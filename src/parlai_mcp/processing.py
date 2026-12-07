"""Processing core: WebRTC noise suppression, then Silero VAD, on 20 ms PCM frames.

Entry points: ProcessingCore (load, process), SpeechStart, SpeechEnd, FRAME_MS and ProcessingError.
No network: the NS has no model file and the Silero model ships inside the pysilero-vad wheel.
PARLAI_VAD_MODEL points at another ggml Silero model file instead.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from parlai_mcp.audio import FRAME_BYTES, RATE, SAMPLE_WIDTH

VAD_MODEL_ENV = "PARLAI_VAD_MODEL"
FRAME_MS = FRAME_BYTES // SAMPLE_WIDTH * 1000 // RATE
_NS_BYTES = RATE // 100 * SAMPLE_WIDTH  # the WebRTC NS only takes 10 ms blocks
START_PROB, END_PROB = 0.5, 0.35  # Silero's defaults; the lower end threshold stops flicker on word tails
# 3 frames span two VAD chunks: a click must not cut the agent's playback, yet it pauses within 100 ms (bargein.py).
START_FRAMES = 3
# Measured with the NS and VAD tail: pauses up to ~240 ms stay in one turn, yet SpeechEnd lands ~360 ms after
# the speech stops, inside the 200-400 ms endpoint budget of docs/market-analysis.md (it adds to every turn).
HANGOVER_FRAMES = 10


class ProcessingError(Exception):
    """The noise suppressor or the VAD model could not be loaded."""


@dataclass(frozen=True)
class SpeechStart:
    frame: int  # 0-based index of the frame (FRAME_MS each, counted from construction) that fired the event


@dataclass(frozen=True)
class SpeechEnd:
    frame: int  # same index; fires once the VAD has reported silence for HANGOVER_FRAMES frames


Event = SpeechStart | SpeechEnd


class ProcessingCore:
    """Feed it consecutive audio-engine frames; it returns the speech events each frame triggers.

    Not thread-safe. Models load lazily on the first frame (or `load()`), so construction never fails.
    """

    def __init__(self, model_path: str | Path | None = None):
        self._model_path = model_path or os.environ.get(VAD_MODEL_ENV)  # None: the model in the wheel
        self._rtc = self._ns = self._vad = None
        self._pending = bytearray()  # denoised audio the VAD cannot use yet: it wants 512-sample chunks
        self._prob = 0.0  # latest VAD probability, held until the next chunk completes
        self._frame = 0
        self._speaking = False
        self._run = 0  # consecutive frames that contradict the current state

    def load(self) -> None:
        """Load the noise suppressor and the VAD model; raise ProcessingError if either fails."""
        if self._vad is not None:
            return
        try:
            from livekit import rtc
            from pysilero_vad import SileroVoiceActivityDetector

            ns = rtc.AudioProcessingModule(noise_suppression=True)
            vad = SileroVoiceActivityDetector(*([self._model_path] if self._model_path else []))
        except Exception as exc:
            raise ProcessingError(f"cannot load noise suppression / VAD (model: {self._model_path or 'bundled'}): {exc}") from exc
        self._rtc, self._ns, self._vad = rtc, ns, vad

    @property
    def probability(self) -> float:
        """The VAD's latest speech probability (0-1): the chunk that ended last, as process() left it."""
        return self._prob

    def reset(self) -> None:
        """Forget the speech in progress, without an event: the next start is judged afresh (a rejected barge-in)."""
        self._speaking, self._run = False, 0

    def process(self, pcm_frame: bytes) -> list[Event]:
        """One audio-engine frame (FRAME_BYTES of 16 kHz int16 mono) in, zero or one event out."""
        if len(pcm_frame) != FRAME_BYTES:
            raise ValueError(f"expected one {FRAME_MS} ms frame of {FRAME_BYTES} bytes, got {len(pcm_frame)}")
        self.load()
        for i in range(0, FRAME_BYTES, _NS_BYTES):
            block = self._rtc.AudioFrame(bytearray(pcm_frame[i : i + _NS_BYTES]), RATE, 1, _NS_BYTES // SAMPLE_WIDTH)
            self._ns.process_stream(block)  # in place
            self._pending += bytes(block.data)
        chunk = self._vad.chunk_bytes()
        while len(self._pending) >= chunk:
            self._prob = self._vad(bytes(self._pending[:chunk]))
            del self._pending[:chunk]

        index, self._frame = self._frame, self._frame + 1
        contradicts = self._prob < END_PROB if self._speaking else self._prob >= START_PROB
        self._run = self._run + 1 if contradicts else 0
        if self._run < (HANGOVER_FRAMES if self._speaking else START_FRAMES):
            return []
        self._speaking, self._run = not self._speaking, 0
        return [(SpeechStart if self._speaking else SpeechEnd)(index)]
