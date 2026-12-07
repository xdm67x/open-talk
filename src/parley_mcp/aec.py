"""Acoustic echo cancellation: the WebRTC AEC3 of livekit's AudioProcessingModule, fed by the agent's playback.

Entry points: EchoCanceller (set_reference, process, load) and AecError. Pipeline order: capture -> AEC -> NS/VAD.
No model file: AEC3 is compiled into the livekit wheel, so nothing is downloaded and nothing leaves the machine.
Lock-free: set_reference (playback side) only appends to a bounded deque and process (capture side) only pops
from it, so neither side ever waits for the other or calls into the audio engine: they cannot deadlock.

Alignment: the reference must be continuous, every block the device played, silence included, as the output
callback hands it over. The deque then pairs the n-th 10 ms of mic with the n-th 10 ms of playback whatever the
timing of either side, so the delay AEC3 sees is the device round trip and stays put. Agent audio alone, released
when the capture side gets round to it, re-anchors that pairing at every reply on the capture timing (PortAudio
delivers macOS input in bursts, the pump stalls): AEC3 then chases a moving delay and the agent hears itself.
"""

import collections

from parley_mcp.audio import FRAME_BYTES, RATE, SAMPLE_WIDTH

_BLOCK = RATE // 100 * SAMPLE_WIDTH  # bytes in 10 ms: the WebRTC APM only takes 10 ms blocks
MAX_REFERENCE_BLOCKS = 100  # 1 s: far above any device round trip; a stalled capture side drops the oldest, not the newest
DEFAULT_DELAY_MS = 50  # typical output + input buffering with 20 ms PortAudio blocks on a laptop


class AecError(Exception):
    """The WebRTC echo canceller could not be built."""


class EchoCanceller:
    """Feed it the playback audio (`set_reference`) and the mic frames (`process`); it returns the mic minus the echo.

    `stream_delay_ms` is the device round trip, from a sample reaching `set_reference` to its echo reaching the mic:
    AEC3 starts its alignment from it, which shortens the convergence. Lazy: nothing loads before the first frame.
    """

    def __init__(self, stream_delay_ms: int = DEFAULT_DELAY_MS):
        self._delay_ms = stream_delay_ms
        self._rtc = self._apm = None
        self._refs = collections.deque(maxlen=MAX_REFERENCE_BLOCKS)  # 10 ms blocks; a full deque drops its oldest
        self._tail = bytearray()  # reference bytes short of a whole block, touched by set_reference only

    def load(self) -> None:
        """Build the echo canceller; raise AecError if it fails."""
        if self._apm is not None:
            return
        try:
            from livekit import rtc

            apm = rtc.AudioProcessingModule(echo_cancellation=True)  # NS is ProcessingCore's job, not ours
            apm.set_stream_delay_ms(self._delay_ms)
        except Exception as exc:
            raise AecError(f"cannot build the WebRTC echo canceller: {exc}") from exc
        self._rtc, self._apm = rtc, apm

    def set_reference(self, pcm: bytes) -> None:
        """Queue audio the speaker is playing, at playback pace, silence included; any whole number of 16-bit samples."""
        if len(pcm) % SAMPLE_WIDTH:
            raise ValueError("PCM must be whole 16-bit samples")
        self._tail += pcm
        while len(self._tail) >= _BLOCK:
            self._refs.append(bytes(self._tail[:_BLOCK]))
            del self._tail[:_BLOCK]

    def process(self, pcm_frame: bytes) -> bytes:
        """One mic frame (FRAME_BYTES of 16 kHz int16 mono) in, the same size out, echo removed.

        The output trails the input by a fixed 8 ms (measured: AEC3 buffers whole 4 ms blocks).
        """
        if len(pcm_frame) != FRAME_BYTES:
            raise ValueError(f"expected one frame of {FRAME_BYTES} bytes, got {len(pcm_frame)}")
        self.load()
        out = bytearray()
        for i in range(0, FRAME_BYTES, _BLOCK):
            try:
                ref = self._refs.popleft()
            except IndexError:
                ref = bytes(_BLOCK)  # silence: the agent is not speaking
            self._apm.process_reverse_stream(self._frame(ref))
            mic = self._frame(pcm_frame[i : i + _BLOCK])
            self._apm.process_stream(mic)  # in place
            out += mic.data
        return bytes(out)

    def _frame(self, block: bytes):
        return self._rtc.AudioFrame(bytearray(block), RATE, 1, _BLOCK // SAMPLE_WIDTH)
