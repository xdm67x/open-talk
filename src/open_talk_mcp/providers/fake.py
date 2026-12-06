"""Deterministic SpeechEngine for tests and CI: no model, no thread, everything runs in the caller."""

from types import SimpleNamespace

from open_talk_mcp.audio import FRAME_BYTES, RATE, SAMPLE_WIDTH
from open_talk_mcp.engine import AudioOut, AudioStream, SpeechEngine, Transcript

TRANSCRIPT = "fake transcript"


class FakeEngine(SpeechEngine):
    """A fixed final transcript per end-of-speech chunk, a silent 20 ms frame per character spoken, streams played as is."""

    def __init__(self):
        self._emit, self._fed = None, 0  # callback; samples received so far (behind its informational t_ms)
        self.interrupts = 0  # calls to interrupt()

    def start(self, session, on_event) -> None:
        self._emit = on_event

    def feed_pcm(self, pcm: bytes, end_of_speech: bool = False) -> None:
        self._fed += len(pcm) // SAMPLE_WIDTH
        if end_of_speech:
            self._emit(Transcript(TRANSCRIPT, True, self._fed * 1000 // RATE))

    def speak_text(self, text: str, voice_id: str | None = None) -> None:
        for _ in text:
            self._emit(AudioOut(bytes(FRAME_BYTES)))

    def open_audio_stream(self, format) -> AudioStream:
        return SimpleNamespace(write=lambda pcm: self._emit(AudioOut(pcm)), close=lambda: None)

    def interrupt(self) -> None:
        self.interrupts += 1  # nothing outlives a call: speak_text and stream writes emit synchronously in their caller

    def close(self) -> None:
        pass
