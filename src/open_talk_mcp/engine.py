"""The SpeechEngine seam: what a session needs from a speech provider, nothing model-specific.

Entry points: SpeechEngine, AudioStream, Transcript, AudioOut. It serves both provider families with no MCP contract
change: a pipeline (STT, agent, TTS) waits for end_of_speech, reports a final Transcript and turns speak_text into
AudioOut; a native speech-to-speech model takes every chunk, ignores end_of_speech and reports both events itself
(speak_text and open_audio_stream may raise if it cannot take text or agent audio).
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from open_talk_mcp.protocol import AudioFormat


@dataclass(frozen=True)
class Transcript:
    text: str
    is_final: bool
    t_ms: int  # informational (e.g. ms of audio fed to feed_pcm() since start()): the session overwrites it with the capture-clock time


@dataclass(frozen=True)
class AudioOut:
    pcm: bytes  # PCM int16 mono 16 kHz, the only format the audio engine plays (it has no resampler)



class AudioStream(Protocol):
    def write(self, pcm: bytes) -> None: ...  # one chunk of the agent's audio, in the format given at open

    def close(self) -> None: ...  # the agent closed the stream and every chunk was written


class SpeechEngine(ABC):
    """A speech provider. feed_pcm and interrupt are called from the session's audio thread, the other methods from the event loop;
    on_event may be called from any thread between start and close. Every method must return promptly (load models
    and synthesize off the caller's thread). An exception becomes a voice/error with a generic message, never a crash.
    Audio out is PCM int16 mono 16 kHz: a TTS at another rate (Kokoro is 24 kHz) converts inside the provider.
    """

    @abstractmethod
    def start(self, session, on_event: Callable[[Transcript | AudioOut], None]) -> None:
        """Begin serving `session` (its id and arguments, e.g. language); report events through on_event."""

    @abstractmethod
    def feed_pcm(self, pcm: bytes, end_of_speech: bool = False) -> None:
        """Captured user audio, in order, whole 16-bit samples; end_of_speech marks the last chunk of an utterance."""

    @abstractmethod
    def speak_text(self, text: str, voice_id: str | None = None) -> None:
        """Synthesize `text` and report it as AudioOut events."""

    @abstractmethod
    def open_audio_stream(self, format: AudioFormat) -> AudioStream:
        """Accept audio produced by the agent itself; it comes back out as AudioOut events."""

    def interrupt(self) -> None:
        """Barge-in: cancel any synthesis in progress and drop any audio not yet emitted. Idempotent, returns promptly,
        callable from any thread. After it returns NO audio belonging to a request made before the call may be emitted.
        The default does nothing, so a provider that cannot cancel keeps working (the session then mutes its stale audio).
        """

    @abstractmethod
    def close(self) -> None:
        """Release everything. Idempotent, and safe after a start() that failed."""
