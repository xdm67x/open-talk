"""The agent's audio on its way to the speaker, and its immediate stop (barge-in).

Entry points: PlaybackController (expect_audio, play, release_reference, stop, is_playing, backlog).
"""

import threading

from open_talk_mcp.audio import FRAME_BYTES, SAMPLE_WIDTH, AudioEngine


class PlaybackController:
    """Offers the agent's PCM to AudioEngine.play() and keeps what the queue refuses in `backlog` (play() is retried
    on every pump tick). With an echo canceller, accepted audio is also copied to `_reference` and handed to it as the
    device consumes it (AudioEngine.position), so the AEC hears what really played.

    One lock covers all of it, so stop() is atomic against an engine thread calling play(): that audio is either
    flushed with the rest or dropped, never played after the stop. Lock order: this one, then AudioEngine's (the
    audio callback takes only the latter).

    is_playing: True from expect_audio() (the agent asked to speak) until the first audio is accepted or stop(), then
    while accepted audio is queued, in the backlog or not yet handed to the device (the last block handed over may
    still sound a few ms). False after stop() and once everything was handed over.
    """

    def __init__(self, audio_engine: AudioEngine, set_reference=None, on_accept=None):
        """`set_reference(pcm)`: the AEC's (None without AEC). `on_accept()`: called under the lock after each accept."""
        self.audio, self._set_reference, self._on_accept = audio_engine, set_reference, on_accept
        self.backlog = bytearray()  # audio the playback queue refused, oldest first
        self._offer = audio_engine.playback_queue.maxsize * FRAME_BYTES
        self._reference = bytearray()  # accepted audio not yet given to the AEC
        self._released = self._accepted = 0  # samples given to the AEC / accepted by the queue
        self._awaiting = self._muted = False  # asked to speak, nothing accepted yet / stopped, nothing asked since
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._awaiting or bool(self.backlog) or self.audio.position < self._accepted

    def expect_audio(self) -> None:
        """The agent asked to speak: play its audio again (stop() muted it) and count as playing until it arrives."""
        with self._lock:
            self._awaiting, self._muted = True, False

    def cancel_expect(self) -> None:
        """The reply produced no audio (the engine call failed): stop counting as playing because of it. No condition
        needed: the first accepted audio already cleared the flag, and audio queued or in the backlog still counts.
        Does not mute and does not touch that audio."""
        with self._lock:
            self._awaiting = False

    def play(self, pcm: bytes = b"") -> None:
        """Queue `pcm` behind the backlog and offer the backlog to the playback queue. Dropped while muted."""
        if len(pcm) % SAMPLE_WIDTH:
            raise ValueError("engine audio must be whole 16-bit samples")
        with self._lock:
            if self._muted:
                return
            self.backlog += pcm
            accepted = self.audio.play(bytes(self.backlog[: self._offer]))
            if not accepted:
                return
            if self._set_reference:
                self._reference += self.backlog[:accepted]
            del self.backlog[:accepted]
            self._accepted += accepted // SAMPLE_WIDTH
            self._awaiting = False
            if self._on_accept:
                self._on_accept()

    def release_reference(self) -> None:
        """Give the AEC the audio the device consumed since the last call."""
        with self._lock:
            n = min(self.audio.position - self._released, len(self._reference) // SAMPLE_WIDTH)
            chunk = bytes(self._reference[: n * SAMPLE_WIDTH])
            del self._reference[: len(chunk)]
            self._released += n
        if chunk:
            self._set_reference(chunk)

    def stop(self) -> None:
        """Cut the audio now and mute engine audio until expect_audio(). Fine when nothing plays; never waits.

        The reference is detached and `_released` follows the device clock: samples that played before the flush
        must not make the next utterance's reference be released early.
        """
        with self._lock:
            self.backlog.clear()
            self.audio.clear_playback()
            self._reference.clear()
            self._released = self._accepted = self.audio.position
            self._awaiting, self._muted = False, True
