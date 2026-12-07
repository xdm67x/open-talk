"""The agent's audio on its way to the speaker, and its immediate stop (barge-in).

Entry points: PlaybackController (expect_audio, play, pause, resume, stop, is_playing, is_sounding, backlog).
"""

import threading

from parley_mcp.audio import FRAME_BYTES, SAMPLE_WIDTH, AudioEngine


class PlaybackController:
    """Offers the agent's PCM to AudioEngine.play() and keeps what the queue refuses in `backlog` (play() is retried
    on every pump tick). The echo canceller's reference is not kept here: the output callback hands it every block the
    device gets (AudioEngine's `on_output`), silence included.

    One lock covers all of it, so stop() is atomic against an engine thread calling play(): that audio is either
    flushed with the rest or dropped, never played after the stop. Lock order: this one, then AudioEngine's (the
    audio callback takes only the latter).

    is_playing: True from expect_audio() (the agent asked to speak) until the first audio is accepted or stop(), then
    while accepted audio is queued, in the backlog or not yet handed to the device (the last block handed over may
    still sound a few ms). False after stop() and once everything was handed over. A pause keeps it True.
    is_sounding: playing and not paused, i.e. the agent's voice can be on its way to the microphone.
    """

    def __init__(self, audio_engine: AudioEngine, on_accept=None):
        """`on_accept()`: called under the lock after each accept."""
        self.audio, self._on_accept = audio_engine, on_accept
        self.backlog = bytearray()  # audio the playback queue refused, oldest first
        self._offer = audio_engine.playback_queue.maxsize * FRAME_BYTES
        self._accepted = 0  # samples accepted by the queue, on the device's `position` clock
        self._awaiting = self._muted = False  # asked to speak, nothing accepted yet / stopped, nothing asked since
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._awaiting or bool(self.backlog) or self.audio.position < self._accepted

    @property
    def is_sounding(self) -> bool:
        return self.is_playing and not self.audio.paused

    def pause(self) -> None:
        """Silence the agent now, keeping everything queued: resume() plays on from the same sample. Never waits."""
        self.audio.paused = True

    def resume(self) -> None:
        self.audio.paused = False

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
            del self.backlog[:accepted]
            self._accepted += accepted // SAMPLE_WIDTH
            self._awaiting = False
            if self._on_accept:
                self._on_accept()

    def stop(self) -> None:
        """Cut the audio now and mute engine audio until expect_audio(). Fine when nothing plays; never waits.

        `_accepted` follows the device clock: what was flushed never reaches `position`, so is_playing turns False now.
        """
        with self._lock:
            self.backlog.clear()
            self.audio.clear_playback()
            self._accepted = self.audio.position
            self._awaiting, self._muted = False, True
            self.audio.paused = False  # nothing left to hold: the next reply must play
