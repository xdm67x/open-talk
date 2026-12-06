import ast
import base64
import inspect
import textwrap

import pytest
from test_aec_speaker import pcm, silence, speech
from test_server import connected
from test_session import FORMAT, call, received
from test_wiring import LoudFrameCore, devices, events_until, spied_core  # noqa: F401

from open_talk_mcp import session as session_mod
from open_talk_mcp.aec import EchoCanceller
from open_talk_mcp.audio import FRAME_BYTES, FRAME_SAMPLES
from open_talk_mcp.engine import AudioOut, Transcript
from open_talk_mcp.playback import PlaybackController
from open_talk_mcp.processing import FRAME_MS, SpeechEnd
from open_talk_mcp.providers.fake import FakeEngine
from open_talk_mcp.session import PRE_ROLL_FRAMES, Voice, sessions

pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures("devices")]  # devices: mock audio devices, from test_wiring
SILENCE = bytes(FRAME_BYTES)
CHUNK = {"pcm_base64": base64.b64encode(bytes([9]) * FRAME_BYTES).decode()}


def frame(n):
    return bytes([n % 250 + 1]) * FRAME_BYTES  # never silent


class Engine(FakeEngine):
    """Speaks numbered loud frames (a pull tells them from silence), logs interrupt() and breaks its contract there:
    it emits one more frame from inside interrupt(), which the session must not play."""

    def __init__(self):
        super().__init__()
        self.log, self.spoken, self.fed = [], 0, []  # fed: frames per feed_pcm call

    def _frame(self):
        self.spoken += 1
        return AudioOut(frame(self.spoken))

    def speak_text(self, text, voice_id=None):
        for _ in text:
            self._emit(self._frame())

    def feed_pcm(self, pcm, end_of_speech=False):
        self.fed.append(len(pcm) // FRAME_BYTES)
        super().feed_pcm(pcm, end_of_speech)

    def interrupt(self):
        super().interrupt()
        self.log.append("interrupt")
        self._emit(self._frame())


class Spy(bytearray):  # logs its own clear()
    def __init__(self, name, log):
        super().__init__()
        self.name, self.log = name, log

    def clear(self):
        self.log.append(self.name)
        super().clear()


async def streams(request, sid):  # also a round trip: the notifications sent before it have been handled
    return (await call(request, "voice_session_status", session_id=sid))[1]["streams"]


async def parked(request, monkeypatch, aec=False, vad=False):
    """Start a session on mock devices and park its pump thread: the test then drives ticks and frames itself.
    The VAD is a stub (loud frame = speech) unless `vad`: the real one is slow on CI. Returns the session id, the
    Voice and the speaker's mock stream."""
    monkeypatch.setattr(sessions, "engine_factory", Engine)
    if not vad:
        monkeypatch.setattr(session_mod, "ProcessingCore", LoudFrameCore)
    sid = (await call(request, "voice_session_start", aec=aec))[1]["session_id"]
    voice = sessions.session.voice
    voice._stop.set()
    voice._thread.join()
    return sid, voice, sessions.audio_factory.streams[1]


def loud(frames):
    return [1000] * (frames * FRAME_SAMPLES)


def feed(voice, samples):
    """Capture frames through the pump's step. Returns the index of the frame that stopped playback, if any."""
    cut, data = None, pcm(samples)
    for i, at in enumerate(range(0, len(data), FRAME_BYTES)):
        was = voice.playback.is_playing
        voice._process(data[at : at + FRAME_BYTES])
        if was and not voice.playback.is_playing:
            cut = i
    return cut


async def test_speech_over_the_agent_stops_playback_once_and_the_new_speech_reaches_the_engine(monkeypatch):
    seen = spied_core(monkeypatch)
    async with connected() as (request, notify, inbox):
        sid, voice, speaker = await parked(request, monkeypatch, vad=True)
        engine, playback = voice.engine, voice.playback
        await call(request, "voice_speak_text", session_id=sid, text="x" * 300)  # 250 frames fit the queue, 50 wait in the backlog
        assert playback.is_playing and len(playback.backlog) == 50 * FRAME_BYTES and speaker.pull() == frame(1)
        old = (await call(request, "voice_stream_audio_open", session_id=sid, format=FORMAT))[1]["handle"]
        await notify("voice/stream_audio_chunk", {"handle": old, **CHUNK})  # buffered: the pump is parked
        assert (await streams(request, sid))[old]["queued_chunks"] == 1

        i = feed(voice, speech(20) + silence(30))  # the real VAD fires SpeechStart i frames in
        assert (await streams(request, sid))[old]["queued_chunks"] == 0  # what the agent had streamed is discarded
        voice._tick()  # the backlog retry has nothing, and the frame the engine emitted from interrupt() is not played
        assert not playback.is_playing and not playback.backlog and voice.audio.playback_queue.empty()
        assert speaker.pull() == SILENCE and engine.interrupts == 1

        events = await events_until(request, sid, "transcript")  # the speech reached the engine: its final transcript
        assert [e["type"] for e in events] == ["interrupt_detected", "transcript"]  # once, before the transcript
        assert events[0]["payload"] == {"session_id": sid, "t_ms": i * FRAME_MS}
        [end] = [e for e in seen if isinstance(e, SpeechEnd)]  # one clock: the transcript is the end of the speech the interrupt began
        assert events[1]["payload"]["t_ms"] == end.frame * FRAME_MS > events[0]["payload"]["t_ms"]
        assert engine.fed[0] == min(i + 1, PRE_ROLL_FRAMES)  # pre-roll first, no delay
        await received(request, inbox, 2)
        assert {n.method: n.params for n in inbox} == {f"voice/{e['type']}": e["payload"] for e in events}

        await notify("voice/stream_audio_chunk", {"handle": old, **CHUNK})  # the stream open at the interrupt is stale
        assert (await streams(request, sid))[old] == {"queued_chunks": 0, "dropped_chunks": 1, "closed": False}
        new = (await call(request, "voice_stream_audio_open", session_id=sid, format=FORMAT))[1]["handle"]
        await notify("voice/stream_audio_chunk", {"handle": new, **CHUNK})  # the agent's next utterance plays
        await streams(request, sid)
        voice._tick()
        assert speaker.pull() == bytes([9]) * FRAME_BYTES


async def test_a_second_speech_start_with_nothing_playing_is_not_an_interrupt(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, _ = await parked(request, monkeypatch)
        await call(request, "voice_speak_text", session_id=sid, text="hello")
        assert feed(voice, loud(3) + silence(2)) is not None
        assert feed(voice, loud(3) + silence(2)) is None  # speech again: nothing left to cut
        events = await events_until(request, sid, "transcript", 2)
        assert [e["type"] for e in events] == ["interrupt_detected", "transcript", "transcript"]  # both utterances heard
        assert voice.engine.log == ["interrupt"] and voice.engine.interrupts == 1


async def test_stop_with_nothing_queued_does_not_crash_and_is_playing_follows_the_audio(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch)
        playback = voice.playback
        assert not playback.is_playing
        playback.stop()
        playback.stop()
        playback.expect_audio()  # asked to speak, the TTS is still starting
        assert playback.is_playing
        playback.stop()
        assert not playback.is_playing
        await call(request, "voice_speak_text", session_id=sid, text="ab")
        assert playback.is_playing and speaker.pull() != SILENCE and playback.is_playing  # one frame to go
        assert speaker.pull() != SILENCE and not playback.is_playing  # drained
        voice.audio.stop()  # the devices are gone
        playback.stop()


async def test_the_stop_path_has_no_sleep_or_polling_loop_and_runs_in_the_documented_order(monkeypatch):
    for fn in (PlaybackController.stop, Voice._barge_in):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        called = {getattr(n.func, "attr", getattr(n.func, "id", "")) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.While)] and not called & {"sleep", "wait", "join"}

    async with connected() as (request, _, _):
        sid, voice, _ = await parked(request, monkeypatch)
        log, playback = voice.engine.log, voice.playback
        playback.backlog, playback._reference = Spy("backlog", log), Spy("reference", log)
        real = voice.audio.clear_playback
        voice.audio.clear_playback = lambda: (log.append("clear_playback"), real())
        await call(request, "voice_speak_text", session_id=sid, text="hello")
        assert feed(voice, loud(3)) is not None
        assert log == ["backlog", "clear_playback", "reference", "interrupt"]  # the engine is told after the audio is cut


async def test_stop_detaches_the_aec_reference_and_resyncs_it_to_the_device_clock(monkeypatch):
    refs = []
    monkeypatch.setattr(EchoCanceller, "set_reference", lambda self, pcm: refs.append(pcm))
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch, aec=True)
        await call(request, "voice_speak_text", session_id=sid, text="abcde")  # frames 1 to 5
        speaker.pull(), speaker.pull()
        voice._tick()
        assert b"".join(refs) == frame(1) + frame(2)  # released as the device consumed them
        speaker.pull()  # frame 3 played, not yet released
        voice.playback.stop()

        await call(request, "voice_speak_text", session_id=sid, text="yz")  # frames 6 and 7
        voice._tick()
        assert len(refs) == 1  # released early: frame 3's leftover would push frame 6 out before it played
        for n in (6, 7):
            speaker.pull()
            voice._tick()
            assert refs[-1] == frame(n)  # frames 4 and 5 (the old reference) never reach the AEC
        assert len(refs) == 3


async def test_an_interim_transcript_is_stamped_with_the_capture_clock_when_the_session_handles_it(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, _ = await parked(request, monkeypatch)
        feed(voice, loud(3) + silence(2))  # SpeechEnd at frame 3: the engine's final is stamped with its capture time
        voice._on_event(Transcript("par", False, 999_999))  # the engine's own t_ms is dropped: 5 frames have been processed
        events = await events_until(request, sid, "transcript", 2)
        assert [(e["payload"]["is_final"], e["payload"]["t_ms"]) for e in events] == [(True, 3 * FRAME_MS), (False, 5 * FRAME_MS)]


async def test_a_reply_that_fails_leaves_nothing_to_interrupt_and_a_normal_one_still_does(monkeypatch):
    def boom(text, voice_id=None):
        raise RuntimeError("synthesis failed")

    async with connected() as (request, _, _):
        sid, voice, _ = await parked(request, monkeypatch)
        speak, voice.engine.speak_text = voice.engine.speak_text, boom
        assert (await call(request, "voice_speak_text", session_id=sid, text="hello"))[0]  # a tool error, no audio is coming
        assert not voice.playback.is_playing
        assert feed(voice, loud(3) + silence(2)) is None  # the user speaks: heard, but nothing to interrupt
        voice.engine.speak_text = speak
        assert not (await call(request, "voice_speak_text", session_id=sid, text="hello"))[0]
        assert feed(voice, loud(3) + silence(2)) is not None  # a reply with audio, then speech over it: one barge-in
        events = await events_until(request, sid, "transcript", 2)
        assert [e["type"] for e in events] == ["error", "transcript", "interrupt_detected", "transcript"]


async def test_a_reply_that_fails_after_some_audio_does_not_cut_that_audio(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch)

        def half(text, voice_id=None):
            voice.engine._emit(AudioOut(frame(1)))
            raise RuntimeError("late failure")

        voice.engine.speak_text = half
        assert (await call(request, "voice_speak_text", session_id=sid, text="hello"))[0]
        assert voice.playback.is_playing and speaker.pull() == frame(1)  # the accepted frame still plays
        assert not voice.playback.is_playing
