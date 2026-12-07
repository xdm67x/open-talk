import ast
import base64
import inspect
import math
import textwrap

import pytest
from test_aec_speaker import pcm, silence, speech
from test_server import connected
from test_session import FORMAT, call, received
from test_wiring import LoudFrameCore, devices, events_until, spied_core  # noqa: F401

from parley_mcp import session as session_mod
from parley_mcp.aec import EchoCanceller
from parley_mcp.audio import FRAME_BYTES, FRAME_SAMPLES
from parley_mcp.bargein import CONFIRM_FRAMES, MAX_STRIKES
from parley_mcp.engine import AudioOut, Transcript
from parley_mcp.playback import PlaybackController
from parley_mcp.processing import FRAME_MS, START_FRAMES, SpeechEnd, SpeechStart
from parley_mcp.providers.fake import FakeEngine
from parley_mcp.session import PRE_ROLL_FRAMES, Voice, sessions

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
    voice = sessions.active.voice
    voice._stop.set()
    voice._thread.join()
    return sid, voice, sessions.audio_factory.streams[1]


def loud(frames):
    return [1000] * (frames * FRAME_SAMPLES)


def over(voice):
    """A user talking over the agent: loud long enough to outlive its echo once it is paused (bargein.py), as many
    frames as the stub VAD needs to confirm the barge-in."""
    return loud(voice.drain + 1 + CONFIRM_FRAMES)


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

        i = feed(voice, speech(20) + silence(30))  # the real VAD fires SpeechStart, the agent pauses, the speech outlives
        # its echo: confirmed and cut i frames in
        assert (await streams(request, sid))[old]["queued_chunks"] == 0  # what the agent had streamed is discarded
        voice._tick()  # the backlog retry has nothing, and the frame the engine emitted from interrupt() is not played
        assert not playback.is_playing and not playback.backlog and voice.audio.playback_queue.empty()
        assert speaker.pull() == SILENCE and engine.interrupts == 1

        events = await events_until(request, sid, "transcript")  # the speech reached the engine: its final transcript
        assert [e["type"] for e in events] == ["interrupt_detected", "transcript"]  # once, before the transcript
        [start] = [e for e in seen if isinstance(e, SpeechStart)]  # when the user began, not when it was confirmed
        assert start.frame < i and events[0]["payload"] == {"session_id": sid, "t_ms": start.frame * FRAME_MS}
        [end] = [e for e in seen if isinstance(e, SpeechEnd)]  # one clock: the transcript is the end of the speech the interrupt began
        assert events[1]["payload"]["t_ms"] == end.frame * FRAME_MS > events[0]["payload"]["t_ms"]
        assert engine.fed[0] == PRE_ROLL_FRAMES + i - start.frame  # the pre-roll and what the verification held, at once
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
        assert feed(voice, over(voice) + silence(2)) is not None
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
        playback.backlog = Spy("backlog", log)
        real = voice.audio.clear_playback
        voice.audio.clear_playback = lambda: (log.append("clear_playback"), real())
        await call(request, "voice_speak_text", session_id=sid, text="hello")
        assert feed(voice, over(voice)) is not None
        assert log == ["backlog", "clear_playback", "interrupt"]  # the engine is told after the audio is cut


async def test_the_aec_reference_is_every_block_the_device_played_silence_and_stops_included(monkeypatch):
    refs = []
    monkeypatch.setattr(EchoCanceller, "set_reference", lambda self, pcm: refs.append(pcm))
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch, aec=True)
        played = [speaker.pull()]  # before the agent speaks
        await call(request, "voice_speak_text", session_id=sid, text="abcde")  # frames 1 to 5
        played += [speaker.pull(), speaker.pull()]
        voice.playback.stop()  # frames 3 to 5 are flushed: they never play
        played += [speaker.pull()]
        await call(request, "voice_speak_text", session_id=sid, text="y")  # frame 6
        played += [speaker.pull(), speaker.pull()]  # then an underrun
        assert played == [SILENCE, frame(1), frame(2), SILENCE, frame(6), SILENCE]
        assert refs == played  # handed over by the output callback, at its pace: no pump tick is involved


class Deaf:
    """Stands in for ProcessingCore when the AEC is under test: hears nothing."""

    def process(self, frame):
        return []


def energy(data):
    samples = memoryview(data).cast("h")
    return sum(s * s for s in samples) / len(samples)


async def test_the_echo_of_every_reply_stays_cancelled_whatever_the_capture_timing(monkeypatch):
    """A simulated room on a 1 ms clock, no device: the speaker emits each block the output callback took 15 ms later,
    the mic hears it at full level, PortAudio delivers the mic in 100 ms bursts (macOS, latency 'high') and the pump
    stalls 60-80 ms as each reply starts and midway. Measured on this room: a reference of agent audio only, released
    by the pump, left -29 and -21 dB of echo on the 2nd and 3rd replies (VAD p 0.81: the agent cut itself off); the
    continuous reference from the output callback leaves -65 and -69 dB."""
    monkeypatch.setattr(session_mod, "ProcessingCore", Deaf)  # the AEC is under test, not the VAD
    async with connected() as (request, _, _):
        _, voice, speaker = await parked(request, monkeypatch, aec=True, vad=True)  # vad=True: keep Deaf
        real, measured = voice.aec.process, []  # (raw mic, after the AEC) energy of each frame, in capture order

        def cancel(frame):
            out = real(frame)
            measured.append((energy(frame), energy(out)))
            return out

        voice.aec.process = cancel
        replies = {1000: speech(100, seed=1), 4000: speech(100, seed=2, start=1), 7000: speech(100, seed=3, start=2)}
        stalls = [(990, 1050), (2000, 2080), (3990, 4050), (5000, 5080), (6990, 7050), (8000, 8080)]
        sps, emitted, mic, captured, deadline = FRAME_SAMPLES // FRAME_MS, [0] * 10_100 * 16, [], 0, None
        for t in range(10_000):
            if t in replies:
                voice.playback.expect_audio()
                voice.playback.play(pcm(replies[t]))
            if t % FRAME_MS == 0:
                emitted[(t + 15) * sps : (t + 15) * sps + FRAME_SAMPLES] = memoryview(speaker.pull()).cast("h")
            if t and t % 100 == 0:  # a burst: every frame captured since the last one
                mic += [pcm(emitted[at : at + FRAME_SAMPLES]) for at in range(captured, t * sps, FRAME_SAMPLES)]
                captured = t * sps
            if any(a <= t < b for a, b in stalls):
                continue
            while True:  # Voice._run: a tick, then the next frame or a 20 ms timeout
                if deadline is None:
                    voice._tick()
                    deadline = t + FRAME_MS
                if mic:
                    voice._process(mic.pop(0))
                    deadline = None
                elif t >= deadline:
                    deadline = None
                else:
                    break
        for start in (4000, 7000):  # the 2nd and 3rd replies: a new reply must not re-anchor the alignment
            frames = measured[start // FRAME_MS : start // FRAME_MS + 100]
            raw, left = sum(f[0] for f in frames), sum(f[1] for f in frames)
            assert 10 * math.log10((left + 1) / raw) < -45




async def queued(request, sid):  # also a round trip: what the pump posted to the event loop has been handled
    return (await call(request, "voice_next_event", session_id=sid, timeout_ms=0))[1]["events"]


async def false_barge_ins(request, sid):
    return (await call(request, "voice_session_status", session_id=sid))[1]["false_barge_ins"]


async def test_an_echo_burst_pauses_the_agent_which_then_resumes_where_it_stopped_and_nothing_is_heard(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch)
        await call(request, "voice_speak_text", session_id=sid, text="abcdef")  # frames 1 to 6
        assert speaker.pull() == frame(1)
        assert feed(voice, loud(3)) is None  # its residual echo scores as speech: a candidate, and the agent pauses...
        assert speaker.pull() == SILENCE and voice.playback.is_playing  # ...at once, with nothing flushed
        feed(voice, silence(1))  # the "speech" ends before it could outlive the echo: dropped
        assert [speaker.pull() for _ in range(5)] == [frame(n) for n in range(2, 7)]  # on from the frame it paused on
        assert voice.engine.fed == [] and voice.engine.interrupts == 0  # no transcript of itself, nothing cancelled
        assert await queued(request, sid) == [] and await false_barge_ins(request, sid) == 1


class Passthrough:
    """Stands in for EchoCanceller: the mock devices have no echo to remove."""

    def set_reference(self, pcm):
        pass

    def process(self, frame):
        return frame


async def test_a_short_burst_does_not_even_pause_the_agent_while_the_aec_warms_up_or_after_a_false_start(monkeypatch):
    monkeypatch.setattr(session_mod, "EchoCanceller", Passthrough)
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch, aec=True)
        await call(request, "voice_speak_text", session_id=sid, text="abcdefgh")  # frames 1 to 8
        assert speaker.pull() == frame(1)
        feed(voice, loud(3))  # the canceller has heard 20 ms of the agent: one strike, 6 frames in a row to pause it
        assert speaker.pull() == frame(2)  # never paused
        feed(voice, silence(1))  # dropped: a second strike, 12 frames now
        feed(voice, loud(9))
        assert speaker.pull() == frame(3)
        feed(voice, silence(1))
        assert voice.engine.fed == [] and await queued(request, sid) == [] and await false_barge_ins(request, sid) == 2
        while speaker.pull() != SILENCE:  # the reply ends; once its echo has drained the next one starts afresh
            feed(voice, silence(1))
        feed(voice, silence(voice.drain + 1))
        assert voice._strikes == 0


async def test_an_echo_that_keeps_leaking_leaves_the_reply_uninterruptible_rather_than_stuttering(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch)
        await call(request, "voice_speak_text", session_id=sid, text="x" * 40)
        for onset in (3, 6, 12):  # each false start pauses the agent, then each needs twice the run of the one before
            feed(voice, loud(onset - START_FRAMES))  # the stub fires on a first loud frame, counted as the START_FRAMES-th
            assert not voice.audio.paused
            feed(voice, loud(1))
            assert voice.audio.paused
            feed(voice, silence(1))  # it fades: rejected, the agent resumes
            assert not voice.audio.paused
        assert voice._strikes == MAX_STRIKES
        feed(voice, loud(40))  # past MAX_STRIKES, however long: this reply plays on
        assert not voice.audio.paused and speaker.pull() != SILENCE
        assert voice.engine.fed == [] and voice.engine.interrupts == 0 and await queued(request, sid) == []
        assert await false_barge_ins(request, sid) == MAX_STRIKES


async def test_its_own_last_words_heard_after_it_finished_are_not_transcribed_but_the_user_then_is(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice, speaker = await parked(request, monkeypatch)
        await call(request, "voice_speak_text", session_id=sid, text="ab")
        feed(voice, silence(1))  # heard while it plays
        speaker.pull(), speaker.pull()  # finished: its echo still drains for voice.drain frames
        feed(voice, silence(1) + loud(3) + silence(2))  # that tail scores as speech: held, then dropped
        assert voice.engine.fed == [] and await queued(request, sid) == [] and await false_barge_ins(request, sid) == 1
        feed(voice, loud(3) + silence(2))  # the user, once the echo has drained: a turn as usual, at once
        events = await events_until(request, sid, "transcript")
        assert [e["type"] for e in events] == ["transcript"] and voice.engine.fed[0] <= PRE_ROLL_FRAMES  # nothing held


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
        assert feed(voice, over(voice) + silence(2)) is not None  # a reply with audio, then speech over it: one barge-in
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
