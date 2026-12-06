import base64

import anyio
import pytest
from test_server import connected
from test_session import FORMAT, call
from test_wiring import devices  # noqa: F401 - a fixture: mock audio devices on the `sessions` singleton

from open_talk_mcp import session as session_mod
from open_talk_mcp.audio import FRAME_SAMPLES
from open_talk_mcp.processing import FRAME_MS, ProcessingError, SpeechEnd, SpeechStart
from open_talk_mcp.providers.fake import FakeEngine
from open_talk_mcp.session import ERRORS, PRE_ROLL_FRAMES, STREAM_CHUNKS, sessions

# The pump thread is parked and the tests drive Voice._tick / _process themselves (as test_playback.py does), with
# the VAD and the AEC stubbed: nothing here depends on thread timing, except where a test says it does not park it.
pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures("devices")]
SECRET = "/home/someone/models/secret.onnx"


def frame(n):
    return n.to_bytes(2, "little") * FRAME_SAMPLES  # one 20 ms frame, unique per n, never silent


LOUD = frame(0xFFFF)


class Core:
    """Stands in for ProcessingCore: the LOUD frame is speech, any other frame ends it."""

    speaking = False

    def process(self, frame):
        was, self.speaking = self.speaking, frame == LOUD
        return [SpeechStart(0) if self.speaking else SpeechEnd(0)] if was != self.speaking else []


class BoomCore:
    def process(self, frame):
        raise ProcessingError(f"cannot load the VAD (model: {SECRET})")


class AecSpy:
    """Stands in for EchoCanceller: records what the session hands over as the reference."""

    def __init__(self):
        self.reference = []

    def set_reference(self, pcm):
        self.reference.append(pcm)

    def process(self, frame):
        return frame


class Recorder(FakeEngine):
    def __init__(self):
        super().__init__()
        self.fed = []  # (pcm, end_of_speech) per feed_pcm call

    def feed_pcm(self, pcm, end_of_speech=False):
        self.fed.append((pcm, end_of_speech))
        super().feed_pcm(pcm, end_of_speech)


async def parked(request, monkeypatch, core=Core, engine=FakeEngine, **args):
    """Start a session on mock devices and park its pump thread. Returns the session id and the Voice."""
    monkeypatch.setattr(sessions, "engine_factory", engine)
    monkeypatch.setattr(session_mod, "ProcessingCore", core)
    sid = (await call(request, "voice_session_start", **{"aec": False, **args}))[1]["session_id"]
    voice = sessions.active.voice
    voice._stop.set()
    voice._thread.join()
    return sid, voice


def step(voice, frame):
    """One iteration of the pump loop (Voice._run) on a frame that was just captured."""
    voice._tick()
    voice._try("processing_error", voice._process, frame)


async def events(request, sid):  # also a round trip: what the pump posted to the event loop has been handled
    return (await call(request, "voice_next_event", session_id=sid, timeout_ms=0))[1]["events"]


async def test_an_agent_stream_keeps_its_order_across_the_backlog_and_the_aec_reference_is_what_the_device_consumed(monkeypatch):
    monkeypatch.setattr(session_mod, "EchoCanceller", AecSpy)
    async with connected() as (request, notify, _):
        sid, voice = await parked(request, monkeypatch, aec=True)
        speaker, frames = sessions.audio_factory.streams[1], [frame(n) for n in range(1, 5 * STREAM_CHUNKS + 1)]  # 320 frames
        handle = (await call(request, "voice_stream_audio_open", session_id=sid, format=FORMAT))[1]["handle"]
        for i in range(0, len(frames), 5):  # a full stream buffer, more than the playback queue (250 frames) and the backlog hold
            await notify("voice/stream_audio_chunk", {"handle": handle, "pcm_base64": base64.b64encode(b"".join(frames[i : i + 5])).decode()})
        await call(request, "voice_session_status", session_id=sid)  # round trip: every chunk is buffered
        voice._tick()
        assert voice.playback.backlog and sessions.active.streams[handle].chunks  # the rest waits in the backlog and in the buffer
        consumed, reference = [], voice.aec.reference
        for _ in frames:
            consumed.append(speaker.pull())
            voice._tick()
            assert b"".join(reference) == b"".join(consumed)  # released as the device played it: never ahead, nothing lost
        assert consumed == frames  # and in order


@pytest.mark.parametrize(("refuse", "opened"), [("input", 0), ("output", 1)])
async def test_a_device_that_refuses_16_khz_leaves_no_session_and_no_open_stream(refuse, opened):
    factory = sessions.audio_factory
    factory.refuse = refuse
    async with connected() as (request, _, _):
        err, text = await call(request, "voice_session_start")
        assert err and text == f"voice_session_start failed: {ERRORS['audio_error']}"  # no device, no driver message
        assert sessions.active is None and len(factory.streams) == opened and all(s.closed for s in factory.streams)


async def test_an_engine_that_fails_in_start_leaves_no_session_and_no_open_stream(monkeypatch):
    class Failing(FakeEngine):
        closed = False

        def start(self, session, on_event):
            raise RuntimeError(f"cannot read {SECRET}")

        def close(self):
            self.closed = True

    engine = Failing()
    monkeypatch.setattr(sessions, "engine_factory", lambda: engine)
    async with connected() as (request, _, _):
        err, text = await call(request, "voice_session_start")
        assert err and text == f"voice_session_start failed: {ERRORS['engine_error']}"
        streams = sessions.audio_factory.streams
        assert sessions.active is None and engine.closed and len(streams) == 2 and all(s.closed for s in streams)


async def test_a_new_audio_error_is_reported_once_then_ends_the_session_and_the_pump():
    async with connected() as (request, _, _):  # the pump runs: waiting for events is what makes this deterministic
        sid = (await call(request, "voice_session_start", aec=False))[1]["session_id"]
        session, voice = sessions.active, sessions.active.voice
        voice.audio.last_error = RuntimeError(f"cannot read {SECRET}")  # what a failing audio callback stores
        with anyio.fail_after(5):
            got = await session.wait_events(5)  # the pump's next tick (20 ms) sees the error
            while sessions.active:  # and ends the session right after reporting it
                await anyio.sleep(0.01)
        voice._thread.join(5)
        assert [(e["type"], e["payload"]["code"], e["payload"]["message"]) for e in got] == [("error", "audio_error", ERRORS["audio_error"])]
        assert SECRET not in str(got) and not session.events and voice.closed and not voice._thread.is_alive()
        # the session is stopped (not deleted): it stays listed and can be switched back to
        _, status = await call(request, "voice_session_status", session_id=sid)
        assert status["state"] == "stopped"


async def test_a_dsp_failure_on_every_frame_gives_one_generic_processing_error(monkeypatch):
    async with connected() as (request, _, _):
        sid, voice = await parked(request, monkeypatch, core=BoomCore)
        for n in range(50):  # every frame fails, all inside the error cooldown
            step(voice, frame(n + 1))
        got = await events(request, sid)
        assert [(e["payload"]["code"], e["payload"]["message"]) for e in got] == [("processing_error", ERRORS["processing_error"])]
        assert SECRET not in str(got) and not (await call(request, "voice_session_status", session_id=sid))[0]


async def test_a_missing_speaker_model_gives_one_generic_speaker_error_and_transcripts_still_flow(monkeypatch, tmp_path):
    missing = tmp_path / "no-such-speaker-model.onnx"
    monkeypatch.setenv("OPEN_TALK_SPEAKER_MODEL", str(missing))
    async with connected() as (request, _, _):
        sid, voice = await parked(request, monkeypatch, diarization=True)
        for _ in range(2):  # two utterances: the tracker fails on both, the second failure is inside the cooldown
            for f in (LOUD, LOUD, frame(1)):
                step(voice, f)
        got = await events(request, sid)
        assert [e["type"] for e in got] == ["error", "transcript", "transcript"]
        assert got[0]["payload"] == {"session_id": sid, "code": "speaker_error", "message": ERRORS["speaker_error"]}
        assert {e["payload"]["speaker"] for e in got[1:]} == {"speaker_0"} and str(missing) not in str(got)


@pytest.mark.parametrize("before", [2, 25])  # frames before the speech: fewer and more than the ring holds
async def test_speech_start_feeds_the_pre_roll_in_one_chunk_then_one_frame_at_a_time(monkeypatch, before):
    assert PRE_ROLL_FRAMES * FRAME_MS == 200  # the documented 200 ms
    async with connected() as (request, _, _):
        _, voice = await parked(request, monkeypatch, engine=Recorder)
        quiet, end = [frame(n) for n in range(1, before + 1)], frame(before + 1)
        for f in [*quiet, LOUD, LOUD, LOUD, end]:
            step(voice, f)
        n = min(before + 1, PRE_ROLL_FRAMES)  # the frames up to the one that fired SpeechStart, itself included
        assert voice.engine.fed == [(b"".join([*quiet, LOUD][-n:]), False), (LOUD, False), (LOUD, False), (end, True)]
