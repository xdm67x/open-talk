import functools

import anyio
import pytest
from test_aec_speaker import pcm, silence, speech, tracker  # noqa: F401 - tracker: skips locally without the model, fails in CI
from test_server import connected
from test_session import call, received

from parley_mcp import audio
from parley_mcp import session as session_mod
from parley_mcp.audio import FRAME_BYTES
from parley_mcp.processing import FRAME_MS, ProcessingCore, SpeechEnd, SpeechStart
from parley_mcp.providers.fake import TRANSCRIPT, FakeEngine
from parley_mcp.session import ERRORS, STAGES, load_config, sessions

pytestmark = pytest.mark.anyio
SECRET = "/home/someone/models/secret.onnx"


@pytest.fixture
def devices(monkeypatch):
    """Mock audio devices, and a capture queue big enough to feed a whole utterance at once."""
    factory = audio.MockFactory()
    monkeypatch.setattr(sessions, "audio_factory", factory)
    monkeypatch.setattr(sessions, "config", load_config({}))
    monkeypatch.setattr(audio, "AudioEngine", functools.partial(audio.AudioEngine, capture_frames=500))
    yield factory
    if sessions.active:
        sessions.stop(sessions.active.id)


class LoudFrameCore:
    """Stands in for ProcessingCore: a segment is a run of non-silent frames (the real VAD is exercised once), and the
    speech probability is 1 on a non-silent frame, 0 on silence."""

    speaking, frames, probability = False, 0, 0.0

    def process(self, frame):
        index, self.frames = self.frames, self.frames + 1  # the frame index of the real core
        was, self.speaking = self.speaking, any(frame)
        self.probability = float(self.speaking)
        return [SpeechStart(index) if self.speaking else SpeechEnd(index)] if was != self.speaking else []

    def reset(self):
        self.speaking = False


def spied_core(monkeypatch):
    """The real ProcessingCore, logging every event it returns."""
    seen = []

    class SpiedCore(ProcessingCore):
        def process(self, frame):
            seen.extend(events := super().process(frame))
            return events

    monkeypatch.setattr(session_mod, "ProcessingCore", SpiedCore)
    return seen


def feed(mic, samples):
    data = pcm(samples)
    for i in range(0, len(data), FRAME_BYTES):
        mic.feed(data[i : i + FRAME_BYTES])


async def events_until(request, sid, type_, n=1):
    """Long-poll voice_next_event until n events of `type_` arrived; returns every event seen."""
    seen = []
    with anyio.fail_after(10):
        while sum(e["type"] == type_ for e in seen) < n:
            seen += (await call(request, "voice_next_event", session_id=sid, timeout_ms=1000))[1]["events"]
    return seen


async def test_scripted_turn_reaches_the_client_the_playback_queue_and_every_latency_stage(devices, monkeypatch):
    seen = spied_core(monkeypatch)
    async with connected() as (request, _, inbox):
        sid = (await call(request, "voice_session_start", aec=False))[1]["session_id"]
        # the real ProcessingCore: leading silence (never fed to the engine), speech, then the silence that ends it
        feed(devices.streams[0], silence(30) + speech(20) + silence(25))
        [event] = await events_until(request, sid, "transcript")
        payload = dict(event["payload"])
        [end] = [e for e in seen if isinstance(e, SpeechEnd)]
        assert payload.pop("t_ms") == end.frame * FRAME_MS > 30 * FRAME_MS  # the capture time of the SpeechEnd, not the engine's count
        assert payload == {"session_id": sid, "text": TRANSCRIPT, "is_final": True, "speaker": "speaker_0"}
        await received(request, inbox, 1)  # the same payload as a notification
        assert [(n.method, n.params) for n in inbox] == [("voice/transcript", event["payload"])]

        assert not (await call(request, "voice_speak_text", session_id=sid, text="hello"))[0]
        assert sessions.active.voice.audio.playback_queue.qsize() == 5  # FakeEngine: one 20 ms frame per character
        latency = (await call(request, "voice_session_status", session_id=sid))[1]["latency_ms"]
        assert all(latency[stage] for stage in STAGES)
        stt, client, first_audio, end_to_end = (latency[s][0] for s in ("stt", "client", "first_audio", "end_to_end"))
        assert abs(end_to_end - (stt + client + first_audio)) < 1  # the stages of one turn add up


@pytest.mark.usefixtures("tracker")
async def test_speaker_changed_is_emitted_when_the_synthetic_voice_changes(devices, monkeypatch):
    monkeypatch.setattr(session_mod, "ProcessingCore", LoudFrameCore)
    async with connected() as (request, _, _):
        sid = (await call(request, "voice_session_start", aec=False, diarization=True))[1]["session_id"]
        voice_b = {"f0": 210, "scale": 1.18, "seed": 7, "start": 2}
        feed(devices.streams[0], speech(100, f0=110) + silence(10) + speech(100, **voice_b) + silence(10))  # two 2 s segments
        events = await events_until(request, sid, "transcript", 2)
        # the first segment is the baseline (no change event); the second flips the speaker before its transcript
        assert [(e["type"], e["payload"]["speaker"]) for e in events] == [
            ("transcript", "speaker_0"),
            ("speaker_changed", "speaker_1"),
            ("transcript", "speaker_1"),
        ]


async def test_failures_become_generic_voice_errors_and_the_server_keeps_serving(devices, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(f"cannot read {SECRET}")

    class Boom(FakeEngine):
        feed_pcm = speak_text = boom

    monkeypatch.setattr(session_mod, "ProcessingCore", LoudFrameCore)
    async with connected() as (request, _, _):
        monkeypatch.setattr(sessions, "engine_factory", Boom)
        sid = (await call(request, "voice_session_start", aec=False))[1]["session_id"]
        feed(devices.streams[0], speech(3) + silence(1))  # four chunks fail: one voice/error, the repeats are not reported
        events = await events_until(request, sid, "error")
        err, text = await call(request, "voice_speak_text", session_id=sid, text="hi")
        assert err and SECRET not in text
        events += await events_until(request, sid, "error")
        assert [(e["payload"]["code"], e["payload"]["message"]) for e in events] == [("engine_error", ERRORS["engine_error"])] * 2
        assert SECRET not in str(events) and not (await call(request, "voice_session_status", session_id=sid))[0]
