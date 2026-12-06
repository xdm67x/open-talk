import os
import queue
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
from test_server import connected
from test_session import call, received
from test_wiring import devices, events_until  # noqa: F401 - devices: a fixture, mock audio devices

from open_talk_mcp.audio import FRAME_BYTES, RATE
from open_talk_mcp.engine import AudioOut, Transcript
from open_talk_mcp.protocol import ContractError
from open_talk_mcp.providers import pipeline_local as pl
from open_talk_mcp.providers.pipeline_local import PipelineError, PipelineLocalEngine
from open_talk_mcp.session import ERRORS, load_config, sessions
from open_talk_mcp.speaker import default_model_path

pytestmark = pytest.mark.anyio
FILES = [(pl.STT_DIR, pl.STT_FILES), (pl.TTS_DIR, pl.TTS_FILES)]
# language -> a sentence and its keywords: a round trip through TTS and STT keeps all four (measured)
ROUND_TRIPS = {
    "en": ("Please turn on the kitchen lamp and set a timer for ten minutes.", ["kitchen", "lamp", "timer", "minutes"]),
    "fr": ("Pouvez-vous allumer la lumière de la cuisine et lancer un minuteur de dix minutes ?", ["lumière", "cuisine", "minuteur", "minutes"]),
}


@pytest.fixture(scope="module")
def models():
    """The real models: absent, that fails in CI (they must have been downloaded) and skips locally."""
    base = default_model_path().parent
    if not all((base / d / f).is_file() for d, files in FILES for f in files):
        reason = "speech models not found. Run `uv run scripts/download_models.py` to download the pinned models"
        if os.environ.get("CI"):
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


def next_of(events, kind):  # the engine puts its events from its worker threads, in order
    while not isinstance(event := events.get(timeout=30), kind):
        pass
    return event


@contextmanager
def running(language, **models):
    engine, events = PipelineLocalEngine(**models), queue.Queue()
    try:
        engine.start(SimpleNamespace(args=SimpleNamespace(language=language)), events.put)
        yield engine, events
    finally:
        engine.close()


def frames(pcm):
    return [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


@pytest.mark.parametrize("language", ROUND_TRIPS)
def test_speech_out_is_16k_pcm_and_heard_back_in_the_session_language(models, language):
    text, words = ROUND_TRIPS[language]
    with running(language) as (engine, events):
        engine.speak_text(text)
        samples = np.frombuffer((out := next_of(events, AudioOut)).pcm, dtype="<i2")  # raises unless whole 16-bit samples
        assert np.abs(samples).max() > 1000 and 3 < len(samples) / RATE < 9  # not silence; 44.1 kHz left unconverted would last 2.8 times longer
        for frame in (chunks := frames(out.pcm)):  # as the session does: 20 ms at a time, the last one ends the speech
            engine.feed_pcm(frame, end_of_speech=frame is chunks[-1])
        final = next_of(events, Transcript)
    assert final.is_final and final.t_ms >= len(samples) * 1000 // RATE
    assert sum(w in final.text.lower() for w in words) >= 2, final.text


def test_interrupt_drops_the_sentence_being_synthesized_and_the_queued_ones(tmp_path, monkeypatch):
    for directory, files in FILES:  # empty files: the loader and the synthesizer are replaced, only the threading is under test
        (tmp_path / directory).mkdir()
        for name in files:
            (tmp_path / directory / name).touch()
    entered, gate = threading.Event(), threading.Event()

    def synthesize(tts, text, language, sid):
        entered.set()
        assert gate.wait(10)
        return b"\x01\x00" * 160

    monkeypatch.setattr(pl, "_probe", lambda *args: None)
    monkeypatch.setattr(pl, "_load", lambda *args: (None, None))
    monkeypatch.setattr(pl, "_synthesize", synthesize)
    with running("en", stt_model=tmp_path / pl.STT_DIR, tts_model=tmp_path / pl.TTS_DIR) as (engine, events):
        engine.speak_text("One. Two. Three.")
        assert entered.wait(10)  # the worker is inside the first sentence
        engine.interrupt()
        engine.interrupt()  # idempotent
        gate.set()  # the synthesis ends after interrupt() returned: its audio must not come out
        engine.speak_text("Four.")  # the worker is serial: this one comes out after the old requests were dealt with
        assert next_of(events, AudioOut) == AudioOut(b"\x01\x00" * 160)
        with pytest.raises(ContractError, match="unknown voice_id"):
            engine.speak_text("Five.", "nobody")
    assert events.empty()  # nothing else: not "One.", not "Two.", not "Three."


def test_a_missing_model_is_a_catchable_error_that_names_no_path(tmp_path):
    engine = PipelineLocalEngine(tmp_path / "stt-model", tmp_path / "tts-model")
    with pytest.raises(PipelineError) as error:
        engine.start(SimpleNamespace(args=SimpleNamespace(language="en")), print)
    assert str(tmp_path) not in str(error.value) and "download_models" in str(error.value)
    engine.close()  # safe after a failed start, and idempotent
    engine.close()
    with pytest.raises(PipelineError, match="not running"):
        engine.feed_pcm(bytes(FRAME_BYTES))


def test_a_corrupt_model_file_cannot_end_the_process(models, tmp_path):
    base = default_model_path().parent
    for directory, files in FILES:
        (tmp_path / directory).mkdir()
        for name in files:
            (tmp_path / directory / name).symlink_to(base / directory / name)
    (tmp_path / pl.STT_DIR / "tokens.txt").unlink()
    (tmp_path / pl.STT_DIR / "tokens.txt").write_text("garbage")  # sherpa-onnx calls exit() on this one, instead of raising
    with pytest.raises(PipelineError, match="failed to load"), running("en", stt_model=tmp_path / pl.STT_DIR, tts_model=tmp_path / pl.TTS_DIR):
        pass


async def test_a_session_started_with_the_real_engine_by_env_speaks_and_hears_french(devices, models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sessions, "config", load_config({"OPEN_TALK_ENGINE": "pipeline_local"}))
    async with connected() as (request, _, _):
        sid = (await call(request, "voice_session_start", aec=False, language="fr"))[1]["session_id"]
        assert not (await call(request, "voice_speak_text", session_id=sid, text="Bonjour, comment puis-je vous aider ?"))[0]
        voice = sessions.session.voice
        playback = voice.audio.playback_queue
        # Wait for the whole reply, not its first frames: play() fills the queue frame by frame and only the backlog
        # drains it, so "queue non-empty and backlog empty" means everything was accepted. Generous budget: the CI
        # runner synthesizes slowly (the suite takes ~180 s there against ~10 s locally).
        with anyio.fail_after(30):
            while not playback.qsize() or voice.playback.backlog:
                await anyio.sleep(0.05)
        spoken = b"".join(playback.queue)
        assert np.abs(np.frombuffer(spoken, dtype="<i2")).max() > 1000  # the TTS really spoke, not silence
        for frame in frames(spoken) + [bytes(FRAME_BYTES)] * 40:  # a microphone hearing it, then silence to end the speech
            devices.streams[0].feed(frame.ljust(FRAME_BYTES, b"\0"))  # the queue ends on a short frame, the device on a whole one
        events = []  # this pipeline only emits final transcripts; same generous budget for the STT round trip
        with anyio.fail_after(30):
            while not any(e["type"] == "transcript" for e in events):
                events += (await call(request, "voice_next_event", session_id=sid, timeout_ms=1000))[1]["events"]
        [event] = [e for e in events if e["type"] == "transcript"][:1]
        # Not the words: on a loaded runner the 180M int8 STT sometimes hallucinates on the looped TTS audio
        # ("Bonsoir, comment piece vous aiderez."), a CI flake. Keyword-level recognition is what the ROUND_TRIPS
        # tests above assert, on audio fed straight to the engine.
        assert event["payload"]["is_final"] and event["payload"]["text"].strip()


async def test_refusals_and_missing_models_are_voice_errors_without_paths_and_the_server_keeps_serving(devices, tmp_path, monkeypatch):  # noqa: F811
    config = load_config({"OPEN_TALK_ENGINE": "pipeline_local", "OPEN_TALK_STT_MODEL": str(tmp_path / "stt"), "OPEN_TALK_TTS_MODEL": str(tmp_path / "tts")})
    monkeypatch.setattr(sessions, "config", config)
    cases = [("pipeline_local", "en", "engine_error", ERRORS["engine_error"]), ("typo", "en", "engine_error", ERRORS["engine_error"]),
             ("pipeline_local", "it", "unsupported_language", "unsupported language: this engine speaks en, fr, es, de")]
    async with connected() as (request, _, inbox):
        for engine, language, _, message in cases:
            config["engine"] = engine
            err, text = await call(request, "voice_session_start", aec=False, language=language)
            assert err and message in text and str(tmp_path) not in text
            assert sessions.session is None and devices.streams[-1].closed  # nothing left open
        await received(request, inbox, 3)
        assert [(n.params["code"], n.params["message"]) for n in inbox if n.method == "voice/error"] == [(c, m) for _, _, c, m in cases]
        config["engine"] = None  # the default: the fake engine
        assert not (await call(request, "voice_session_start", aec=False))[0]


def test_text_with_nothing_pronounceable_is_a_client_error_not_silence(models):
    with running("en") as (engine, events):
        for text in ("...", "?! \n …", "-"):
            with pytest.raises(ContractError, match="nothing to say") as error:
                engine.speak_text(text)
            assert error.value.code == "empty_text"
        engine.speak_text("Hello.")  # the engine is unaffected
        assert next_of(events, AudioOut).pcm


async def test_a_reply_with_nothing_to_say_is_a_tool_error_and_the_session_does_not_wait_for_audio(devices, models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sessions, "config", load_config({"OPEN_TALK_ENGINE": "pipeline_local"}))
    async with connected() as (request, _, _):
        sid = (await call(request, "voice_session_start", aec=False))[1]["session_id"]
        err, text = await call(request, "voice_speak_text", session_id=sid, text="...")
        assert err and "nothing to say" in text
        assert not sessions.session.voice.playback.is_playing  # no audio is coming: the user's next speech is not a barge-in
        [event] = await events_until(request, sid, "error")
        assert event["payload"]["code"] == "empty_text"
