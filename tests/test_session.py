import base64
import json
import time

import anyio
import pytest
from test_server import ERAS, connected

from open_talk_mcp import audio, server
from open_talk_mcp import protocol as p
from open_talk_mcp.session import (
    END_TO_END,
    MAX_EVENTS,
    STAGES,
    STREAM_CHUNKS,
    Voice,
    load_config,
    sessions,
)

pytestmark = pytest.mark.anyio
server.discover()  # registers the session tools and the two audio notification handlers

DEVICES = [{"id": 1, "name": "Test Mic", "direction": "input"}, {"id": 2, "name": "Test Speaker", "direction": "output"}]
FORMAT = {"rate": 16000, "channels": 1, "encoding": "pcm_s16le"}
FINAL = {"text": "hi", "is_final": True, "speaker": "speaker_0", "t_ms": 1}
GOOD = {  # one valid payload per schema of the contract
    p.SessionStart: {"device_in": "Test Mic", "device_out": 2, "vad": {"aggressiveness": 3}, "aec": False},
    p.SpeakText: {"session_id": "s", "text": "hello", "voice_id": "v"},
    p.StreamOpen: {"session_id": "s", "format": FORMAT},
    p.NextEvent: {"session_id": "s", "timeout_ms": 30_000},
    p.StreamChunk: {"handle": "h", "pcm_base64": "AAA="},
    p.StreamClose: {"handle": "h"},
    p.Transcript: {"session_id": "s", **FINAL},
    p.InterruptDetected: {"session_id": "s", "t_ms": 5},
    p.SpeakerChanged: {"session_id": "s", "speaker": "speaker_1"},
    p.ErrorEvent: {"code": "c", "message": "m"},
}


@pytest.fixture(autouse=True)
def idle_manager(monkeypatch):
    monkeypatch.setattr(sessions, "sessions", {})
    monkeypatch.setattr(sessions, "active_id", None)
    monkeypatch.setattr(sessions, "config", load_config({}))
    monkeypatch.setattr(sessions, "audio_factory", audio.MockFactory())  # a started session must never open a real device
    monkeypatch.setattr(audio, "device_list", lambda: DEVICES)
    yield
    if sessions.active:
        sessions.stop(sessions.active.id)  # end its pump thread


async def call(request, name, **args):
    result = await request("tools/call", {"name": name, "arguments": args})
    return result.get("isError", False), result.get("structuredContent") or result["content"][0]["text"]


async def start(request):
    return (await call(request, "voice_session_start"))[1]["session_id"]


async def poll(request, sid, timeout_ms=0):
    return (await call(request, "voice_next_event", session_id=sid, timeout_ms=timeout_ms))[1]["events"]


async def received(request, inbox, n):  # notifications are sent by tasks: wait until n reached the client
    with anyio.fail_after(5):
        while len(inbox) < n:
            await request("tools/list")


def test_schemas_accept_good_payloads_and_reject_bad_ones():
    p.parse(p.SessionStart, {})  # every argument has a default
    for model, good in GOOD.items():
        p.parse(model, good)
        required = model.model_json_schema().get("required", [])
        for bad in [{**good, "extra": 1}, *({k: v for k, v in good.items() if k != r} for r in required)]:
            with pytest.raises(p.ContractError, match="invalid"):
                p.parse(model, bad)
    for model, bad in [
        (p.SessionStart, {"vad": {"aggressiveness": 4}}),
        (p.SessionStart, {"aec": "yes"}),  # strict: no coercion
        (p.SessionStart, {"stt_model": "/m"}),  # model paths come from the config, never from arguments
        (p.NextEvent, {"session_id": "s", "timeout_ms": 30_001}),
        (p.StreamOpen, {"session_id": "s", "format": {**FORMAT, "rate": 44100}}),
    ]:
        with pytest.raises(p.ContractError):
            p.parse(model, bad)


@pytest.mark.parametrize("era", ERAS)
async def test_tools_list_shows_the_six_tools_with_schemas(era):
    async with connected(era) as (request, _, _):
        tools = {t["name"]: t["inputSchema"] for t in (await request("tools/list"))["tools"]}
    names = ["devices_list", "session_start", "session_stop", "session_status", "speak_text", "stream_audio_open", "next_event"]
    assert {f"voice_{n}" for n in names} <= set(tools) and all(s["type"] == "object" for s in tools.values())
    assert set(tools["voice_stream_audio_open"]["required"]) == {"session_id", "format"}
    assert tools["voice_next_event"]["properties"]["timeout_ms"]["maximum"] == 30_000
    assert {"voice/stream_audio_chunk", "voice/stream_audio_close"} <= set(server.NOTIFICATIONS)


@pytest.mark.parametrize("era", ERAS)
async def test_session_lifecycle_start_status_stop(era):
    async with connected(era) as (request, _, _):
        err, started = await call(request, "voice_session_start", device_in="Test Mic", device_out=2)
        sid = started["session_id"]
        assert not err
        # starting a second session stops the first one (one active session owns the devices)
        err2, started2 = await call(request, "voice_session_start")
        sid2 = started2["session_id"]
        assert not err2 and sid2 != sid
        assert (await call(request, "voice_session_status", session_id=sid))[1]["state"] == "stopped"
        assert (await call(request, "voice_session_status", session_id=sid2))[1]["state"] == "active"
        assert not (await call(request, "voice_speak_text", session_id=sid2, text="hello"))[0]  # contract-shaped stub
        sessions.record(END_TO_END, 412.34)
        _, status = await call(request, "voice_session_status", session_id=sid2)
        assert status["state"] == "active" and status["latency_ms"].keys() == set(STAGES)
        assert status["latency_ms"][END_TO_END] == [412.3]  # recent per-turn samples, not an average
        assert (await call(request, "voice_session_stop", session_id=sid2))[1]["state"] == "stopped"
        assert (await call(request, "voice_session_status", session_id=sid2))[1]["state"] == "stopped"  # kept after stop


@pytest.mark.parametrize("era", ERAS)
async def test_session_list_and_switch(era):
    async with connected(era) as (request, _, _):
        sid_a = (await call(request, "voice_session_start"))[1]["session_id"]
        sid_b = (await call(request, "voice_session_start"))[1]["session_id"]  # stops A, activates B
        _, listing = await call(request, "voice_session_list")
        assert listing["active_id"] == sid_b
        states = {s["session_id"]: s["state"] for s in listing["sessions"]}
        assert states == {sid_a: "stopped", sid_b: "active"}
        # switch back to A: B is stopped, A resumes
        _, switched = await call(request, "voice_session_switch", session_id=sid_a)
        assert switched == {"session_id": sid_a, "state": "active"}
        _, listing = await call(request, "voice_session_list")
        assert listing["active_id"] == sid_a
        assert {s["session_id"]: s["state"] for s in listing["sessions"]} == {sid_a: "active", sid_b: "stopped"}
        # switching to the active session or to a non-stopped one is refused
        err, _ = await call(request, "voice_session_switch", session_id=sid_a)
        assert err and "already active" in str(_)
        err, _ = await call(request, "voice_session_switch", session_id="nope")
        assert err and "unknown session" in str(_)


async def test_unknown_devices_are_rejected_and_the_config_supplies_defaults(tmp_path, monkeypatch):
    conf = tmp_path / "conf.json"
    conf.write_text(json.dumps({"device_out": "Nope", "stt_model": "file-model", "voice_id": "file-voice"}))
    config = load_config({"OPEN_TALK_CONFIG": str(conf), "OPEN_TALK_STT_MODEL": "env-model"})
    assert (config["stt_model"], config["device_out"], config["voice_id"]) == ("env-model", "Nope", "file-voice")
    assert load_config({"OPEN_TALK_CONFIG": str(tmp_path / "missing.json")}) == load_config({})  # ignored, not fatal
    monkeypatch.setattr(sessions, "config", config)
    async with connected() as (request, _, _):
        for args in ({}, {"device_out": 2, "device_in": "Nope"}, {"device_in": 2}, {"device_out": 1}):
            err, text = await call(request, "voice_session_start", **args)
            assert err and "device matches" in text and sessions.active is None


@pytest.mark.parametrize("era", ERAS)
async def test_failures_return_an_mcp_error_and_emit_voice_error_and_the_server_keeps_serving(era):
    async with connected(era) as (request, _, inbox):
        sid = await start(request)
        for name, args in [
            ("voice_speak_text", {"session_id": sid, "text": {"k": "SECRET"}}),  # invalid payload
            ("voice_session_status", {"session_id": "nope"}),  # unknown session
            ("voice_next_event", {"session_id": sid, "timeout_ms": 10**9}),
        ]:
            err, text = await call(request, name, **args)
            assert err and "SECRET" not in text
        events = await poll(request, sid)
        codes = [e["payload"]["code"] for e in events]
        assert codes == ["invalid_payload", "unknown_session", "invalid_payload"]
        assert all(e["type"] == "error" and e["payload"]["session_id"] == sid for e in events)
        assert not (await call(request, "voice_session_status", session_id=sid))[0]  # still serving
        if era == "legacy":
            await received(request, inbox, 3)
            assert [(n.method, n.params["code"]) for n in inbox] == [("voice/error", c) for c in codes]


@pytest.mark.parametrize("era", ERAS)
async def test_next_event_delivers_in_order_and_each_event_is_also_notified(era):
    async with connected(era) as (request, _, inbox):
        sid = await start(request)
        payloads = {
            "transcript": {"session_id": sid, **FINAL},
            "interrupt_detected": {"session_id": sid, "t_ms": 1500},
            "speaker_changed": {"session_id": sid, "speaker": "speaker_1"},
            "error": {"session_id": sid, "code": "device_lost", "message": "input device unavailable"},
        }
        for type_, payload in payloads.items():
            sessions.emit(type_, payload)
        assert await poll(request, sid) == [{"seq": i, "type": t, "payload": x} for i, (t, x) in enumerate(payloads.items(), 1)]
        assert await poll(request, sid) == []  # consumed
        if era == "legacy":  # best effort: the same payloads, in any order
            await received(request, inbox, 4)
            assert {n.method: n.params for n in inbox} == {f"voice/{t}": x for t, x in payloads.items()}
        else:
            await request("tools/list")
            assert inbox == []  # nothing is written on the modern era: the queue is the only path


@pytest.mark.parametrize("era", ERAS)
async def test_next_event_times_out_empty_and_wakes_as_soon_as_an_event_is_emitted(era):
    async with connected(era) as (request, _, _):
        sid = await start(request)
        t0 = time.monotonic()
        assert await poll(request, sid, timeout_ms=150) == [] and time.monotonic() - t0 >= 0.14

        async def emit_soon():
            await anyio.sleep(0.05)
            sessions.emit("interrupt_detected", {"session_id": sid, "t_ms": 7})

        async with anyio.create_task_group() as tg:
            tg.start_soon(emit_soon)
            t0 = time.monotonic()
            events = await poll(request, sid, timeout_ms=5000)
        assert [e["type"] for e in events] == ["interrupt_detected"] and time.monotonic() - t0 < 2


async def test_event_queue_never_drops_a_final_transcript_or_an_error():
    session = sessions.start(p.SessionStart())
    sid = session.id
    sessions.emit("transcript", {"session_id": sid, **FINAL})
    sessions.emit("error", {"code": "c", "message": "m"})  # no session_id: goes to the active session
    for i in range(MAX_EVENTS + 10):
        sessions.emit("transcript", {"session_id": sid, "text": str(i), "is_final": False, "speaker": "s", "t_ms": i})
    kept = await sessions.next_events(sid, 0)
    assert len(kept) == MAX_EVENTS and session.dropped_events == 12  # the oldest non-final items went
    assert [e["type"] for e in kept[:2]] == ["transcript", "error"] and kept[0]["payload"]["is_final"]
    assert [e["payload"]["text"] for e in kept[2:]] == [str(i) for i in range(12, MAX_EVENTS + 10)]
    assert [e["seq"] for e in kept[:2]] == [1, 2] and kept[-1]["seq"] == MAX_EVENTS + 12  # gaps reveal drops
    for _ in range(MAX_EVENTS + 5):  # only finals queued: the bound yields rather than lose one
        sessions.emit("transcript", {"session_id": sid, **FINAL})
    assert len(await sessions.next_events(sid, 0)) == MAX_EVENTS + 5


@pytest.mark.parametrize("era", ERAS)
async def test_stream_chunks_are_buffered_in_order_and_bad_ones_emit_voice_error(era, monkeypatch):
    monkeypatch.setattr(Voice, "_drain_streams", lambda self: None)  # this test is about the buffer: the pump would play the chunks
    async with connected(era) as (request, notify, _):
        sid = await start(request)
        _, opened = await call(request, "voice_stream_audio_open", session_id=sid, format=FORMAT)
        handle = opened["handle"]
        for i in range(STREAM_CHUNKS + 6):  # numbered chunks, 6 more than the buffer holds
            await notify("voice/stream_audio_chunk", {"handle": handle, "pcm_base64": base64.b64encode(i.to_bytes(2, "little")).decode()})
        await notify("voice/stream_audio_chunk", {"handle": "nope", "pcm_base64": "AAA="})
        await notify("voice/stream_audio_chunk", {"handle": handle, "pcm_base64": "!!!"})
        await notify("voice/stream_audio_close", {"handle": handle})
        _, status = await call(request, "voice_session_status", session_id=sid)  # round trip: the handlers have run
        chunks = sessions.active.streams[handle].chunks
        assert [int.from_bytes(c, "little") for c in chunks] == list(range(STREAM_CHUNKS))  # arrival order kept
        assert status["streams"][handle] == {"queued_chunks": STREAM_CHUNKS, "dropped_chunks": 6, "closed": True}
        assert [e["payload"]["code"] for e in await poll(request, sid)] == ["unknown_handle", "invalid_audio"]
