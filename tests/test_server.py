import itertools
import sys
from contextlib import asynccontextmanager

import anyio
import pytest
from mcp import Client, types
from mcp.client.stdio import StdioServerParameters
from mcp.shared.message import SessionMessage

from parley_mcp import prompts, server, tools  # noqa: F401  (importing registers the prompt)

pytestmark = pytest.mark.anyio

ERAS = ["legacy", "modern"]  # `initialize` handshake (2025-11-25) / stateless per-request _meta (2026-07-28)
MODERN_META = {types.PROTOCOL_VERSION_META_KEY: "2026-07-28", types.CLIENT_CAPABILITIES_META_KEY: {}}
INIT = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}


@asynccontextmanager
async def connected(era="legacy"):  # raw JSON-RPC peer <-> server.serve() over memory streams
    to_server_w, to_server = anyio.create_memory_object_stream(64)
    from_server_w, from_server = anyio.create_memory_object_stream(64)
    ids, inbox = itertools.count(1), []  # inbox: notifications the server sent us

    async def notify(method, params=None):
        await to_server_w.send(SessionMessage(types.JSONRPCNotification(jsonrpc="2.0", method=method, params=params)))

    async def request(method, params=None):  # returns the result of the response
        params = {**(params or {}), **({"_meta": MODERN_META} if era == "modern" and method != "initialize" else {})}
        rid = next(ids)
        await to_server_w.send(SessionMessage(types.JSONRPCRequest(jsonrpc="2.0", id=rid, method=method, params=params or None)))
        with anyio.fail_after(5):
            while True:
                msg = (await from_server.receive()).message
                if not isinstance(msg, types.JSONRPCNotification):
                    assert isinstance(msg, (types.JSONRPCResponse, types.JSONRPCError)) and msg.id == rid, msg
                    return msg.result if isinstance(msg, types.JSONRPCResponse) else msg
                inbox.append(msg)

    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve, to_server, from_server_w)
        # the first request fixes the era of the connection, as a real client's opening probe would
        if era == "legacy":
            await request("initialize", INIT)
            await notify("notifications/initialized")
        else:
            await request("server/discover")
        yield request, notify, inbox
        tg.cancel_scope.cancel()


@pytest.mark.parametrize(("mode", "version"), [("legacy", "2025-11-25"), ("auto", "2026-07-28")])
async def test_stdio_lists_and_calls_ping_on_both_eras(mode, version):
    params = StdioServerParameters(command=sys.executable, args=["-m", "parley_mcp"])
    async with Client(params, mode=mode) as client:
        assert client.protocol_version == version
        assert "ping" in [t.name for t in (await client.list_tools()).tools]
        ping = await client.call_tool("ping", {})
        assert ping.structured_content == {"pong": True}
        assert '"pong": true' in ping.content[0].text
        unknown = await client.call_tool("nope", {})  # error boundary: a tool result, not a protocol error
        assert unknown.is_error and unknown.content[0].text.startswith("nope failed:")
        assert "parley-voice-loop" in [p.name for p in (await client.list_prompts()).prompts]
        prompt = await client.get_prompt("parley-voice-loop")
        assert prompt.messages[0].content.text == server.VOICE_LOOP_PROTOCOL
        assert client.server_capabilities.prompts is not None  # announced because on_list_prompts is set
        assert server.VOICE_LOOP_PROTOCOL in (client.instructions or "")  # the handshake carries the full protocol


async def test_dropped_in_tool_module_is_discovered(tmp_path, monkeypatch):
    server.discover()  # registers ping before TOOLS is swapped for a throwaway copy
    monkeypatch.setattr(server, "TOOLS", dict(server.TOOLS))
    (tmp_path / "dropped_in.py").write_text(
        "from parley_mcp.server import tool\n\n\n@tool()\nasync def dropped_in():\n    return {}\n"
    )
    monkeypatch.setattr(tools, "__path__", [*tools.__path__, str(tmp_path)])
    server.discover()
    async with connected() as (request, _, _):
        names = {t["name"] for t in (await request("tools/list"))["tools"]}
    assert {"ping", "dropped_in"} <= names


@pytest.mark.parametrize("era", ERAS)
async def test_custom_notification_reaches_handler(era, monkeypatch):
    monkeypatch.setattr(server, "NOTIFICATIONS", {})
    received = []

    @server.notification("voice/test_chunk")
    async def on_chunk(params):
        received.append(params)

    params = {"handle": "h", "pcm_base64": "AAA="}
    async with connected(era) as (request, notify, _):
        await notify("voice/test_chunk", params)
        await request("tools/list")  # a round trip is the barrier: the handler has run by now
    assert received == [params]


@pytest.mark.parametrize("era", ERAS)
async def test_notification_handlers_start_in_arrival_order_and_do_not_block_each_other(era, monkeypatch):
    monkeypatch.setattr(server, "NOTIFICATIONS", {})
    seen, release = [], anyio.Event()

    @server.notification("voice/test_chunk")
    async def on_chunk(params):
        seen.append(params["n"])
        if params["n"] == 0:
            await release.wait()  # slow first handler: it must not hold back the 19 that follow

    async with connected(era) as (request, notify, _):
        for n in range(20):
            await notify("voice/test_chunk", {"n": n})
        await request("tools/list")
        assert seen == list(range(20))
        release.set()


@pytest.mark.parametrize("era", ERAS)
async def test_prompts_list_and_get_voice_loop(era):
    async with connected(era) as (request, _, _):
        listed = (await request("prompts/list"))["prompts"]
        assert "parley-voice-loop" in [p["name"] for p in listed]
        got = await request("prompts/get", {"name": "parley-voice-loop"})
    assert got["description"]  # filled from the registered prompt's docstring
    (message,) = got["messages"]
    assert message["role"] == "user" and message["content"]["type"] == "text"
    text = message["content"]["text"]
    assert text == server.VOICE_LOOP_PROTOCOL  # one source of truth
    for marker in ("sub-agent", "voice_next_event", "voice_session_status", "voice_speak_text", "voice_stream_audio_open", "interrupt_detected"):
        assert marker in text


@pytest.mark.parametrize("era", ERAS)
async def test_unknown_prompt_is_invalid_params_and_the_server_survives(era):
    async with connected(era) as (request, _, _):
        bad = await request("prompts/get", {"name": "nope"})
        # -32602 per spec 2026-07-28: prompts/get is implemented, the name is unknown
        assert isinstance(bad, types.JSONRPCError) and bad.error.code == types.INVALID_PARAMS
        assert (await request("tools/list"))["tools"]  # the connection is still usable


@pytest.mark.parametrize("era", ERAS)
async def test_prompt_with_unexpected_argument_is_invalid_params(era):
    async with connected(era) as (request, _, _):
        bad = await request("prompts/get", {"name": "parley-voice-loop", "arguments": {"lang": "fr"}})
    assert isinstance(bad, types.JSONRPCError) and bad.error.code == types.INVALID_PARAMS


@pytest.mark.parametrize("era", ERAS)
async def test_prompt_arguments_come_from_the_signature(era, monkeypatch):
    monkeypatch.setattr(server, "PROMPTS", dict(server.PROMPTS))

    @server.prompt(name="test-with-args")
    async def with_args(lang: str, tone: str = "neutral", **extra):
        return types.GetPromptResult(messages=[])

    async with connected(era) as (request, _, _):
        listed = {p["name"]: p for p in (await request("prompts/list"))["prompts"]}
        args = {a["name"]: a for a in listed["test-with-args"]["arguments"]}
        assert set(args) == {"lang", "tone"}  # **extra is not advertised
        assert args["lang"]["required"] is True and args["tone"]["required"] is False
        bad = await request("prompts/get", {"name": "test-with-args"})  # missing required lang
        assert isinstance(bad, types.JSONRPCError) and bad.error.code == types.INVALID_PARAMS
        ok = await request("prompts/get", {"name": "test-with-args", "arguments": {"lang": "fr"}})
        assert ok["messages"] == []


@pytest.mark.parametrize("era", ERAS)
async def test_notify_sends_on_legacy_and_writes_nothing_on_modern(era):
    assert await server.notify("voice/transcript", {}) is False  # no client connected: False, no raise
    payload = {"text": "hi", "final": None}
    async with connected(era) as (request, _, inbox):
        sent = await server.notify("voice/transcript", payload)
        await request("tools/list")  # anything notify() wrote comes before this response
    assert sent is (era == "legacy")
    assert [(n.method, n.params) for n in inbox] == ([("voice/transcript", payload)] if era == "legacy" else [])
    assert await server.notify("voice/transcript", payload) is False  # client gone again
