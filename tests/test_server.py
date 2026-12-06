import sys
from contextlib import asynccontextmanager

import anyio
import pytest
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.message import SessionMessage

from open_talk_mcp import server, tools

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def connected():  # in-process client <-> server.serve() over memory streams
    to_server_w, to_server = anyio.create_memory_object_stream(8)
    from_server_w, from_server = anyio.create_memory_object_stream(8)
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve, to_server, from_server_w)
        async with ClientSession(from_server, to_server_w) as client:
            await client.initialize()
            yield client, to_server_w
        tg.cancel_scope.cancel()


async def test_stdio_handshake_lists_ping():
    params = StdioServerParameters(command=sys.executable, args=["-m", "open_talk_mcp"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        assert "ping" in [t.name for t in (await client.list_tools()).tools]


async def test_dropped_in_tool_module_is_discovered(tmp_path, monkeypatch):
    server.discover()  # registers ping before TOOLS is swapped for a throwaway copy
    monkeypatch.setattr(server, "TOOLS", dict(server.TOOLS))
    (tmp_path / "dropped_in.py").write_text(
        "from open_talk_mcp.server import tool\n\n\n@tool()\nasync def dropped_in():\n    return {}\n"
    )
    monkeypatch.setattr(tools, "__path__", [*tools.__path__, str(tmp_path)])
    server.discover()
    async with connected() as (client, _):
        names = {t.name for t in (await client.list_tools()).tools}
    assert {"ping", "dropped_in"} <= names


async def test_custom_notification_reaches_handler(monkeypatch):
    monkeypatch.setattr(server, "NOTIFICATIONS", {})
    received = []

    @server.notification("voice/test_chunk")
    async def on_chunk(params):
        received.append(params)

    params = {"handle": "h", "pcm_base64": "AAA="}
    raw = types.JSONRPCNotification(jsonrpc="2.0", method="voice/test_chunk", params=params)
    async with connected() as (client, to_server):
        await to_server.send(SessionMessage(types.JSONRPCMessage(raw)))
        await client.send_ping()  # messages are forwarded in order: the handler has run by now
    assert received == [params]
