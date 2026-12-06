"""Generic MCP stdio server: tools and notification handlers are auto-discovered."""

import importlib
import inspect
import json
import logging
import pkgutil
import sys

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.message import SessionMessage

log = logging.getLogger("open_talk_mcp")
TOOLS: dict = {}  # name -> (types.Tool, async fn)
NOTIFICATIONS: dict = {}  # method -> async fn(params)


def tool(schema: dict | None = None):
    """Register an async function as a tool; its docstring is the description."""

    def register(fn):
        spec = types.Tool(
            name=fn.__name__,
            description=inspect.getdoc(fn) or "",
            inputSchema=schema or {"type": "object", "properties": {}},
        )
        TOOLS[fn.__name__] = (spec, fn)
        return fn

    return register


def notification(method: str):
    """Register an async handler(params) for a client->server notification."""

    def register(fn):
        NOTIFICATIONS[method] = fn
        return fn

    return register


def discover(package: str = "open_talk_mcp") -> None:
    """Import every module of the package so decorated handlers register themselves."""
    for info in pkgutil.walk_packages(importlib.import_module(package).__path__, f"{package}."):
        importlib.import_module(info.name)


async def serve(read, write) -> None:
    """Run the MCP server on a pair of message streams."""
    server = Server("open-talk")

    @server.list_tools()
    async def list_tools():
        return [spec for spec, _ in TOOLS.values()]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        try:
            return await TOOLS[name][1](**arguments)
        except Exception as exc:  # error boundary: a failing tool never kills the server
            log.exception("tool %s failed", name)
            text = types.TextContent(type="text", text=f"{name} failed: {exc}")
            return types.CallToolResult(content=[text], isError=True)

    # The SDK session validates incoming notifications against the closed set of
    # standard MCP methods and drops anything else, so custom-method notifications
    # are dispatched here, before the session sees them. Handlers run inline to
    # keep message order, so they must return quickly (enqueue, do not process).
    sdk_read_w, sdk_read = anyio.create_memory_object_stream(0)

    async def route_notifications():
        async with read, sdk_read_w:
            async for msg in read:
                root = msg.message.root if isinstance(msg, SessionMessage) else None
                if isinstance(root, types.JSONRPCNotification) and root.method in NOTIFICATIONS:
                    try:
                        await NOTIFICATIONS[root.method](root.params or {})
                    except Exception:
                        log.exception("notification handler %s failed", root.method)
                else:
                    await sdk_read_w.send(msg)

    async with anyio.create_task_group() as tg:
        tg.start_soon(route_notifications)
        await server.run(sdk_read, write, server.create_initialization_options())
        tg.cancel_scope.cancel()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def main() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    discover()

    async def run() -> None:
        async with stdio_server() as (read, write):
            # stdio_server already holds the real stdout: a stray print() elsewhere
            # must go to stderr, not into the JSON-RPC stream.
            sys.stdout = sys.stderr
            await serve(read, write)

    anyio.run(run)
