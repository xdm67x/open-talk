"""Generic MCP stdio server: tools and notification handlers are auto-discovered."""

import importlib
import inspect
import json
import logging
import pkgutil
import sys
from functools import partial

import anyio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types.version import MODERN_PROTOCOL_VERSIONS

log = logging.getLogger("parley_mcp")
TOOLS: dict = {}  # name -> (types.Tool, async fn)
NOTIFICATIONS: dict = {}  # method -> async fn(params)
_session = None  # ServerSession of the latest inbound message: the one active client (v1: single client)

# Sent to the client in the initialize result: tells the connected agent how to drive a voice session.
INSTRUCTIONS = """\
Parley is a local speech-to-speech voice server: the server itself listens continuously from
voice_session_start until voice_session_stop and publishes events (voice_next_event pull, plus
best-effort voice/* notifications). The client agent provides the brain. While a voice session is
active, spawn a dedicated sub-agent that runs its live listen-and-reply loop:
1. Get the active session with voice_session_list (active_id).
2. Loop on voice_next_event {session_id, timeout_ms: 30000} until voice_session_status reports the
   session is no longer active (stopped) — then exit the loop.
3. For each event of type "transcript" with payload.is_final true, compose a short, natural spoken
   reply in the session's language (plain text only, no markdown) and say it out loud with
   voice_speak_text {session_id, text}.
4. On "interrupt_detected" (user barged in), briefly acknowledge the interruption out loud.
5. On "error", surface it to the user. One looping sub-agent per active session; stop it when the
   session stops."""


def tool(schema: dict | None = None):
    """Register an async function as a tool; its docstring is the description."""

    def register(fn):
        # 2.x rejects a tools/list entry whose schema lacks "type": "object", so default it
        schema_ = {"type": "object", "properties": {}, **(schema or {})}
        TOOLS[fn.__name__] = (types.Tool(name=fn.__name__, description=inspect.getdoc(fn) or "", input_schema=schema_), fn)
        return fn

    return register


def notification(method: str):
    """Register an async handler(params: dict) for a client->server notification.

    Handlers run as concurrent tasks started in arrival order: a slow one does not block the next ones and
    completion order is not guaranteed, so to keep order (audio chunks) enqueue synchronously and return.
    """

    def register(fn):
        NOTIFICATIONS[method] = fn
        return fn

    return register


def discover(package: str = "parley_mcp") -> None:
    """Import every module of the package so decorated handlers register themselves."""
    for info in pkgutil.walk_packages(importlib.import_module(package).__path__, f"{package}."):
        importlib.import_module(info.name)


async def notify(method: str, params: dict) -> bool:
    """Send a server->client notification with any method (e.g. voice/transcript); True if sent. Never raises.

    Legacy `initialize` era: sent free-standing. Modern era (2026-07-28 over stdio): the spec allows only
    responses and request-tied notifications, yet 2.x would write a custom method to the pipe, so this
    returns False (use the voice_next_event pull tool). Also False, logged at DEBUG, with no client connected.
    """
    session = _session
    if session is None or session.protocol_version in MODERN_PROTOCOL_VERSIONS:
        log.debug("notify %s dropped: no client, or modern era", method)
        return False
    try:  # 2.x has no raw-method send: a generic Notification dumps as is (the ServerNotification union is not enforced)
        await session.send_notification(types.Notification[dict, str](method=method, params=params))
    except Exception:
        log.exception("notify %s failed", method)
        return False
    return True


async def _call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    try:
        if params.name not in TOOLS:
            raise LookupError("unknown tool")
        data = await TOOLS[params.name][1](**(params.arguments or {}))
        # 2.x no longer wraps a returned dict: structured content plus a JSON text block, as 1.x did
        text = types.TextContent(type="text", text=json.dumps(data, indent=2))
        return types.CallToolResult(content=[text], structured_content=data)
    except Exception as exc:  # error boundary: 2.x no longer turns exceptions into is_error results
        log.exception("tool %s failed", params.name)
        return types.CallToolResult(content=[types.TextContent(type="text", text=f"{params.name} failed: {exc}")], is_error=True)


async def _track(ctx, call_next):
    global _session
    _session = ctx.session  # a proxy over the connection: still usable by notify() after the handler returns
    return await call_next(ctx)


async def serve(read, write) -> None:
    """Run the MCP server on a pair of message streams; serves both protocol eras."""
    global _session

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[spec for spec, _ in TOOLS.values()])

    async def handle(fn, ctx, params):  # MCP types drop unknown fields: hand over the raw params, not `params`
        await fn(dict(ctx.params or {}))

    server = Server("parley", instructions=INSTRUCTIONS, on_list_tools=list_tools, on_call_tool=_call_tool)
    for method, fn in NOTIFICATIONS.items():
        server.add_notification_handler(method, types.NotificationParams, partial(handle, fn))
    server.middleware.append(_track)
    try:
        await server.run(read, write, server.create_initialization_options())
    finally:
        _session = None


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
            # 2.x already points fd 1 at stderr while serving (raw writes and children are safe), but a
            # buffered print() is only flushed at exit, after fd 1 is restored: onto the real stdout.
            sys.stdout = sys.stderr
            await serve(read, write)

    anyio.run(run)
