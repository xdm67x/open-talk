"""Generic MCP stdio server: tools, prompts and notification handlers are auto-discovered."""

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
from mcp.shared.exceptions import MCPError
from mcp.types.version import MODERN_PROTOCOL_VERSIONS

log = logging.getLogger("parlai_mcp")
TOOLS: dict = {}  # name -> (types.Tool, async fn)
PROMPTS: dict = {}  # name -> (types.Prompt, async fn(arguments) -> types.GetPromptResult)
NOTIFICATIONS: dict = {}  # method -> async fn(params)
_session = None  # ServerSession of the latest inbound message: the one active client (v1: single client)

# The full voice-loop protocol, served as the MCP prompt "parlai-voice-loop" (prompts/get): the
# single source of truth for how the client agent drives a live voice session.
VOICE_LOOP_PROTOCOL = """\
Parlai voice-loop protocol — follow this whenever a voice session is active.

Parlai owns the audio: from voice_session_start until voice_session_stop the server listens
continuously, runs VAD, echo cancellation and barge-in detection, and publishes events. You are
the brain: you read the events and decide what to say.

Run the loop in a dedicated sub-agent (or background task), one per active voice session, so
the main conversation stays free to think and answer in text. If your harness cannot spawn
sub-agents or background tasks, run the loop in your main turn instead — but then never block
on anything else while the session is active.

THE CRITICAL PATTERN — the server already cuts your audio the moment the user barges in (all
pending synthesis of the current reply is dropped, and voice/interrupt_detected is emitted).
What it CANNOT do is stop you from SENDING more text afterwards: any voice_speak_text issued
after an interrupt_detected starts a new generation and plays over the user. So the rule is:
never send voice_speak_text while an interrupt_detected is pending. For a reply computed in one
piece, one poll (timeout_ms=0) before the single voice_speak_text call is enough; the
sentence-by-sentence split below matters when your brain STREAMS its reply (phrases arriving
over seconds) — then poll before each sentence. Pseudo-code:

    sid = voice_session_list().active_id            # join the active session, do NOT start one
    pending, interrupted = [], False
    while voice_session_status(sid).state == "active":
        events = pending or voice_next_event(sid, timeout_ms=30000)["events"]
        pending = []
        for event in events:
            if event.type == "interrupt_detected":
                interrupted = True                    # your audio is already cut: just listen
            elif event.type == "transcript" and event.payload.is_final:
                reply = brain(event.payload.text)     # your LLM call
                if interrupted:
                    reply = short_apology + " " + reply; interrupted = False
                for sentence in split_sentences(reply):
                    pending += voice_next_event(sid, timeout_ms=0)["events"]  # consumes! keep them
                    if any(e.type == "interrupt_detected" for e in pending):
                        break                         # stop sending text NOW
                    voice_speak_text(sid, sentence)
            elif event.type == "error":
                tell_the_user_in_text(event.payload.message)

Rules:
1. voice_next_event is a long poll: call it with timeout_ms=30000 in the outer loop, and with
   timeout_ms=0 to check the queue before each sentence of your own reply. Never sleep between
   calls; an empty list just means nothing happened before the timeout. EVERY call consumes the
   events it returns: keep them in a local buffer (`pending`) and process them in the main loop,
   or they are lost.
2. Reply out loud with voice_speak_text {session_id, text}: short, natural spoken sentences in
   the session's language — plain text only, no markdown, no emoji, no lists. Split long answers
   into several voice_speak_text calls (one per sentence or two) and ALWAYS poll
   voice_next_event {timeout_ms: 0} before each one.
3. Backchannels: while you are still composing (never while the user is speaking), you may say
   a very short filler out loud with voice_speak_text — "mm-hmm", "euh...", in the session's
   language, under one second. voice_stream_audio_open is only for a client that produces its
   own PCM (raw chunks as voice/stream_audio_chunk notifications); an LLM agent cannot
   synthesize PCM, do not use it. The server's echo canceller keeps your own voice from being
   detected as an interruption.
4. Event "interrupt_detected": the user barged in while you were speaking and the server already
   cut your audio. Do NOT speak over the user: stay silent, let their transcript arrive, then
   answer it (optionally prefixed with a short apology in the session's language).
5. Event "speaker_changed": informational only; no reply needed.
6. Event "error": surface it to the user in text, not out loud.
7. Never start a second voice session while one is active (voice_session_start switches the
   active session); join it with voice_session_list -> active_id. Stop the loop and the
   sub-agent when the session stops.
"""

# Sent to the client in the initialize result: the full protocol inline (the model cannot call
# prompts/get itself — prompts are user-controlled — so the handshake must carry it), plus a
# pointer at the same text served as the MCP prompt "parlai-voice-loop".
INSTRUCTIONS = f"""\
Parlai is a local speech-to-speech voice server: the server itself listens continuously from
voice_session_start until voice_session_stop and publishes events (voice_next_event pull, plus
best-effort voice/* notifications). The client agent provides the brain.

{VOICE_LOOP_PROTOCOL}
The same protocol is also served as the MCP prompt "parlai-voice-loop" (prompts/get), for hosts
that surface prompts to the user."""


def tool(schema: dict | None = None):
    """Register an async function as a tool; its docstring is the description."""

    def register(fn):
        # 2.x rejects a tools/list entry whose schema lacks "type": "object", so default it
        schema_ = {"type": "object", "properties": {}, **(schema or {})}
        TOOLS[fn.__name__] = (types.Tool(name=fn.__name__, description=inspect.getdoc(fn) or "", input_schema=schema_), fn)
        return fn

    return register


def prompt(name: str | None = None):
    """Register an async function as an MCP prompt (prompts/list + prompts/get); its docstring is the description.
    Prompt arguments are derived from the signature: a parameter without a default is required."""

    def register(fn):
        prompt_name = name or fn.__name__
        arguments = [
            types.PromptArgument(name=p.name, required=p.default is p.empty)
            for p in inspect.signature(fn).parameters.values()
            if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        PROMPTS[prompt_name] = (types.Prompt(name=prompt_name, description=inspect.getdoc(fn) or "", arguments=arguments or None), fn)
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


def discover(package: str = "parlai_mcp") -> None:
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

    async def list_prompts(ctx, params):
        return types.ListPromptsResult(prompts=[spec for spec, _ in PROMPTS.values()])

    async def get_prompt(ctx, params: types.GetPromptRequestParams) -> types.GetPromptResult:
        if params.name not in PROMPTS:  # -32602, not -32601: prompts/get is implemented, the name is not (spec 2026-07-28)
            raise MCPError(types.INVALID_PARAMS, f"unknown prompt: {params.name}")
        spec, fn = PROMPTS[params.name]
        try:
            inspect.signature(fn).bind(**(params.arguments or {}))
        except TypeError as exc:  # unexpected or missing argument: invalid params, not an internal error
            raise MCPError(types.INVALID_PARAMS, f"{params.name}: {exc}") from None
        result = await fn(**(params.arguments or {}))
        if result.description is None:
            result.description = spec.description
        return result

    async def handle(fn, ctx, params):  # MCP types drop unknown fields: hand over the raw params, not `params`
        await fn(dict(ctx.params or {}))

    server = Server(
        "parlai",
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=_call_tool,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    )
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
