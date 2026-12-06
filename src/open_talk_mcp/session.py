"""Session lifecycle, event queue, latency metrics and inbound stream buffers (no audio: that is #8).

Entry points: `sessions` (the SessionManager singleton), SessionManager.emit / record, STAGES.
"""

import asyncio
import base64
import json
import logging
import os
import secrets
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio

from open_talk_mcp import audio, protocol, server
from open_talk_mcp.protocol import ContractError, parse

log = logging.getLogger("open_talk_mcp.session")

# Latency stages of one turn in pipeline order; END_TO_END is the figure of the whole turn.
CAPTURE, VAD, STT, CLIENT, FIRST_AUDIO, END_TO_END = "capture", "vad", "stt", "client", "first_audio", "end_to_end"
STAGES = (CAPTURE, VAD, STT, CLIENT, FIRST_AUDIO, END_TO_END)
LATENCY_WINDOW = 200  # per-turn samples kept per stage
MAX_EVENTS = 256
STREAM_CHUNKS = 64  # buffered chunks per inbound audio stream
CONFIG_KEYS = ("stt_model", "tts_model", "voice_id", "device_in", "device_out")


def load_config(env=None) -> dict:
    """OPEN_TALK_<KEY> env vars over the optional JSON file named by OPEN_TALK_CONFIG. Never from session arguments."""
    env = os.environ if env is None else env
    data = {}
    if path := env.get("OPEN_TALK_CONFIG"):
        try:
            data = dict(json.loads(Path(path).read_text()))
        except (OSError, ValueError, TypeError) as exc:  # a bad file must not crash the server; keep its path out of logs
            log.warning("config file ignored: %s", type(exc).__name__)
    return {k: env.get(f"OPEN_TALK_{k.upper()}", data.get(k)) for k in CONFIG_KEYS}


class Session:
    def __init__(self, args, device_in, device_out):
        self.id, self.state = secrets.token_hex(8), "active"
        self.args, self.device_in, self.device_out = args, device_in, device_out  # devices resolved to ids, None = default
        self.latency = {stage: deque(maxlen=LATENCY_WINDOW) for stage in STAGES}
        self.events, self.seq, self.dropped_events = [], 0, 0
        self.streams = {}  # handle -> SimpleNamespace(chunks, closed, dropped)
        self._wake = anyio.Event()

    def push(self, type: str, payload: dict) -> None:
        """Queue an event. Past MAX_EVENTS the oldest non-final item is dropped (counted, and visible as a gap in
        `seq`); final transcripts and errors are never dropped, so a queue holding only those may exceed the bound."""
        self.seq += 1
        self.events.append({"seq": self.seq, "type": type, "payload": payload})
        if len(self.events) > MAX_EVENTS:
            for i, e in enumerate(self.events):
                if e["type"] != "error" and not e["payload"].get("is_final"):
                    del self.events[i]
                    self.dropped_events += 1
                    break
        self.wake()

    def wake(self) -> None:  # waiters hold the old Event, later ones wait on a fresh one
        self._wake.set()
        self._wake = anyio.Event()

    async def wait_events(self, timeout_s: float) -> list:
        with anyio.move_on_after(timeout_s):
            while not self.events and self.state == "active":
                await self._wake.wait()
        events, self.events = self.events, []
        return events


class SessionManager:
    """At most one active session. Everything runs on the event loop thread except `record`."""

    def __init__(self, config: dict | None = None):
        self.config = load_config() if config is None else config
        self.session = None
        self._tasks = set()  # in-flight notify() tasks, referenced until done

    def get(self, session_id: str) -> Session:
        if not self.session or self.session.id != session_id:
            raise ContractError("unknown_session", "unknown session_id")
        return self.session

    def _device(self, value, way: str):
        if value is None:
            return None
        for d in audio.device_list():
            if d["direction"] == way and str(value) in (str(d["id"]), d["name"]):
                return d["id"]
        raise ContractError("unknown_device", f"no {way} device matches the requested one")

    def start(self, args) -> Session:
        if self.session:
            raise ContractError("session_active", "a session is already active: stop it first")
        device_in = self._device(self.config["device_in"] if args.device_in is None else args.device_in, "input")
        device_out = self._device(self.config["device_out"] if args.device_out is None else args.device_out, "output")
        self.session = Session(args, device_in, device_out)
        return self.session

    def stop(self, session_id: str) -> dict:
        session = self.get(session_id)
        self.session, session.state = None, "stopped"
        session.streams.clear()
        session.wake()  # release a pending voice_next_event
        return {"session_id": session.id, "state": session.state}

    def status(self, session_id: str) -> dict:
        s = self.get(session_id)
        return {
            "session_id": s.id,
            "state": s.state,
            "latency_ms": {stage: list(samples) for stage, samples in s.latency.items()},  # recent turns, oldest first
            "queued_events": len(s.events),
            "dropped_events": s.dropped_events,
            "streams": {h: {"queued_chunks": len(x.chunks), "dropped_chunks": x.dropped, "closed": x.closed} for h, x in s.streams.items()},
        }

    def record(self, stage: str, ms: float) -> None:
        """Add one per-turn latency sample to the active session (no-op without one). Safe from any thread."""
        if session := self.session:
            session.latency[stage].append(round(ms, 1))  # KeyError on a name outside STAGES

    def emit(self, type: str, payload: dict) -> None:
        """The single way to publish an event: validate `payload` (the voice/<type> notification payload), queue it
        for voice_next_event and schedule the best-effort notification.

        MUST be called on the event loop thread (it creates a task and wakes waiters): engine and audio threads hop
        first, e.g. loop.call_soon_threadsafe(sessions.emit, ...). An event naming another session than the active
        one (a late one after stop) is discarded; an error without session_id goes to the active session, if any.
        Notifications may reach the client out of order: `seq` is the order.
        """
        data = parse(protocol.EVENTS[type], payload).model_dump(exclude_none=True)
        active = self.session.id if self.session else None
        if data.get("session_id", active) != active:
            log.debug("event %s for a stopped session discarded", type)
            return
        if self.session:
            self.session.push(type, data)
        task = asyncio.get_running_loop().create_task(server.notify(f"voice/{type}", data))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @contextmanager
    def reporting(self, reraise: bool = True):
        """Turn any failure inside into a voice/error event, then re-raise it as a ContractError (the MCP error)
        unless reraise is False: notification handlers have nobody to return an error to."""
        try:
            yield
        except Exception as exc:
            err = exc
            if not isinstance(exc, ContractError):
                log.exception("unexpected error")
                err = ContractError("internal_error", "internal error, see the server log")
            self.emit("error", {"code": err.code, "message": str(err), "session_id": self.session and self.session.id})
            if reraise:
                raise err

    async def next_events(self, session_id: str, timeout_ms: int) -> list:
        """Consume the queued events in order; wait up to timeout_ms for the first one (empty list on timeout)."""
        return await self.get(session_id).wait_events(timeout_ms / 1000)

    def open_stream(self, session_id: str) -> str:
        handle = secrets.token_hex(8)
        self.get(session_id).streams[handle] = SimpleNamespace(chunks=deque(), closed=False, dropped=0)
        return handle

    def _stream(self, handle: str):
        stream = self.session and self.session.streams.get(handle)
        if not stream or stream.closed:
            raise ContractError("unknown_handle", "unknown or closed stream handle")
        return stream

    def on_chunk(self, params: dict) -> None:
        """voice/stream_audio_chunk. Synchronous on purpose (handlers run concurrently, so chunk order depends on the
        append happening before any await) and never raises. A full buffer rejects the new chunk, counted."""
        with self.reporting(reraise=False):
            msg = parse(protocol.StreamChunk, params)
            stream = self._stream(msg.handle)
            try:
                pcm = base64.b64decode(msg.pcm_base64, validate=True)
            except ValueError:
                raise ContractError("invalid_audio", "pcm_base64 is not valid base64") from None
            if len(pcm) % 2:
                raise ContractError("invalid_audio", "pcm must be whole 16-bit samples")
            if len(stream.chunks) >= STREAM_CHUNKS:
                stream.dropped += 1
            else:
                stream.chunks.append(pcm)

    def on_close(self, params: dict) -> None:
        """voice/stream_audio_close: mark the stream closed; its buffered chunks stay readable."""
        with self.reporting(reraise=False):
            self._stream(parse(protocol.StreamClose, params).handle).closed = True


sessions = SessionManager()
