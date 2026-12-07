"""Session lifecycle, event queue, latency metrics, inbound stream buffers and the per-session audio pipeline.

Entry points: `sessions` (the SessionManager singleton), SessionManager.emit / record, STAGES, Voice.
"""

import asyncio
import base64
import json
import logging
import os
import queue
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio

from parlai_mcp import audio, bargein, processing, protocol, server
from parlai_mcp.aec import EchoCanceller
from parlai_mcp.bargein import CONFIRM, PAUSE, REJECT, Candidate
from parlai_mcp.engine import AudioOut, Transcript
from parlai_mcp.playback import PlaybackController
from parlai_mcp.processing import ProcessingCore, SpeechEnd, SpeechStart
from parlai_mcp.protocol import ContractError, parse
from parlai_mcp.providers.fake import FakeEngine
from parlai_mcp.speaker import SpeakerTracker

log = logging.getLogger("parlai_mcp.session")

# Latency stages of one turn in pipeline order; END_TO_END is the figure of the whole turn. Voice defines each one.
CAPTURE, VAD, STT, CLIENT, FIRST_AUDIO, END_TO_END = "capture", "vad", "stt", "client", "first_audio", "end_to_end"
STAGES = (CAPTURE, VAD, STT, CLIENT, FIRST_AUDIO, END_TO_END)
LATENCY_WINDOW = 200  # per-turn samples kept per stage
MAX_EVENTS = 256
STREAM_CHUNKS = 64  # buffered chunks per inbound audio stream
TICK_S = 0.02  # pump wake-up when the mic delivers nothing: one capture frame, so playback is still serviced
# SpeechStart fires START_FRAMES after the onset, the VAD works on 32 ms chunks and a soft attack scores late: keep 200 ms before it
PRE_ROLL_FRAMES = processing.START_FRAMES + 7
# the ring also holds what a barge-in candidate kept back while it was verified (bargein.py), at most this many frames
HELD_FRAMES = bargein.MAX_ONSET_FRAMES + bargein.MAX_DRAIN_FRAMES + 2 * bargein.VERIFY_FRAMES + 1
AEC_WARMUP_SAMPLES = bargein.AEC_WARMUP_S * audio.RATE
MAX_SEGMENT_BYTES = 30 * audio.RATE * audio.SAMPLE_WIDTH  # speaker tracking: a segment is kept up to 30 s, which bounds memory
MAX_BACKLOG = audio.RATE * audio.SAMPLE_WIDTH  # 1 s of audio: agent stream chunks stay buffered (and are counted dropped) beyond it
ERROR_COOLDOWN_S = 5.0  # a failing frame loop would report 50 times a second: once per code per window
# code -> the only text a client sees; the detail (model paths, device names) goes to the server log
ERRORS = {c: f"{c.replace('_', ' ')}, see the server log" for c in ("audio_error", "engine_error", "processing_error", "aec_error", "speaker_error")}
CONFIG_KEYS = ("engine", "stt_model", "tts_model", "voice_id", "device_in", "device_out")


def load_config(env=None) -> dict:
    """PARLAI_<KEY> env vars over the optional JSON file named by PARLAI_CONFIG. Never from session arguments."""
    env = os.environ if env is None else env
    data = {}
    if path := env.get("PARLAI_CONFIG"):
        try:
            data = dict(json.loads(Path(path).read_text()))
        except (OSError, ValueError, TypeError) as exc:  # a bad file must not crash the server; keep its path out of logs
            log.warning("config file ignored: %s", type(exc).__name__)
    return {k: env.get(f"PARLAI_{k.upper()}", data.get(k)) for k in CONFIG_KEYS}


class Session:
    def __init__(self, args, device_in, device_out):
        self.id, self.state = secrets.token_hex(8), "active"  # active | stopped
        self.args, self.device_in, self.device_out = args, device_in, device_out  # devices resolved to ids, None = default
        self.latency = {stage: deque(maxlen=LATENCY_WINDOW) for stage in STAGES}
        self.events, self.seq, self.dropped_events = [], 0, 0
        self.false_barge_ins = 0  # kept across stop/resume, like the latency samples
        self.streams = {}  # handle -> SimpleNamespace(chunks, closed, dropped, sink, stale): sink is the engine's AudioStream
        self.voice = None  # the Voice pipeline, set by SessionManager.start/resume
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
    """Multi-session: every session lives in `sessions`; at most one is active (owns the audio devices and the
    engine). `start` stops the active one first; `switch` stops the active and resumes another. Everything runs
    on the event loop thread except `record`."""

    def __init__(self, config: dict | None = None, audio_factory=audio.sounddevice_factory, engine_factory=None):
        self.config = load_config() if config is None else config
        # the injection points: tests pass audio.MockFactory() and a factory of their own, which wins over the `engine` config
        self.audio_factory, self.engine_factory = audio_factory, engine_factory
        self.sessions: dict[str, Session] = {}  # id -> Session, kept after stop for history/list
        self.active_id: str | None = None
        self._tasks = set()  # in-flight notify() tasks, referenced until done

    @property
    def active(self) -> Session | None:
        return self.sessions.get(self.active_id) if self.active_id else None

    def get(self, session_id: str) -> Session:
        if session := self.sessions.get(session_id):
            return session
        raise ContractError("unknown_session", "unknown session_id")

    def make_engine(self):
        """A fresh engine: the injected factory, else the `engine` config: fake (default) or pipeline_local, imported
        here so that the server and the fake path never load sherpa-onnx."""
        if self.engine_factory:
            return self.engine_factory()
        name = self.config.get("engine") or "fake"
        if name == "fake":
            return FakeEngine()
        if name == "pipeline_local":
            from parlai_mcp.providers.pipeline_local import PipelineLocalEngine

            return PipelineLocalEngine(self.config.get("stt_model"), self.config.get("tts_model"), self.config.get("voice_id"))
        raise ValueError(f"unknown engine {name!r}: PARLAI_ENGINE (or `engine` in the config file) must be fake or pipeline_local")

    def _device(self, value, way: str):
        if value is None:
            return None
        for d in audio.device_list():
            if d["direction"] == way and str(value) in (str(d["id"]), d["name"]):
                return d["id"]
        raise ContractError("unknown_device", f"no {way} device matches the requested one")

    def _open_voice(self, session: Session) -> None:
        """Create and start the Voice pipeline of `session`; on failure release whatever was opened and re-raise."""
        try:
            session.voice = Voice(self, session, asyncio.get_running_loop())
            session.voice.start()
        except Exception:
            session.voice = None
            raise

    def start(self, args) -> Session:
        if active := self.active:
            self._stop(active)  # one active session owns the devices: starting a new one stops the current one
        device_in = self._device(self.config["device_in"] if args.device_in is None else args.device_in, "input")
        device_out = self._device(self.config["device_out"] if args.device_out is None else args.device_out, "output")
        session = Session(args, device_in, device_out)
        self.sessions[session.id] = session
        try:
            self._open_voice(session)
        except Exception:
            del self.sessions[session.id]
            raise
        self.active_id = session.id
        return session

    def switch(self, session_id: str) -> Session:
        """Stop the active session and resume `session_id` (its devices and engine are reopened)."""
        target = self.get(session_id)
        if session_id == self.active_id:
            raise ContractError("session_active", "that session is already active")
        if target.state != "stopped":
            raise ContractError("session_not_stopped", "only a stopped session can be resumed")
        if active := self.active:
            self._stop(active)
        target.state = "active"
        try:
            self._open_voice(target)
        except Exception:
            target.state = "stopped"
            raise
        self.active_id = target.id
        return target

    def _stop(self, session: Session) -> None:
        """Stop one session in place (keeps it in `sessions`); clears active_id when it was the active one."""
        session.state = "stopped"
        if session.voice:
            session.voice.stop()
            session.voice = None
        session.streams.clear()
        session.wake()
        if self.active_id == session.id:
            self.active_id = None

    def stop(self, session_id: str) -> dict:
        session = self.get(session_id)
        self._stop(session)
        return {"session_id": session.id, "state": session.state}

    def list_sessions(self) -> dict:
        return {
            "active_id": self.active_id,
            "sessions": [
                {"session_id": s.id, "state": s.state, "active": s.id == self.active_id, "language": s.args.language, "queued_events": len(s.events)}
                for s in self.sessions.values()
            ],
        }

    def status(self, session_id: str) -> dict:
        s = self.get(session_id)
        return {
            "session_id": s.id,
            "state": s.state,
            "active": s.id == self.active_id,
            "latency_ms": {stage: list(samples) for stage, samples in s.latency.items()},  # recent turns, oldest first
            "queued_events": len(s.events),
            "dropped_events": s.dropped_events,
            "streams": {h: {"queued_chunks": len(x.chunks), "dropped_chunks": x.dropped, "closed": x.closed} for h, x in s.streams.items()},
            "false_barge_ins": s.false_barge_ins,  # speech over the agent dropped as its own echo (bargein.py), since start
        }

    def record(self, stage: str, ms: float) -> None:
        """Add one per-turn latency sample to the active session (no-op without one). Safe from any thread."""
        if session := self.active:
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
        active = self.active_id
        if data.get("session_id", active) != active:
            log.debug("event %s for a stopped session discarded", type)
            return
        if session := self.active:
            session.push(type, data)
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
            self.emit("error", {"code": err.code, "message": str(err), "session_id": self.active_id})
            if reraise:
                raise err

    async def next_events(self, session_id: str, timeout_ms: int) -> list:
        """Consume the queued events in order; wait up to timeout_ms for the first one (empty list on timeout)."""
        return await self.get(session_id).wait_events(timeout_ms / 1000)

    def open_stream(self, session_id: str, format: protocol.AudioFormat) -> str:
        session = self.get(session_id)
        sink = session.voice.open_stream(format)
        handle = secrets.token_hex(8)
        session.streams[handle] = SimpleNamespace(chunks=deque(), closed=False, dropped=0, sink=sink, stale=False)
        return handle

    def _stream(self, handle: str):
        session = self.active
        stream = session and session.streams.get(handle)
        if not stream or stream.closed:
            raise ContractError("unknown_handle", "unknown or closed stream handle")
        return stream

    def on_chunk(self, params: dict) -> None:
        """voice/stream_audio_chunk. Synchronous on purpose (handlers run concurrently, so chunk order depends on the
        append happening before any await) and never raises. A full buffer rejects the new chunk, counted, and so does
        a stream that was open at a barge-in (`stale`): the agent opens a new one for its next utterance."""
        with self.reporting(reraise=False):
            msg = parse(protocol.StreamChunk, params)
            stream = self._stream(msg.handle)
            try:
                pcm = base64.b64decode(msg.pcm_base64, validate=True)
            except ValueError:
                raise ContractError("invalid_audio", "pcm_base64 is not valid base64") from None
            if len(pcm) % 2:
                raise ContractError("invalid_audio", "pcm must be whole 16-bit samples")
            if stream.stale or len(stream.chunks) >= STREAM_CHUNKS:
                stream.dropped += 1
            else:
                stream.chunks.append(pcm)

    def on_close(self, params: dict) -> None:
        """voice/stream_audio_close: mark the stream closed; its buffered chunks stay readable."""
        with self.reporting(reraise=False):
            self._stream(parse(protocol.StreamClose, params).handle).closed = True


class Voice:
    """The audio pipeline of one session: devices, DSP, engine and the pump thread that joins them.

    Threads: the pump (_run) is the only user of the EchoCanceller's capture side, ProcessingCore and SpeakerTracker
    (not thread-safe); the output callback feeds the AEC reference (lock-free); anything the pump or the engine
    publishes hops to the event loop (_post), where emit must run.
    Frames: capture -> AEC (if aec) -> ProcessingCore -> engine, which hears post-AEC, pre-noise-suppression audio. v1
    accepts `noise_suppression` and `vad.aggressiveness` but cannot apply them: ProcessingCore has no switch for either.
    Playback: `playback` (PlaybackController) holds the backlog; the pump retries it every tick. The AEC reference is
    every block the device gets, silence included, straight from the output callback (see aec.py: why continuous).
    Own voice: a SpeechStart while the agent's echo may be in the microphone (it is sounding, or stopped less than a
    `drain` ago) is a bargein.Candidate: the agent is paused at once and the speech held back until it outlives the
    echo. Confirmed, it is a barge-in and the held audio (pre-roll included) reaches the engine; rejected, the agent
    resumes where it paused and nothing reaches the engine or the client (counted in `false_barge_ins`).
    Barge-in (a confirmed candidate while playback.is_playing), in the pump thread, before the speech reaches the engine:
    playback.stop(), engine.interrupt() (a failure is a generic engine_error), drop what the agent streamed and the
    chunks it still sends on those streams (until it opens a new one), emit voice/interrupt_detected once.
    Engine audio is muted from the stop until the agent's next speak/open_stream: a belt to interrupt()'s braces.
    Errors: logged in full, sent as voice/error with a stable code and fixed text (ERRORS), once per code per
    ERROR_COOLDOWN_S. A new AudioEngine.last_error also ends the session.

    Latency stages (ms, time.perf_counter(), one sample per turn, a turn starts at SpeechEnd; proxies are named):
    - capture: lag of the SpeechEnd frame (frames queued behind it x 20 ms: a lower bound) + its AEC time. Proxy: the
      device and driver delay before the callback is unobservable.
    - vad: ProcessingCore's time on the SpeechEnd frame. Proxy: its endpoint hangover (HANGOVER_FRAMES x 20 ms) is not
      in this figure, nor in end_to_end.
    - stt: SpeechEnd (stamped before speaker tracking and the engine's end-of-speech feed) to the first final Transcript
      reaching the event loop.
    - client: that final transcript emitted to the agent's reply (voice_speak_text, voice_stream_audio_open): its own time.
    - first_audio: reply received to the first audio AudioEngine.play() accepted. Proxy: the device buffer after play()
      is unobservable.
    - end_to_end: SpeechEnd to that same first accepted audio.
    Only the first reply of a turn counts; a stage without its start stamp (an agent speaking unprompted) gets no sample.
    """

    def __init__(self, manager, session, loop):
        self.manager, self.session, self.loop = manager, session, loop
        self.aec = EchoCanceller() if session.args.aec else None
        self.audio, self.engine = audio.AudioEngine(manager.audio_factory, on_output=self.aec and self.aec.set_reference), None
        self.core = ProcessingCore()
        self.tracker = SpeakerTracker() if session.args.diarization else None
        self.speaker = "speaker_0"  # current speaker, and the baseline: the first segment is not a "change"
        self.playback = PlaybackController(self.audio, self._first_audio)
        self._ring, self._segment, self._speaking = deque(maxlen=PRE_ROLL_FRAMES + HELD_FRAMES), bytearray(), False
        self.drain = bargein.drain_frames(0)  # set from the devices' latency once they are open (start)
        self._echo_until = -1  # last frame index that may still hold the agent's echo
        self._candidate, self._strikes = None, 0  # speech under verification; rejections in the current reply
        self._t_end = self._t_final = self._t_reply = None  # turn stamps: SpeechEnd, final transcript, agent reply
        # The capture clock behind every t_ms the client sees: the pump counts frames and stores the last end-of-speech time,
        # the loop thread reads them. A plain int store is atomic, so no lock: a stale read is at worst one frame behind.
        self._frames = self._end_ms = 0
        self._reported, self._seen_error, self.closed = {}, None, False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="parlai-pump", daemon=True)

    def start(self) -> None:
        """Open devices and engine, start the pump. On failure release what was opened; raise a generic ContractError."""
        code = "audio_error"
        try:
            self.audio.start(self.session.device_in, self.session.device_out)
            self.drain = bargein.drain_frames(self.audio.round_trip_ms)
            code = "engine_error"
            self.engine = self.manager.make_engine()
            self.engine.start(self.session, self._on_event)
        except ContractError:  # a refusal the engine words for the client itself (unsupported language, unknown voice)
            self.stop()
            raise
        except Exception:
            log.exception("voice session start failed: %s", code)
            self.stop()
            raise ContractError(code, ERRORS[code]) from None
        self._thread.start()
        log.info(
            "voice session started: engine=%s aec=%s diarization=%s round_trip_ms=%.0f drain_frames=%d",
            type(self.engine).__name__, bool(self.aec), bool(self.tracker), self.audio.round_trip_ms, self.drain,
        )

    def stop(self) -> None:
        """Idempotent, never raises: end the pump, close the engine, release the devices."""
        self.closed = True
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        try:
            if self.engine:
                self.engine.close()
        except Exception:
            log.exception("engine close failed")
        self.audio.stop()

    def speak(self, text: str, voice_id: str | None) -> None:
        self._reply(lambda: self.engine.speak_text(text, voice_id))

    def open_stream(self, format):
        return self._reply(lambda: self.engine.open_audio_stream(format))

    def _reply(self, call):
        """The agent answered: stamp the turn, call the engine, turn its failure into a generic ContractError."""
        now = time.perf_counter()
        if self._t_final is not None:
            self.manager.record(CLIENT, (now - self._t_final) * 1000)
            self._t_final = None
        self._t_reply = now
        self.playback.expect_audio()  # before the call: a synchronous engine emits its audio inside it
        try:
            return call()
        except Exception as exc:
            self.playback.cancel_expect()  # no audio is coming: the user's next speech is not a barge-in
            if isinstance(exc, ContractError):
                raise
            log.exception("engine call failed")
            raise ContractError("engine_error", ERRORS["engine_error"]) from None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._tick()
            try:
                frame = self.audio.capture_queue.get(timeout=TICK_S)
            except queue.Empty:
                continue
            self._try("processing_error", self._process, frame)

    def _try(self, code, fn, *args, default=None):
        """One pipeline step: a failure is reported under `code` and the step yields `default`; the pump goes on."""
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 - the pump must outlive any failure
            self._post(self._report, code, exc)
            return default

    def _tick(self) -> None:
        """Each capture frame period: retry the backlog, move agent stream chunks in, watch the device."""
        self._try("audio_error", self.playback.play)
        self._try("engine_error", self._drain_streams)
        error = self.audio.last_error
        if error is not None and error is not self._seen_error:
            self._seen_error = error
            self._post(self._report, "audio_error", error)
            self._post(self.manager.stop, self.session.id)  # the devices are suspect: end the session after the voice/error

    def _process(self, frame: bytes) -> None:
        index, self._frames = self._frames, self._frames + 1  # this frame's index on the capture clock (ProcessingCore's)
        sounding = self.playback.is_sounding
        if sounding:  # the agent's echo can be in the microphone until a drain from now
            self._echo_until = index + self.drain
        lag = self.audio.capture_queue.qsize() * processing.FRAME_MS  # frames queued behind this one were captured after it
        t0 = time.perf_counter()
        if self.aec:
            frame = self._try("aec_error", self.aec.process, frame, default=frame)
        t1 = time.perf_counter()
        self._ring.append(frame)
        events = self._try("processing_error", self.core.process, frame, default=[])
        t2 = time.perf_counter()
        end = next((e for e in events if isinstance(e, SpeechEnd)), None)
        start, held = next((e for e in events if isinstance(e, SpeechStart)), None), 0
        if start and index <= self._echo_until:  # the VAD may be hearing the agent: verified before anything happens
            if self._strikes >= bargein.MAX_STRIKES:  # its echo keeps leaking: this reply plays on, uninterruptible
                self.core.reset()  # judged afresh on the next frames: once the echo is gone, the user's start is a start
            else:
                warm = self.aec is not None and self.audio.position < AEC_WARMUP_SAMPLES  # the canceller is converging
                self._candidate = Candidate(start, index, self._echo_until + 1, self.drain, self._strikes + warm)
            start = None
        elif not self._candidate and index > self._echo_until:
            self._strikes = 0  # out of the agent's reach: its next reply starts with a clean slate
        if self._candidate:
            held = index - self._candidate.index
            if (start := self._verify(index, sounding, end)) is None:
                return  # held back, or dropped as the agent's echo
        if start:
            self._try("audio_error", self._barge_in, start)  # whatever it does, the new speech still reaches the engine
            self.playback.resume()  # a candidate confirmed after the agent finished paused nothing that stop() released
            pre_roll = list(self._ring)[-(PRE_ROLL_FRAMES + held) :]  # ends with this frame
            self._speaking, self._segment, chunk = True, bytearray(), b"".join(pre_roll)
        elif self._speaking:
            chunk = frame
        else:
            return
        if self.tracker and len(self._segment) < MAX_SEGMENT_BYTES:
            self._segment += chunk
        if end:
            self._speaking, self._t_end, self._t_final = False, t2, None
            self._end_ms = end.frame * processing.FRAME_MS  # before the engine hears the end: its transcript reads this
            self.manager.record(CAPTURE, lag + (t1 - t0) * 1000)
            self.manager.record(VAD, (t2 - t1) * 1000)
            if self.tracker:  # before the engine hears the end, so the final transcript carries the right speaker
                self._track_speaker(bytes(self._segment))
        self._try("engine_error", self.engine.feed_pcm, chunk, bool(end))

    def _verify(self, index: int, sounding: bool, end) -> SpeechStart | None:
        """Step the barge-in candidate and act on its verdict (bargein.py). Returns its SpeechStart once confirmed."""
        candidate = self._candidate
        verdict = REJECT if end else candidate.step(index, self.core.probability, sounding)  # it ended unverified
        if verdict == PAUSE:
            self.playback.pause()  # the user hears the agent yield now; nothing is flushed or cancelled yet
        if verdict not in (CONFIRM, REJECT):
            return None
        self._candidate = None
        if verdict == CONFIRM:
            return candidate.start
        self.playback.resume()  # from the very sample it paused on
        if not end:
            self.core.reset()  # the next start is judged afresh: real speech after the echo is not lost
        self._strikes += 1
        self.session.false_barge_ins += 1
        log.info("speech over the agent dropped as its own echo: frame %d, strike %d", candidate.index, self._strikes)
        return None

    def _barge_in(self, start: SpeechStart) -> None:
        """The user speaks over the agent: cut its audio first, then tell the engine and the agent. Does nothing unless
        the agent is playing. Synchronous in the pump thread, no wait: a flush (the candidate's pause already silenced it)."""
        if not self.playback.is_playing:
            return
        self.playback.stop()
        self._try("engine_error", self.engine.interrupt)
        for stream in list(self.session.streams.values()):
            stream.chunks.clear()
            stream.stale = True
        self._t_end = None  # the turn this reply answered is over: a later reply is no end_to_end sample of it
        # t_ms: the frame that fired SpeechStart (not the onset), on the capture clock
        self._post(self.manager.emit, "interrupt_detected", {"session_id": self.session.id, "t_ms": start.frame * processing.FRAME_MS})

    def _track_speaker(self, segment: bytes) -> None:
        label = self._try("speaker_error", self.tracker.on_segment, segment, default=self.speaker)
        if label != self.speaker:
            self.speaker = label
            self._post(self.manager.emit, "speaker_changed", {"session_id": self.session.id, "speaker": label})

    def _drain_streams(self) -> None:
        """Hand buffered agent stream chunks to the engine while the backlog is short; close a drained, closed stream's sink."""
        for stream in list(self.session.streams.values()):
            while stream.sink and stream.chunks and len(self.playback.backlog) < MAX_BACKLOG:
                stream.sink.write(stream.chunks.popleft())
            if stream.sink and stream.closed and not stream.chunks:
                sink, stream.sink = stream.sink, None
                sink.close()

    def _first_audio(self) -> None:
        """PlaybackController.on_accept, under its lock: stamp the first accepted audio of the turn."""
        now = time.perf_counter()
        if self._t_reply is not None:
            self.manager.record(FIRST_AUDIO, (now - self._t_reply) * 1000)
            self._t_reply = None
        if self._t_end is not None:
            self.manager.record(END_TO_END, (now - self._t_end) * 1000)
            self._t_end = None

    def _on_event(self, event) -> None:
        """The engine's callback."""
        if self.closed:
            return
        try:
            if isinstance(event, Transcript):
                self._post(self._transcript, event)
            elif isinstance(event, AudioOut):
                self.playback.play(event.pcm)
        except Exception as exc:  # noqa: BLE001 - the engine is third-party code
            self._post(self._report, "engine_error", exc)

    def _post(self, fn, *args) -> None:
        """Run fn(*args) on the event loop thread; a failure there is reported, not left to the loop's handler."""

        def run():
            if self.closed:
                return
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - a failure in a loop callback must not reach asyncio's handler
                self._report("engine_error", exc)

        try:
            self.loop.call_soon_threadsafe(run)
        except RuntimeError:  # the loop is closed: nobody left to tell
            pass

    def _report(self, code: str, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._reported.get(code, -ERROR_COOLDOWN_S) < ERROR_COOLDOWN_S:
            return
        self._reported[code] = now
        log.error("%s", code, exc_info=exc)
        self.manager.emit("error", {"code": code, "message": ERRORS[code], "session_id": self.session.id})

    def _transcript(self, event: Transcript) -> None:
        now = time.perf_counter()
        if event.is_final:
            if self._t_end is not None and self._t_final is None:
                self.manager.record(STT, (now - self._t_end) * 1000)
            self._t_final = now
        # The session owns the clock: ms since it started, on the capture clock, like interrupt_detected; the engine's own
        # t_ms (audio fed, which skips the silence) is dropped. A final is the end of the utterance it transcribes: the last
        # end-of-speech fed to the engine. Approximate if a second utterance ends before the first transcript arrives (the
        # engine is serial, a transcript takes ~0.1-0.2 s and the next utterance ends >= ~1 s later): no queue, an empty
        # utterance yields no transcript and would desynchronise it.
        t_ms = self._end_ms if event.is_final else self._frames * processing.FRAME_MS
        self.manager.emit(
            "transcript", {"session_id": self.session.id, "text": event.text, "is_final": event.is_final, "speaker": self.speaker, "t_ms": t_ms}
        )


sessions = SessionManager()
