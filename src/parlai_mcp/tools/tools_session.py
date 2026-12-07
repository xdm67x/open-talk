"""Every tool and client->server notification of the voice contract, thin handlers over the SessionManager."""

import functools

from parlai_mcp import protocol as p
from parlai_mcp.server import notification, tool
from parlai_mcp.session import sessions


def contract_tool(model):
    """Register a tool whose arguments must match `model`; a refusal is emitted as voice/error, then raised."""

    def register(fn):
        @functools.wraps(fn)
        async def run(**args):  # **args: a bad argument set must reach parse(), not fail as a TypeError
            with sessions.reporting():
                return await fn(p.parse(model, args))

        return tool(model.model_json_schema())(run)

    return register


@contract_tool(p.SessionStart)
async def voice_session_start(args):
    """Start a voice session and make it active: opens the devices and the speech engine. If another session is
    active it is stopped first (one active session owns the audio devices). Devices: id or exact name, null = default."""
    return {"session_id": sessions.start(args).id}


@tool()
async def voice_session_list():
    """List every session (active one first) with its state, language and queued event count."""
    with sessions.reporting():
        return sessions.list_sessions()


@contract_tool(p.SessionRef)
async def voice_session_switch(args):
    """Switch the active session: stops the current active one and resumes this (stopped) session, reopening its
    devices and engine. The stopped session stays listed and can be switched back to."""
    return {"session_id": sessions.switch(args.session_id).id, "state": "active"}


@contract_tool(p.SessionRef)
async def voice_session_stop(args):
    """Stop the session and release its devices and engine. The session stays listed (state=stopped) and can be resumed with voice_session_switch."""
    return sessions.stop(args.session_id)


@contract_tool(p.SessionRef)
async def voice_session_status(args):
    """Session state, queue counters and the recent per-turn latency samples (ms) of each pipeline stage."""
    return sessions.status(args.session_id)


@contract_tool(p.SpeakText)
async def voice_speak_text(args):
    """Speak `text` with the server TTS; returns once the engine has taken it (a barge-in cuts playback and emits voice/interrupt_detected)."""
    voice_id = args.voice_id or sessions.config["voice_id"]
    sessions.get(args.session_id).voice.speak(args.text, voice_id)
    return {"session_id": args.session_id, "voice_id": voice_id}


@contract_tool(p.StreamOpen)
async def voice_stream_audio_open(args):
    """Open an inbound audio stream for an agent producing its own PCM: the chunks are played and used as echo reference.

    Send voice/stream_audio_chunk {handle, pcm_base64} notifications, then voice/stream_audio_close {handle}.
    """
    return {"session_id": args.session_id, "handle": sessions.open_stream(args.session_id, args.format)}


@contract_tool(p.NextEvent)
async def voice_next_event(args):
    """Long-poll the session events (transcript, interrupt_detected, speaker_changed, error) as {seq, type, payload}.

    Returns the queued events in order, consuming them, or an empty list after timeout_ms (0..30000).
    Use timeout_ms=30000 in the outer loop, and timeout_ms=0 between two voice_speak_text calls
    of the same reply: an interrupt_detected there means the user barged in mid-reply — stop
    speaking and handle it. The voice/* notifications carry the same payloads but are best
    effort: this tool is the reliable path.
    """
    return {"events": await sessions.next_events(args.session_id, args.timeout_ms)}


@notification("voice/stream_audio_chunk")
async def on_stream_audio_chunk(params):
    sessions.on_chunk(params)  # no await: handlers run concurrently, chunk order depends on the synchronous append


@notification("voice/stream_audio_close")
async def on_stream_audio_close(params):
    sessions.on_close(params)
