"""Every tool and client->server notification of the voice contract, as stubs behind the SessionManager."""

import functools

from open_talk_mcp import protocol as p
from open_talk_mcp.server import notification, tool
from open_talk_mcp.session import sessions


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
    """Start the one voice session. Devices: id or exact name, null = default. Stub: no audio is opened yet."""
    return {"session_id": sessions.start(args).id, "wired": False}


@contract_tool(p.SessionRef)
async def voice_session_stop(args):
    """Stop the session and release its buffers."""
    return sessions.stop(args.session_id)


@contract_tool(p.SessionRef)
async def voice_session_status(args):
    """Session state, queue counters and the recent per-turn latency samples (ms) of each pipeline stage."""
    return sessions.status(args.session_id)


@contract_tool(p.SpeakText)
async def voice_speak_text(args):
    """Speak `text` with the server TTS (barge-in aware). Stub: nothing is synthesized yet."""
    voice_id = args.voice_id or sessions.config["voice_id"]
    return {"session_id": sessions.get(args.session_id).id, "voice_id": voice_id, "wired": False}


@contract_tool(p.StreamOpen)
async def voice_stream_audio_open(args):
    """Open an inbound audio stream for an agent producing its own PCM; stub: the audio is buffered, not played yet.

    Send voice/stream_audio_chunk {handle, pcm_base64} notifications, then voice/stream_audio_close {handle}.
    """
    return {"session_id": args.session_id, "handle": sessions.open_stream(args.session_id), "wired": False}


@contract_tool(p.NextEvent)
async def voice_next_event(args):
    """Long-poll the session events (transcript, interrupt_detected, speaker_changed, error) as {seq, type, payload}.

    Returns the queued events in order, consuming them, or an empty list after timeout_ms (max 30000).
    The voice/* notifications carry the same payloads but are best effort: this tool is the reliable path.
    """
    return {"events": await sessions.next_events(args.session_id, args.timeout_ms)}


@notification("voice/stream_audio_chunk")
async def on_stream_audio_chunk(params):
    sessions.on_chunk(params)  # no await: handlers run concurrently, chunk order depends on the synchronous append


@notification("voice/stream_audio_close")
async def on_stream_audio_close(params):
    sessions.on_close(params)
