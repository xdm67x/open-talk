"""The correct voice loop, ready to copy into any MCP agent — see docs/usage.md and the
`parlai-voice-loop` prompt / initialize instructions the server sends.

Why this exists: the naive loop (long-poll voice_next_event, answer each final transcript with
one voice_speak_text) can send text after a barge-in, which the server then plays over the
user (a voice_speak_text issued after an interrupt_detected starts a new generation). This
module implements the protocol as the server states it:

- `voice_loop` long-polls `voice_next_event` (event-driven, no sleeps) and hands EVERY event
  to `brain(event) -> reply | None` (None for informational events). A final transcript gets
  a reply; an `interrupt_detected` sets a flag so the next reply is prefixed with an apology;
  errors are surfaced in text by the brain.
- `speak_interruptible` speaks a reply sentence by sentence, polling
  `voice_next_event {timeout_ms: 0}` BEFORE each sentence and buffering what it reads into
  `pending` (every call consumes events — never drop them). Returns False if an
  interrupt_detected was seen mid-reply.
- The loop runs until the session stops or `turns` replies were given.

Only text crosses MCP, never audio. Usage:

    from examples.voice_loop import voice_loop
    await voice_loop(client, brain=my_llm_reply)   # my_llm_reply(event_dict) -> str | None
"""

import re
from collections.abc import Awaitable, Callable

SENTENCES = re.compile(r"(?<=[.!?…。！？])\s+|\n+")
Brain = Callable[[dict], Awaitable[str | None]]


def split_sentences(text: str) -> list[str]:
    """Split a reply into speakable sentences (same pattern as the server's TTS provider)."""
    return [s.strip() for s in SENTENCES.split(text) if any(c.isalnum() for c in s)]


async def speak_interruptible(client, sid: str, text: str, pending: list, voice_id: str | None = None) -> bool:
    """Speak `text` sentence by sentence, checking the event queue BEFORE each sentence.

    Events read by the check polls are appended to `pending` (voice_next_event consumes them:
    never drop them). Returns True if the whole reply was sent, False if an interrupt_detected
    arrived mid-reply (the server already cut the audio — just stop sending text).
    """
    for sentence in split_sentences(text):
        pending += (await client.call_tool("voice_next_event", {"session_id": sid, "timeout_ms": 0})).structured_content["events"]
        # an interrupt_detected, or even a partial transcript, means the user is speaking now
        if any(e["type"] == "interrupt_detected" or (e["type"] == "transcript" and not e["payload"].get("is_final")) for e in pending):
            return False
        await client.call_tool("voice_speak_text", {"session_id": sid, "text": sentence, **({"voice_id": voice_id} if voice_id else {})})
    return True


async def voice_loop(client, brain: Brain, start: dict | None = None, turns: int | None = None, apology: str = "Sorry about that.") -> list[str]:
    """Run one voice session to completion (or `turns` replies), following the voice-loop protocol.

    `brain(event)` receives EVERY event dict {seq, type, payload}; return the text to speak for
    a final transcript (or an error to say something), None for informational events. `start`,
    if given, is passed to voice_session_start; otherwise the active session is joined. Returns
    the final transcripts answered.
    """
    if start is not None:
        result = await client.call_tool("voice_session_start", start)
        assert not result.is_error, result.content[0].text
        sid = result.structured_content["session_id"]
    else:
        listing = await client.call_tool("voice_session_list", {})
        sid = listing.structured_content["active_id"]
        assert sid, "no active voice session: pass start= to create one"
    answered: list[str] = []
    pending: list[dict] = []
    interrupted = False
    try:
        while turns is None or len(answered) < turns:
            status = await client.call_tool("voice_session_status", {"session_id": sid})
            if status.structured_content["state"] != "active":
                break
            events = pending or (await client.call_tool("voice_next_event", {"session_id": sid, "timeout_ms": 30_000})).structured_content["events"]
            pending = []
            for event in events:
                if event["type"] == "interrupt_detected":
                    interrupted = True  # our audio is already cut: stay silent, listen
                reply = await brain(event)  # called on EVERY event; only final transcripts are spoken
                if event["type"] == "transcript" and event["payload"].get("is_final") and reply:
                    if interrupted:
                        reply = f"{apology} {reply}"
                    interrupted = False
                    if await speak_interruptible(client, sid, reply, pending):
                        answered.append(event["payload"]["text"])
    finally:
        if start is not None:
            await client.call_tool("voice_session_stop", {"session_id": sid})
    return answered
