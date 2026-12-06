"""Demo MCP client: the copy-paste template for plugging any AI agent into the open-talk voice server.

Run from the repo root: `uv run examples/demo_agent.py [turns]` (turns optional, default: until Ctrl-C).
It launches the server as a subprocess on the default microphone/speaker, opens one voice session,
prints every event it pulls, and answers each final transcript with `voice_speak_text`. The agent's
brain is respond() below: scripted here, replace it with any local LLM call. Only text crosses MCP,
never audio. The server also sends voice/* notifications with the same payloads, but they are best
effort; voice_next_event is the reliable path (docs/usage.md has the full contract).

Engine: the subprocess inherits the environment, so `OPEN_TALK_ENGINE=pipeline_local uv run
examples/demo_agent.py` runs real speech (models first: `uv run scripts/download_models.py`);
the default `fake` engine answers instantly and needs no model.
"""

import asyncio
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent
REPLY = "Got it."  # the scripted answer


async def respond(transcript: str) -> str:
    """The agent's brain. Any local LLM works: the contract is text in, `voice_speak_text` out."""
    return REPLY


async def run(client, turns: int | None = None, start: dict | None = None) -> list[str]:
    """One voice session on the default devices: answer each final transcript with a spoken reply.

    `turns` None = until interrupted; `start` overrides the voice_session_start arguments ({} = defaults).
    Returns the final transcripts answered."""
    result = await client.call_tool("voice_session_start", start or {})
    assert not result.is_error, result.content[0].text
    sid = result.structured_content["session_id"]
    print(f"session {sid}: speak to the microphone")
    answered = []
    try:
        while turns is None or len(answered) < turns:
            result = await client.call_tool("voice_next_event", {"session_id": sid, "timeout_ms": 30_000})
            for event in result.structured_content["events"]:
                p = event["payload"]
                if event["type"] == "transcript":
                    print(f"[{p['t_ms']:>6} ms] {'final  ' if p['is_final'] else 'partial'} {p['speaker']}: {p['text']}")
                    if p["is_final"]:
                        reply = await respond(p["text"])
                        await client.call_tool("voice_speak_text", {"session_id": sid, "text": reply})
                        answered.append(p["text"])
                        print(f"          replied: {reply}")
                elif event["type"] == "interrupt_detected":
                    print(f"[{p['t_ms']:>6} ms] interrupt: playback cut, listening again")
                elif event["type"] == "speaker_changed":
                    print(f"speaker changed: {p['speaker']}")
                elif event["type"] == "error":
                    print(f"error {p['code']}: {p['message']}")
    finally:
        await client.call_tool("voice_session_stop", {"session_id": sid})
    return answered


def main() -> None:
    turns = int(sys.argv[1]) if len(sys.argv) > 1 else None
    # env is passed whole: the stdio transport's default allowlist would drop the OPEN_TALK_* config
    params = StdioServerParameters(command=sys.executable, args=["-m", "open_talk_mcp"], cwd=ROOT, env=dict(os.environ))

    async def amain() -> None:
        async with Client(params) as client:
            await run(client, turns)

    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
