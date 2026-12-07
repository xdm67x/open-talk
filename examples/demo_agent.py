"""Demo MCP client: the copy-paste template for plugging any AI agent into the parlai voice server.

Run from the repo root: `uv run examples/demo_agent.py [turns]` (turns optional, default: until Ctrl-C).
It launches the server as a subprocess on the default microphone/speaker and runs the correct
voice loop from `examples/voice_loop.py`: long-poll `voice_next_event`, answer each final
transcript with `voice_speak_text`, polling `voice_next_event {timeout_ms: 0}` before speaking
so a barge-in (`interrupt_detected`) that arrived while the brain was thinking never gets
spoken over. The agent's brain is `brain()` below: scripted here, replace it with any local LLM
call. Only text crosses MCP, never audio.

Engine: the subprocess inherits the environment, so `PARLAI_ENGINE=pipeline_local uv run
examples/demo_agent.py` runs real speech (models first: `uv run scripts/download_models.py`);
the default `fake` engine answers instantly and needs no model.
"""

import asyncio
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from examples.voice_loop import voice_loop

ROOT = Path(__file__).resolve().parent.parent
REPLY = "Got it."  # the scripted answer


async def brain(event: dict) -> str | None:
    """The agent's brain. Receives EVERY event {seq, type, payload}; return the text to speak
    (for a final transcript), or None for informational events. Any local LLM works: the
    contract is text in, `voice_speak_text` out."""
    p = event["payload"]
    if event["type"] == "transcript":
        print(f"[{p['t_ms']:>6} ms] {'final  ' if p.get('is_final') else 'partial'} {p['speaker']}: {p['text']}")
        if p.get("is_final"):
            print(f"          replied: {REPLY}")
            return REPLY
    elif event["type"] == "interrupt_detected":
        print(f"[{p['t_ms']:>6} ms] interrupt: playback cut, listening again")
    elif event["type"] == "speaker_changed":
        print(f"speaker changed: {p['speaker']}")
    elif event["type"] == "error":
        print(f"error {p['code']}: {p['message']}")  # surfaced in text, per the protocol
    return None


async def run(client, turns: int | None = None, start: dict | None = None) -> list[str]:
    """One voice session on the default devices, run with the interruptible voice loop.

    `turns` None = until interrupted; `start` overrides the voice_session_start arguments ({} = defaults).
    Returns the final transcripts answered."""
    return await voice_loop(client, brain=brain, start=start or {}, turns=turns)


def main() -> None:
    turns = int(sys.argv[1]) if len(sys.argv) > 1 else None
    # env is passed whole: the stdio transport's default allowlist would drop the PARLAI_* config
    params = StdioServerParameters(command=sys.executable, args=["-m", "parlai_mcp"], cwd=ROOT, env=dict(os.environ))

    async def amain() -> None:
        async with Client(params) as client:
            await run(client, turns)

    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
