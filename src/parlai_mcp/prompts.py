"""The MCP prompts of the server, auto-discovered like the tools in tools/."""

from mcp import types

from parlai_mcp.server import VOICE_LOOP_PROTOCOL, prompt


@prompt(name="parlai-voice-loop")
async def voice_loop() -> types.GetPromptResult:
    """Full protocol for driving a live voice session: the listen-and-reply loop in a dedicated
    sub-agent, event handling, backchannels and barge-in etiquette."""
    return types.GetPromptResult(
        messages=[types.PromptMessage(role="user", content=types.TextContent(type="text", text=VOICE_LOOP_PROTOCOL))],
    )
