from open_talk_mcp import audio
from open_talk_mcp.server import tool


@tool()
async def voice_devices_list() -> dict:
    """List the host's audio input and output devices (id, name, direction, default sample rate)."""
    return {"devices": audio.device_list()}
