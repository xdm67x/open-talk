from open_talk_mcp.server import tool


@tool()
async def ping() -> dict:
    """Liveness check; proves tool auto-discovery works."""
    return {"pong": True}
