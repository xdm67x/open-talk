# open-talk

Local speech-to-speech MCP server for AI agents: stdio only (no network port),
macOS / Apple Silicon, built on the low-level [`mcp`](https://github.com/modelcontextprotocol/python-sdk)
SDK. Skeleton for now: the only tool is `ping`; design in
[issue #1](https://github.com/xdm67x/open-talk/issues/1).

## Install

Needs [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/xdm67x/open-talk && cd open-talk
uv sync
uv run open-talk-mcp   # waits for JSON-RPC on stdin
```

`uv tool install .` (or `pipx install .`) puts `open-talk-mcp` on your PATH.

## MCP client configuration

Paste this into the client config (Claude Desktop:
`~/Library/Application Support/Claude/claude_desktop_config.json`) and set the
path to your checkout. If the client cannot find `uv`, use `which uv` as `command`.

```json
{
  "mcpServers": {
    "open-talk": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/open-talk", "open-talk-mcp"]
    }
  }
}
```

Every module under `src/open_talk_mcp/` is imported at startup: add tools with
`@tool()` and custom notifications with `@notification("method")` from
`open_talk_mcp.server`. Logs are JSON lines on stderr; stdout is JSON-RPC only.

## Usage

See [docs/usage.md](docs/usage.md): model provisioning, the tool/notification contract, the demo
agent (`examples/demo_agent.py`), the latency harness (`examples/measure_latency.py`) and how to
measure end-to-end latency on a MacBook Pro M5 Pro. The design and the market analysis behind it
are in [docs/market-analysis.md](docs/market-analysis.md).
