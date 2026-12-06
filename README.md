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

Point your MCP client at the server and set the path to your checkout. If the
client cannot find `uv`, use `which uv` as `command`.

Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "open-talk": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/open-talk", "open-talk-mcp"],
      "env": {
        "OPEN_TALK_ENGINE": "pipeline_local"
      }
    }
  }
}
```

Mistral Vibe (`~/.vibe/config.toml`, restart Vibe Desktop afterwards):

```toml
[[mcp_servers]]
name = "open-talk"
transport = "stdio"
command = "uv"
args = ["run", "--directory", "/absolute/path/to/open-talk", "open-talk-mcp"]

[mcp_servers.env]
OPEN_TALK_ENGINE = "pipeline_local"
```

Any MCP client that supports stdio servers and per-server environment variables
works the same way: set `command`/`args` to launch `open-talk-mcp` and pass
`OPEN_TALK_ENGINE` in the server's `env`.

## Speech engine

The engine is chosen by `OPEN_TALK_ENGINE` (env var or `"engine"` key in the JSON
file named by `OPEN_TALK_CONFIG`):

| Engine | What it does |
|---|---|
| `fake` (default) | No models, no audio: `voice_speak_text` emits silent frames, STT always returns `"fake transcript"`. For tests and CI only. |
| `pipeline_local` | Real local speech: NeMo Canary-180M-Flash int8 (STT, en/fr/es/de) + Supertonic 3 int8 (TTS, 31 languages) via sherpa-onnx. Models must be downloaded first: `uv run scripts/download_models.py` (~306 MB to `~/.cache/open-talk/`). |

Related env vars: `OPEN_TALK_STT_MODEL`, `OPEN_TALK_TTS_MODEL` (model directories),
`OPEN_TALK_VOICE_ID` (default TTS voice, e.g. `F1`…`M5`), `OPEN_TALK_MODEL_DIR`
(model cache location, default `~/.cache/open-talk`).

Every module under `src/open_talk_mcp/` is imported at startup: add tools with
`@tool()` and custom notifications with `@notification("method")` from
`open_talk_mcp.server`. Logs are JSON lines on stderr; stdout is JSON-RPC only.

## Usage

See [docs/usage.md](docs/usage.md): model provisioning, the tool/notification contract, the demo
agent (`examples/demo_agent.py`), the latency harness (`examples/measure_latency.py`) and how to
measure end-to-end latency on a MacBook Pro M5 Pro. The design and the market analysis behind it
are in [docs/market-analysis.md](docs/market-analysis.md).
