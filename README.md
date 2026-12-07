# parley

Local speech-to-speech MCP server for AI agents: stdio only (no network port),
macOS / Apple Silicon, built on the low-level [`mcp`](https://github.com/modelcontextprotocol/python-sdk)
SDK. Full-duplex voice sessions with barge-in, real local STT/TTS (or a fake
engine for tests); design in [issue #1](https://github.com/xdm67x/parley/issues/1).

## Tools & events

Ten tools: `ping`, `voice_devices_list`, `voice_session_start`, `voice_session_stop`,
`voice_session_list`, `voice_session_switch`, `voice_session_status`, `voice_speak_text`,
`voice_stream_audio_open` (then send `voice/stream_audio_chunk` / `voice/stream_audio_close`
notifications with the agent's own PCM), `voice_next_event` (polls the event queue,
`timeout_ms` <= 30000, returns `{seq, type, payload}[]`).

One prompt: `parley-voice-loop` (`prompts/get`) returns the full voice-loop protocol — the
listen-and-reply loop to run in a dedicated sub-agent, event handling, backchannels and
barge-in etiquette. The handshake instructions (`initialize` / `server/discover`) carry the same
protocol in full and point at the prompt.

Events (server -> client): `voice/transcript`, `voice/interrupt_detected`,
`voice/speaker_changed`, `voice/error` — as best-effort `voice/*` notifications and
reliably via `voice_next_event`. Every event carries `t_ms` on one session clock
(ms since the session started). `voice_session_status` also returns `latency_ms`:
per-turn samples of `capture`, `vad`, `stt`, `client`, `first_audio`, `end_to_end`; and
`false_barge_ins`: speech over the agent that turned out to be its own echo (see below).

### The agent does not react to its own voice

With speakers (or a headset that leaks), the microphone hears the agent. Its residual echo must
neither cut the agent off (a false barge-in) nor come back as a transcript it would answer.
Three layers, in [`aec.py`](src/parley_mcp/aec.py) and [`bargein.py`](src/parley_mcp/bargein.py):

1. **A continuous echo-canceller reference.** WebRTC AEC3 gets every block the speaker plays,
   silence included, straight from the output callback, so the n-th 10 ms of microphone is always
   paired with the n-th 10 ms of playback. Feeding it the agent's audio alone re-anchored that
   pairing at every reply on the capture timing (macOS delivers the microphone in bursts), and
   AEC3 chased a moving delay. In a simulated room the residual went from -21 dB (enough for the
   VAD to fire mid-reply) to -65 dB.
2. **Detect, verify, recover** ([Ström & Seneff, *Intelligent barge-in*, ICSLP 2000](https://sls.csail.mit.edu/archives/root/publications/2000/03082.pdf);
   the pause-and-resume of [LiveKit's false interruptions](https://docs.livekit.io/agents/logic/turns/tuning/)).
   Speech that starts while the agent may be in the microphone pauses the agent at once (as fast as
   a barge-in used to stop it) and is held back. With the agent silent, its echo leaves the
   microphone within the device round trip plus 120 ms. Speech still there after that is the user:
   barge-in, `voice/interrupt_detected`, and the held audio is transcribed. Speech that faded with
   the echo was the echo: the agent resumes exactly where it paused, no event, no transcript.
3. **Strikes.** Each false start in a reply doubles the speech the next one needs before it
   pauses the agent. The first 3 s of agent audio count as one strike while AEC3 converges (as in
   Kyutai's [Unmute](https://github.com/kyutai-labs/unmute): "at least on Mac, the echo
   cancellation takes a while to kick in"). After 3 false starts the rest of the reply cannot be
   interrupted by voice, rather than stutter.

Cost: a real barge-in is committed (flush, event, transcript) one echo drain after the pause,
about 0.25 s with PortAudio's default input latency on macOS; a word shorter than that is taken
for echo and the agent resumes. Details in [docs/usage.md](docs/usage.md).

### Multi-session

Several sessions can exist; at most one is **active** (owns the audio devices and the
engine). `voice_session_start` creates a session, makes it active and stops the
previously active one. `voice_session_stop` stops a session but keeps it listed
(state `stopped`). `voice_session_list` returns `active_id` and every session with its
state. `voice_session_switch {session_id}` stops the active session and resumes a
stopped one, reopening its devices and engine.

## Install

Needs [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/xdm67x/parley && cd parley
uv sync
uv run parley-mcp   # waits for JSON-RPC on stdin
```

`uv tool install .` (or `pipx install .`) puts `parley-mcp` on your PATH.

## MCP client configuration

Point your MCP client at the server and set the path to your checkout. If the
client cannot find `uv`, use `which uv` as `command`.

Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "parley": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/parley", "parley-mcp"],
      "env": {
        "PARLEY_ENGINE": "pipeline_local"
      }
    }
  }
}
```

Mistral Vibe (`~/.vibe/config.toml`, restart Vibe Desktop afterwards):

```toml
[[mcp_servers]]
name = "parley"
transport = "stdio"
command = "uv"
args = ["run", "--directory", "/absolute/path/to/parley", "parley-mcp"]

[mcp_servers.env]
PARLEY_ENGINE = "pipeline_local"
```

Any MCP client that supports stdio servers and per-server environment variables
works the same way: set `command`/`args` to launch `parley-mcp` and pass
`PARLEY_ENGINE` in the server's `env`.

## Speech engine

The engine is chosen by `PARLEY_ENGINE` (env var or `"engine"` key in the JSON
file named by `PARLEY_CONFIG`):

| Engine | What it does |
|---|---|
| `fake` (default) | No models, no audio: `voice_speak_text` emits silent frames, STT always returns `"fake transcript"`. For tests and CI only. |
| `pipeline_local` | Real local speech: NeMo Canary-180M-Flash int8 (STT, en/fr/es/de) + Supertonic 3 int8 (TTS, 31 languages) via sherpa-onnx. Models must be downloaded first: `uv run scripts/download_models.py` (~306 MB to `~/.cache/parley/`). |

Related env vars: `PARLEY_STT_MODEL`, `PARLEY_TTS_MODEL` (model directories),
`PARLEY_VOICE_ID` (default TTS voice, e.g. `F1`…`M5`), `PARLEY_MODEL_DIR`
(model cache location, default `~/.cache/parley`).

Every module under `src/parley_mcp/` is imported at startup: add tools with
`@tool()`, prompts with `@prompt()`, and custom notifications with
`@notification("method")` from `parley_mcp.server`. Logs are JSON lines on
stderr; stdout is JSON-RPC only.

## Usage

See [docs/usage.md](docs/usage.md): model provisioning, the tool/notification contract, the demo
agent (`examples/demo_agent.py`), the latency harness (`examples/measure_latency.py`) and how to
measure end-to-end latency on a MacBook Pro M5 Pro. The design and the market analysis behind it
are in [docs/market-analysis.md](docs/market-analysis.md).
