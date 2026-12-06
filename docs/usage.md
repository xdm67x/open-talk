# Usage: run open-talk with any MCP agent

Local speech-to-speech MCP server: stdio only, all inference on the machine, macOS / Apple Silicon.
Design and market analysis: [market-analysis.md](market-analysis.md).

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python >= 3.11.

```sh
git clone https://github.com/xdm67x/open-talk && cd open-talk
uv sync
uv run open-talk-mcp   # waits for JSON-RPC on stdin; logs are JSON lines on stderr
```

`uv tool install .` (or `pipx install .`) puts `open-talk-mcp` on your PATH.

## Model provisioning (real speech engine)

The default engine `fake` answers instantly and needs no model (CI uses it). For real speech:

```sh
uv run scripts/download_models.py   # 306 MB download, 377 MB on disk, sha256-pinned
```

Files land in `$OPEN_TALK_MODEL_DIR` or `~/.cache/open-talk/`: NeMo SpeakerNet (speaker change,
23 MB), Canary-180M-Flash int8 (STT, en/fr/es/de, 154 MB), Supertonic 3 int8 (TTS, 31 languages,
10 voices `F1`-`F5`/`M1`-`M5`, 129 MB). Select the real engine via the environment:

```sh
OPEN_TALK_ENGINE=pipeline_local uv run open-talk-mcp
```

Missing or corrupt models surface as a `voice/error` (`engine_error`), never a crash.

## MCP client configuration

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

Server configuration is environment-only (never session arguments): `OPEN_TALK_ENGINE`
(`fake` default | `pipeline_local`), `OPEN_TALK_STT_MODEL`, `OPEN_TALK_TTS_MODEL`,
`OPEN_TALK_VOICE_ID`, `OPEN_TALK_DEVICE_IN`, `OPEN_TALK_DEVICE_OUT`, or a JSON file named by
`OPEN_TALK_CONFIG` with the same keys.

## Contract summary

Tools: `voice_devices_list`, `voice_session_start` (`device_in`/`device_out` = id or exact name,
null = default; `language` en/fr/es/de; `vad.aggressiveness`, `diarization`, `aec`,
`noise_suppression`), `voice_session_stop`, `voice_session_list`, `voice_session_switch`,
`voice_session_status`, `voice_speak_text`,
`voice_stream_audio_open` (agent's own PCM: then send `voice/stream_audio_chunk` notifications
`{handle, pcm_base64}` and `voice/stream_audio_close`), `voice_next_event` (`timeout_ms` <= 30000,
returns `{seq, type, payload}[]`, consuming them).

Events (server -> client): `voice/transcript`, `voice/interrupt_detected`, `voice/speaker_changed`,
`voice/error`, as `voice/*` notifications (best effort) and reliably via `voice_next_event`.
`voice_session_status` returns `latency_ms`: recent per-turn samples (ms) of the stages
`capture`, `vad`, `stt`, `client`, `first_audio`, `end_to_end`. Barge-in
cuts playback within one 20 ms frame and emits `voice/interrupt_detected` once.

### Multi-session

Several sessions can exist; at most one is **active** (owns the audio devices and the engine).
`voice_session_start` creates a session and makes it active, stopping the previously active one.
`voice_session_stop` stops a session but keeps it listed (state `stopped`).
`voice_session_list` returns `active_id` and every session with its state.
`voice_session_switch {session_id}` stops the active session and resumes a stopped one
(reopening its devices and engine).

## Demo agent

`examples/demo_agent.py` is the copy-paste template for any AI agent: it starts a session on the
default devices, prints every event, and answers each final transcript with `voice_speak_text`
(scripted; replace `respond()` with your LLM — only text crosses MCP, never audio).

```sh
uv run examples/demo_agent.py 3                                  # 3 turns, fake engine
OPEN_TALK_ENGINE=pipeline_local uv run examples/demo_agent.py    # real speech, until Ctrl-C
```

## Latency harness

`examples/measure_latency.py` runs N turns with synthetic PCM (generated in the script, never
recorded; no LLM needed) and prints a P50/P90 table of the stages above plus end-to-end:

```sh
uv run examples/measure_latency.py --ci --turns 10    # mock audio devices, in-process server
```

`--ci` results are labelled "pipeline latency only": the audio devices are mocked, only the
pipeline runs. No recorded audio anywhere.

## Measuring on real hardware (MacBook Pro M5 Pro)

The headline requirement is end-to-end latency < 500 ms in real conditions; CI can only measure
pipeline latency, so this is a manual procedure, run by a human on the M5 Pro:

1. `uv sync` and `uv run scripts/download_models.py` on the MacBook Pro M5 Pro.
2. Run `OPEN_TALK_ENGINE=pipeline_local uv run examples/measure_latency.py --turns 20`.
   The harness uses the default microphone and speaker: each turn's synthetic utterance is played
   on the speaker and heard back by the real microphone (the harness starts sessions with
   `aec: false` so the utterance is not cancelled as echo).
3. Read the table it prints: per-stage P50/P90 and the `end_to_end` row. The same samples are in
   `voice_session_status` (`latency_ms`) of a live session started by `examples/demo_agent.py`.
4. If end-to-end P50 is above 500 ms (expected: see below), read the per-stage P90 to find the
   slow stage and report the numbers on issue #11.

Expected numbers on Apple Silicon (measured, CPU, int8; see the analysis addendum): endpoint
~360 ms after speech stops, STT 105-132 ms for 2.3-2.9 s utterances (grows with length: 185 ms at
4.5 s, 922 ms at 18 s), TTS first audio 264-289 ms per sentence, barge-in stop path 0.2 ms
(software). Server share ~0.73-0.87 s before the agent's reply and the output buffer, so
end-to-end with an agent in the loop is expected ABOVE 500 ms — the harness is the falsifiable
test of that verdict.
