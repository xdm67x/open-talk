"""Latency harness: N voice turns with synthetic PCM (generated here, never recorded), then a P50/P90 table.

Run from the repo root:
  uv run examples/measure_latency.py --ci --turns 10    # CI mode: mock audio devices, server in-process
  OPEN_TALK_ENGINE=pipeline_local uv run examples/measure_latency.py --turns 20   # real hardware, see docs/usage.md

Each turn is one fresh session (a fresh pipeline: the WebRTC noise suppressor learns a repeated synthetic
signal and would stop passing it): one synthetic utterance reaches the microphone (fed to the mock stream
with --ci, played on the speaker so the real mic hears it back otherwise), the final transcript is answered
with a scripted voice_speak_text (no LLM needed), and the turn's per-stage samples are read from
voice_session_status. --ci labels the results "pipeline latency only": the devices are mocked, only the
pipeline runs. The table reports the stages voice_session_status exposes: capture, vad, stt, client,
first_audio, end_to_end.
"""

import asyncio
import math
import random
import struct
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from mcp import Client

from open_talk_mcp import audio, server
from open_talk_mcp.audio import FRAME_BYTES, FRAME_SAMPLES, RATE
from open_talk_mcp.session import STAGES, load_config, sessions

ROOT = Path(__file__).resolve().parent.parent
server.discover()  # register the tools on this in-process server
VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (300, 870, 2240)]  # formants in Hz
REPLY = "Got it."  # scripted answer: the harness needs no LLM
TURN_TIMEOUT_S = 30


def speech(frames: int, seed: int = 1) -> list[int]:
    """Synthetic speech (generated, never recorded): a glottal pulse train through cycling formant
    resonators, the signal shape the Silero VAD fires on. -> int16 samples at 16 kHz."""
    rng, syllable, phase, memory, out = random.Random(seed), int(RATE * 0.22), 0.0, [[0.0, 0.0] for _ in range(3)], []
    r = math.exp(-math.pi * 100 / RATE)  # 100 Hz resonator bandwidth
    for i in range(frames * FRAME_SAMPLES):
        phase = (phase + (130 + 25 * math.sin(2 * math.pi * 0.7 * i / RATE)) / RATE) % 1.0
        source, sample = 2 * phase - 1 + 0.03 * rng.uniform(-1, 1), 0.0
        for mem, formant, gain in zip(memory, VOWELS[(i // syllable) % len(VOWELS)], (1.0, 0.6, 0.3)):
            a1, a2 = 2 * r * math.cos(2 * math.pi * formant / RATE), -r * r
            mem[:] = [(1 - a1 - a2) * source + a1 * mem[0] + a2 * mem[1], mem[0]]
            sample += gain * mem[0]
        out.append(sample * (0.25 + 0.375 * (1 - math.cos(2 * math.pi * (i % syllable) / syllable))))
    peak = max(map(abs, out))
    return [int(s / peak * 9000) for s in out]


def pcm(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def percentile(samples: list[float], p: int) -> float:
    s = sorted(samples)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]  # nearest rank


class InProcess:
    """mcp transport running the server in-process on memory streams; the mock seam is injected the same
    way the tests inject it (`sessions.audio_factory = audio.MockFactory()`)."""

    @asynccontextmanager
    async def _streams(self):
        to_server_w, to_server = anyio.create_memory_object_stream(64)
        from_server_w, from_server = anyio.create_memory_object_stream(64)
        async with anyio.create_task_group() as tg:
            tg.start_soon(server.serve, to_server, from_server_w)
            try:
                yield from_server, to_server_w
            finally:
                tg.cancel_scope.cancel()

    def __aenter__(self):
        self._cm = self._streams()
        return self._cm.__aenter__()

    def __aexit__(self, *exc):
        return self._cm.__aexit__(*exc)


async def run_turns(client, turns: int, feed) -> dict[str, list[float]]:
    """N turns, one session each; `feed(pcm_bytes)` delivers one utterance to the microphone of the running
    session. Returns the latency samples per stage, accumulated over the turns."""
    samples = {stage: [] for stage in STAGES}
    for turn in range(turns):
        # aec off: the synthetic utterance must reach the VAD (with AEC it would be cancelled as echo)
        result = await client.call_tool("voice_session_start", {"aec": False})
        assert not result.is_error, result.content[0].text
        sid = result.structured_content["session_id"]
        try:
            await feed(pcm(speech(30, seed=turn + 1) + [0] * 20 * FRAME_SAMPLES))  # 0.6 s speech, then silence to end it
            with anyio.fail_after(TURN_TIMEOUT_S):
                while not any(e["type"] == "transcript" and e["payload"]["is_final"] for e in await _events(client, sid)):
                    pass  # wait for the turn's final transcript
            await client.call_tool("voice_speak_text", {"session_id": sid, "text": REPLY})
            with anyio.fail_after(TURN_TIMEOUT_S):  # until the reply's first audio landed: the turn's samples are recorded
                while not (await _status(client, sid))["latency_ms"]["end_to_end"]:
                    await anyio.sleep(0.05)
            latency = (await _status(client, sid))["latency_ms"]
            for stage in STAGES:
                samples[stage] += latency[stage]
            print(f"turn {turn + 1}/{turns}")
        finally:
            await client.call_tool("voice_session_stop", {"session_id": sid})
    return samples


async def _events(client, sid, timeout_ms: int = 1000) -> list:
    result = await client.call_tool("voice_next_event", {"session_id": sid, "timeout_ms": timeout_ms})
    return result.structured_content["events"]


async def _status(client, sid) -> dict:
    return (await client.call_tool("voice_session_status", {"session_id": sid})).structured_content


def report(samples: dict[str, list[float]], turns: int, ci: bool) -> None:
    label = "pipeline latency only (mock audio devices)" if ci else "real hardware (default microphone/speaker)"
    print(f"\n{turns} turns, {label}. Per-stage latency in ms (P50/P90):")
    print(f"{'stage':<12}{'P50':>8}{'P90':>8}")
    for stage in STAGES:
        if s := samples[stage]:
            print(f"{stage:<12}{percentile(s, 50):>8.1f}{percentile(s, 90):>8.1f}")
    if e2e := samples["end_to_end"]:
        p50 = percentile(e2e, 50)
        print(f"end-to-end P50 {p50:.0f} ms: {'under' if p50 < 500 else 'ABOVE'} the 500 ms headline requirement")


def main() -> None:
    args = sys.argv[1:]
    ci = "--ci" in args
    turns = int(args[args.index("--turns") + 1]) if "--turns" in args else 10
    sessions.config = load_config()  # OPEN_TALK_* env: engine, models, devices
    factory = audio.MockFactory() if ci else None
    if ci:
        sessions.audio_factory = factory

    async def amain() -> None:
        async with Client(InProcess()) as client:
            if ci:

                async def feed(data: bytes) -> None:  # straight into the mock mic, one 20 ms frame at a time
                    mic = factory.streams[-2]  # the input stream of the just-started session (input, output order)
                    for i in range(0, len(data), FRAME_BYTES):
                        mic.feed(data[i : i + FRAME_BYTES])
                        await anyio.sleep(0.02)

            else:

                async def feed(data: bytes) -> None:  # on the speaker; the real microphone hears it back
                    sessions.session.voice.audio.play(data)

            report(await run_turns(client, turns, feed), turns, ci)

    asyncio.run(amain())


if __name__ == "__main__":
    main()
