# Market analysis: full-duplex speech-to-speech for a self-hosted voice agent on Apple Silicon

Written 2026-12-06 for issue #2 (parent plan #1). Target: MacBook Pro M5 Pro, macOS, all inference local (invariant I2: no audio leaves the machine). Status: for human review.

## Summary

- Self-host on M5 Pro is feasible for every approach that has Apple Silicon support. Nothing here needs a cloud call for audio.
- Native speech-to-speech (S2S) models (Moshi, PersonaPlex) can reach 0.2-0.3 s. They cannot implement the frozen MCP contract: they produce no transcript of the user, and the reply comes from their own small LLM, not from the MCP agent.
- A local cascade (VAD, STT, agent, TTS) implements the contract. Best case is about 0.5 s and typical is about 1.1 s [E].
- Recommendation: v1 provider `pipeline_local.py`. Verdict on "< 500 ms end to end, self-hosted, M5 Pro, agent in the loop": **NO** (section 8).

## 1. How to read this document

Tags: **[M]** measured, hardware stated. **[V]** vendor claim, method or hardware missing. **[T]** theoretical. **[E]** extrapolation by this document, reasoning given. "Cloud" or "device" marks where it ran. "Not published" means no source gave the number. Numbers in the tables are sourced in sections 2 and 4.

Target hardware: M5 Pro has up to 307 GB/s memory bandwidth, up to 64 GB, up to 20 GPU cores with one Neural Accelerator each ([Apple, 2026-03-03](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)). Apple quotes 120 GB/s for M4 and 153 GB/s for M5. Time to first token is compute-bound and token generation is bandwidth-bound. MLX needs macOS 26.2+ for the Neural Accelerators ([Apple MLX post](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)). Almost every speech benchmark below is from M1-M4 chips. M5 Pro figures are [E].

## 2. Approaches

**A. Moshi (Kyutai), native full-duplex, MLX (`moshi_mlx`, q4/q8/bf16)**
- Latency: 160 ms [T] (80 ms Mimi frame + 80 ms acoustic delay) and about 200 ms in practice on an L4 GPU (datacenter GPU, not a Mac) ([README](https://github.com/kyutai-labs/moshi), [paper](https://arxiv.org/abs/2410.00037)). On Mac: not published. Kyutai only says the MLX path was tested on a MacBook Pro M3. One M2 24 GB user reports broken audio and large lag with q4 and q8, no fix posted ([HF thread](https://huggingface.co/kyutai/moshika-mlx-q8/discussions/2)). A Rust port claims about 70 ms per frame on unnamed Apple Silicon, Q4 about 4 GB [V] ([rlx-moshi](https://docs.rs/crate/rlx-moshi/0.2.9)). Real time needs under 80 ms per frame.
- Fit: the model has no text stream for the user ("we do not use the textual representation corresponding to the stream of the user", [paper sec. 3.4.4](https://arxiv.org/html/2410.00037v2)). The card says "cannot access tools", "limited abilities for complex tasks", "for research only", English only ([model card](https://huggingface.co/kyutai/moshiko-mlx-q8)). The CLI does no echo cancellation; the web UI does ([README](https://github.com/kyutai-labs/moshi)). The ChipChat authors say Moshi keeps generating while the user speaks, without numbers ([paper](https://arxiv.org/html/2509.00078v1)).
- Licence: weights CC-BY 4.0, Python MIT, Rust Apache (README). Public download, no gate shown.

**B. PersonaPlex 7B (NVIDIA, Moshi architecture), MLX ports**
- NVIDIA bench (hardware not stated): response latency 0.170 s (turn taking) and 0.240 s (user interruption). Moshi 0.265 s and 0.257 s. Gemini Live (cloud) 1.301 s and 1.183 s. Task score 4.34 vs Moshi 1.26 (GPT-4o judge, own benchmark) ([NVIDIA](https://research.nvidia.com/labs/adlr/personaplex)). Context is a sliding window of about 2.5 min. The official repo does not mention Apple Silicon or MLX ([GitHub](https://github.com/NVIDIA/personaplex)).
- Device, community 4-bit MLX port of a PersonaPlex fine-tune, M4 MacBook Pro 16 GB, 14 clean mostly synthetic clips [M]: real-time factor 0.86, mean output interval 66.6 ms, p95 83.1 ms, 7.68% of frames miss the 80 ms deadline, 259 ms to first audio in a paced WebSocket test, peak 5.03 GiB. Q4 word error 6.57% vs 4.37% for bf16. No echo, noise or interruption study ([HF card](https://huggingface.co/Mayank022/personaplex-edge-q4)).
- Device, Swift port, M2 Max: about 112 ms per step in 8-bit (real-time factor about 1.4, not real time), 9.1 GB, about 11 GB peak. The same page says 4-bit degrades quality ([soniqo guide](https://soniqo.audio/guides/speech-to-speech)). The project README says about 0.94 on M2 Max, so the two pages disagree ([speech-swift](https://github.com/soniqo/speech-swift)).
- Licence: code MIT, weights NVIDIA Open Model License ([GitHub](https://github.com/NVIDIA/personaplex)). Both community ports state CC BY-NC 4.0 for the weights ([HF card](https://huggingface.co/aufklarer/PersonaPlex-7B-MLX-4bit)), which conflicts with NVIDIA's "ready for commercial use". Resolve before use.

**C. Local cascade: VAD + chunked STT + agent text + streaming TTS (recommended)**
- STT: whisper.cpp 1.8.4 `ggml-small.en`, final transcript 122-125 ms median (p95 152-161 ms) after the last audio chunk, 4-10 s read-speech clips, M5 Max 128 GiB, macOS 26.5 [M]. Apple SpeechAnalyzer measured 125-132 ms with a better word error (1.98% vs 4.28%). Backend (Core ML or Metal) not stated, the author sells a product built on Apple's path, post year not shown ([DEV post](https://dev.to/iravoice/apple-speechanalyzer-vs-whispercpp-a-40-speaker-mac-benchmark-40i4)).
- LLM first token on M5 Pro, community runs (2026-10/11): LFM3-1.7B 8-bit 0.218 s with prefill 4,689 tok/s at 1K tokens; Nemotron 3.5 Bolt E4B 0.341 s ([LLMCheck](https://llmcheck.net/benchmarks)). A short voice prompt is faster [E]. A cloud agent adds its own network and first-token time: not measured here.
- TTS first audio: Kokoro Core ML (Swift) warm median 54-99 ms for 3-7 s buckets on M2 Ultra and M1 Mini, author-reported, Mac rows labelled upper bounds ([card](https://huggingface.co/mattmireles/kokoro-coreml)). Pocket TTS (100M) about 200 ms to first chunk, 6x real time on a MacBook Air M4 CPU [V] ([repo](https://github.com/kyutai-labs/pocket-tts)). A Python Kokoro first-audio figure is not published.
- Prior art: VoiceMode, an MIT MCP server with local whisper.cpp + Kokoro. Its `converse` tool speaks, then listens until silence, with `vad_aggressiveness` 0-3. Its README mentions no echo cancellation or barge-in and gives no latency ([repo](https://github.com/mbailey/voicemode), [parameters](https://raw.githubusercontent.com/mbailey/voicemode/master/voice_mode/resources/docs/parameters.md)).

**D. Kyutai Unmute stack (Kyutai STT + LLM + Kyutai TTS)**
- Needs CUDA, 16 GB+ VRAM, x86_64. "No aarch64 support is planned", Mac not supported. TTS latency about 750 ms on one L40S, about 450 ms split over GPUs (server GPU, not a Mac) ([README](https://github.com/kyutai-labs/unmute)). Kyutai STT has a 0.5 s delay (1B en/fr) or 2.5 s (2.6B en). A flush trick gives about 125 ms after end of speech on a GPU server, and the semantic VAD exists only in the Rust server ([Kyutai STT](https://kyutai.org/stt)). An MLX STT exists, but only the 2.6B MLX repo is named ([DSM repo](https://github.com/kyutai-labs/delayed-streams-modeling)). STT weights CC-BY 4.0.

**E. Apple ChipChat (research cascade in MLX)**
- M2 Ultra 192 GB. Cumulative time: ASR 165-175 ms, LLM about 576 ms, TTS about 880 ms, vocoder about 920 ms. The 920 ms is the closest figure to first audio; that reading is an inference, the table is partly garbled in the page text. A naive version took over 4 s. Models are custom (45B MoE LLM). No memory figure, no interruption latency, no quality benchmark. The ASR doubles as VAD and an n-gram cache handles interruptions ([paper](https://arxiv.org/html/2509.00078v1)). Release of weights: not checked. Even a tuned cascade on the largest Mac chip is sub-second, not sub-500 ms.

**F. Liquid LFM2.5-Audio-1.5B (small end-to-end audio model)**
- LFM2-Audio-1.5B (predecessor): "under 100 ms" from end of a 4 s question to first audible sound, hardware not stated [V] ([blog](https://www.liquid.ai/blog/lfm2-audio-an-end-to-end-audio-foundation-model.md)). LFM2.5 offers llama.cpp GGUF for CPU, English only, LFM Open License v1.0, 1.2B language model. Full-duplex and barge-in are not mentioned. Whether an external LLM can supply the text: not stated ([card](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B)).

**G. CUDA-class peers named in the issue (all exist; none documents Apple Silicon)**
- Hertz-dev: 8.5B, 80 ms [T], 120 ms on one RTX 4090 (device, CUDA), Apache-2.0, a base model with no instruction-following behavior ([card](https://huggingface.co/si-pbc/hertz-dev)).
- Kimi-Audio 7B: no latency published, code Apache/MIT, weights licence not stated ([repo](https://github.com/MoonshotAI/Kimi-Audio)). Step-Audio 2 mini: Apache-2.0, CUDA/vLLM, no latency, no full-duplex mention ([repo](https://github.com/stepfun-ai/Step-Audio2)).
- Ultravox (MIT): audio in, text out only. First token about 150 ms on an A100-40GB; needs a separate TTS ([card](https://huggingface.co/fixie-ai/ultravox-v0_4_1-llama-3_1-8b)).

**H. Cloud S2S (excluded by I2).** Gemini Live measured 1.18-1.30 s in NVIDIA's table above. Shown only as the cloud reference. Cost: every local option has no per-minute fee.

## 3. Scores (6 criteria)

Good / Partial / Poor / Fail / Unknown. [E] marks extrapolation. Rows A-H match section 2.

| | Latency on Apple Silicon | Self-host on M5 Pro | Barge-in | Echo / noise | Multi-speaker | MCP integrability |
|---|---|---|---|---|---|---|
| A Moshi MLX | Unknown on Mac. 200 ms on L4 GPU. Real time on M5 Pro likely [E] (307 vs 120 GB/s) | Good. CC-BY weights, about 4 GB q4 | Good by design (both streams always on). Our 100 ms flush still needed | Poor. No AEC in CLI. Must add WebRTC AEC | Poor. One user stream | Fail. No user transcript, own LLM, no tools |
| B PersonaPlex MLX | Partial. 259 ms to first audio on M4 (community). Not real time on M2 Max 8-bit | Partial. 5-11 GB. Community weights non-commercial | Good. 0.24 s on NVIDIA bench | Poor. Not studied | Poor. One user stream | Fail. Same as A, 2.5 min context |
| C Local cascade | Partial. About 0.5 s best, about 1.1 s typical [E] | Good. Under 2 GB for STT+TTS [E] | Good. Server owns playback. VAD under 1 ms per chunk | Good. AEC reference is our own playback | Partial. Speaker change by embeddings, not full diarization | Good. Matches the contract |
| D Unmute | Poor. 450-750 ms for TTS alone, GPU | Fail. No Mac support | Unknown. Not described | Unknown | Unknown | Good. Any text LLM |
| E ChipChat | Partial. 0.92 s on M2 Ultra | Unknown. Release not checked; 45B LLM | Good. ASR-as-VAD, n-gram cache | Unknown | Partial. Speaker model, 3 s enrolment | Partial. Custom stack |
| F LFM2.5-Audio | Unknown on Mac. Under 100 ms [V], hardware not stated | Good. 1.2B GGUF, CPU | Unknown | Unknown | Unknown | Unknown. Text input control not stated |
| G Hertz / Kimi / Step / Ultravox | Fail on Mac. 120 ms is RTX 4090 | Fail. CUDA only | Hertz: full-duplex. Others unknown | Unknown | Unknown | Ultravox: text out, fits an agent. Others Poor |
| H Cloud S2S | Poor. 1.18-1.30 s measured | Fail. Violates I2 | Good | Unknown | Unknown | Partial |

## 4. Components

| Need | Options (licence, key fact) | Pick for v1 |
|---|---|---|
| VAD | Silero: MIT, under 1 ms per 30+ ms chunk on one CPU thread, about 2 MB ([repo](https://github.com/snakers4/silero-vad)). TEN VAD: Apache-2.0 "with additional conditions", 10/16 ms frames, claims a lower end-of-speech delay than Silero, Python bindings tuned for Linux x64 ([repo](https://github.com/TEN-framework/ten-vad)). webrtcvad: 10/20/30 ms frames, mode 0-3, last release 2.0.10 ([repo](https://github.com/wiseman/py-webrtcvad)) | Silero. Re-test TEN VAD later |
| AEC + NS | `pywebrtc-audio` 0.2.0: Apache-2.0, arm64 wheels, WebRTC AEC3 + noise suppression + gain, 10 ms frames, 7 ms CPU per audio second on M3 Pro (project benchmark) ([PyPI](https://pypi.org/project/pywebrtc-audio/)). RNNoise: BSD-3, noise only, 48 kHz, no echo ([repo](https://github.com/xiph/rnnoise)). DeepFilterNet: MIT/Apache, noise only, 48 kHz ([repo](https://github.com/Rikorose/DeepFilterNet)). LocalVQE AEC: Core ML, 16 ms algorithmic latency, Swift ([speech-swift](https://github.com/soniqo/speech-swift)). Apple voice processing needs the engine stopped before enabling ([WWDC19](https://developer.apple.com/videos/play/wwdc19/510/)) | `pywebrtc-audio`, reference = our playback signal |
| Speaker change | WeSpeaker ResNet34 embeddings: Apache-2.0 code, 0.723% EER on VoxCeleb1-O with AS-Norm ([repo](https://github.com/wenet-e2e/wespeaker)). The pyannote wrapper is CC-BY-4.0 and follows the VoxCeleb dataset licence ([HF](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)). diart (MIT): 0.5-5 s latency, default pyannote models need accepted terms and an account ([repo](https://github.com/juanmc2005/diart)). Streaming Sortformer v2: CC-BY-4.0, max 4 speakers, 0.32-1.04 s latency ([HF](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)); Core ML port in Swift ([HF](https://huggingface.co/FluidInference/diar-streaming-sortformer-coreml)) | Embedding distance on a sliding window (issue #7). Sortformer is a v2 option |
| STT | whisper.cpp (MIT): small is 466 MiB disk, about 852 MB RAM; runs on the GPU via Metal; Core ML encoder is more than 3x faster than CPU-only, first run compiles slowly ([README](https://github.com/ggml-org/whisper.cpp)). Apple SpeechAnalyzer: Swift only. Voxtral Mini 4B Realtime (Apache-2.0): delay 80-2400 ms, 8.87 GB fp16 MLX, no Apple timings ([card](https://huggingface.co/mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16)). `mlx-audio` (MIT) also runs Parakeet, Whisper and Kokoro, with `stream=True` for some ([repo](https://github.com/Blaizzy/mlx-audio)) | whisper.cpp `small.en` through `pywhispercpp` (MIT, auto-download, Core ML needs `WHISPER_COREML=1` at install) ([repo](https://github.com/absadiki/pywhispercpp)) |
| TTS | Kokoro-82M: Apache-2.0, 24 kHz ([card](https://huggingface.co/hexgrad/Kokoro-82M)). Pocket TTS: code MIT, weights CC-BY-4.0, gated on HF, voice licences listed separately ([card](https://huggingface.co/kyutai/pocket-tts)). Piper: GPL-3.0 ([repo](https://github.com/OHF-Voice/piper1-gpl)) | Kokoro-82M. Pocket TTS as fallback |

## 5. MCP patterns for streaming audio over stdio

- Framing: one JSON-RPC message per line, no embedded newline. The server must write nothing but MCP messages to stdout and may log to stderr ([stdio, rev. 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio.md)). Any library that prints to stdout corrupts the stream. Route logs to stderr.
- Audio on the wire: the spec has an `audio` content type with base64 `data` and `mimeType` ([tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)). I found no streaming or binary primitive. 16 kHz mono 16-bit is 32,000 B/s, so base64 is about 42.7 KB/s (arithmetic).
- Best pattern: keep capture, VAD, AEC and playback inside the server. Only text and events cross MCP, so no audio crosses the wire. Use `voice_stream_audio_open` only for an agent that makes its own audio.
- Contract risk for issue #5: in revision 2026-07-28 the server may send only responses, notifications tied to an in-flight request (`notifications/progress`, `notifications/message`), or notifications on a `subscriptions/listen` stream (same stdio page). My reading: a free-standing `voice/transcript` notification is not one of those kinds. Whether common MCP hosts forward custom notifications to the model: not verified. Safer design: also give the agent a blocking pull tool that returns the next final transcript, as VoiceMode's `converse` does, and use progress or log notifications for partials. Support of this revision by the Python SDK: not checked.

## 6. Latency budget of the recommended cascade (end of user speech to first audio)

| Stage | Best | Typical | Basis |
|---|---|---|---|
| Endpoint silence (VAD) | 200 ms | 400 ms | Design parameter. No published reference |
| STT final | 125 ms | 200 ms | 122-125 ms measured on M5 Max for 4-10 s clips. M5 Pro has 307 GB/s vs up to 614 GB/s on M5 Max (Apple newsroom) [E]. Longer speech grows it |
| Agent first token | 100 ms | 280 ms | Local 1.7-4B on M5 Pro: 0.218-0.341 s at about 1K tokens. Short prompt [E]. Cloud agent: not measured |
| TTS first chunk | 60 ms | 200 ms | Kokoro Core ML 54-99 ms (Swift, other chips). Pocket TTS about 200 ms. Python Kokoro: not published |
| Output buffer | 15 ms | 30 ms | Not sourced [E] |
| **Total** | **about 0.5 s** | **about 1.1 s** | Sum of the rows [E] |

Without the agent stage, the server's own share is about 0.4 s (best) to 0.8 s (typical). Barge-in stop under 100 ms (invariant I4) looks feasible [E]: Silero chunks are 30+ ms, so two positive chunks plus an output flush fit.

## 7. Unsourced, extrapolated or conflicting claims

- The issue's "whisper.cpp Core ML about 33x real time" was not found. The README gives "more than x3 faster than CPU-only" for the encoder. The only Core ML number found is 174 ms vs 1030 ms for one encoder run on an M1 Air ([discussion](https://github.com/ggerganov/whisper.cpp/discussions/548)).
- All M5 Pro speech figures are [E]. The only M5-class speech measurement is the M5 Max whisper.cpp run (not M5 Pro, not independent, backend unstated).
- Endpoint delay, output-buffer time, under-2 GB RAM, barge-in under 100 ms and every "Total" in section 6 are design estimates, not measurements.
- LLM first-token rows are community-reported on a third-party site that mixes measured and estimated rows. Prompt length is not stated for the 4B row.
- Moshi on Mac has no first-party latency number. PersonaPlex on M2 Max has two conflicting figures. The M4 result is a small clean test by one author, and its 259 ms start point is not defined. The NVIDIA latency chart was read by a page-extraction tool that inferred which row belongs to which system. Re-check on the page.
- Unchecked: release status of ChipChat weights, the dataset licence behind the pyannote WeSpeaker wrapper, the Whisper weight licence, the espeak-ng licence (used by Kokoro's G2P, installed with apt in the card), and Voxtral Realtime's deprecation note (seen in a search result, page not opened).
- Whether Kimi-Audio or Step-Audio run on MPS/MLX was not tested. No vendor documents it.
- The PersonaPlex weight licence conflict (NVIDIA Open Model License vs CC BY-NC 4.0 on the ports) is unresolved.

## 8. Recommendation and verdict

> Update 2026-12-06: v1 shipped with other parts than the ones named below. See the addendum at the end of this document.

**Verdict: NO.** A self-hosted, agent-in-the-loop voice path on M5 Pro should not be expected under 500 ms end to end. Best case is about 0.5 s with a 1.7B local LLM and a 200 ms endpoint. Typical is about 1.1 s [E]. Self-host itself is not at risk. The verdict is falsifiable: the T10 harness should record per-stage p50 and p95 on the M5 Pro. If the end-to-end p50 is under 500 ms, the verdict flips.

**Why not Moshi or PersonaPlex as v1.** They meet the latency goal (259 ms to first audio on an M4 [M, community]; real time on M5 Pro likely [E]). They break the contract: no user transcript, no agent-written reply, no tools. U4 (speakers) and U6 (any MCP agent) fail. Community PersonaPlex weights are non-commercial, and Moshi's card says "for research only".

**One v1 provider: `pipeline_local.py` (issue #9).** Implement the `SpeechEngine` with these parts. Sizes and licences come from sections 2 and 4.

| Part | Choice | Download / install | Licence |
|---|---|---|---|
| STT | whisper.cpp `small.en` via `pywhispercpp`. Start on the default Metal path. Enable Core ML (`WHISPER_COREML=1`) only if measured faster | small model: 466 MiB disk, about 852 MB RAM (`.en` size not listed separately) | MIT (code) |
| TTS | Kokoro-82M, 24 kHz, `pip install "kokoro>=0.9.2"`. The card installs espeak-ng too | `hexgrad/Kokoro-82M`, no gate shown | Apache-2.0 |
| VAD | Silero VAD (`silero-vad`) | about 2 MB | MIT |
| AEC + NS | `pywebrtc-audio`, reference = playback signal | wheel only | Apache-2.0 |
| Fallback TTS | Pocket TTS | gated on HF: accept the terms in a browser, never store credentials in the repo | MIT code, CC-BY-4.0 weights |

- Local-only: all four parts run on the machine. The agent receives text, not audio. If the MCP agent is a cloud model, transcripts reach it, but no audio leaves the machine (I2).
- RAM: STT + TTS + VAD under 2 GB [E]. A local dev LLM adds more (Qwen3-8B 4-bit uses 5.61 GB per Apple's post). M5 Pro has up to 64 GB.
- Download once in `scripts/download_models.py`. At runtime open no network socket (I2).
- Speed rules: warm all models at session start (Core ML first run compiles slowly). Synthesize the agent text sentence by sentence. Transcribe during speech in chunks, so long utterances do not wait. Record per-stage times in `voice_session_status`.
- Do not use Piper (GPL-3.0) unless a GPL dependency is accepted.

**What would change the verdict to YES**
1. Accept an S2S model as the brain (Moshi or PersonaPlex as the agent). About 0.26 s is then realistic, but U4 and U6 are dropped and the licence must allow it.
2. A text-controllable S2S model with a fitting licence. None verified (LFM2.5-Audio is unconfirmed).
3. Change the U3 metric to "agent text received to first audio" (about 0.06-0.2 s here) [E].
4. Streaming STT with semantic endpointing (Kyutai's 125 ms flush trick, not available on Mac today) plus a speculative LLM start. This may reach about 0.6-0.7 s [E], still above 500 ms.

**Needs a human decision:** keep U3 as written and accept that it fails with an agent in the loop, or redefine U3 or the product. Keep S2S as a later provider behind the same interface (D2, I3).

## Addendum 2026-12-06: what v1 shipped and what changed from this analysis

Sections 1-8 stay as written. v1 shipped as `pipeline_local.py` ([#23]): same family (local cascade) and file name, but other parts, four languages instead of English only, and measured numbers. Sources: merged PRs [#16] (noise suppression, VAD), [#19] (AEC), [#20] (speaker change), [#22] (barge-in), [#23] (provider), the [#7 comment] that compares speaker models, and pages linked inline. [M] is measured by those PRs, [E] is extrapolated here. Where a PR body and the merged code could differ I read the code (constants, languages, thread counts) and found no conflict on the points used below.

| Part | This document recommended | Shipped | Why, with source |
|---|---|---|---|
| VAD | Silero (`silero-vad`) | Silero through `pysilero-vad` 3.4.1, model inside the wheel (885 KB) | `silero-vad` needs torch. `silero-vad-lite` and `onnxruntime`: wheels up to cp314 only. TEN VAD loaded but did not separate speech from silence or white noise on the test signals [M, synthetic] ([#16]) |
| Noise suppression | `pywebrtc-audio` | WebRTC NS in `livekit` 1.3 (`rtc.AudioProcessingModule`) | `pywebrtc-audio` 0.2.0 has wheels for cp310 to cp314 only ([PyPI file list](https://pypi.org/pypi/pywebrtc-audio/json), checked). The `livekit` wheel is `py3-none` ([#16]) |
| AEC | `pywebrtc-audio`, reference = playback | WebRTC AEC3 from the same `livekit` module, reference = playback | No new dependency, no model file. About 55 dB of echo removed on a synthetic digital loopback, no room [M] ([#19]) |
| Speaker change | WeSpeaker ResNet34 embeddings, Sortformer later | NeMo SpeakerNet (English) through `sherpa-onnx` 2.0.3, cosine 0.65, segments of 1 s or more | On synthetic voices WeSpeaker ResNet34 separated same and other voices by +0.07 at 2 s (too small), CAM++ failed, SpeakerNet gave +0.44 [M]. `onnxruntime` direct has no cp315 wheel ([#7 comment], [#20]) |
| STT | whisper.cpp `small.en` via `pywhispercpp` | NeMo Canary-180M-Flash int8 through `sherpa-onnx` (en, fr, es, de) | `small.en` is English only. Multilingual whisper small works: 256-328 ms per 4.5-6.7 s utterance, one wrong French word, 8 more packages. Canary: 191-345 ms, 4 of 4 French exact (four utterances, not a word-error benchmark), no new dependency [M] ([#23]) |
| TTS | Kokoro-82M (`kokoro` >= 0.9.2) | Supertonic 3 int8 through `sherpa-onnx` | `kokoro` 0.9.4 needs torch and transformers. `kokoro-onnx` 0.6.1 needs `onnxruntime` (no cp315 wheel) and `espeakng-loader`. Kokoro in sherpa-onnx 2.0.3 is lexicon-only and cannot speak French; its int8 took 0.85-1.1 s for 1.5-1.8 s of audio [M] ([#23]) |
| Resampling | not specified (Kokoro is 24 kHz) | `livekit.rtc.AudioResampler`, 44.1 kHz to 16 kHz | Plain interpolation would alias the 8-22 kHz band into speech. The resampler is already loaded for NS ([#23]) |
| Fallback TTS | Pocket TTS | not built | No Pocket TTS code in the merged tree (I searched it) |

**The constraint behind most deviations.** CI runs CPython 3.15.2 on `macos-26-arm64` with no network at test time ([#16], [#23]). A package without a cp315 macOS arm64 wheel would build from source on CI, so it was rejected. That hit `pywebrtc-audio`, `silero-vad-lite`, `onnxruntime` (latest wheels stop at cp314, 1.32.0), `webrtc-noise-gain` and `webrtcvad` (no macOS wheel). Packages that needed torch: `silero-vad`, `kokoro`, `resemblyzer`, `speechbrain` ([#16], [#23], [#7 comment]). Models are not in wheels, so `scripts/download_models.py` fetches them with pinned sha256 ([#20], [#23]). Read most swaps as fitting this environment, not as proof that the recommended parts are worse. STT is the exception: whisper.cpp installs on cp315 ([#23]) and lost on French quality and dependency count.

**Language.** `small.en` is English only, and this document did not treat language as a criterion. The owner required multilingual support, French included ([#23]). That excludes `.en` models and any TTS that cannot speak French. Shipped: STT in en, fr, es, de ([Canary card](https://huggingface.co/nvidia/canary-180m-flash)), a narrowing from Whisper's 99 languages ([#23]); TTS with 31 languages ([Supertonic 3 card](https://huggingface.co/Supertone/supertonic-3)). The `language` argument of `voice_session_start` picks both, and any other language is `unsupported_language`. The TTS needs 4 diffusion steps: at 2-3, French and German came back garbled in a round trip. French was checked by speaking a sentence with the TTS and feeding it back to the STT: 4 of 4 keywords in 12 of 12 runs [M]. Spanish and German were checked by hand only, exact [M]. All of it is TTS audio, not a French speaker in a room ([#23]).

**Measured numbers of the shipped provider** ([#23], CPython 3.15, an Apple Silicon Mac, CPU only, int8, STT 4 threads and TTS 2 per the code). Inputs were TTS-generated utterances (the PR says so for the STT comparison, not per row). 264, 289, 185 and 222 ms are medians of 6 runs, the others single runs.

| Stage | Section 6 best / typical | Shipped [M] |
|---|---|---|
| Endpoint silence | 200 / 400 ms, design value | `SpeechEnd` 360 ms (18 frames) after speech stops on a synthetic signal: 200 ms hangover plus about 160 ms of NS and VAD tail ([#16]) |
| STT final | 125 / 200 ms | 105-132 ms for 2.3-2.9 s utterances (en, fr, es, de), 185 ms at 4.5 s, 222 ms at 5.9 s, 547 ms at 12 s, 922 ms at 18 s (these three were measured before a 0.3 s padding that adds about 25 ms) |
| Agent first token | 100 / 280 ms | outside the provider, not measured |
| TTS first audio | 60 / 200 ms | 264 ms for a 2.3 s English sentence, 289 ms for a 2.8 s French sentence. One whole sentence per chunk, not a streaming first chunk |
| Output buffer | 15 / 30 ms | not measured |
| Engine memory | under 2 GB [E] | 1.15-1.18 GB peak RSS, both models loaded |
| Start, download | not in the budget | `start()` 1.7 s for the first start of a process, 0.74 s after. Download 306 MB (it includes the 23.4 MB speaker model), 377 MB on disk |

Barge-in ([#22]): the `SpeechStart` step took 0.2 ms and `stop()` 0.07 ms, measured once on a development machine. The under-100 ms bound is not asserted as wall-clock time, and one 20 ms block already at the device can still sound.

**Not measured.** A real microphone and room acoustics: every input was synthetic or TTS-generated, so word error on real speech, VAD endpointing and AEC in a room are open ([#16], [#19], [#20], [#23]). An M5 Pro: no number above comes from one, so the M5 Pro rows of section 6 stay [E]. End to end with an agent in the loop: the latency harness is [#11], still open when this was written. whisper.cpp with Core ML. Barge-in on real hardware.

**Verdict.** The original NO still stands. The server share alone is about 0.6-0.95 s ([#23]: endpoint 200-400 ms as a design value, STT 0.1-0.2 s, TTS 0.26-0.29 s, buffer 15-30 ms) against 0.4-0.8 s in section 6 [E]. With the endpoint measured above (360 ms) the measured stages add up to about 0.73-0.87 s before output buffer and agent [E]. Even with the best endpoint of section 6 (200 ms) and the fastest measured STT and TTS, the sum is about 0.57 s [E], over 500 ms with an agent that answers in zero time. This does not show the end-to-end time with a real agent, anything about an M5 Pro, or that no later change (shorter endpoint, streaming first chunk, faster models) could get under 500 ms. The falsifiable test of section 8 is still open: it needs the harness of [#11].

**Licences and obligations of the shipped parts.**
- Canary-180M-Flash: CC-BY-4.0 on the [model card](https://huggingface.co/nvidia/canary-180m-flash). Credit NVIDIA ([#23]). The card gives no attribution wording, and I did not read the CC-BY-4.0 text.
- Supertonic 3: sample code MIT, weights OpenRAIL-M ([card](https://huggingface.co/Supertone/supertonic-3)). The card lists no use restrictions and points to a LICENSE file I did not read, so the restrictions are to review ([#23]). Licence of the sherpa-onnx int8 export: not verified.
- NeMo SpeakerNet: the [NGC card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/speakerverification_speakernet) says its licence "is covered by the license of the NeMo Toolkit", and the [NeMo LICENSE](https://github.com/NVIDIA/NeMo/blob/main/LICENSE) is Apache-2.0. The card names VoxCeleb 1, VoxCeleb 2 and MUSAN as training data: their terms were not checked. k2-fsa's ONNX conversion has no separate licence statement that [#20] could find.
- Silero VAD: `pysilero-vad` 3.4.1 is MIT ([PyPI metadata](https://pypi.org/pypi/pysilero-vad/json), [#16]); the Silero repo is MIT (section 4). Whether the bundled ggml conversion has its own notice: not verified, its README names none.
- sherpa-onnx: Apache-2.0 ([#20]). Licence of the onnxruntime it bundles: not checked.
- livekit 1.3.0 (NS and AEC3): Apache-2.0 per its [PyPI metadata](https://pypi.org/pypi/livekit/json). Its macOS arm64 wheel ships `livekit/rtc/resources/LICENSE.md`, which opens with the WebRTC authors' BSD-style notice (2011); by that text, binary redistribution must reproduce it. The rest of that file was not reviewed.
- The espeak-ng question of section 7 no longer applies: neither shipped model uses it ([#23]).

**Known limits that affect the choice.**
- Non-speech that passes the VAD can give an invented transcript: white noise gave "I don't know, I don't know." The provider drops only silence (peak under 0.005), results with no letter or digit, and clips under 0.1 s. No confidence gate yet ([#23]).
- An utterance is cut at 20 s and each part is reported final. A cut can fall mid-word. Worst final latency about 1.2 s. Nothing is transcribed during speech ([#23], code).
- sherpa-onnx 2.0.3 calls `exit()` instead of raising on some corrupt files (`tokens.txt`, `voice.bin`, `tts.json`, exit code 255). A corrupt `.onnx` raises. The first start of a model pair loads it once in a child process, about 0.9 s extra ([#23]).
- First start about 1.7 s, and `start()` blocks the event loop by design. Canary needs 0.3 s of padding around speech or it can mishear ("Bonsoir" for "Bonjour") ([#23]).
- Speaker change compares the previous segment only (A, B, A gives three labels), ignores segments under 1 s and merges close voices (cosine 0.74-0.80 for voices about 10% apart). The model is the English one, synthetic voices only ([#20]).
- The Silero binding fixes 4 compute threads: one 32 ms chunk took 130-250 ms on a 3-vCPU runner and 0.17 ms on a 5-vCPU runner ([#16]).

**Corrections to this document.**
- Section 6, TTS first chunk (60 / 200 ms): the shipped CPU provider measured 264-289 ms per sentence. The Kokoro Core ML figures (Swift, other chips) did not carry over, and "Python Kokoro: not published" remains true for the `kokoro` package ([#23]).
- Section 8, "agent text received to first audio about 0.06-0.2 s [E]": measured 0.26-0.29 s ([#23]). Section 6 server share "0.4 to 0.8 s": the shipped parts sum to about 0.6-0.95 s, so the typical end holds and the best case is not reached.
- Section 4 and 8, `pywebrtc-audio` "arm64 wheels" and `kokoro >= 0.9.2`: the wheels stop at cp314, and `kokoro` pulls torch and transformers ([#16], [#23]). Section 4, Silero "under 1 ms per chunk": true on a laptop (0.1 ms), not on a 3-vCPU runner ([#16]).
- whisper.cpp `small.en` "122-125 ms" on M5 Max: not reproduced. Multilingual `small` through `pywhispercpp` took 256-328 ms on 4.5-6.7 s utterances ([#23]). Chip, model and clip length differ, so the gap is no proof against the figure.
- Core ML: nothing new on the "33x" claim (section 7). In sherpa-onnx the CoreML provider ran Canary slower than CPU (361-757 ms vs 191-345 ms, 1.9 GB RSS) ([#23]). whisper.cpp with Core ML was not tested there.
- Section 4, WeSpeaker "0.723% EER" is on real VoxCeleb speech and says nothing about the +0.07 gap on synthetic voices ([#7 comment]). Section 6, "barge-in stop under 100 ms looks feasible [E]": the software path measured 0.2 ms, the hardware path is not measured ([#22]).

[#7 comment]: https://github.com/xdm67x/open-talk/issues/7#issuecomment-7457076030
[#11]: https://github.com/xdm67x/open-talk/issues/11
[#16]: https://github.com/xdm67x/open-talk/pull/16
[#19]: https://github.com/xdm67x/open-talk/pull/19
[#20]: https://github.com/xdm67x/open-talk/pull/20
[#22]: https://github.com/xdm67x/open-talk/pull/22
[#23]: https://github.com/xdm67x/open-talk/pull/23
