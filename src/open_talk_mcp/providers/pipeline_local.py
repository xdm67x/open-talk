"""The v1 speech provider of the analysis: a local cascade (STT here, the agent writes the reply, TTS here), CPU only.

Entry points: PipelineLocalEngine, PipelineError. Both models run in sherpa-onnx (already a dependency, no network):
NeMo Canary-180M-Flash int8 for STT (en, fr, es, de) and Supertonic 3 int8 for TTS (31 languages, 10 voices); the
session language picks both languages. Models come from `stt_model` / `tts_model` (directories, see
scripts/download_models.py), never from session arguments. Why not the analysis' whisper.cpp + Kokoro: see the PR of #9.
Limit: STT latency grows with the utterance (0.1-0.2 s at 3-5 s, 1 s at 18 s): transcribing during speech would cut
words, so an utterance is only cut at MAX_UTTERANCE_S, and each part is reported final.
"""

import logging
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sherpa_onnx
from livekit import rtc

from open_talk_mcp.audio import RATE, SAMPLE_WIDTH
from open_talk_mcp.engine import AudioOut, AudioStream, SpeechEngine, Transcript
from open_talk_mcp.protocol import ContractError
from open_talk_mcp.speaker import default_model_path

log = logging.getLogger("open_talk_mcp.pipeline_local")

STT_DIR = "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8"
TTS_DIR = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
STT_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")
TTS_FILES = ("duration_predictor.int8.onnx", "text_encoder.int8.onnx", "vector_estimator.int8.onnx", "vocoder.int8.onnx", "tts.json", "unicode_indexer.bin", "voice.bin")
LANGUAGES = ("en", "fr", "es", "de")  # what Canary hears; Supertonic speaks them all
VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")  # speaker ids 0-9 of the pinned voice.bin, in this order
DEFAULT_VOICE = "F1"  # the voice styles are language independent: one default serves every language
TTS_STEPS = 4  # diffusion steps: at 2-3 French and German come back garbled in a round trip, 4 is the first that holds
STT_THREADS, TTS_THREADS = 4, 2  # more TTS threads measured no faster
MAX_UTTERANCE_S = 20
PAD_S = 0.3  # silence added before and after an utterance: Canary hears a VAD-tight cut as empty, and says "Bonsoir" for "Bonjour"
SILENCE_PEAK = 0.005  # full scale = 1: an utterance never louder than this is not worth a decode
SENTENCES = re.compile(r"(?<=[.!?…。！？])\s+|\n+")


class PipelineError(Exception):
    """A model is missing, corrupt or failed. str(exc) holds no path: the detail is in the log."""


def _load(stt_dir: Path, tts_dir: Path, language: str):
    """Load both models and run one dummy inference each so the first real turn pays nothing. -> (recognizer, tts)"""
    # the file lists follow the order of the constructors' positional parameters
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_canary(
        *(str(stt_dir / f) for f in STT_FILES), src_lang=language, tgt_lang=language, num_threads=STT_THREADS
    )
    supertonic = sherpa_onnx.OfflineTtsSupertonicModelConfig(*(str(tts_dir / f) for f in TTS_FILES))
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(supertonic=supertonic, num_threads=TTS_THREADS)))
    _decode(recognizer, np.zeros(RATE, dtype=np.float32))
    _synthesize(tts, "Hello.", language, 0)
    return recognizer, tts


def _decode(recognizer, samples: np.ndarray) -> str:
    stream = recognizer.create_stream()
    stream.accept_waveform(RATE, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def _synthesize(tts, text: str, language: str, sid: int) -> bytes:
    """One sentence to PCM int16 mono 16 kHz. The model runs at 44.1 kHz: livekit's sox resampler (already loaded for
    the noise suppressor, high quality) converts; plain interpolation would alias the band above 8 kHz into the speech."""
    config = sherpa_onnx.GenerationConfig()
    config.sid, config.num_steps = sid, TTS_STEPS
    config.extra["lang"] = language
    audio = tts.generate(text, config)
    if len(audio.samples) == 0:
        raise PipelineError("synthesis produced no audio")
    pcm = (np.clip(np.asarray(audio.samples, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    resampler = rtc.AudioResampler(audio.sample_rate, RATE)
    return b"".join(bytes(f.data) for f in resampler.push(bytearray(pcm.tobytes())) + resampler.flush())


_probed: set = set()


def _probe(stt_dir: Path, tts_dir: Path, language: str) -> None:
    """sherpa-onnx calls exit() instead of raising on some corrupt files (tokens, voice, json) and the server must never
    die of a model file: the first start of a directory pair loads it once in a child process (one extra load)."""
    if (stt_dir, tts_dir) in _probed:
        return
    try:
        run = subprocess.run([sys.executable, "-m", __name__, str(stt_dir), str(tts_dir), language], check=False, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        run = SimpleNamespace(returncode="timeout", stderr=str(exc))
    if run.returncode:
        log.error("speech models failed to load (%s): %s", run.returncode, run.stderr[-500:])
        raise PipelineError("speech models failed to load")
    _probed.add((stt_dir, tts_dir))


class PipelineLocalEngine(SpeechEngine):
    """STT and TTS each in their own worker thread: every method of the interface only enqueues, except start(), which
    blocks for the model load and warm-up (1-2 s): a missing or corrupt model must fail the session start, not a
    conversation. A failure inside a worker has nobody to raise to: the next feed_pcm / speak_text raises it.
    """

    def __init__(self, stt_model: str | Path | None = None, tts_model: str | Path | None = None, voice_id: str | None = None):
        base = default_model_path().parent  # OPEN_TALK_MODEL_DIR or ~/.cache/open-talk, like speaker.py and the download script
        self._stt_dir, self._tts_dir = Path(stt_model or base / STT_DIR), Path(tts_model or base / TTS_DIR)
        self._voice_id, self._language = voice_id, None
        self._stt = self._tts = self._emit = self._error = None
        self._lock = threading.Lock()  # guards _gen and every audio emission: see interrupt()
        self._gen = 0
        self._stt_jobs, self._tts_jobs = queue.SimpleQueue(), queue.SimpleQueue()
        self._utterance, self._fed = bytearray(), 0  # buffered speech; samples fed since start (its informational t_ms)
        self._threads, self._closed = [], False

    def start(self, session, on_event) -> None:
        self._language = re.split(r"[-_]", session.args.language.lower())[0]
        if self._language not in LANGUAGES:
            raise ContractError("unsupported_language", f"unsupported language: this engine speaks {', '.join(LANGUAGES)}")
        self._sid(None)  # a configured voice_id that does not exist fails here
        for directory, files in ((self._stt_dir, STT_FILES), (self._tts_dir, TTS_FILES)):
            if missing := [f for f in files if not (directory / f).is_file()]:
                log.error("speech model files missing in %s: %s", directory, ", ".join(missing))
                raise PipelineError("speech model files are missing: run scripts/download_models.py")
        _probe(self._stt_dir, self._tts_dir, self._language)
        try:
            self._stt, self._tts = _load(self._stt_dir, self._tts_dir, self._language)
        except Exception:
            log.exception("speech models failed to load")
            raise PipelineError("speech models failed to load") from None
        self._emit = on_event
        for name, jobs, handle in (("stt", self._stt_jobs, self._transcribe), ("tts", self._tts_jobs, self._speak)):
            thread = threading.Thread(target=self._work, args=(jobs, handle), name=f"open-talk-{name}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def feed_pcm(self, pcm: bytes, end_of_speech: bool = False) -> None:
        self._ready()
        self._utterance += pcm
        self._fed += len(pcm) // SAMPLE_WIDTH
        if end_of_speech or len(self._utterance) >= MAX_UTTERANCE_S * RATE * SAMPLE_WIDTH:
            utterance, self._utterance = bytes(self._utterance), bytearray()
            self._stt_jobs.put((utterance, self._fed * 1000 // RATE))

    def speak_text(self, text: str, voice_id: str | None = None) -> None:
        self._ready()
        sid = self._sid(voice_id)
        sentences = [s.strip() for s in SENTENCES.split(text) if any(c.isalnum() for c in s)]
        if not sentences:  # e.g. "...": nothing would be synthesized, and the session would wait for audio that never comes
            raise ContractError("empty_text", "nothing to say: the text has no pronounceable sentence")
        with self._lock:  # one generation for the whole request: an interrupt in between drops all of it
            for sentence in sentences:
                self._tts_jobs.put((self._gen, sentence, sid))

    def open_audio_stream(self, format) -> AudioStream:
        self._ready()  # the agent's PCM is already 16 kHz int16 mono: straight out, nothing is queued here
        return SimpleNamespace(write=lambda pcm: self._emit(AudioOut(pcm)), close=lambda: None)

    def interrupt(self) -> None:
        """Cancel speech: no audio of a request made before this call is emitted after it returns, including the
        sentence being synthesized right now (it finishes, its audio is dropped). Idempotent, any thread, and prompt:
        it only waits for an emit already in progress, so never call it holding a lock that on_event takes."""
        with self._lock:
            self._gen += 1

    def close(self) -> None:
        """Idempotent, safe after a failed start. Frees the models once the workers are done with them."""
        if self._closed:
            return
        self._closed = True
        self.interrupt()
        for jobs in (self._stt_jobs, self._tts_jobs):
            jobs.put(None)
        for thread in self._threads:
            thread.join(timeout=5)
        if not any(t.is_alive() for t in self._threads):
            self._stt = self._tts = None

    def _ready(self) -> None:
        if self._emit is None or self._closed:
            raise PipelineError("the speech engine is not running")
        if self._error:
            error, self._error = self._error, None
            raise error

    def _sid(self, voice_id: str | None) -> int:
        name = (voice_id or self._voice_id or DEFAULT_VOICE).upper()
        if name not in VOICES:
            raise ContractError("unknown_voice", f"unknown voice_id: available voices are {', '.join(VOICES)}")
        return VOICES.index(name)

    def _work(self, jobs, handle) -> None:
        while (job := jobs.get()) is not None:
            try:
                handle(*job)
            except Exception:  # one bad job must not end the worker
                log.exception("speech worker job failed")
                self._error = PipelineError("speech processing failed, see the server log")

    def _transcribe(self, pcm: bytes, t_ms: int) -> None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if len(samples) < RATE // 10 or np.abs(samples).max() < SILENCE_PEAK:
            return
        text = _decode(self._stt, np.pad(samples, int(PAD_S * RATE)))
        if any(c.isalnum() for c in text):  # an empty or punctuation-only result is not a transcript
            self._emit(Transcript(text, True, t_ms))

    def _speak(self, generation: int, sentence: str, sid: int) -> None:
        if generation != self._gen:  # interrupted while queued: skip the synthesis
            return
        pcm = _synthesize(self._tts, sentence, self._language, sid)
        with self._lock:  # interrupted during the synthesis: drop it. Checked and emitted under one lock hold
            if generation == self._gen:
                self._emit(AudioOut(pcm))


if __name__ == "__main__":  # the child of _probe
    _load(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
