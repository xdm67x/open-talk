"""Speaker-change detection: one speaker embedding per VAD segment, compared with the previous segment's.

Entry points: SpeakerTracker (on_segment, load) and SpeakerError. Labels are speaker_0, speaker_1, ...
v1 limit: only the previous segment is compared, so the sequence A, B, A yields three labels, not two.
No network: the sherpa-onnx extractor reads a local NeMo SpeakerNet file, OPEN_TALK_SPEAKER_MODEL or else
<model dir>/nemo_en_speakerverification_speakernet.onnx, which `uv run scripts/download_models.py` fetches.
"""

import os
from pathlib import Path

import numpy as np

from open_talk_mcp.audio import RATE, SAMPLE_WIDTH

SPEAKER_MODEL_ENV = "OPEN_TALK_SPEAKER_MODEL"
MODEL_DIR_ENV = "OPEN_TALK_MODEL_DIR"  # also read by scripts/download_models.py: keep the two defaults identical
MODEL_FILE = "nemo_en_speakerverification_speakernet.onnx"
# Measured on synthetic voices from 1 s up: the same voice scores 0.79 or more, clearly different voices 0.52 or less
# (a voice only 10% off in formants scores 0.77, so close voices merge). 0.65 sits between the two.
SAME_SPEAKER_COSINE = 0.65
# At 0.5 s the ranges overlap (same voice down to 0.37, other voices up to 0.60): a short segment proves nothing either way.
MIN_SEGMENT_S = 1.0


class SpeakerError(Exception):
    """The speaker embedding model is missing, corrupt or failed on a segment."""


def default_model_path() -> Path:
    model_dir = os.environ.get(MODEL_DIR_ENV) or Path.home() / ".cache" / "open-talk"
    return Path(model_dir) / MODEL_FILE


class SpeakerTracker:
    """Feed it each VAD segment (SpeechStart to SpeechEnd) in order; it returns who is talking.

    Not thread-safe. The model loads lazily on the first segment (or `load()`), so construction never fails.
    """

    def __init__(self, model_path: str | Path | None = None):
        self._model_path = Path(model_path or os.environ.get(SPEAKER_MODEL_ENV) or default_model_path())
        self._extractor = None
        self._previous = None  # embedding of the last segment long enough to trust
        self._speaker = 0

    def load(self) -> None:
        """Load the embedding model; raise SpeakerError if the file is missing or not a usable model."""
        if self._extractor is not None:
            return
        if not self._model_path.is_file():  # check first: a native library may abort the process instead of raising
            raise SpeakerError(f"speaker model not found: {self._model_path}")
        try:
            import sherpa_onnx

            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(self._model_path))
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        except Exception as exc:
            raise SpeakerError(f"cannot load speaker model {self._model_path}: {exc}") from exc

    def on_segment(self, pcm_segment: bytes) -> str:
        """One whole segment of 16 kHz int16 mono PCM in, the current speaker label out.

        A segment shorter than MIN_SEGMENT_S changes nothing: same label, and it is not kept as the reference.
        """
        if len(pcm_segment) % SAMPLE_WIDTH:
            raise ValueError("PCM must be whole 16-bit samples")
        self.load()
        if len(pcm_segment) < MIN_SEGMENT_S * RATE * SAMPLE_WIDTH:
            return self.label
        embedding = self._embed(pcm_segment)
        if self._previous is not None:
            cosine = float(embedding @ self._previous / (np.linalg.norm(embedding) * np.linalg.norm(self._previous)))
            if cosine < SAME_SPEAKER_COSINE:
                self._speaker += 1
        self._previous = embedding
        return self.label

    @property
    def label(self) -> str:
        return f"speaker_{self._speaker}"

    def _embed(self, pcm_segment: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm_segment, dtype="<i2").astype(np.float32) / 32768  # [-1, 1) at RATE
        try:
            stream = self._extractor.create_stream()
            stream.accept_waveform(sample_rate=RATE, waveform=samples)
            stream.input_finished()
            return np.asarray(self._extractor.compute(stream), dtype=np.float32)
        except Exception as exc:
            raise SpeakerError(f"cannot embed the segment: {exc}") from exc
