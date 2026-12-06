"""Wire schemas of the voice contract: one strict pydantic model per tool argument set and message.

Tool inputSchema values come from `model_json_schema()`; unknown fields are refused.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_TIMEOUT_MS = 30_000
MAX_CHUNK_BYTES = 64 * 1024  # decoded PCM per stream chunk: 2 s of 16 kHz mono


class ContractError(Exception):
    """A refused request. str(exc) reaches the client: no path, secret or raw payload in it."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _Msg(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Vad(_Msg):
    aggressiveness: int = Field(2, ge=0, le=3)


class SessionStart(_Msg):
    device_in: int | str | None = None  # id or exact name; None = default (or configured) device
    device_out: int | str | None = None
    language: str = Field("en", min_length=2, max_length=16)
    vad: Vad = Field(default_factory=Vad)
    diarization: bool = False
    aec: bool = True
    noise_suppression: bool = True


class SessionRef(_Msg):
    session_id: str


class SpeakText(SessionRef):
    text: str = Field(min_length=1, max_length=10_000)
    voice_id: str | None = None


class AudioFormat(_Msg):  # what the audio engine plays without a resampler; widening later is compatible
    rate: Literal[16000]
    channels: Literal[1]
    encoding: Literal["pcm_s16le"]


class StreamOpen(SessionRef):
    format: AudioFormat


class NextEvent(SessionRef):
    timeout_ms: int = Field(1000, ge=0, le=MAX_TIMEOUT_MS)


class StreamChunk(_Msg):  # client -> server notification
    handle: str
    pcm_base64: str = Field(max_length=MAX_CHUNK_BYTES * 4 // 3 + 4)


class StreamClose(_Msg):  # client -> server notification
    handle: str


# server -> client `voice/<type>` notifications; the payload is also the `payload` of a voice_next_event item
class Transcript(SessionRef):
    text: str
    is_final: bool
    speaker: str
    t_ms: int


class InterruptDetected(SessionRef):
    t_ms: int


class SpeakerChanged(SessionRef):
    speaker: str


class ErrorEvent(_Msg):
    session_id: str | None = None
    code: str
    message: str


EVENTS = {"transcript": Transcript, "interrupt_detected": InterruptDetected, "speaker_changed": SpeakerChanged, "error": ErrorEvent}


def parse(model: type[_Msg], data) -> _Msg:
    """Validate `data` or raise ContractError; the message names fields and rules, never the values."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ContractError("invalid_payload", f"invalid {model.__name__}: {detail}"[:300]) from None
