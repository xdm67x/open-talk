import math
import os
import random
import struct

import pytest

from open_talk_mcp.aec import EchoCanceller
from open_talk_mcp.audio import FRAME_SAMPLES, RATE
from open_talk_mcp.processing import ProcessingCore, SpeechEnd, SpeechStart
from open_talk_mcp.speaker import SpeakerError, SpeakerTracker

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (300, 870, 2240)]  # formants in Hz
DELAY_MS = 40  # simulated device round trip, and what the canceller is told
# A speaker quieter than a talker at the mic: with a louder echo AEC3 also eats more of the near end in double talk
# (measured out/near: -1 dB at 0.3, -6 dB at 0.6 for the voice used below).
ECHO_GAIN = 0.3
LEAD, WARMUP = 20, 25  # frames of agent silence first; frames to skip while AEC3 converges, see below


def speech(frames, f0=130, scale=1.0, seed=1, start=0):
    """Vowel-like synthetic speech the VAD fires on: a glottal source (pitch f0) through formant resonators
    (shifted by `scale`, starting at vowel `start`) with syllable-rate modulation, as in test_processing.py."""
    rng = random.Random(seed)
    syllable, phase, memory, out = int(RATE * 0.22), 0.0, [[0.0, 0.0] for _ in VOWELS[0]], []
    r = math.exp(-math.pi * 100 / RATE)  # 100 Hz resonator bandwidth
    for i in range(frames * FRAME_SAMPLES):
        phase = (phase + (f0 + 25 * math.sin(2 * math.pi * 0.7 * i / RATE)) / RATE) % 1.0
        source, sample = 2 * phase - 1 + 0.03 * rng.uniform(-1, 1), 0.0
        for mem, formant, gain in zip(memory, VOWELS[(i // syllable + start) % len(VOWELS)], (1.0, 0.6, 0.3)):
            a1, a2 = 2 * r * math.cos(2 * math.pi * formant * scale / RATE), -r * r
            mem[:] = [(1 - a1 - a2) * source + a1 * mem[0] + a2 * mem[1], mem[0]]
            sample += gain * mem[0]
        out.append(sample * (0.25 + 0.375 * (1 - math.cos(2 * math.pi * (i % syllable) / syllable))))
    peak = max(map(abs, out))
    return [int(s / peak * 9000) for s in out]


def pcm(samples):
    return struct.pack(f"<{len(samples)}h", *samples)


def energy(samples):
    return sum(s * s for s in samples) / len(samples)


def db(a, b):
    return 10 * math.log10((a + 1e-9) / (b + 1e-9))


def silence(frames):
    return [0] * (frames * FRAME_SAMPLES)


def echo_of(reference):
    """What the mic hears of the speaker: the reference, quieter and DELAY_MS later."""
    d = RATE * DELAY_MS // 1000
    return [0] * d + [int(ECHO_GAIN * s) for s in reference[: len(reference) - d]]


def cancel(reference, mic):
    """Feed both through the canceller frame by frame, as the capture and playback sides would."""
    aec, out = EchoCanceller(DELAY_MS), []
    for i in range(0, len(mic), FRAME_SAMPLES):
        aec.set_reference(pcm(reference[i : i + FRAME_SAMPLES]))
        out += struct.unpack(f"<{FRAME_SAMPLES}h", aec.process(pcm(mic[i : i + FRAME_SAMPLES])))
    return out


def vad_events(samples):
    core, data, size = ProcessingCore(), pcm(samples), FRAME_SAMPLES * 2
    return [e for i in range(0, len(data), size) for e in core.process(data[i : i + size])]


def test_speech_passes_when_no_reference_is_playing():
    mic = silence(LEAD) + speech(60) + silence(40)
    out = cancel(silence(len(mic) // FRAME_SAMPLES), mic)
    assert abs(db(energy(out), energy(mic))) < 1  # measured -0.3 dB
    assert [type(e) for e in vad_events(out)] == [SpeechStart, SpeechEnd]


def test_looped_back_reference_is_suppressed():
    reference = silence(LEAD) + speech(150)
    echo = echo_of(reference)
    assert isinstance(vad_events(echo)[0], SpeechStart)  # the echo alone is what would make the agent hear itself
    out = cancel(reference, echo)
    settled = slice((LEAD + WARMUP) * FRAME_SAMPLES, None)
    # Measured: the first 100 ms after the agent starts are already 55 dB down and it stays there (AEC3 suppresses
    # hard from its initial state; no slow tail), so WARMUP is a 5x margin. Without a reference the drop is -0.3 dB.
    assert db(energy(out[settled]), energy(echo[settled])) < -25
    assert vad_events(out) == []


def test_independent_speech_survives_the_echo_cancellation():
    reference = silence(LEAD) + speech(150)
    near_start = LEAD + 75  # the user starts talking over the agent
    near = silence(near_start) + speech(75, f0=190, scale=1.18, seed=7, start=2)
    mic = [e + n for e, n in zip(echo_of(reference), near)]
    out = cancel(reference, mic)
    settled = slice((near_start + WARMUP) * FRAME_SAMPLES, None)
    assert db(energy(out[settled]), energy(near[settled])) > -3  # measured -1.1 dB
    # The first event is the user's speech, not the echo that plays for 1.5 s before it.
    [start] = vad_events(out)
    assert isinstance(start, SpeechStart) and near_start <= start.frame < near_start + 12


SEG = 100  # frames: a 2 s segment, well above the tracker's minimum length
VOICE_A, VOICE_B = {"f0": 110}, {"f0": 210, "scale": 1.18}  # pitch and formants both clearly apart


@pytest.fixture
def tracker():
    """A tracker on the real model: missing, that fails in CI (it must have been downloaded) and skips locally."""
    tracker = SpeakerTracker()
    try:
        tracker.load()
    except SpeakerError as exc:
        reason = f"{exc}. Run `uv run scripts/download_models.py` to download the pinned model"
        if os.environ.get("CI"):
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    return tracker


def test_two_different_voices_change_the_speaker(tracker):
    first = tracker.on_segment(pcm(speech(SEG, **VOICE_A, seed=1)))
    second = tracker.on_segment(pcm(speech(SEG, **VOICE_B, seed=7, start=2)))
    assert (first, second) == ("speaker_0", "speaker_1")  # measured cosine 0.45, threshold 0.65


def test_the_same_voice_repeated_keeps_the_speaker(tracker):
    # Another noise seed, vowel order and slight pitch change each time (measured cosine 0.96). The 0.98 s
    # segment of the other voice is just under the minimum length: it must neither flip nor become the reference.
    segments = [speech(SEG, f0=110, seed=1), speech(SEG, f0=113, seed=2, start=1), speech(49, **VOICE_B, seed=3),
                speech(SEG, f0=107, seed=4, start=2)]
    assert [tracker.on_segment(pcm(s)) for s in segments] == ["speaker_0"] * 4


@pytest.mark.parametrize("content", [None, b"not an onnx model"], ids=["missing", "garbage"])
def test_a_missing_or_corrupt_model_raises_a_catchable_error(tmp_path, content):
    path = tmp_path / "speaker.onnx"
    if content:
        path.write_bytes(content)
    with pytest.raises(SpeakerError):  # in-process on purpose: a native abort would kill the whole pytest run
        SpeakerTracker(path).on_segment(pcm(speech(SEG)))
