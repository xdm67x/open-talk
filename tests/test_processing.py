import math
import random
import struct

import pytest

from parley_mcp.audio import FRAME_SAMPLES, RATE
from parley_mcp.processing import (
    HANGOVER_FRAMES,
    VAD_MODEL_ENV,
    ProcessingCore,
    ProcessingError,
    SpeechEnd,
    SpeechStart,
)

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (300, 870, 2240)]  # formants in Hz
LEAD, TAIL = 20, 40  # frames of background noise before and after: the NS needs a noise floor to adapt to


def speech(frames):
    """Vowel-like synthetic speech: a ~130 Hz glottal source through formant resonators, with syllable-rate
    modulation. Silero is trained on real speech and ignores band-passed noise, but fires on this."""
    rng = random.Random(1)
    syllable, phase, memory, out = int(RATE * 0.22), 0.0, [[0.0, 0.0] for _ in VOWELS[0]], []
    r = math.exp(-math.pi * 100 / RATE)  # 100 Hz resonator bandwidth
    for i in range(frames * FRAME_SAMPLES):
        phase = (phase + (130 + 25 * math.sin(2 * math.pi * 0.7 * i / RATE)) / RATE) % 1.0
        source, sample = 2 * phase - 1 + 0.03 * rng.uniform(-1, 1), 0.0
        for mem, formant, gain in zip(memory, VOWELS[i // syllable % len(VOWELS)], (1.0, 0.6, 0.3)):
            a1, a2 = 2 * r * math.cos(2 * math.pi * formant / RATE), -r * r
            mem[:] = [(1 - a1 - a2) * source + a1 * mem[0] + a2 * mem[1], mem[0]]
            sample += gain * mem[0]
        out.append(sample * (0.25 + 0.375 * (1 - math.cos(2 * math.pi * (i % syllable) / syllable))))
    peak = max(map(abs, out))
    return [int(s / peak * 9000) for s in out]


def noise(frames, amp):
    rng = random.Random(2)
    return [int(rng.gauss(0, amp)) for _ in range(frames * FRAME_SAMPLES)]


def run(*segments):
    samples = [s for segment in segments for s in segment]
    pcm, core = struct.pack(f"<{len(samples)}h", *samples), ProcessingCore()
    size = FRAME_SAMPLES * 2
    return [e for i in range(0, len(pcm), size) for e in core.process(pcm[i : i + size])]


def kinds(events):
    return [type(e) for e in events]


def test_speech_gives_start_then_end_within_the_frame_budget():
    events = run(noise(LEAD, 100), speech(60), noise(TAIL, 100))
    assert kinds(events) == [SpeechStart, SpeechEnd]
    start, end = events
    last = LEAD + 60  # first frame after the speech
    assert LEAD <= start.frame < LEAD + 12
    assert last + HANGOVER_FRAMES <= end.frame < last + HANGOVER_FRAMES + 15


def test_silence_and_low_level_noise_make_no_events():
    assert run(noise(30, 0), noise(40, 300), noise(30, 1000)) == []  # silence, then white noise, then louder


def test_short_pause_stays_in_one_segment_but_a_long_one_splits():
    def utterance(pause):
        return run(noise(LEAD, 100), speech(30), noise(pause, 100), speech(30), noise(TAIL, 100))

    one = utterance(12)  # 240 ms: longer than the VAD's own tail, so only the hangover bridges it
    assert kinds(one) == [SpeechStart, SpeechEnd]
    assert one[1].frame >= LEAD + 30 + 12 + 30
    assert kinds(utterance(40)) == [SpeechStart, SpeechEnd, SpeechStart, SpeechEnd]


def test_reset_drops_the_speech_in_progress_without_an_event_and_a_new_start_follows():
    samples = noise(LEAD, 100) + speech(60) + noise(TAIL, 100)
    pcm, core, size = struct.pack(f"<{len(samples)}h", *samples), ProcessingCore(), FRAME_SAMPLES * 2
    frames = [pcm[i : i + size] for i in range(0, len(pcm), size)]
    events, at = [], 0
    while not events:
        events, at = core.process(frames[at]), at + 1
    assert kinds(events) == [SpeechStart] and core.probability >= 0.5
    core.reset()  # e.g. a barge-in candidate rejected while the speech goes on
    after = [(i, e) for i in range(at, len(frames)) for e in core.process(frames[i])]
    assert [type(e) for _, e in after] == [SpeechStart, SpeechEnd]
    assert after[0][0] < at + 3 + 2  # judged afresh: START_FRAMES more frames of speech, give or take a VAD chunk


@pytest.mark.parametrize("via_env, content", [(False, None), (True, b"not a model")])
def test_missing_or_corrupt_model_raises_processing_error(tmp_path, monkeypatch, via_env, content):
    path = tmp_path / "silero.bin"
    if content:
        path.write_bytes(content)
    if via_env:
        monkeypatch.setenv(VAD_MODEL_ENV, str(path))
    core = ProcessingCore(None if via_env else path)  # lazy: nothing fails before the first frame
    with pytest.raises(ProcessingError, match="silero.bin"):
        core.process(bytes(FRAME_SAMPLES * 2))
