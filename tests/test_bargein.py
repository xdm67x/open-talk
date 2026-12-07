import pytest

from parlai_mcp.bargein import (
    CONFIRM,
    CONFIRM_FRAMES,
    MAX_DRAIN_FRAMES,
    PAUSE,
    REJECT,
    REJECT_FRAMES,
    VERIFY_FRAMES,
    Candidate,
    drain_frames,
)
from parlai_mcp.processing import SpeechStart

DRAIN = 6


def verdicts(probabilities, sounding=None, strikes=0, drained=DRAIN + 1):
    """Run a candidate that fired on frame 0 (the 3rd frame of speech) over one probability per frame. `sounding`: the
    frames on which the agent can be heard, by default all of them until the candidate pauses it (a pause silences it).
    Returns {frame: verdict} up to the final one."""
    candidate, out = Candidate(SpeechStart(0), 0, drained, DRAIN, strikes), {}
    for index, probability in enumerate(probabilities):
        heard = (sounding is None or index in sounding) and not candidate.paused
        if verdict := candidate.step(index, probability, heard):
            out[index] = verdict
            if verdict != PAUSE:
                break
    return out


def test_speech_that_outlives_the_echo_is_confirmed_once_it_has_drained():
    got = verdicts([0.9] * 30)
    assert got == {0: PAUSE, DRAIN + CONFIRM_FRAMES: CONFIRM}  # paused at once, confirmed CONFIRM_FRAMES past the drain


def test_speech_that_fades_with_the_echo_is_rejected_and_never_confirmed():
    got = verdicts([0.9] * 4 + [0.0] * 30)  # the agent is paused: its echo goes, and the "speech" with it
    assert got == {0: PAUSE, DRAIN + REJECT_FRAMES: REJECT}  # silence heard during the drain is no evidence either


def test_a_candidate_whose_speech_never_settles_is_dropped_at_the_deadline():
    got = verdicts([0.9] + [0.4] * 40)  # neither speech nor silence: not enough to cut the agent
    assert got == {0: PAUSE, DRAIN + 1 + VERIFY_FRAMES: REJECT}


def test_in_the_echo_tail_only_what_is_left_of_the_drain_is_waited_for():
    assert verdicts([0.9] * 30, sounding=(), drained=3) == {0: PAUSE, 3 + CONFIRM_FRAMES - 1: CONFIRM}


def test_the_drain_runs_from_the_last_frame_the_agent_sounded():
    # started in the echo tail (drained by frame 3), but the agent spoke again on frame 1, before the candidate paused it
    got = verdicts([0.9] * 30, sounding=(1,), strikes=1, drained=3)
    assert got == {3: PAUSE, 1 + DRAIN + CONFIRM_FRAMES: CONFIRM}


def test_strikes_double_the_onset_and_a_short_burst_is_dropped_without_pausing_the_agent():
    burst = [0.9] * 3 + [0.0] * 20  # 5 frames of "speech" in all: the 2 before the start, then 3
    assert verdicts(burst, strikes=1) == {2 + REJECT_FRAMES: REJECT}  # 5 < 6 in a row: dropped, the agent never paused
    assert verdicts([0.9] * 30, strikes=1) == {3: PAUSE, 3 + DRAIN + CONFIRM_FRAMES: CONFIRM}  # 6 in a row: paused
    assert next(iter(verdicts([0.9] * 30, strikes=9))) == 12  # capped at MAX_ONSET_FRAMES (15) in a row


@pytest.mark.parametrize(("round_trip_ms", "frames"), [(0, 6), (113, 12), (5000, MAX_DRAIN_FRAMES)])
def test_the_drain_covers_the_device_round_trip_and_a_margin(round_trip_ms, frames):
    assert drain_frames(round_trip_ms) == frames  # 113 ms: PortAudio's 'high' latency on the G535 headset, macOS
