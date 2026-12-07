"""Barge-in verification: speech heard while the agent may be in the microphone is a candidate until it outlives the
agent's own echo.

Entry points: Candidate (step -> PAUSE, CONFIRM, REJECT or None), drain_frames, AEC_WARMUP_S, MAX_STRIKES.

Why: the echo canceller leaves a residual the VAD can score as speech (AEC3 converging on a session's first reply, a
loud or distorting speaker, an echo path that just changed). Acted on at once, it makes the agent cut itself off and
then answer its own words. The design follows the three phases of Ström & Seneff, "Intelligent barge-in in
conversational systems" (ICSLP 2000: detection, verification, recovery; their "rewind and resume" stops the output at
detection and resumes it when verification fails), as LiveKit Agents does for false interruptions (pause, resume when
nothing is confirmed):
1. Detection: ProcessingCore's usual start (~60 ms of speech). The agent is paused at once, so the user hears it yield as
   fast as before (barge-in under 100 ms), but nothing is flushed, cancelled or transcribed yet.
2. Verification, a physical double-talk test: with the agent silent, its echo leaves the microphone within the device
   round trip plus a margin (drain_frames). Speech still there after that is not the agent's: confirm. Speech that
   fades with the echo was the echo: reject.
3. Recovery: confirmed, the barge-in proceeds (flush, engine.interrupt(), voice/interrupt_detected) and the held audio,
   pre-roll included, reaches the STT. Rejected, the agent resumes exactly where it paused and the held audio is dropped:
   no interrupt, no transcript of itself.
Strikes: an echo path that keeps leaking must not make the agent stutter. Each rejection in the same reply doubles the
run of speech frames the next candidate must show before it pauses the agent; a candidate that fades before that is
dropped without any pause. After MAX_STRIKES rejections the rest of the reply cannot be interrupted by voice at all:
better than cutting itself off or stuttering. The echo canceller's warm-up counts as one strike, after Unmute
(Kyutai), where VAD barge-in is off for the first 3 s because "at least on Mac, the echo cancellation takes a while
to kick in" (their fallback too: a reply the VAD may not interrupt).
Cost: a real barge-in commits (flush + transcript) one drain later than before, while the agent is already silent; a
word shorter than the drain (~0.25 s with PortAudio's 'high' input latency on macOS) is taken for echo and the agent
resumes, as LiveKit's 0.5 s minimum interruption also does.
"""

import math

from parlai_mcp.processing import END_PROB, FRAME_MS, START_FRAMES, START_PROB

PAUSE, CONFIRM, REJECT = "pause", "confirm", "reject"
ECHO_MARGIN_MS = 120  # beyond the device round trip: room reverb, the block already at the device, Silero's memory
MAX_DRAIN_FRAMES = 25  # a Bluetooth round trip (~250 ms) still fits; the held audio stays bounded
CONFIRM_FRAMES = 3  # frames scored as speech once the echo has drained (not necessarily in a row)
REJECT_FRAMES = 4  # frames in a row scored as silence that end a candidate: past a pause between two words
VERIFY_FRAMES = 10  # the most frames a candidate is given after the drain (or past its onset) before it is dropped
MAX_ONSET_FRAMES = 15  # the run strikes may demand, at most (300 ms)
MAX_STRIKES = 3  # rejections in one reply after which its echo is taken to leak for good: the reply plays on
AEC_WARMUP_S = 3  # agent audio the echo canceller must have heard before it is trusted (Unmute's figure)


def drain_frames(round_trip_ms: float) -> int:
    """Frames for the agent's echo to leave the microphone after its audio stops: output + input latency + margin."""
    return min(MAX_DRAIN_FRAMES, math.ceil((round_trip_ms + ECHO_MARGIN_MS) / FRAME_MS))


class Candidate:
    """A SpeechStart that may be the agent's own echo. Feed it every frame from the one that fired the start on; it
    answers PAUSE once (pause the agent now), then CONFIRM or REJECT once (final). Pure logic: the session acts."""

    def __init__(self, start, index: int, drained: int, drain: int, strikes: int = 0):
        """`start`: the SpeechStart event; `index`: its frame on the session's capture clock. `drained`: the first frame
        free of the agent's echo as things stand. `drain`: drain_frames of the devices. `strikes`: see the module."""
        self.start, self.index, self.drained, self.drain = start, index, drained, drain
        self.onset = min(START_FRAMES << strikes, MAX_ONSET_FRAMES)  # speech frames in a row before pausing the agent
        self.run = START_FRAMES  # what made ProcessingCore fire the start
        self.paused = False
        self.hits = self.misses = 0

    def step(self, index: int, probability: float, sounding: bool) -> str | None:
        """One frame: its index, the VAD's speech probability after it, and whether the agent's audio is reaching the
        speaker now (playing and not paused). Returns PAUSE, CONFIRM, REJECT or None (still undecided)."""
        if sounding:  # its echo can be in the microphone until a drain from now
            self.drained = index + self.drain + 1
        self.misses = self.misses + 1 if probability < END_PROB else 0
        if not self.paused:
            if index > self.index:
                self.run = self.run + 1 if probability >= START_PROB else 0
            if self.run >= self.onset:
                self.paused, self.misses = True, 0
                return PAUSE
            if self.misses >= REJECT_FRAMES or index - self.index >= self.onset + VERIFY_FRAMES:
                return REJECT  # faded before it showed enough: dropped without ever pausing the agent
            return None
        if index < self.drained:
            self.misses = 0  # what the microphone hears now may still be the agent: no evidence either way
            return None
        self.hits += probability >= START_PROB
        if self.hits >= CONFIRM_FRAMES:
            return CONFIRM
        if self.misses >= REJECT_FRAMES or index - self.drained >= VERIFY_FRAMES:
            return REJECT
        return None
