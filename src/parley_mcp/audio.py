"""Audio I/O: PCM 16 kHz 16-bit mono capture and playback through bounded queues.

Entry points: device_list(), AudioEngine (start/stop, capture_queue, play, clear_playback,
position), MockFactory (the hardware-free test seam) and AudioError.
"""

import contextlib
import logging
import queue
import threading

log = logging.getLogger("parley_mcp.audio")

RATE = 16_000
SAMPLE_WIDTH = 2  # bytes: int16, mono
# 20 ms: the low end of the 20-30 ms contract, which keeps barge-in latency (one
# frame + one queue flush) well under 100 ms and is a valid frame size for VAD.
FRAME_SAMPLES = RATE * 20 // 1000  # 320
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH  # 640


def _drain(q: queue.Queue) -> None:
    with contextlib.suppress(queue.Empty):
        while True:
            q.get_nowait()


class AudioError(Exception):
    """A device could not be opened or started (including: it refuses 16 kHz)."""


def device_list() -> list[dict]:
    """One record per device and direction ("input"/"output"); a duplex device yields two.

    Returns [] when PortAudio is missing or fails, so callers never crash on a headless host.
    """
    try:
        import sounddevice as sd

        devices = list(sd.query_devices())
    except Exception:
        log.warning("audio device enumeration failed", exc_info=True)
        return []
    return [
        {"id": d["index"], "name": d["name"], "direction": way, "default_samplerate": d["default_samplerate"]}
        for d in devices
        for way in ("input", "output")
        if d[f"max_{way}_channels"] > 0
    ]


def sounddevice_factory(direction, device, callback):
    """Default factory: a PortAudio raw stream, 16 kHz mono int16, 20 ms blocks."""
    import sounddevice as sd  # lazy: this module must import where PortAudio is missing

    cls = sd.RawInputStream if direction == "input" else sd.RawOutputStream
    return cls(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME_SAMPLES, device=device, callback=callback)


class AudioEngine:
    """Capture and playback streams bridged to thread-safe bounded queues.

    Overflow policy, the one real design choice here:
    - capture: drop OLDEST. Audio older than a second is worthless to a real-time
      pipeline, and dropping the head keeps latency bounded; the loss is counted in
      `dropped_frames`.
    - playback: reject NEWEST. `play()` returns how many bytes it accepted and the
      producer retries the rest (backpressure). Dropping queued speech would clip words.
    """

    def __init__(self, factory=sounddevice_factory, capture_frames=50, playback_frames=250, on_output=None):
        """`on_output(pcm)`: called from the output callback with every block exactly as the device gets it, silence
        included (the echo canceller's reference). It must not block and should not raise: a raise is `last_error`."""
        self._factory = factory  # factory(direction, device, callback) -> stream with start()/close()
        self._on_output_hook = on_output
        self._streams = []
        self._pending = bytearray()  # playback bytes taken from the queue, not yet played
        self._lock = threading.Lock()  # _pending and the queue pulls: _on_output vs clear_playback, never nested
        self.position = 0  # samples of queued audio handed to the device (silence excluded): the playback progress clock
        self.capture_queue = queue.Queue(capture_frames)
        self.playback_queue = queue.Queue(playback_frames)
        self.dropped_frames = 0
        self.last_error = None  # last exception caught inside a callback
        self.paused = False  # True: the device plays silence and the queue waits, untouched (barge-in verification)
        self.round_trip_ms = 0.0  # input + output latency PortAudio reports for the open streams (0 when unknown)

    def start(self, device_in=None, device_out=None) -> None:
        """Open and start both streams; on any failure close what was opened and raise AudioError."""
        if self._streams:
            raise AudioError("audio engine already started")
        self.position = self.dropped_frames = 0
        self.last_error, self.paused = None, False
        self.clear_playback()
        _drain(self.capture_queue)
        try:
            for direction, device, callback in (
                ("input", device_in, self._on_input),
                ("output", device_out, self._on_output),
            ):
                stream = self._factory(direction, device, callback)
                self._streams.append(stream)
                stream.start()
        except Exception as exc:
            self.stop()
            raise AudioError(f"cannot start 16 kHz mono {direction} stream on device {device!r}: {exc}") from exc
        # sounddevice gives each stream's actual latency in seconds (macOS, latency 'high': ~100 ms in, 10-25 ms out)
        self.round_trip_ms = sum(float(getattr(s, "latency", 0) or 0) for s in self._streams) * 1000

    def stop(self) -> None:
        """Close every stream (aborting pending buffers) so the devices are released. Never raises."""
        streams, self._streams = self._streams, []
        for stream in streams:
            try:
                stream.close()
            except Exception:
                log.warning("closing audio stream failed", exc_info=True)

    def play(self, pcm: bytes) -> int:
        """Queue 16-bit mono PCM without blocking; returns bytes accepted (< len(pcm) if the queue is full)."""
        if len(pcm) % SAMPLE_WIDTH:
            raise ValueError("PCM must be whole 16-bit samples")
        accepted = 0
        for i in range(0, len(pcm), FRAME_BYTES):
            try:
                self.playback_queue.put_nowait(pcm[i : i + FRAME_BYTES])
            except queue.Full:
                break
            accepted += len(pcm[i : i + FRAME_BYTES])
        return accepted

    def clear_playback(self) -> None:
        """Drop all queued audio; the device falls silent within one block.

        The block the callback is assembling right now may still complete (the hardware already holds it).
        """
        with self._lock:
            self._pending.clear()
            _drain(self.playback_queue)

    # PortAudio calls these on a real-time thread: never raise, and block on nothing but _lock, which
    # clear_playback holds for microseconds (a drain is at most `playback_frames` get_nowait calls).
    def _on_input(self, indata, frames, _time, status):
        try:
            frame = bytes(indata)
            try:
                self.capture_queue.put_nowait(frame)
            except queue.Full:
                self.dropped_frames += 1
                with contextlib.suppress(queue.Empty):
                    self.capture_queue.get_nowait()
                self.capture_queue.put_nowait(frame)
        except Exception as exc:  # noqa: BLE001 - a raise would crash the PortAudio thread
            self.last_error = exc

    def _on_output(self, outdata, frames, _time, status):
        want = frames * SAMPLE_WIDTH
        chunk, paused = b"", self.paused  # read once: the pump may flip it meanwhile
        with self._lock:  # one critical section with clear_playback: a taken frame cannot outlive a flush
            try:
                while not paused and len(self._pending) < want:
                    self._pending += self.playback_queue.get_nowait()
            except queue.Empty:
                pass
            except Exception as exc:  # noqa: BLE001 - a raise would crash the PortAudio thread
                self.last_error = exc
            if not paused:
                chunk = bytes(self._pending[:want])
                del self._pending[: len(chunk)]
        block = chunk.ljust(want, b"\0")  # underrun or pause: silence
        outdata[:] = block
        self.position += len(chunk) // SAMPLE_WIDTH
        if self._on_output_hook:
            try:
                self._on_output_hook(block)
            except Exception as exc:  # noqa: BLE001 - a raise would crash the PortAudio thread
                self.last_error = exc


class MockStream:
    """Stands in for a PortAudio stream: tests drive its callback by hand."""

    def __init__(self, callback):
        self._callback = callback
        self.closed = False

    def start(self):
        pass

    def close(self):
        self.closed = True

    def feed(self, frame: bytes) -> None:
        """Input stream: deliver one captured frame to the engine."""
        self._callback(frame, len(frame) // SAMPLE_WIDTH, None, None)

    def pull(self, frames: int = FRAME_SAMPLES) -> bytes:
        """Output stream: ask the engine for one block, as the sound card would."""
        out = bytearray(frames * SAMPLE_WIDTH)
        self._callback(out, frames, None, None)
        return bytes(out)


class MockFactory:
    """Drop-in for `sounddevice_factory`; `refuse` ("input"/"output") simulates a device rejecting 16 kHz."""

    def __init__(self, refuse=None):
        self.refuse = refuse
        self.streams = []  # in creation order: input, output

    def __call__(self, direction, device, callback):
        if direction == self.refuse:
            raise RuntimeError("Invalid sample rate [PaErrorCode -9997]")
        self.streams.append(MockStream(callback))
        return self.streams[-1]
