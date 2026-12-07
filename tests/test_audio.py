import queue
import sys
import threading

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from parley_mcp.audio import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    AudioEngine,
    AudioError,
    MockFactory,
    device_list,
)


@pytest.mark.anyio
async def test_device_listing_returns_a_list():
    assert isinstance(device_list(), list)  # [] on a headless CI runner is fine
    params = StdioServerParameters(command=sys.executable, args=["-m", "parley_mcp"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        result = await client.call_tool("voice_devices_list", {})
    assert not result.is_error
    assert isinstance(result.structured_content["devices"], list)


def test_loopback_moves_frames_through_the_queues():
    factory = MockFactory()
    engine = AudioEngine(factory)
    engine.start()
    mic, speaker = factory.streams
    frames = [bytes([i]) * FRAME_BYTES for i in range(1, 4)]
    for frame in frames:
        mic.feed(frame)
    captured = [engine.capture_queue.get_nowait() for _ in frames]
    assert captured == frames
    assert all(engine.play(frame) == FRAME_BYTES for frame in captured)
    assert [speaker.pull() for _ in frames] == frames
    assert engine.position == 3 * FRAME_SAMPLES
    assert speaker.pull() == bytes(FRAME_BYTES)  # underrun: silence, position holds
    assert engine.position == 3 * FRAME_SAMPLES
    engine.stop()
    assert all(s.closed for s in factory.streams)


def test_the_output_hook_gets_every_block_as_the_device_does_and_a_failing_hook_is_only_recorded():
    got, factory = [], MockFactory()
    engine = AudioEngine(factory, on_output=got.append)
    engine.start()
    _, speaker = factory.streams
    voice = bytes([7]) * FRAME_BYTES
    engine.play(voice)
    assert [speaker.pull(), speaker.pull()] == got == [voice, bytes(FRAME_BYTES)]  # the underrun's silence too
    failure = RuntimeError("hook failed")

    def boom(pcm):
        raise failure

    engine._on_output_hook = boom
    engine.play(voice)
    assert speaker.pull() == voice and engine.last_error is failure  # the device still got its block
    engine.stop()


def test_queue_bound_drops_oldest_capture_and_rejects_newest_playback():
    factory = MockFactory()
    engine = AudioEngine(factory, capture_frames=2, playback_frames=2)
    engine.start()
    mic, _ = factory.streams
    for i in range(5):
        mic.feed(bytes([i]) * FRAME_BYTES)
    assert [engine.capture_queue.get_nowait()[0] for _ in range(2)] == [3, 4]
    assert engine.dropped_frames == 3
    assert engine.play(bytes(3 * FRAME_BYTES)) == 2 * FRAME_BYTES  # third frame refused, not lost silently
    engine.clear_playback()
    assert engine.playback_queue.empty()


@pytest.mark.parametrize("refused", ["input", "output"])
def test_device_refusing_16khz_raises_a_catchable_error_and_releases_devices(refused):
    factory = MockFactory(refuse=refused)
    engine = AudioEngine(factory)
    with pytest.raises(AudioError, match=refused):
        engine.start()
    assert all(s.closed for s in factory.streams)


def test_clear_playback_leaves_nothing_of_a_frame_the_callback_already_took():
    taken, settled, resume = threading.Event(), threading.Event(), threading.Event()

    class Gate(queue.Queue):  # parks the callback right after it took a frame, mid-assembly
        def get_nowait(self):
            frame = super().get_nowait()
            if not taken.is_set():
                taken.set()
                resume.wait(5)
            return frame

    class Probe:  # stands in for engine._lock; reports when a second thread finds it held
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                settled.set()
                self._lock.acquire()

        def __exit__(self, *exc):
            self._lock.release()

    factory = MockFactory()
    engine = AudioEngine(factory)
    engine.start()
    _, speaker = factory.streams
    engine.playback_queue, engine._lock = Gate(250), Probe()
    half = FRAME_SAMPLES // 2  # blocks smaller than a frame leave the rest of the taken frame in _pending
    engine.play(b"\x01" * FRAME_BYTES)
    blocks = []
    callback = threading.Thread(target=lambda: blocks.append(speaker.pull(half)), daemon=True)
    callback.start()
    assert taken.wait(5)
    clear = threading.Thread(target=lambda: (engine.clear_playback(), settled.set()), daemon=True)
    clear.start()
    assert settled.wait(5)  # the clear ran to completion (no lock) or is queued behind the callback (lock)
    resume.set()
    callback.join(5)
    clear.join(5)
    assert not callback.is_alive() and not clear.is_alive()
    assert blocks == [b"\x01" * (FRAME_BYTES // 2)]  # the block already being assembled may complete
    assert speaker.pull(half) == bytes(FRAME_BYTES // 2)  # the next one is silence
    assert engine.position == half
