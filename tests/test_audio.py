import sys

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from open_talk_mcp.audio import (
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
    params = StdioServerParameters(command=sys.executable, args=["-m", "open_talk_mcp"])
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
