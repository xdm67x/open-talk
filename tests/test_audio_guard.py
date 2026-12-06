import pytest

from open_talk_mcp import audio


def test_the_conftest_guard_refuses_to_open_a_real_audio_device(no_real_audio_device):
    pytest.importorskip("sounddevice", exc_type=(ImportError, OSError))  # without PortAudio there is nothing to guard
    for direction in ("input", "output"):
        with pytest.raises(AssertionError, match="audio.MockFactory"):
            audio.sounddevice_factory(direction, None, lambda *args: None)
    assert len(no_real_audio_device) == 2
    no_real_audio_device.clear()  # expected here: do not fail at teardown
