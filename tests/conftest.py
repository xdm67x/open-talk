import pytest

REFUSAL = "a test tried to open a real audio device: tests must inject audio.MockFactory (SessionManager(audio_factory=...), sessions.audio_factory)"


@pytest.fixture(autouse=True)
def no_real_audio_device(monkeypatch):
    """Opening a real PortAudio stream fails the test. The `sessions` singleton defaults to the real device factory, so
    a fixture that forgets to inject the mock would open the machine's microphone and speakers. Listing devices stays
    allowed. The refusal is also recorded and re-raised at teardown: the pipeline turns it into a generic error that a
    test may never look at. Yields the recorded attempts (a test that provokes one on purpose clears them)."""
    attempts = []
    try:
        import sounddevice
    except (ImportError, OSError):  # no PortAudio on this host: nothing can open a device either
        yield attempts
        return

    def refuse(*args, **kwargs):
        attempts.append(kwargs)
        raise AssertionError(REFUSAL)

    monkeypatch.setattr(sounddevice, "RawInputStream", refuse)
    monkeypatch.setattr(sounddevice, "RawOutputStream", refuse)
    yield attempts
    assert not attempts, REFUSAL
