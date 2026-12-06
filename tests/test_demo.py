"""The demo client (examples/demo_agent.py) against the server in-process, mock audio seam, one scripted turn."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest
from mcp import Client
from test_aec_speaker import pcm, silence, speech
from test_wiring import devices  # noqa: F401 - the fixture: mock audio devices on the sessions singleton

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import demo_agent

from open_talk_mcp import server
from open_talk_mcp.audio import FRAME_BYTES
from open_talk_mcp.providers.fake import TRANSCRIPT
from open_talk_mcp.session import sessions

pytestmark = pytest.mark.anyio
server.discover()


class InProcess:
    """mcp transport running server.serve() on memory streams: the demo client connects to the server in-process."""

    @asynccontextmanager
    async def _streams(self):
        to_server_w, to_server = anyio.create_memory_object_stream(64)
        from_server_w, from_server = anyio.create_memory_object_stream(64)
        async with anyio.create_task_group() as tg:
            tg.start_soon(server.serve, to_server, from_server_w)
            try:
                yield from_server, to_server_w
            finally:
                tg.cancel_scope.cancel()

    def __aenter__(self):
        self._cm = self._streams()
        return self._cm.__aenter__()

    def __aexit__(self, *exc):
        return self._cm.__aexit__(*exc)


async def test_demo_client_completes_one_scripted_turn_in_process(devices):  # noqa: F811 - the fixture as a parameter, like test_provider
    async with Client(InProcess()) as client:

        async def speaker():  # the "user": synthetic speech into the mock mic once the session is up
            with anyio.fail_after(10):
                while not (sessions.session and sessions.session.voice and devices.streams):
                    await anyio.sleep(0.01)
            data = pcm(speech(20) + silence(25))
            for i in range(0, len(data), FRAME_BYTES):
                devices.streams[0].feed(data[i : i + FRAME_BYTES])
                await anyio.sleep(0.02)

        async with anyio.create_task_group() as tg:
            tg.start_soon(speaker)
            answered = await demo_agent.run(client, turns=1, start={"aec": False})  # aec off: the mock has no echo reference
    assert answered == [TRANSCRIPT]  # the fake engine's final transcript was answered with voice_speak_text
