"""Shared fixture: a real local fake Ollama socket server."""
import pytest

from test_bounded_streaming import Fake


@pytest.fixture
def serve():
    servers = []

    def make(script):
        server = Fake(script)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.shutdown()
        server.server_close()
