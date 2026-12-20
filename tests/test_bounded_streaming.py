"""Streaming safety against a real socket: stalls, truncation, cancellation, admission."""
from __future__ import annotations

import json
import select
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hamllm import admission
from hamllm.ollama import (
    OllamaCancelled,
    OllamaClient,
    OllamaError,
    OllamaIncomplete,
    OllamaNotAdmitted,
    OllamaStalled,
)


class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script, hold=3.0):
        super().__init__(("127.0.0.1", 0), Handler)
        self.script = script
        self.hold = hold                  # seconds the connection stays open after the script, so a client abort is observable
        self.disconnected = threading.Event()
        self.payloads = []
        # shutdown() waits for one poll of serve_forever: the 0.5 s default cost every test half a second
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def client_gone(self, seconds):
        """Sleep up to ``seconds`` but notice an orderly or abortive client close."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            readable, _, _ = select.select([self.connection], [], [], 0.05)
            if readable:
                try:
                    if self.connection.recv(1, 2) == b"":  # MSG_PEEK
                        return True
                except OSError:
                    return True
        return False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.server.payloads.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            for step in self.server.script:
                if isinstance(step, (int, float)):
                    if self.client_gone(step):
                        self.server.disconnected.set()
                        return
                else:
                    self.wfile.write(json.dumps(step).encode() + b"\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.server.disconnected.set()
            return
        # Hold the connection open briefly so a client abort is observable as a disconnect.
        try:
            for _ in range(int(round(self.server.hold / 0.1))):
                time.sleep(0.1)
                self.wfile.write(b"")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.server.disconnected.set()


def piece(text):
    return {"response": text, "done": False}


DONE = {"response": "", "done": True, "done_reason": "stop"}


def test_complete_stream_is_returned(serve):
    server = serve([piece("he"), piece("llo"), DONE])
    out = OllamaClient(server.url, timeout=5).generate("m", "p", first_output_timeout=5)
    assert out == "hello"


def test_bounded_calls_request_a_streaming_response(serve):
    server = serve([piece("a"), DONE])
    OllamaClient(server.url, timeout=5).generate("m", "p", first_output_timeout=5)
    assert server.payloads[0]["stream"] is True


def test_cancel_mid_stream_disconnects(serve):
    server = serve([piece("first"), 5, DONE])
    seen = threading.Event()
    threading.Timer(0.3, seen.set).start()
    with pytest.raises(OllamaCancelled):
        OllamaClient(server.url, timeout=30).generate("m", "p", cancelled=seen.is_set)
    assert server.disconnected.wait(3)


def test_stream_without_terminal_done_is_rejected(serve):
    server = serve([piece("par"), piece("tial")])
    server.hold = 0                       # this test needs the server to close (EOF), not to observe an abort
    # Server closes after the script: EOF with no done chunk.
    server.script.append(0)
    with pytest.raises(OllamaIncomplete):
        OllamaClient(server.url, timeout=5).generate("m", "p", first_output_timeout=5)


def test_empty_stream_is_rejected(serve):
    server = serve([])
    server.hold = 0                       # the empty stream ends at once: EOF, no abort to observe
    with pytest.raises(OllamaIncomplete):
        OllamaClient(server.url, timeout=5).generate("m", "p", first_output_timeout=5)


def test_length_truncation_is_rejected_only_when_requested(serve):
    chunks = [piece("x"), {"response": "", "done": True, "done_reason": "length"}]
    server = serve(chunks)
    client = OllamaClient(server.url, timeout=5)
    assert client.generate("m", "p", first_output_timeout=5) == "x"
    with pytest.raises(OllamaIncomplete):
        client.generate("m", "p", first_output_timeout=5, reject_truncated=True)


def test_error_chunk_is_an_error(serve):
    server = serve([{"error": "boom"}])
    with pytest.raises(OllamaError, match="boom"):
        OllamaClient(server.url, timeout=5).generate("m", "p", first_output_timeout=5)


def test_stalled_prefill_hits_first_output_deadline_and_disconnects(serve):
    server = serve([5, DONE])  # server silent for 5 s
    started = time.monotonic()
    with pytest.raises(OllamaStalled, match="prefill"):
        OllamaClient(server.url, timeout=30).generate("m", "p", first_output_timeout=0.4)
    assert time.monotonic() - started < 2
    assert server.disconnected.wait(3), "client abort must be visible to the server"


def test_cancellation_during_stalled_prefill_is_prompt(serve):
    server = serve([5, DONE])
    flag = threading.Event()
    threading.Timer(0.3, flag.set).start()
    started = time.monotonic()
    with pytest.raises(OllamaCancelled):
        OllamaClient(server.url, timeout=30).generate("m", "p", cancelled=flag.is_set)
    assert time.monotonic() - started < 2
    assert server.disconnected.wait(3)


def test_mid_stream_stall_is_detected(serve):
    server = serve([piece("a"), 5, DONE])
    with pytest.raises(OllamaStalled, match="mid-stream"):
        OllamaClient(server.url, timeout=30).generate("m", "p", stall_timeout=0.4)


def test_total_deadline_bounds_a_trickling_stream(serve):
    server = serve([piece("a"), 0.2, piece("b"), 0.2, piece("c"), 0.2, piece("d"), 3, DONE])
    with pytest.raises(OllamaStalled, match="total"):
        OllamaClient(server.url, timeout=30).generate("m", "p", total_timeout=0.5)


def test_denied_admission_never_contacts_the_server(serve):
    server = serve([DONE])
    server.disconnected.clear()
    with pytest.raises(OllamaNotAdmitted):
        OllamaClient(server.url, timeout=5).generate("m", "p", admit=lambda: False)


def test_admission_withdrawn_mid_request_aborts(monkeypatch, serve):
    monkeypatch.setattr("hamllm.ollama.ADMISSION_RECHECK_SECONDS", 0.2)
    server = serve([piece("a"), 5, DONE])
    answers = iter([True])

    def admit():
        return next(answers, False)

    with pytest.raises(OllamaNotAdmitted, match="withdrawn"):
        OllamaClient(server.url, timeout=30).generate("m", "p", admit=lambda: True, monitor=admit)
    assert server.disconnected.wait(3)


def test_unreachable_server_is_a_clean_error():
    with pytest.raises(OllamaError, match="Cannot reach"):
        OllamaClient("http://127.0.0.1:9", timeout=2).generate("m", "p", first_output_timeout=2)


def test_http_error_is_reported(serve):
    class Bad(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"nope")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Bad)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        with pytest.raises(OllamaError, match="HTTP 500: nope"):
            OllamaClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=5).generate(
                "m", "p", first_output_timeout=5
            )
    finally:
        server.shutdown()
        server.server_close()


# --- admission command semantics -------------------------------------------------


def test_command_admission_exit_zero_admits():
    assert admission.command_admission([sys.executable, "-c", "raise SystemExit(0)"])() is True


def test_command_admission_nonzero_denies():
    assert admission.command_admission([sys.executable, "-c", "raise SystemExit(1)"])() is False


def test_command_admission_missing_binary_denies():
    assert admission.command_admission(["/nonexistent/hamllm-admit"])() is False


def test_command_admission_timeout_denies():
    admit = admission.command_admission(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.3
    )
    assert admit() is False


def test_from_environment_unset_is_none_and_garbage_denies():
    assert admission.from_environment({}) is None
    assert admission.from_environment({admission.ENV_COMMAND: "  "}) is None
    assert admission.from_environment({admission.ENV_COMMAND: "'unterminated"}) is not None
    assert admission.from_environment({admission.ENV_COMMAND: "'unterminated"})() is False


def test_from_environment_helix_selects_the_arbiter_command():
    assert admission.HELIX_COMMAND == ("helix-resources", "admit")
    assert callable(admission.from_environment({admission.ENV_COMMAND: "helix"}))


def test_empty_command_is_rejected():
    with pytest.raises(ValueError):
        admission.command_admission([])




def test_attempts_ride_out_transient_denial_but_not_a_persistent_one(tmp_path):
    counter = tmp_path / "n"
    counter.write_text("0")
    script = (
        "import pathlib,sys;p=pathlib.Path(sys.argv[1]);n=int(p.read_text())+1;p.write_text(str(n));"
        "raise SystemExit(0 if n>=3 else 1)"
    )
    naps = []
    flaky = admission.command_admission(
        [sys.executable, "-c", script, str(counter)], attempts=4, sleep=naps.append
    )
    assert flaky() is True and len(naps) == 2
    never = admission.command_admission([sys.executable, "-c", "raise SystemExit(1)"], attempts=3, sleep=lambda _s: None)
    assert never() is False


def test_monitor_replaces_admit_for_in_flight_checks(monkeypatch, serve):
    monkeypatch.setattr("hamllm.ollama.ADMISSION_RECHECK_SECONDS", 0.2)
    server = serve([piece("a"), 5, DONE])
    calls = {"admit": 0}

    def admit():
        calls["admit"] += 1
        return True

    with pytest.raises(OllamaNotAdmitted):
        OllamaClient(server.url, timeout=30).generate("m", "p", admit=admit, monitor=lambda: False)
    assert calls["admit"] == 1  # pre-flight only; the probe is never polled mid-request


def test_environment_helix_pairs_probe_and_monitor():
    env = {admission.ENV_COMMAND: "helix"}
    assert callable(admission.from_environment(env)) and callable(admission.monitor_from_environment(env))
    assert admission.monitor_from_environment({admission.ENV_COMMAND: "true"}) is None
    assert admission.monitor_from_environment({}) is None


def test_helix_monitor_reads_status_only(monkeypatch):
    import subprocess as sp

    def fake(argv, **_kw):
        assert argv == admission.HELIX_STATUS_COMMAND
        return sp.CompletedProcess(argv, 0, stdout=fake.out)

    monkeypatch.setattr(admission.subprocess, "run", fake)
    monitor = admission.helix_monitor()
    for out, expected in [("idle\n", True), ("gaming\n", False), ("draining\n", False), ("", False), ("unavailable", False)]:
        fake.out = out
        assert monitor() is expected
