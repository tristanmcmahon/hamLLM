"""MCP/CLI wiring and compatibility of the admission and bounded-streaming changes."""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from hamllm import admission, cli
from hamllm.ollama import OllamaClient, OllamaError, OllamaNotAdmitted, OllamaCancelled
from test_bounded_streaming import DONE, piece
from test_mcp import FakeClient, call, server


@pytest.fixture(autouse=True)
def default_model(monkeypatch):
    monkeypatch.setenv("HAMLLM_MODEL", "m")


def test_mcp_passes_admit_monitor_and_meta_to_generate():
    admit, monitor = (lambda: True), (lambda: True)
    client = FakeClient()
    call(server(client, admit=admit, monitor=monitor), "ask_local", prompt="hi")
    sent = client.generated[0]
    assert sent["admit"] is admit and sent["monitor"] is monitor and isinstance(sent["meta"], dict)


def test_mcp_without_authority_configured_passes_none(monkeypatch):
    monkeypatch.delenv(admission.ENV_COMMAND, raising=False)
    client = FakeClient()
    call(server(client), "ask_local", prompt="hi")
    assert client.generated[0]["admit"] is None and client.generated[0]["monitor"] is None


def test_mcp_environment_helix_wires_probe_and_monitor(monkeypatch):
    monkeypatch.setenv(admission.ENV_COMMAND, "helix")
    srv = server(FakeClient())
    assert callable(srv.admit) and callable(srv.monitor)


@pytest.mark.parametrize("error", [OllamaNotAdmitted("denied"), OllamaError("incomplete")])
def test_mcp_reports_denial_and_incomplete_as_tool_errors(error):
    result = call(server(FakeClient(error=error)), "ask_local", prompt="hi")
    assert result["isError"] is True


def test_mcp_marks_truncation_at_max_tokens():
    class Truncating(FakeClient):
        def generate(self, *a, meta=None, **kw):
            meta["done_reason"] = "length"
            return "cut off"

    text = call(server(Truncating()), "ask_local", prompt="hi")["content"][0]["text"]
    assert "truncated at max_tokens" in text


def test_cli_run_once_wires_admission(monkeypatch, capsys):
    seen = {}

    class Client(FakeClient):
        def generate(self, model, prompt, system=None, **kw):
            seen.update(kw)
            return "ok"

    monkeypatch.setenv(admission.ENV_COMMAND, "helix")
    monkeypatch.setattr(cli, "_client", lambda _a: Client())
    monkeypatch.setenv("HAMLLM_MODEL", "m")
    cli.main(["run", "--model", "m", "hi"])
    assert callable(seen["admit"]) and callable(seen["monitor"])


def test_unbounded_generate_is_still_non_streaming():
    seen = []
    import json
    import urllib.request
    from unittest.mock import patch

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def read(self): return json.dumps({"response": "x"}).encode()

    with patch("urllib.request.urlopen", return_value=Resp()) as urlopen:
        OllamaClient("http://127.0.0.1:1").generate("m", "p")
        seen.append(json.loads(urlopen.call_args.args[0].data)["stream"])
    assert seen == [False] and urllib.request


def test_helix_pre_flight_retries_four_times(monkeypatch):
    calls = []

    def fake(argv, **_kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(admission.subprocess, "run", fake)
    monkeypatch.setattr(admission.time, "sleep", lambda _s: None)
    assert admission.helix_admission()() is False
    assert len(calls) == 4 and all(c == admission.HELIX_COMMAND for c in calls)


def test_helix_monitor_denies_on_timeout_and_nonzero(monkeypatch):
    def timeout(argv, **_kw):
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(admission.subprocess, "run", timeout)
    assert admission.helix_monitor()() is False
    monkeypatch.setattr(admission.subprocess, "run", lambda argv, **_k: subprocess.CompletedProcess(argv, 3, stdout="idle\n"))
    assert admission.helix_monitor()() is False


def test_cancel_is_prompt_while_the_preflight_probe_blocks(serve):
    release = threading.Event()
    flag = threading.Event()
    threading.Timer(0.3, flag.set).start()
    started = time.monotonic()
    with pytest.raises(OllamaCancelled):
        OllamaClient("http://127.0.0.1:9", timeout=30).generate(
            "m", "p", cancelled=flag.is_set, admit=lambda: release.wait(10))
    assert time.monotonic() - started < 2
    release.set()


def test_a_blocking_monitor_does_not_delay_total_deadline(monkeypatch, serve):
    monkeypatch.setattr("hamllm.ollama.ADMISSION_RECHECK_SECONDS", 0.1)
    server_ = serve([piece("a"), 5, DONE])
    gate = threading.Event()
    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        OllamaClient(server_.url, timeout=30).generate(
            "m", "p", admit=lambda: True, monitor=lambda: gate.wait(10) or True, total_timeout=0.6)
    gate.set()
    assert time.monotonic() - started < 2.5 and "total deadline" in str(caught.value)


def test_one_flaky_monitor_check_does_not_abort(monkeypatch, serve):
    monkeypatch.setattr("hamllm.ollama.ADMISSION_RECHECK_SECONDS", 0.1)
    server_ = serve([piece("a"), 0.6, piece("b"), DONE])
    answers = iter([False, True, True, True, True, True, True, True])
    out = OllamaClient(server_.url, timeout=30).generate(
        "m", "p", admit=lambda: True, monitor=lambda: next(answers, True))
    assert out == "ab"


def test_two_consecutive_monitor_failures_abort(monkeypatch, serve):
    monkeypatch.setattr("hamllm.ollama.ADMISSION_RECHECK_SECONDS", 0.1)
    server_ = serve([piece("a"), 5, DONE])
    with pytest.raises(OllamaNotAdmitted):
        OllamaClient(server_.url, timeout=30).generate("m", "p", admit=lambda: True, monitor=lambda: False)
    assert server_.disconnected.wait(3)


def test_denied_preflight_sends_nothing(serve):
    server_ = serve([DONE])
    with pytest.raises(OllamaNotAdmitted):
        OllamaClient(server_.url, timeout=5).generate("m", "p", admit=lambda: False)
    assert server_.payloads == []


def test_abort_before_connect_never_sends(serve):
    server_ = serve([DONE])
    flag = threading.Event()
    flag.set()
    with pytest.raises(OllamaCancelled):
        OllamaClient(server_.url, timeout=5).generate("m", "p", cancelled=flag.is_set)
    time.sleep(0.3)
    assert server_.payloads == []
    assert sys  # keep import for parity with sibling tests
