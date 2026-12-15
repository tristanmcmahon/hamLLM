from __future__ import annotations

import contextlib
import http.client
import json
import os
import queue
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 300.0


class OllamaError(RuntimeError):
    """A local Ollama request failed or returned an invalid response."""


class OllamaCancelled(OllamaError):
    """A cancellable local Ollama request was stopped by its caller."""


class OllamaIncomplete(OllamaError):
    """The stream ended without a terminal ``done`` chunk, or was cut short on request."""


class OllamaStalled(OllamaError):
    """No output arrived within a bounded deadline (for example a stalled prefill)."""


class OllamaNotAdmitted(OllamaError):
    """Resource admission was denied or withdrawn; the request was not (or no longer) allowed."""


# How often the streaming loop wakes to check cancellation, admission and deadlines.
POLL_SECONDS = 0.1
# Admission is re-checked at most this often while a request is in flight, and withdrawn only
# after this many consecutive failed checks (one slow or flaky probe must not kill a good request).
ADMISSION_RECHECK_SECONDS = 1.0
ADMISSION_FAILURES_TO_ABORT = 2


class _Probe:
    """Run a blocking callable off-thread so cancellation and deadlines are never held up by it."""

    def __init__(self, fn: Callable[[], bool]) -> None:
        self.done = threading.Event()
        self.value = False

        def run() -> None:
            try:
                self.value = bool(fn())
            except BaseException:  # a probe that raises denies
                self.value = False
            finally:
                self.done.set()

        threading.Thread(target=run, name="hamllm-probe", daemon=True).start()


def _admitted_before_start(admit: Callable[[], bool], cancelled: Callable[[], bool] | None) -> bool:
    probe = _Probe(admit)
    while not probe.done.wait(POLL_SECONDS):
        if cancelled is not None and cancelled():
            raise OllamaCancelled("request cancelled")
    return probe.value


def _apply_common(
    payload: dict[str, Any],
    think: str | None,
    options: dict[str, Any] | None,
    keep_alive: str | None,
) -> None:
    """Add optional fields only when set, so default payloads stay minimal."""
    if think is not None:
        payload["think"] = think
    if options:
        payload["options"] = options
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive


def _shutdown(sock: socket.socket) -> None:
    """Tear the connection down at the OS level so the server notices and stops work."""
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


@dataclass(frozen=True)
class OllamaClient:
    host: str = DEFAULT_HOST
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        host = self.host.strip().rstrip("/")
        parsed = urllib.parse.urlparse(host)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Ollama host must be an http(s) URL")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        object.__setattr__(self, "host", host)

    @classmethod
    def from_environment(cls) -> "OllamaClient":
        host = (
            os.environ.get("HAMLLM_HOST")
            or os.environ.get("OLLAMA_HOST")
            or DEFAULT_HOST
        )
        timeout = float(os.environ.get("HAMLLM_TIMEOUT") or DEFAULT_TIMEOUT_SECONDS)
        return cls(host=host, timeout=timeout)

    def _request(
        self, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body = None
        headers = {"Accept": "application/json"}
        method = "GET"
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            method = "POST"
        request = urllib.request.Request(
            f"{self.host}{path}", data=body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise OllamaError(f"Ollama returned HTTP {exc.code}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaError(f"Cannot reach Ollama at {self.host}: {reason}") from exc

        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise OllamaError("Ollama returned an unexpected response")
        if result.get("error"):
            raise OllamaError(f"Ollama error: {result['error']}")
        return result

    def version(self) -> str:
        version = self._request("/api/version").get("version")
        if not isinstance(version, str) or not version:
            raise OllamaError("Ollama did not report a version")
        return version

    def installed(self) -> dict[str, str]:
        """Installed model tags mapped to their content digest ("" if unreported)."""
        entries = self._request("/api/tags").get("models")
        if not isinstance(entries, list):
            raise OllamaError("Ollama did not return a model list")
        found: dict[str, str] = {}
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]:
                digest = entry.get("digest")
                found[entry["name"]] = digest if isinstance(digest, str) else ""
        return found

    def capabilities(self, model: str) -> list[str]:
        """Ollama's declared capabilities for a model (e.g. completion, tools, embedding).

        Empty when the server does not report any, so callers must treat "unknown" as possible.
        """
        reported = self._request("/api/show", {"model": model}).get("capabilities")
        return [c for c in reported if isinstance(c, str)] if isinstance(reported, list) else []

    def models(self) -> list[str]:
        return sorted(self.installed())

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        *,
        think: str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
        cancelled: Callable[[], bool] | None = None,
        admit: Callable[[], bool] | None = None,
        monitor: Callable[[], bool] | None = None,
        first_output_timeout: float | None = None,
        stall_timeout: float | None = None,
        total_timeout: float | None = None,
        reject_truncated: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Generate text.

        Plain calls are a single non-streaming request. Supplying any of
        ``cancelled``, ``admit`` or a deadline switches to a bounded stream:

        * ``cancelled`` is polled every ``POLL_SECONDS`` even when the server is
          silent (a stalled prefill), and the connection is torn down on cancel.
        * ``admit`` must be true before the request starts (run off-thread, so
          cancellation is still prompt). While the request runs only ``monitor``
          is re-checked (every ``ADMISSION_RECHECK_SECONDS``, off-thread); after
          ``ADMISSION_FAILURES_TO_ABORT`` consecutive failures the request is
          aborted with ``OllamaNotAdmitted``. No monitor means no in-flight
          recheck: ``admit`` is never re-run mid-request. A monitor must be cheap
          and side-effect free.
        * ``first_output_timeout``/``stall_timeout``/``total_timeout`` bound the
          wait for the first chunk, the gap between chunks and the whole call.
        * A stream that ends without a terminal ``done: true`` chunk is rejected
          with ``OllamaIncomplete``; ``reject_truncated`` also rejects
          ``done_reason == "length"``.
        """
        bounded = any(
            value is not None
            for value in (cancelled, admit, first_output_timeout, stall_timeout, total_timeout)
        )
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": bounded,
        }
        if system:
            payload["system"] = system
        _apply_common(payload, think, options, keep_alive)
        if not bounded:
            response = self._request("/api/generate", payload).get("response")
            if not isinstance(response, str):
                raise OllamaError("Ollama returned no generated response")
            return response

        if cancelled is not None and cancelled():
            raise OllamaCancelled("request cancelled")
        if admit is not None and not _admitted_before_start(admit, cancelled):
            raise OllamaNotAdmitted("resource admission denied")

        chunks: list[str] = []
        done = False
        for item in self._stream(
            "/api/generate",
            payload,
            cancelled=cancelled,
            admit=monitor,
            first_output_timeout=first_output_timeout,
            stall_timeout=stall_timeout,
            total_timeout=total_timeout,
        ):
            if item.get("error"):
                raise OllamaError(f"Ollama error: {item['error']}")
            piece = item.get("response")
            if isinstance(piece, str):
                chunks.append(piece)
            if item.get("done") is True:
                done = True
                if meta is not None:
                    meta["done_reason"] = item.get("done_reason")
                if reject_truncated and item.get("done_reason") == "length":
                    raise OllamaIncomplete("generation hit its token limit and is truncated")
                break
        if not done:
            raise OllamaIncomplete("stream ended without a terminal done chunk")
        if cancelled is not None and cancelled():
            raise OllamaCancelled("request cancelled")
        return "".join(chunks)

    def _stream(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        cancelled: Callable[[], bool] | None,
        admit: Callable[[], bool] | None,
        first_output_timeout: float | None,
        stall_timeout: float | None,
        total_timeout: float | None,
    ):
        """Yield decoded JSON chunks; the caller thread owns every deadline.

        A reader thread does the blocking network I/O so that cancellation,
        admission loss and deadlines are honoured even while the server sends
        nothing. Aborting shuts the socket down, which makes Ollama stop work.
        """
        parsed = urllib.parse.urlparse(self.host)
        connection_class = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        connection = connection_class(parsed.netloc, timeout=self.timeout)
        events: queue.Queue = queue.Queue()
        body = json.dumps(payload).encode("utf-8")
        # http.client forgets the socket once a response says it will close, so keep our own handle.
        held: dict[str, Any] = {"sock": None, "aborted": False}
        lock = threading.Lock()

        def read() -> None:
            try:
                with lock:
                    if held["aborted"]:
                        return
                connection.request(
                    "POST",
                    parsed.path.rstrip("/") + path,
                    body=body,
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                )
                with lock:
                    held["sock"] = connection.sock
                    if held["aborted"] and held["sock"] is not None:
                        _shutdown(held["sock"])
                        with contextlib.suppress(OSError):
                            held["sock"].close()
                        return
                response = connection.getresponse()
                if response.status != 200:
                    detail = response.read(4096).decode("utf-8", errors="replace").strip()
                    events.put(("http", response.status, detail))
                    return
                for raw in response:
                    events.put(("line", raw))
                events.put(("eof",))
            except BaseException as exc:  # reported to the caller thread
                events.put(("exc", exc))

        def abort() -> None:
            with lock:
                held["aborted"] = True
                if held["sock"] is not None:
                    _shutdown(held["sock"])
            connection.close()

        threading.Thread(target=read, name="hamllm-stream", daemon=True).start()
        started = last_output = last_admit = time.monotonic()
        seen_output = False
        probe: _Probe | None = None
        failures = 0
        try:
            while True:
                now = time.monotonic()
                if cancelled is not None and cancelled():
                    raise OllamaCancelled("request cancelled")
                if admit is not None:
                    if probe is not None and probe.done.is_set():
                        failures = 0 if probe.value else failures + 1
                        probe = None
                        if failures >= ADMISSION_FAILURES_TO_ABORT:
                            raise OllamaNotAdmitted("resource admission withdrawn during request")
                    if probe is None and now - last_admit >= ADMISSION_RECHECK_SECONDS:
                        last_admit = now
                        probe = _Probe(admit)
                if total_timeout is not None and now - started > total_timeout:
                    raise OllamaStalled(f"request exceeded its {total_timeout:g}s total deadline")
                if not seen_output and first_output_timeout is not None and now - started > first_output_timeout:
                    raise OllamaStalled(f"no output within {first_output_timeout:g}s (stalled prefill)")
                if seen_output and stall_timeout is not None and now - last_output > stall_timeout:
                    raise OllamaStalled(f"no output for {stall_timeout:g}s mid-stream")
                try:
                    event = events.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                kind = event[0]
                if kind == "eof":
                    return
                if kind == "http":
                    suffix = f": {event[2]}" if event[2] else ""
                    raise OllamaError(f"Ollama returned HTTP {event[1]}{suffix}")
                if kind == "exc":
                    exc = event[1]
                    if isinstance(exc, (OSError, http.client.HTTPException, TimeoutError)):
                        raise OllamaError(f"Cannot reach Ollama at {self.host}: {exc}") from exc
                    raise exc
                line = event[1].decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise OllamaError("Ollama returned invalid streaming JSON") from exc
                if not isinstance(item, dict):
                    raise OllamaError("Ollama returned an unexpected streaming response")
                seen_output = True
                last_output = time.monotonic()
                yield item
        finally:
            abort()

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        think: str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        _apply_common(payload, think, options, keep_alive)
        return self._request("/api/chat", payload)

    def chat_content(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        think: str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> str:
        response = self.chat(
            model, messages, think=think, options=options, keep_alive=keep_alive
        ).get("message")
        if not isinstance(response, dict) or not isinstance(
            response.get("content"), str
        ):
            raise OllamaError("Ollama returned no chat response")
        return response["content"]
