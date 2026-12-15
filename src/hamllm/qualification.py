"""Bounded, explicit, local-only qualification of one model for one task class.

This module only *prepares* qualification (hamLife #12). It does not decide that any
model is qualified for production and writes no profile. Properties:

* The caller names one exact installed tag and one task class. No alias resolution,
  no profile lookup, and no fallback to another model or provider on any failure.
* Only the injected ``OllamaClient`` is used, and it must point at a loopback host.
* Every attempt needs fresh, reliable admission evidence (see ``AdmissionDecision``).
  hamLLM has no gaming/resource-pressure probe of its own (its only admission-like
  mechanism is the MCP server's single serialized GPU worker, which does not observe
  the host), so the probe is an integration point and this module fails closed
  without one. Admission is re-polled while a generation streams; a denial cancels it.
* Output must be non-empty strict JSON matching the task class schema.
* The report states model tag, digest, wall-clock timing and token usage. Usage is
  ``None`` because ``OllamaClient.generate`` returns text only; that is reported as
  unavailable, never estimated.
"""

from __future__ import annotations

import ipaddress
import json
import math
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

from .ollama import OllamaCancelled, OllamaClient, OllamaError

MAX_ATTEMPTS = 5
MAX_TIMEOUT_SECONDS = 600.0
MAX_NUM_CTX = 32768
MAX_NUM_PREDICT = 2048
ADMISSION_POLL_SECONDS = 1.0
QUALIFICATION_KEEP_ALIVE = "0"  # unload after the run; do not leave a model resident
SUITE_VERSION = 1
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_NUM_CTX = 4096


class QualificationError(RuntimeError):
    """Qualification could not start; nothing was sent to a model."""


@dataclass(frozen=True)
class AdmissionDecision:
    """Evidence from the host's gaming/resource admission mechanism.

    ``reliable`` must be True only when the probe positively observed host state.
    ``cancellation_evidence`` must be True only when the integration has shown that
    a denial/cancel really stops GPU work. Anything else is treated as a refusal.
    """

    admitted: bool
    reliable: bool
    cancellation_evidence: bool
    reason: str = ""


AdmissionProbe = Callable[[], AdmissionDecision]


@dataclass(frozen=True)
class TaskClass:
    name: str
    system: str
    prompt: str
    # field -> ("string" | "integer" | "number" | "boolean" | tuple of allowed strings)
    schema: dict[str, Any]
    expected: dict[str, Any] = field(default_factory=dict)


TASK_CLASSES: dict[str, TaskClass] = {
    "classify": TaskClass(
        name="classify",
        system="Reply with a single JSON object and nothing else. No prose, no code fences.",
        prompt=(
            'Classify the sentiment of this text: "The build finished and every check passed."\n'
            'Return {"label": "positive"|"negative"|"neutral", "confidence": <number 0..1>}.'
        ),
        schema={"label": ("positive", "negative", "neutral"), "confidence": "number"},
        expected={"label": "positive"},
    ),
    "extract": TaskClass(
        name="extract",
        system="Reply with a single JSON object and nothing else. No prose, no code fences.",
        prompt=(
            "Extract fields from: 'Ticket 4821 opened by Sam for the printer, urgent: no.'\n"
            'Return {"ticket": <integer>, "subject": <string>, "urgent": <boolean>}.'
        ),
        schema={"ticket": "integer", "subject": "string", "urgent": "boolean"},
        expected={"ticket": 4821, "urgent": False},
    ),
}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def validate_output(task: TaskClass, text: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Return (parsed, None) when valid, else (None, reason). Strict: no repair or fence stripping."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty output"
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        return None, f"malformed JSON: {exc}"
    if not isinstance(value, dict):
        return None, "JSON is not an object"
    missing = sorted(set(task.schema) - set(value))
    if missing:
        return None, f"missing fields: {', '.join(missing)}"
    extra = sorted(set(value) - set(task.schema))
    if extra:
        return None, f"unexpected fields: {', '.join(extra)}"
    for key, kind in task.schema.items():
        item = value[key]
        if isinstance(kind, tuple):
            ok = isinstance(item, str) and item in kind
        elif kind == "string":
            ok = isinstance(item, str) and bool(item.strip())
        elif kind == "integer":
            ok = isinstance(item, int) and not isinstance(item, bool)
        elif kind == "number":
            ok = (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
                and (key != "confidence" or 0 <= item <= 1)
            )
        elif kind == "boolean":
            ok = isinstance(item, bool)
        else:  # unknown schema kind: fail closed
            ok = False
        if not ok:
            return None, f"field {key!r} has an invalid value"
    for key, wanted in task.expected.items():
        if value[key] != wanted:
            return None, f"field {key!r} is {value[key]!r}, expected {wanted!r}"
    return value, None


def _is_loopback(host: str) -> bool:
    name = urllib.parse.urlparse(host).hostname or ""
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _check_admission(probe: AdmissionProbe) -> tuple[bool, str]:
    try:
        decision = probe()
    except Exception as exc:  # noqa: BLE001 - any probe failure is a refusal
        return False, f"admission probe failed: {exc}"
    if not isinstance(decision, AdmissionDecision):
        return False, "admission probe returned no decision"
    if decision.reliable is not True:
        return False, f"admission evidence unreliable: {decision.reason or 'no reason given'}"
    if decision.cancellation_evidence is not True:
        return False, "no evidence that cancellation stops GPU work"
    if decision.admitted is not True:
        return False, f"not admitted: {decision.reason or 'resource busy'}"
    return True, decision.reason


def _attempt(
    client: OllamaClient,
    model: str,
    task: TaskClass,
    admission: AdmissionProbe,
    timeout: float,
    num_ctx: int,
    num_predict: int,
    clock: Callable[[], float],
) -> dict[str, Any]:
    record: dict[str, Any] = {"passed": False, "reason": None, "seconds": None, "output_chars": None,
                              "usage": None}
    ok, why = _check_admission(admission)
    if not ok:
        record.update(reason=f"admission refused: {why}", refused=True)
        return record

    start = clock()
    state = {"stop": None, "last_poll": start}

    def cancelled() -> bool:
        now = clock()
        if now - start >= timeout:
            state["stop"] = "timeout"
        elif now - state["last_poll"] >= ADMISSION_POLL_SECONDS:
            state["last_poll"] = now
            still, reason = _check_admission(admission)
            if not still:
                state["stop"] = f"admission withdrawn: {reason}"
        return state["stop"] is not None

    try:
        text = client.generate(
            model,
            task.prompt,
            task.system,
            options={"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0},
            keep_alive=QUALIFICATION_KEEP_ALIVE,
            cancelled=cancelled,
        )
    except OllamaCancelled:
        record["reason"] = state["stop"] or "cancelled"
        record["seconds"] = round(clock() - start, 3)
        return record
    except OllamaError as exc:
        record["reason"] = f"ollama error: {exc}"
        record["seconds"] = round(clock() - start, 3)
        return record
    except Exception as exc:  # noqa: BLE001 - never let a transport surprise escape as a pass
        record["reason"] = f"unexpected failure: {type(exc).__name__}: {exc}"
        record["seconds"] = round(clock() - start, 3)
        return record

    elapsed = clock() - start
    record["seconds"] = round(elapsed, 3)
    record["output_chars"] = len(text) if isinstance(text, str) else None
    if elapsed > timeout:
        record["reason"] = "timeout"
        return record
    _, problem = validate_output(task, text)
    if problem:
        record["reason"] = problem
        return record
    record["passed"] = True
    return record


def qualify(
    client: OllamaClient,
    model: str,
    task_class: str,
    *,
    admission: AdmissionProbe | None,
    attempts: int = 3,
    timeout: float = 120.0,
    num_ctx: int = 4096,
    num_predict: int = 256,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run bounded local-only qualification and return a report. Never falls back.

    Raises ``QualificationError`` before any generation when preconditions fail.
    A qualification run passes only if every attempt returned valid, expected JSON.
    """
    task = TASK_CLASSES.get(task_class)
    if task is None:
        raise QualificationError(f"unknown task class {task_class!r}; known: {', '.join(TASK_CLASSES)}")
    if not isinstance(model, str) or not model.strip():
        raise QualificationError("an explicit model tag is required")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or not 1 <= attempts <= MAX_ATTEMPTS:
        raise QualificationError(f"attempts must be 1..{MAX_ATTEMPTS}")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not (
        math.isfinite(timeout) and 0 < timeout <= MAX_TIMEOUT_SECONDS
    ):
        raise QualificationError(f"timeout must be above 0 and at most {MAX_TIMEOUT_SECONDS:g} seconds")
    if not isinstance(num_ctx, int) or isinstance(num_ctx, bool) or not 512 <= num_ctx <= MAX_NUM_CTX:
        raise QualificationError(f"num_ctx must be 512..{MAX_NUM_CTX}")
    if not isinstance(num_predict, int) or isinstance(num_predict, bool) or not 1 <= num_predict <= MAX_NUM_PREDICT:
        raise QualificationError(f"num_predict must be 1..{MAX_NUM_PREDICT}")
    if not _is_loopback(client.host):
        raise QualificationError(f"host {client.host} is not loopback; qualification is local-only")
    # The transport's socket timeout is the only bound on a stalled stream, so it must not exceed ours.
    if not client.timeout <= timeout:
        raise QualificationError("client timeout must not exceed the qualification timeout")
    if admission is None:
        raise QualificationError(
            "no admission probe is integrated; refusing to run without reliable gaming/resource "
            "admission and cancellation evidence (see docs/QUALIFICATION.md)"
        )
    ok, why = _check_admission(admission)
    if not ok:
        raise QualificationError(f"admission refused before start: {why}")

    try:
        installed = client.installed()
    except OllamaError as exc:
        raise QualificationError(f"cannot list installed models: {exc}") from exc
    if model not in installed:
        raise QualificationError(f"model {model!r} is not installed (exact tag required; no fallback)")
    digest = installed[model]
    if not digest:
        raise QualificationError(f"model {model!r} reports no digest; identity cannot be recorded")
    try:
        capabilities = client.capabilities(model)
    except OllamaError as exc:
        raise QualificationError(f"cannot read capabilities for {model!r}: {exc}") from exc
    if capabilities and "completion" not in capabilities:
        raise QualificationError(f"model {model!r} does not support text generation")

    started = clock()
    results: list[dict[str, Any]] = []
    for _ in range(attempts):
        result = _attempt(client, model, task, admission, float(timeout), num_ctx, num_predict, clock)
        results.append(result)
        if result.get("refused"):
            break  # do not keep probing a host that refused us

    # Identity must be unchanged after the run, or the evidence describes different weights.
    identity_stable = True
    try:
        identity_stable = client.installed().get(model) == digest
    except OllamaError:
        identity_stable = False

    seconds = sorted(r["seconds"] for r in results if isinstance(r.get("seconds"), (int, float)))
    passed = sum(r["passed"] for r in results)
    complete = len(results) == attempts
    return {
        "suite_version": SUITE_VERSION,
        "qualified": bool(complete and passed == attempts and identity_stable),
        "model": model,
        "digest": digest,
        "identity_stable": identity_stable,
        "task_class": task.name,
        "host": client.host,
        "fallback": None,
        "bounds": {"attempts": attempts, "timeout_seconds": float(timeout), "num_ctx": num_ctx,
                   "num_predict": num_predict, "keep_alive": QUALIFICATION_KEEP_ALIVE},
        "attempts_run": len(results),
        "passed": passed,
        "total_seconds": round(clock() - started, 3),
        "median_seconds": seconds[len(seconds) // 2] if seconds else None,
        "max_seconds": seconds[-1] if seconds else None,
        "usage": None,
        "usage_note": "token usage unavailable: OllamaClient.generate returns text only",
        "results": results,
    }
