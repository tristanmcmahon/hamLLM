"""Resource admission: ask the host's resource authority before using the GPU.

hamLLM never decides gaming priority itself. It asks an external authority and
fails closed: anything other than a clean positive answer means "not admitted".
"""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from typing import Callable

ENV_COMMAND = "HAMLLM_ADMISSION_COMMAND"
DEFAULT_TIMEOUT_SECONDS = 5.0
# Helix's arbiter: exit status 0 means admitted. Status output is only used for diagnostics.
HELIX_COMMAND = ("helix-resources", "admit")
HELIX_STATUS_COMMAND = ("helix-resources", "status")


def command_admission(
    command: tuple[str, ...] | list[str],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    attempts: int = 1,
    delay: float = 0.3,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[], bool]:
    """Admitted only if ``command`` exits 0 within ``timeout``; every error denies.

    ``attempts`` > 1 retries a denial after ``delay`` seconds. A real denial (a
    game is running) persists across attempts, so this only rides out momentary
    contention in the authority; the answer stays fail-closed.
    """
    argv = tuple(command)
    if not argv or not all(isinstance(part, str) and part for part in argv):
        raise ValueError("admission command must be a non-empty argument list")
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    def once() -> bool:
        try:
            result = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0

    def admit() -> bool:
        for attempt in range(attempts):
            if once():
                return True
            if attempt + 1 < attempts:
                sleep(delay)
        return False

    return admit


def helix_admission(*, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Callable[[], bool]:
    """Pre-flight admission through the arbiter's ``admit`` verb."""
    return command_admission(HELIX_COMMAND, timeout=timeout, attempts=4)


def helix_monitor(*, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Callable[[], bool]:
    """In-flight check: the arbiter's published state must still read ``idle``.

    This only reads the published status, so it never perturbs the arbiter's
    lease; the arbiter itself still preempts and stops inference when a game
    starts. Unreadable or unknown state denies. The streaming loop only aborts
    after consecutive failures, so one slow call does not kill a request.
    """

    def monitor() -> bool:
        try:
            result = subprocess.run(
                HELIX_STATUS_COMMAND,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
                text=True,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0 and result.stdout.strip() == "idle"

    return monitor


def monitor_from_environment(env: dict[str, str] | None = None) -> Callable[[], bool] | None:
    """In-flight companion to :func:`from_environment`; ``None`` unless Helix is selected."""
    value = (env if env is not None else os.environ).get(ENV_COMMAND, "").strip()
    return helix_monitor() if value == "helix" else None


def from_environment(env: dict[str, str] | None = None) -> Callable[[], bool] | None:
    """``None`` when no authority is configured (unchanged behaviour); otherwise a fail-closed check.

    ``HAMLLM_ADMISSION_COMMAND`` set to ``helix`` selects the Helix arbiter; any
    other non-empty value is parsed as a shell-style argument list.
    """
    value = (env if env is not None else os.environ).get(ENV_COMMAND, "").strip()
    if not value:
        return None
    if value == "helix":
        return helix_admission()
    try:
        return command_admission(shlex.split(value))
    except ValueError:
        # A configured but unusable authority must deny, not silently allow.
        return lambda: False
