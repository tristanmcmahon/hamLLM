"""Shared helpers for the historical-engineering qualification harness (#82 Phase I).

Everything that executes model- or history-derived code does so in a bubblewrap sandbox with no network, a
read-only root, hidden home and a private scratch tree. Corpus data and results live outside the repo.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

STATE = Path(os.environ.get("HAMLIFE_QUAL_STATE", Path.home() / ".local/state/hamlife/qualification"))
CORPUS = STATE / "corpus-v1"
RESULTS = STATE / "results-v1"
PROJECTS = Path.home() / "Projects"
REPOS = ("hamLife", "hamYak", "hamSteam", "hamComp", "hamCade", "hamComp-ui", "hamFence", "hamGwen", "hamology", "hamSidian", "hamTunes")  # unittest repos; hamLLM is the subject, held out of v1
BWRAP = shutil.which("bwrap") or "bwrap"
TEST_TIMEOUT = 120


def git(repo, *args, check=True, text=True):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, check=False)
    if check and r.returncode:
        raise RuntimeError("git %s failed: %s" % (" ".join(args), (r.stderr or "")[:200]))
    return r.stdout


def materialize(repo, commit, dest):
    """Extract the tree of ``commit`` (no .git) into ``dest``."""
    data = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", commit],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            if m.issym() or m.islnk() or m.name.startswith(("/", "..")) or ".." in m.name.split("/"):
                continue
            tar.extract(m, dest, filter="data")


def show(repo, commit, path):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def sandbox_run(work, argv, timeout=TEST_TIMEOUT):
    """Run argv with cwd ``work`` inside bwrap: no network, read-only system, writable only ``work``."""
    cmd = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/home", "--tmpfs", "/tmp", "--tmpfs", "/run/user",
           "--bind", str(work), str(work), "--chdir", str(work),
           "--setenv", "HOME", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--clearenv",
           "--setenv", "PATH", os.environ.get("PATH", "/run/current-system/sw/bin"), "--setenv", "HOME", "/tmp",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1", *argv]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.returncode, (r.stdout + r.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def test_argv(modules):
    return ["python3", "-m", "unittest", *modules, "-q"]


def modules_of(test_paths):
    return [p[:-3].replace("/", ".") for p in test_paths]


def scratch(prefix="qual-"):
    return Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ.get("QUAL_TMP")))


def load_tasks():
    return json.loads((CORPUS / "tasks.json").read_text())
