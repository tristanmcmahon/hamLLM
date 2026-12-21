"""Shared helpers for the historical-engineering qualification harness (#82 Phase I).

Everything that executes model- or history-derived code does so in a bubblewrap sandbox with no network, a
read-only root, hidden home and a private scratch tree. Corpus data and results live outside the repo.
"""
from __future__ import annotations

import hashlib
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
# Held-out evaluation cases live outside every sandbox (bwrap mounts a tmpfs over /home and /tmp).
HELDOUT = Path(os.environ.get("HAMLIFE_HELDOUT", Path.home() / ".local/state/hamlife/corpus-staging-v1"))
MANIFEST = Path(__file__).with_name("corpus-v1.manifest.json")
SPLITS = ("visible", "heldout")  # visible: fix is in repository history; heldout: evaluation only, never shown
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


def sandbox_run(work, argv, timeout=TEST_TIMEOUT, *, roots=None, ro_work=False, extra=(), path=None):
    """Run argv with cwd ``work`` inside bwrap: no network, read-only system, writable only ``work``.

    ``roots``: bind only these paths (read-only) instead of all of /, e.g. the closure of the tools a verifier
    needs, so nothing else on the host (such as a deployed system's store paths) is visible. ``ro_work`` binds
    ``work`` read-only. ``extra``: (source, dest) pairs bound read-only. ``path``: PATH inside the sandbox.
    """
    system = ["--ro-bind", "/", "/"] if roots is None else [a for r in roots for a in ("--ro-bind", r, r)]
    binds = [a for src, dest in extra for a in ("--ro-bind", str(src), dest)]
    cmd = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session", *system,
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/home", "--tmpfs", "/tmp", "--tmpfs", "/run/user",
           "--ro-bind" if ro_work else "--bind", str(work), str(work), *binds, "--chdir", str(work), "--clearenv",
           "--setenv", "PATH", path or os.environ.get("PATH", "/run/current-system/sw/bin"), "--setenv", "HOME", "/tmp",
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


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def record_hash(task):
    """Canonical hash of a mined task record (key order and whitespace independent)."""
    return sha256(json.dumps(task, sort_keys=True, separators=(",", ":")))


def manifest():
    return json.loads(MANIFEST.read_text())


def split_of(task_id):
    for e in manifest()["tasks"]:
        if e["id"] == task_id:
            return e["split"]
    raise KeyError("task %r is not in the corpus manifest" % task_id)


def load_tasks(verify=True):
    """The visible mined tasks, each checked against the committed manifest (a changed corpus is refused)."""
    tasks = json.loads((CORPUS / "tasks.json").read_text())
    if verify:
        want = {e["id"]: e for e in manifest()["tasks"] if e["split"] == "visible"}
        if sorted(want) != sorted(t["id"] for t in tasks):
            raise ValueError("the mined corpus does not hold exactly the manifest's visible tasks")
        for t in tasks:
            e = want.get(t["id"])
            if e is None or e["split"] != "visible" or e.get("sha256") != record_hash(t):
                raise ValueError("mined task %s does not match the corpus manifest" % t["id"])
    return tasks
