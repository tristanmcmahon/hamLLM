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
import threading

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

# Resource limits for everything sandbox_run starts (hamLLM#28). This host is also the owner's GPU and gaming
# machine, so they are deliberately tight: a runaway test or model-written solution fails instead of starving the host.
LIMIT_AS = 4 << 30          # address space per process, bytes (prlimit --as)
LIMIT_CPU_GRACE = 10        # CPU seconds per process = the wall-time timeout plus this (prlimit --cpu)
LIMIT_NPROC = 256           # processes inside the sandbox (set inside its user namespace; see sandbox_run)
LIMIT_NOFILE = 1024         # open file descriptors per process (prlimit --nofile)
LIMIT_FSIZE = 256 << 20     # largest file a process may write, bytes (prlimit --fsize)
LIMIT_CORE = 0              # no core dumps (prlimit --core); a crash must not write to the host
NICE = 10                   # scheduling niceness within the scope
OOM_SCORE_ADJ = 1000        # inside the sandbox: under memory pressure the kernel kills candidate code first
# The whole sandbox runs in a transient systemd user scope (cgroup v2), which bounds it in aggregate: --as is per
# process, so without this 256 processes could each take 4 GiB. Weights well below the default 100 make games and
# interactive work win CPU and disk; no swap, so a memory-hungry candidate is killed instead of thrashing the host.
SCOPE = {"MemoryMax": "6G", "MemorySwapMax": "0", "TasksMax": "512", "CPUWeight": "20", "IOWeight": "20"}
TMPFS_SIZE = 256 << 20      # the sandbox's own /tmp (also HOME); charged to the scope's memory
SHM_SIZE = 64 << 20         # /dev/shm (bwrap's --dev gives an unsized one); /dev itself is charged to the scope
MASK_SIZE = 1 << 20         # every other tmpfs mask is near-empty and stays that way
OUTPUT_CAP = 1 << 20        # bytes kept of each of stdout and stderr; the rest is counted and dropped
OUTPUT_TAIL = 6000          # characters of combined output returned (unchanged from before the limits)
# Host paths hidden behind an empty tmpfs (hamLLM#29): home directories, scratch space, runtime state (sockets,
# credentials, keys), mounted disks and leftover world-writable scratch. Masks for paths the host lacks are skipped.
# /nix/var holds the nix-daemon socket (a client inside could add paths to the host store) and the profiles.
MASKED = ("/home", "/tmp", "/run", "/mnt", "/media", "/srv", "/var/tmp", "/nix/var")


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


_scope_ok = None


def _scope():
    """The systemd-run prefix that puts the sandbox in a bounded cgroup scope; fails closed if it cannot."""
    global _scope_ok
    run = shutil.which("systemd-run")
    if not run:
        raise RuntimeError("systemd-run is not installed; the qualification sandbox will not run without a cgroup bound")
    cmd = [run, "--user", "--scope", "--quiet", "--collect", *[a for k, v in SCOPE.items() for a in ("-p", "%s=%s" % (k, v))]]
    if _scope_ok is None:  # once per process: without a user manager every run would look like a failing test
        r = subprocess.run([*cmd, "true"], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        _scope_ok = r.returncode == 0 or r.stderr.strip()[:300]
    if _scope_ok is not True:
        raise RuntimeError("systemd-run --user --scope failed (%s); the qualification sandbox will not run without a "
                           "cgroup bound" % _scope_ok)
    return [*cmd, "--"]


def _limits(timeout):
    """The prlimit argv that wraps bwrap. RLIMIT_NPROC is not here: it counts every process the user owns, so on a
    desktop the bwrap clone itself would fail; sandbox_run sets it inside the sandbox's user namespace instead."""
    prlimit = shutil.which("prlimit")
    if not prlimit:
        raise RuntimeError("prlimit (util-linux) is not installed; the qualification sandbox will not run unbounded")
    nice = shutil.which("nice")
    if not nice:
        raise RuntimeError("nice (coreutils) is not installed; the qualification sandbox only runs at lowered priority")
    ionice = shutil.which("ionice")
    return [prlimit, "--as=%d" % LIMIT_AS, "--cpu=%d" % (int(timeout) + LIMIT_CPU_GRACE), "--nofile=%d" % LIMIT_NOFILE,
            "--fsize=%d" % LIMIT_FSIZE, "--core=%d" % LIMIT_CORE, "--", nice, "-n", str(NICE),
            *([ionice, "-c", "3"] if ionice else [])]


def _drain(stream, cap, out):
    """Read ``stream`` to EOF keeping at most ``cap`` bytes; out = [kept bytes, dropped byte count]."""
    kept, dropped = bytearray(), 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            room = cap - len(kept)
            if room > 0:
                kept += chunk[:room]
            dropped += max(0, len(chunk) - max(room, 0))
    except (OSError, ValueError):
        pass
    out[:] = [bytes(kept), dropped]


def _text(captured):
    data, dropped = captured or [b"", 0]
    text = data.decode(errors="replace")
    return text + ("\n[truncated %d bytes]\n" % dropped if dropped else "")


def sandbox_run(work, argv, timeout=TEST_TIMEOUT, *, roots=None, ro_work=False, extra=(), path=None):
    """Run argv with cwd ``work`` inside bwrap: no network, read-only system, writable only ``work``.

    ``roots``: bind only these paths (read-only) instead of all of /, e.g. the closure of the tools a verifier
    needs, so nothing else on the host (such as a deployed system's store paths) is visible. ``ro_work`` binds
    ``work`` read-only. ``extra``: (source, dest) pairs bound read-only. ``path``: PATH inside the sandbox.

    Everything runs under the module's resource limits, at lowered priority, for at most ``timeout`` seconds of wall
    time, and at most OUTPUT_CAP bytes of each output stream are kept. Returns (exit code, output tail); a timeout is
    (124, "timeout").
    """
    limits = [*_scope(), *_limits(timeout)]
    bash = os.path.realpath(shutil.which("bash") or "/bin/bash")
    if roots is not None and not any(bash.startswith(r.rstrip("/") + "/") for r in roots):
        raise RuntimeError("bash (which applies the in-sandbox process limit) is not inside the sandbox roots")
    system = ["--ro-bind", "/", "/"] if roots is None else [a for r in roots for a in ("--ro-bind", r, r)]
    masks = [a for m in MASKED if roots is not None or os.path.lexists(m)
             for a in ("--size", str(TMPFS_SIZE if m == "/tmp" else MASK_SIZE), "--tmpfs", m)]
    if roots is None and os.path.islink("/run/current-system"):  # NixOS: keep the system profile on PATH under /run
        masks += ["--symlink", os.readlink("/run/current-system"), "/run/current-system"]
    binds = [a for src, dest in extra for a in ("--ro-bind", str(src), dest)]
    cmd = [*limits, BWRAP, "--unshare-all", "--die-with-parent", "--new-session", *system,
           "--dev", "/dev", "--size", str(SHM_SIZE), "--tmpfs", "/dev/shm",
           "--proc", "/proc", *masks,
           # a writable work tree is an overlay whose writes land in the sandbox's memory (bounded by the scope),
           # never on the host disk; nothing reads a work tree back after sandbox_run
           *(["--ro-bind", str(work), str(work)] if ro_work else ["--overlay-src", str(work), "--tmp-overlay", str(work)]),
           *binds, "--chdir", str(work), "--clearenv",
           "--setenv", "PATH", path or os.environ.get("PATH", "/run/current-system/sw/bin"), "--setenv", "HOME", "/tmp",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
           bash, "-c", 'echo %d > /proc/self/oom_score_adj && ulimit -u %d && exec "$@"' % (OOM_SCORE_ADJ, LIMIT_NPROC),
           "qual-sandbox", *argv]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    captured = [[], []]
    readers = [threading.Thread(target=_drain, args=(s, OUTPUT_CAP, c), daemon=True)
               for s, c in ((proc.stdout, captured[0]), (proc.stderr, captured[1]))]
    for t in readers:
        t.start()
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()  # --die-with-parent and the PID namespace take everything inside down with bwrap
        proc.wait()
        code = None
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    for t in readers:
        t.join(5)
    for s in (proc.stdout, proc.stderr):
        s.close()
    if code is None:
        return 124, "timeout"
    return code, (_text(captured[0]) + _text(captured[1]))[-OUTPUT_TAIL:]


# The test runner: -P keeps the work tree off the front of sys.path, and it is appended after the standard library,
# so a candidate's unittest/ or json.py cannot replace the runner or a stdlib module (hamLLM#35 review).
RUNNER = ("import sys; sys.path.append(''); import unittest; "
          "unittest.main(module=None, argv=['python3 -m unittest', *sys.argv[1:]])")


def test_argv(modules):
    return ["python3", "-P", "-c", RUNNER, *modules, "-q"]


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
