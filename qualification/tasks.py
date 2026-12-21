"""Task prompts and scorers: diagnose, repair, testgen, and scripted (held-out cases scored by their own verifier).

The fix diff is never shown to a model; a held-out case's reference and verifier are never shown either."""
from __future__ import annotations

import json
import re
import shutil

from . import importer
from .common import PROJECTS, materialize, modules_of, sandbox_run, scratch, show, test_argv

MAX_PROMPT_CHARS = 48000
MAX_SCRIPTED_PROMPT_CHARS = 128000  # a held-out merge shows whole conflicted files; run.py widens the context to fit
DIAG_LIST_LIMIT = 200


def _prepared(task):
    """Parent tree with the fix commit's tests overlaid (what a developer sees: failing tests)."""
    repo = PROJECTS / task["repo"]
    w = scratch()
    materialize(repo, task["parent"], w)
    for t in task["tests"]:
        (w / t).parent.mkdir(parents=True, exist_ok=True)
        (w / t).write_bytes(show(repo, task["fix"], t))
    return w


def _read(w, rel):
    return (w / rel).read_text(errors="replace") if (w / rel).is_file() else None


def _tree(w):
    out = []
    for p in sorted(w.rglob("*.py")):
        rel = str(p.relative_to(w))
        if not rel.startswith("tests/"):
            out.append(rel)
    return out[:DIAG_LIST_LIMIT]


def prompt(task, kind):
    """Return (prompt text or None if the task does not fit, scratch dir to reuse for scoring or None)."""
    if task.get("type") == "scripted":
        return _scripted_prompt(task)
    repo = PROJECTS / task["repo"]
    w = _prepared(task)
    try:
        fail = task["before"]["tail"][-1800:]
        tests = "\n\n".join("### %s\n%s" % (t, _read(w, t)) for t in task["tests"])
        if kind == "diagnose":
            text = ("A project's test suite fails. Identify which NON-TEST source files need to change to fix it.\n\n"
                    "Failing test output:\n%s\n\nTest files:\n%s\n\nSource files in the repository:\n%s\n\n"
                    'Answer with ONLY a JSON list of up to 3 file paths from the list above, most likely first, '
                    'e.g. ["pkg/mod.py"].' % (fail, tests[:12000], "\n".join(_tree(w))))
        elif kind == "repair":
            files = {s: _read(w, s) for s in task["src"]}
            if any(v is None for v in files.values()):
                files = {s: (v if v is not None else "") for s, v in files.items()}  # newly created files start empty
            body = "\n\n".join("### FILE: %s\n%s" % (s, v) for s, v in files.items())
            text = ("Fix the source code so the failing tests pass. Do NOT modify test files. The files you may need to "
                    "change are shown in full.\n\nFailing test output:\n%s\n\nTests:\n%s\n\nSource files:\n%s\n\n"
                    "Reply with edits ONLY, using this exact format for each edit (SEARCH must match the file exactly "
                    "and be unique; to create a new file use an empty SEARCH):\n"
                    "FILE: path/to/file.py\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\n"
                    % (fail, tests[:12000], body))
        else:  # testgen: spec = post-fix code + commit subject; tests must pass on fix and fail on parent
            wf = scratch()
            try:
                materialize(repo, task["fix"], wf)
                body = "\n\n".join("### FILE: %s\n%s" % (s, _read(wf, s) or "") for s in task["src"])
            finally:
                shutil.rmtree(wf, ignore_errors=True)
            text = ("A change was made to this code described as: %r.\nWrite ONE new Python unittest file that passes "
                    "on the code below but would FAIL on the version before this change. Use only the standard library "
                    "and the project's own modules; import them as the project does (run from the repo root as "
                    "`python3 -m unittest tests.test_generated`). Reply with the complete test file in a single "
                    "```python block.\n\nCode after the change:\n%s\n" % (task["subject"], body))
        return (text if len(text) <= MAX_PROMPT_CHARS else None), w
    except Exception:
        shutil.rmtree(w, ignore_errors=True)
        raise


def _scripted_prompt(task):
    w = scratch()
    try:
        importer.prepare(task["id"], w)
        files = "\n\n".join("=== CONFLICTED FILE: %s ===\n%s\n=== END ===" % (f, _read(w, f)) for f in task["editable"])
        text = ("Repository %s. Task: %s\nThe merge stopped with conflicts in the files below, shown in full with git "
                "conflict markers. Resolve every conflict so that BOTH sides' behaviour is kept, and fix anything the "
                "textual merge broke. Only these files may change. Reply with the complete resolved content of each "
                "file you change, in this exact format:\n=== FILE: path/to/file ===\n<entire file>\n=== END FILE ===\n\n%s\n"
                % (task["repo"], task["statement"], files))
        importer.assert_public(task["id"], text)
        return (text if len(text) <= MAX_SCRIPTED_PROMPT_CHARS else None), w
    except BaseException:
        shutil.rmtree(w, ignore_errors=True)
        raise


FILE_BLOCK = re.compile(r"^=== FILE: (\S+) ===\n(.*?)\n?^=== END FILE ===$", re.S | re.M)


def apply_files(w, task, answer):
    blocks = FILE_BLOCK.findall(answer)
    if not blocks:
        return "no file blocks"
    for path, _ in blocks:
        if path not in task["editable"]:
            return "edit outside allowed paths: %s" % path
    for path, body in blocks:
        (w / path).write_text(body + "\n")
    return None


BLOCK = re.compile(r"FILE:\s*(\S+)\s*\n<<<<<<< SEARCH\n(.*?)\n?=======\n(.*?)\n?>>>>>>> REPLACE", re.S)


def apply_edits(w, task, answer):
    edits = BLOCK.findall(answer)
    if not edits:
        return "no edit blocks"
    for path, old, new in edits:
        path = path.strip().strip("`")
        if path.startswith(("/", "..")) or ".." in path.split("/") or path.startswith("tests/"):
            return "edit outside allowed paths: %s" % path
        f = w / path
        cur = f.read_text(errors="replace") if f.is_file() else ""
        if old.strip() == "" and not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(new + "\n")
            continue
        if cur.count(old) != 1:
            return "search block matches %d times in %s" % (cur.count(old), path)
        f.write_text(cur.replace(old, new, 1))
    return None


def score(task, kind, answer, w):
    """Return (passed: bool, reason: str). ``w`` is the prepared tree from prompt(); it is consumed."""
    if task.get("type") == "scripted":
        err = apply_files(w, task, answer)
        if err:
            return False, err
        ok, good, bad, _ = importer.verify(task["id"], w)
        return ok, "verifier passes" if ok else "verifier: %d of %d checks fail" % (bad, good + bad)
    mods = modules_of(task["tests"])
    if kind == "diagnose":
        try:
            m = re.search(r"\[.*?\]", answer, re.S)
            guess = [g for g in json.loads(m.group(0)) if isinstance(g, str)][:3]
        except Exception:
            return False, "unparseable"
        hit = set(guess) & set(task["src"])
        if set(task["src"]) <= set(guess):
            return True, "all files named"
        return bool(hit), ("partial: %d/%d files" % (len(hit), len(task["src"]))) if hit else "wrong files"
    if kind == "repair":
        err = apply_edits(w, task, answer)
        if err:
            return False, err
        code, out = sandbox_run(w, test_argv(mods))
        return code == 0, "tests pass" if code == 0 else ("timeout" if code == 124 else "tests fail")
    # testgen
    m = re.search(r"```(?:python)?\n(.*?)```", answer, re.S)
    if not m:
        return False, "no code block"
    repo = PROJECTS / task["repo"]
    results = []
    for commit in (task["fix"], task["parent"]):
        t = scratch()
        try:
            materialize(repo, commit, t)
            (t / "tests").mkdir(exist_ok=True)
            (t / "tests" / "test_generated.py").write_text(m.group(1))
            if not (t / "tests" / "__init__.py").exists():
                (t / "tests" / "__init__.py").write_text("")
            results.append(sandbox_run(t, test_argv(["tests.test_generated"]))[0])
        finally:
            shutil.rmtree(t, ignore_errors=True)
    if results[0] != 0:
        return False, "generated test fails on the fixed code"
    return results[1] != 0, "discriminates" if results[1] != 0 else "also passes on the unfixed code"
