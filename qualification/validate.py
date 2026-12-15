"""Validate mined candidates in a sandbox: new tests must FAIL on the parent and PASS on the fix commit.

Only tasks that pass both are admitted to the corpus. Nothing here uses a model.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys

from .common import CORPUS, PROJECTS, materialize, modules_of, sandbox_run, scratch, show, test_argv


def validate(c):
    repo = PROJECTS / c["repo"]
    res = dict(c)
    w = scratch()
    try:
        materialize(repo, c["parent"], w)
        for t in c["tests"]:  # tests from the fix commit, onto the parent tree
            data = show(repo, c["fix"], t)
            if data is None:
                return dict(res, valid=False, why="test missing at fix")
            (w / t).parent.mkdir(parents=True, exist_ok=True)
            (w / t).write_bytes(data)
        mods = modules_of(c["tests"])
        code, out = sandbox_run(w, test_argv(mods))
        res["before"] = {"code": code, "tail": out[-1500:]}
        if code == 0 or code == 124:
            return dict(res, valid=False, why="tests do not fail before the fix" if code == 0 else "timeout before")
        shutil.rmtree(w)
        w.mkdir()
        materialize(repo, c["fix"], w)
        code2, out2 = sandbox_run(w, test_argv(mods))
        res["after"] = {"code": code2, "tail": out2[-500:]}
        if code2 != 0:
            return dict(res, valid=False, why="tests do not pass at the fix")
        res["valid"] = True
        res["why"] = ""
        # failure mode before the fix: a missing name/import means the commit adds an interface, not repairs a defect
        res["failure_mode"] = "interface-missing" if any(k in out for k in ("ImportError", "AttributeError", "ModuleNotFoundError", "NameError")) else "behaviour"
        return res
    except Exception as exc:
        return dict(res, valid=False, why="error: %s" % str(exc)[:100])
    finally:
        shutil.rmtree(w, ignore_errors=True)


def main():
    cands = json.loads((CORPUS / "candidates.json").read_text())
    with ThreadPoolExecutor(6) as ex:
        done = list(ex.map(validate, cands))
    good = [d for d in done if d.get("valid")]
    for i, d in enumerate(good):
        d["id"] = "t%03d" % (i + 1)
    (CORPUS / "validated.json").write_text(json.dumps(done, indent=1))
    (CORPUS / "tasks.json").write_text(json.dumps(good, indent=1))
    why = {}
    for d in done:
        if not d.get("valid"):
            why[d["why"][:40]] = why.get(d["why"][:40], 0) + 1
    modes = {}
    for d in good:
        modes[(d["kind"], d["failure_mode"])] = modes.get((d["kind"], d["failure_mode"]), 0) + 1
    print(len(cands), "candidates;", len(good), "valid;", why, modes)


if __name__ == "__main__":
    sys.exit(main())
