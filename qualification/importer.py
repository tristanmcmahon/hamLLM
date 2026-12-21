"""Held-out evaluation cases: import staged cases as scripted-verifier tasks (corpus-v1 increment 1).

A staged case is a directory under ``common.HELDOUT`` holding ``task.json`` (version 2), ``verify.sh`` and
``reference.bundle``. Nothing is copied into the repository or into the state tree: the committed manifest records
the sha256 of each file and the case is read in place, read-only, and refused if any hash differs.

Candidates see only ``task()``: the statement and the conflicted start tree. The verifier and the reference never
enter a prompt or a candidate's work tree. The verifier text is passed to bash as an argument at scoring time, after
the answer is fixed. The reference is only ever extracted for the controls, into a scratch directory that
``sandbox_run`` hides (tmpfs over /home and /tmp).

    python3 -m qualification.importer                   # check staged cases against the manifest, run controls
    python3 -m qualification.importer --write-manifest  # rewrite the committed manifest (owner-reviewed change)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import common
from .common import PROJECTS, git, load_tasks, materialize, record_hash, sandbox_run, scratch, sha256

FILES = ("task.json", "verify.sh", "reference.bundle")
HIDDEN = ("/home/", "/tmp/")  # sandbox_run mounts a tmpfs over these, so a sibling scratch dir is invisible
SHA = re.compile(r"\b[0-9a-f]{40}\b")


class Refused(Exception):
    """The harness will not do this: it would expose or rely on unverified held-out material."""


def _entry(case_id):
    for e in common.manifest()["tasks"]:
        if e["id"] == case_id:
            return e
    raise Refused("%s is not in the corpus manifest" % case_id)


def heldout_ids():
    return [e["id"] for e in common.manifest()["tasks"] if e["split"] == "heldout"]


def _private(case_id):
    """(meta, verifier text, bundle path), hash-checked against the manifest. Never pass these to a candidate."""
    e = _entry(case_id)
    if e["split"] != "heldout" or e.get("type") != "scripted":
        raise Refused("%s is not a held-out scripted case" % case_id)
    d = common.HELDOUT / case_id
    data = {}
    for f in FILES:
        b = (d / f).read_bytes()
        if sha256(b) != e["files"][f]:
            raise Refused("%s/%s does not match the corpus manifest" % (case_id, f))
        data[f] = b
    meta = json.loads(data["task.json"])
    if meta.get("version") != 2 or meta.get("id") != case_id:
        raise Refused("%s: unsupported task.json" % case_id)
    return meta, data["verify.sh"].decode(), d / "reference.bundle"


def _sha_after(text, word):
    m = re.search(word + r"\D{0,12}(" + SHA.pattern + ")", text)
    if not m:
        raise Refused("task.json does not name the %s commit" % word)
    return m.group(1)


class _Case:
    """A scratch bare repository borrowing the local clone's objects, holding the reference bundle."""

    def __init__(self, case_id):
        self.meta, self.verifier, bundle = _private(case_id)
        self.ref = _sha_after(self.meta["reference"], "commit")
        src = PROJECTS / self.meta["repo"].split("/")[-1]
        objects = Path(git(src, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()) / "objects"
        self.repo = scratch("qual-case-")
        try:
            git(self.repo, "init", "-q", "--bare")
            (self.repo / "objects/info/alternates").write_text("%s\n" % objects)
            git(self.repo, "fetch", "-q", "--no-tags", str(bundle), "+refs/*:refs/reference/*")
            if self.ref not in git(self.repo, "for-each-ref", "--format=%(objectname)", "refs/reference/"):
                raise Refused("reference.bundle does not hold the stated reference commit")
            self.ours, self.theirs = git(self.repo, "rev-parse", self.ref + "^1", self.ref + "^2").split()
            if self.theirs != _sha_after(self.meta["task"], "head"):
                raise Refused("reference does not merge the stated head")
            git(self.repo, "merge-base", "--is-ancestor", self.meta["base"], self.ours)
            p = subprocess.run(["git", "-C", str(self.repo), "merge-tree", "--write-tree", "--name-only",
                                self.ours, self.theirs], capture_output=True, text=True, check=False)
            lines = p.stdout.split("\n")
            if p.returncode != 1 or "" not in lines:
                raise Refused("expected a conflicted merge")
            self.start, self.conflicted = lines[0], lines[1:lines.index("")]
        except BaseException:
            self.close()
            raise

    def close(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def task(case_id):
    """Candidate-facing view of a held-out case: public fields only."""
    with _Case(case_id) as c:
        return {"id": case_id, "type": "scripted", "split": "heldout", "kind": "merge", "failure_mode": "heldout",
                "repo": c.meta["repo"].split("/")[-1], "statement": c.meta["task"], "editable": list(c.conflicted)}


def prepare(case_id, dest):
    """Write the conflicted start tree (what the candidate starts from) into ``dest``."""
    with _Case(case_id) as c:
        materialize(c.repo, c.start, dest)


def control_tree(case_id, which, dest):
    """Controls only: 'reference', 'ours' (take-ours: the unmodified stack) or 'theirs'. Never a candidate input."""
    if not str(Path(dest).resolve()).startswith(HIDDEN):
        raise Refused("held-out trees may only be written where the sandbox hides them")
    with _Case(case_id) as c:
        materialize(c.repo, {"reference": c.ref, "ours": c.ours, "theirs": c.theirs}[which], dest)


def assert_public(case_id, text):
    """Refuse a candidate-facing text that carries the reference commit or any verifier check."""
    meta, verifier, _ = _private(case_id)
    secrets = [_sha_after(meta["reference"], "commit"), "reference.bundle"]
    secrets += [line.strip() for line in verifier.splitlines() if line.strip().startswith("chk ")]
    if any(s in text for s in secrets):
        raise Refused("candidate text would expose held-out material for %s" % case_id)


def verify(case_id, work):
    """Run the case's verifier over ``work`` in the sandbox. Returns (passed, checks passed, checks failed, output)."""
    _, verifier, _ = _private(case_id)
    code, out = sandbox_run(work, ["bash", "-c", verifier, "verify.sh", str(work)])
    ok, bad = out.count("PASS "), out.count("FAIL ")
    return code == 0 and bad == 0 and ok > 0, ok, bad, out


def controls(case_id):
    """Reference must pass; take-ours, take-theirs and the unresolved start (an empty answer) must fail."""
    res = {}
    for name in ("reference", "ours", "theirs", "empty"):
        w = scratch()
        try:
            prepare(case_id, w) if name == "empty" else control_tree(case_id, name, w)
            res[name] = verify(case_id, w)[:3]
        finally:
            shutil.rmtree(w, ignore_errors=True)
    return res


def build_manifest():
    entries = [{"id": t["id"], "split": "visible", "source": "mined", "failure_mode": t["failure_mode"],
                "sha256": record_hash(t)} for t in load_tasks(verify=False)]
    for d in sorted(p for p in common.HELDOUT.iterdir() if (p / "task.json").is_file()):
        entries.append({"id": d.name, "split": "heldout", "source": "staged", "type": "scripted",
                        "files": {f: sha256((d / f).read_bytes()) for f in FILES}})
    return {"corpus": "corpus-v1", "version": 1, "splits": {
        "visible": "mined from repository history; the fix is public to anyone with the history; may train",
        "heldout": "evaluation only; reference and verifier never shown to a candidate; never train"},
        "tasks": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args(argv)
    if a.write_manifest:
        common.MANIFEST.write_text(json.dumps(build_manifest(), indent=1) + "\n")
        return 0
    bad = 0
    for case_id in heldout_ids():
        res = controls(case_id)
        right = res["reference"][0] and not any(res[k][0] for k in ("ours", "theirs", "empty"))
        bad += not right
        print(case_id, "controls", "OK" if right else "WRONG",
              {k: "%s %d/%d" % ("pass" if v[0] else "fail", v[1], v[1] + v[2]) for k, v in res.items()})
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
