"""Held-out evaluation cases: import staged cases as scripted-verifier tasks (corpus-v1 increment 1).

A staged case is a directory under ``common.HELDOUT`` holding ``task.json`` (version 2), ``verify.sh`` and
``reference.bundle``. Nothing is copied into the repository or into the state tree: the committed manifest records
the sha256 of each file, plus the public commits the start tree is built from, and the case is read in place,
read-only, and refused if anything differs.

Candidates see only ``task()``: the statement and the conflicted start tree, built from the pinned public commits
without touching the reference bundle. The bundle is fetched only on the control path (``control_tree``) and when
the owner rewrites the manifest, always into scratch space the sandbox hides. The verifier runs after the answer is
fixed, in a sandbox that binds only the verifier's tool closure (not all of /), with the answer tree read-only and
hashed before and after; node fixtures must run to completion (see ``HARNESS_FIXTURE``).

    python3 -m qualification.importer                   # check staged cases against the manifest, run controls
    python3 -m qualification.importer --write-manifest  # rewrite the committed manifest (owner-reviewed change)
"""
from __future__ import annotations

import argparse
import json
import os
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
VERIFY_TOOLS = ("bash", "grep", "node", "od", "tr", "cat")
DONE = "HARNESS-FIXTURE-COMPLETE"

# Runs a node fixture as a module of this harness: the nonce is read (and its descriptor closed) before any fixture
# or candidate code runs, and printed only after the fixture's last statement returns. An early process.exit, a
# swallowed exception or a crash leaves no marker. The assert module is frozen so candidate code cannot stub it, and
# every function's inherited `constructor` throws, which closes the known vm escape `f.constructor("return process")()`
# (candidate code reaches outer-realm functions through the objects a fixture passes into its context). The global
# `Function` still works for fixtures' own code (test-activity-lamps compiles a non-editable module with it).
HARNESS_FIXTURE = """"use strict";
const fs = require("fs"), path = require("path");
const nonce = fs.readFileSync(3, "utf8").trim();
fs.closeSync(3);
for (const m of ["assert", "assert/strict"]) Object.freeze(require(m));
const blocked = function () { throw new EvalError("string code generation is closed to candidate code"); };
for (const f of [function () {}, async function () {}, function* () {}, async function* () {}]) {
  Object.defineProperty(Object.getPrototypeOf(f), "constructor", {value: blocked, writable: false, configurable: false});
}
require(path.resolve(process.argv[2]));
fs.writeSync(1, "\\n%s " + nonce + "\\n");
""" % DONE

# `node` as the verifier sees it: a fixture passes only with exit 0 AND the nonce marker printed after its last statement.
NODE_SHIM = """#!%(bash)s
if [ "$#" -eq 1 ] && [[ "$1" == scripts/test-*.cjs ]]; then
  nonce=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \\n')
  out=$(%(node)s /harness/fixture.cjs "$1" 2>&1 3<<<"$nonce"); code=$?
  printf '%%s\\n' "${out//%(done)s $nonce/}"
  if [ "$code" -eq 0 ] && [[ "$out" == *"%(done)s $nonce"* ]]; then exit 0; fi
  echo "fixture $1 did not run to completion (exit $code)" >&2
  exit 1
fi
exec %(node)s "$@"
"""


class Refused(Exception):
    """The harness will not do this: it would expose or rely on unverified held-out material."""


def _entry(case_id):
    for e in common.manifest()["tasks"]:
        if e["id"] == case_id:
            return e
    raise Refused("%s is not in the corpus manifest" % case_id)


def heldout_ids():
    return [e["id"] for e in common.manifest()["tasks"] if e["split"] == "heldout"]


def _read_case(case_id, hashes):
    d = common.HELDOUT / case_id
    data = {f: (d / f).read_bytes() for f in FILES}
    if hashes is not None and any(sha256(data[f]) != hashes[f] for f in FILES):
        raise Refused("%s does not match the corpus manifest" % case_id)
    meta = json.loads(data["task.json"])
    if meta.get("version") != 2 or meta.get("id") != case_id:
        raise Refused("%s: unsupported task.json" % case_id)
    return meta, data["verify.sh"].decode(), d / "reference.bundle"


def _private(case_id):
    """(meta, verifier text, bundle path, manifest entry), hash-checked. Never pass these to a candidate."""
    e = _entry(case_id)
    if e["split"] != "heldout" or e.get("type") != "scripted":
        raise Refused("%s is not a held-out scripted case" % case_id)
    return (*_read_case(case_id, e["files"]), e)


def _sha_after(text, word):
    m = re.search(word + r"\D{0,12}(" + SHA.pattern + ")", text)
    if not m:
        raise Refused("task.json does not name the %s commit" % word)
    return m.group(1)


def _hidden_scratch(prefix):
    d = scratch(prefix)
    if not str(d.resolve()).startswith(HIDDEN):
        shutil.rmtree(d, ignore_errors=True)
        raise Refused("held-out material may only be written where the sandbox hides it (QUAL_TMP under /tmp or /home)")
    return d


class _Repo:
    """A scratch bare repository borrowing the local clone's objects (git alternates; nothing is written to it)."""

    def __init__(self, meta):
        src = PROJECTS / meta["repo"].split("/")[-1]
        objects = Path(git(src, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()) / "objects"
        self.path = _hidden_scratch("qual-case-")
        git(self.path, "init", "-q", "--bare")
        (self.path / "objects/info/alternates").write_text("%s\n" % objects)

    def merge_tree(self, ours, theirs):
        p = subprocess.run(["git", "-C", str(self.path), "merge-tree", "--write-tree", "--name-only", ours, theirs],
                           capture_output=True, text=True, check=False)
        lines = p.stdout.split("\n")
        if p.returncode != 1 or "" not in lines:
            raise Refused("expected a conflicted merge")
        return lines[0], lines[1:lines.index("")]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)


def _derive(repo, meta, bundle):
    """Control path only: fetch the reference bundle and derive the start commits from the reference's parents."""
    ref = _sha_after(meta["reference"], "commit")
    git(repo.path, "fetch", "-q", "--no-tags", str(bundle), "+refs/*:refs/reference/*")
    if ref not in git(repo.path, "for-each-ref", "--format=%(objectname)", "refs/reference/"):
        raise Refused("reference.bundle does not hold the stated reference commit")
    ours, theirs = git(repo.path, "rev-parse", ref + "^1", ref + "^2").split()
    if theirs != _sha_after(meta["task"], "head"):
        raise Refused("reference does not merge the stated head")
    git(repo.path, "merge-base", "--is-ancestor", meta["base"], ours)
    tree, editable = repo.merge_tree(ours, theirs)
    return ref, {"ours": ours, "theirs": theirs, "tree": tree, "editable": editable}


def task(case_id):
    """Candidate-facing view of a held-out case: public fields only. Does not read the reference bundle."""
    meta, _, _, e = _private(case_id)
    return {"id": case_id, "type": "scripted", "split": "heldout", "kind": "merge", "failure_mode": "heldout",
            "repo": meta["repo"].split("/")[-1], "statement": meta["task"], "editable": list(e["start"]["editable"])}


def prepare(case_id, dest):
    """Write the conflicted start tree (what the candidate starts from) into ``dest``, from the pinned commits."""
    meta, _, _, e = _private(case_id)
    s = e["start"]
    with _Repo(meta) as repo:
        if repo.merge_tree(s["ours"], s["theirs"]) != (s["tree"], s["editable"]):
            raise Refused("%s: the start tree differs from the manifest" % case_id)
        materialize(repo.path, s["tree"], dest)


def control_tree(case_id, which, dest):
    """Controls only: 'reference', 'ours' (take-ours: the unmodified stack) or 'theirs'. Never a candidate input."""
    if not str(Path(dest).resolve()).startswith(HIDDEN):
        raise Refused("held-out trees may only be written where the sandbox hides them")
    meta, _, bundle, e = _private(case_id)
    with _Repo(meta) as repo:
        ref, start = _derive(repo, meta, bundle)
        if start != e["start"]:
            raise Refused("%s: the reference's parents differ from the manifest's start commits" % case_id)
        materialize(repo.path, {"reference": ref, "ours": start["ours"], "theirs": start["theirs"]}[which], dest)


def assert_public(case_id, text):
    """Refuse a candidate-facing text that carries the reference commit or any verifier check."""
    meta, verifier, _, _ = _private(case_id)
    secrets = [_sha_after(meta["reference"], "commit"), "reference.bundle"]
    secrets += [line.strip() for line in verifier.splitlines() if line.strip().startswith("chk ")]
    if any(s in text for s in secrets):
        raise Refused("candidate text would expose held-out material for %s" % case_id)


def tool_closure(tools=VERIFY_TOOLS):
    """(read-only roots, PATH) holding just ``tools`` and what they load; never the whole store or /."""
    real = []
    for t in tools:
        w = shutil.which(t)
        if not w:
            raise Refused("verifier tool %s is not installed" % t)
        real.append(os.path.realpath(w))
    if all(r.startswith("/nix/store/") for r in real):
        tops = sorted({"/".join(r.split("/")[:4]) for r in real})
        roots = subprocess.run(["nix-store", "-qR", *tops], capture_output=True, text=True, check=True).stdout.split()
    else:
        roots = [d for d in ("/usr", "/bin", "/lib", "/lib64", "/sbin") if os.path.isdir(d)]
        roots += sorted({os.path.dirname(os.path.dirname(r)) for r in real  # e.g. a node under /opt
                         if not any(r.startswith(d + "/") for d in roots)})
    return roots, ":".join(dict.fromkeys(os.path.dirname(r) for r in real))


def tree_hash(root):
    h = []
    for p in sorted(Path(root).rglob("*")):
        rel = str(p.relative_to(root))
        h.append(rel + ("->" + os.readlink(p) if p.is_symlink() else ":" + sha256(p.read_bytes()) if p.is_file() else "/"))
    return sha256("\n".join(h))


def run_fixture_harness(work, argv):
    """Run argv in the verifier sandbox: tool closure only, ``work`` read-only, node behind the completion shim."""
    roots, path = tool_closure()
    h = _hidden_scratch("qual-harness-")
    try:
        (h / "fixture.cjs").write_text(HARNESS_FIXTURE)
        (h / "node").write_text(NODE_SHIM % {"bash": os.path.realpath(shutil.which("bash")),
                                             "node": os.path.realpath(shutil.which("node")), "done": DONE})
        (h / "node").chmod(0o755)
        return sandbox_run(work, argv, roots=roots, ro_work=True, extra=[(h, "/harness")], path="/harness:" + path)
    finally:
        shutil.rmtree(h, ignore_errors=True)


def verify(case_id, work):
    """Run the case's verifier over ``work``. Returns (passed, checks passed, checks failed, output).

    Fails if anything in ``work`` changes while the verifier runs (it is bound read-only as well)."""
    _, verifier, _, _ = _private(case_id)
    before = tree_hash(work)
    code, out = run_fixture_harness(work, [os.path.realpath(shutil.which("bash")), "-c", verifier, "verify.sh",
                                           str(work)])
    if tree_hash(work) != before:
        return False, 0, 1, out + "\nthe answer tree changed during verification"
    ok, bad = out.count("PASS "), out.count("FAIL ")
    return code == 0 and bad == 0 and ok > 0, ok, bad, out


def controls(case_id):
    """Reference must pass; take-ours, take-theirs and the unresolved start (an empty answer) must fail."""
    res = {}
    for name in ("reference", "ours", "theirs", "empty"):
        w = _hidden_scratch("qual-")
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
        meta, _, bundle = _read_case(d.name, None)
        with _Repo(meta) as repo:
            start = _derive(repo, meta, bundle)[1]
        entries.append({"id": d.name, "split": "heldout", "source": "staged", "type": "scripted",
                        "files": {f: sha256((d / f).read_bytes()) for f in FILES}, "start": start})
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
