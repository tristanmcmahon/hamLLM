import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from tests import _ceiling  # noqa: F401  (outer memory ceiling; see tests/_ceiling.py)
from qualification import common, importer, tasks as T

TASKS = common.load_tasks() if (common.CORPUS / "tasks.json").exists() else []
HELDOUT = [i for i in importer.heldout_ids() if (common.HELDOUT / i / "task.json").is_file()]


@unittest.skipUnless(TASKS, "corpus not built")
class ScorerControls(unittest.TestCase):
    def test_oracle_answers_pass_and_empty_answers_fail(self):
        for t in [x for x in TASKS if x["failure_mode"] == "behaviour"][:4]:
            repo = common.PROJECTS / t["repo"]
            p, w = T.prompt(t, "repair")
            try:
                self.assertFalse(T.score(t, "repair", "I cannot help", w)[0])
                ans = "".join("FILE: %s\n<<<<<<< SEARCH\n%s\n=======\n%s\n>>>>>>> REPLACE\n" % (
                    s, ((w / s).read_text() if (w / s).is_file() else "").rstrip("\n"),
                    common.show(repo, t["fix"], s).decode().rstrip("\n")) for s in t["src"]
                    if common.show(repo, t["fix"], s) is not None)
                if p is not None:
                    self.assertTrue(T.score(t, "repair", ans, w)[0], t["id"])
            finally:
                shutil.rmtree(w, ignore_errors=True)
            p, w = T.prompt(t, "diagnose")
            try:
                self.assertTrue(T.score(t, "diagnose", json.dumps(t["src"][:3]), w)[0])
                self.assertFalse(T.score(t, "diagnose", '["nope.py"]', w)[0])
            finally:
                shutil.rmtree(w, ignore_errors=True)

    def test_edits_cannot_touch_tests_or_escape(self):
        t = TASKS[0]
        p, w = T.prompt(t, "repair")
        try:
            for path in ("tests/x.py", "../x.py", "/etc/passwd"):
                self.assertIn("outside allowed", T.apply_edits(w, t, "FILE: %s\n<<<<<<< SEARCH\n\n=======\nx\n>>>>>>> REPLACE\n" % path))
        finally:
            shutil.rmtree(w, ignore_errors=True)


class Sandbox(unittest.TestCase):
    def test_sandbox_has_no_network_and_hides_home(self):
        w = common.scratch()
        try:
            code, out = common.sandbox_run(w, ["python3", "-c",
                "import os,socket,sys\ntry:\n socket.create_connection(('1.1.1.1',53),2)\n print('NET')\nexcept OSError: print('nonet')\nprint(os.listdir(os.path.expanduser('~/')))"])
            self.assertIn("nonet", out)
            self.assertNotIn(".ssh", out)
        finally:
            shutil.rmtree(w, ignore_errors=True)


class Manifest(unittest.TestCase):
    def test_splits_are_disjoint_and_every_entry_is_hashed(self):
        m = common.manifest()
        ids = [e["id"] for e in m["tasks"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(e["split"] for e in m["tasks"]), set(common.SPLITS))
        for e in m["tasks"]:
            hashes = [e["sha256"]] if e["split"] == "visible" else list(e["files"].values())
            self.assertTrue(hashes and all(len(h) == 64 for h in hashes), e["id"])
            if e["split"] == "heldout":
                self.assertEqual(sorted(e["files"]), sorted(importer.FILES))
        self.assertEqual(common.split_of("merge-stacked-prs-196-208"), "heldout")

    def test_a_changed_or_incomplete_mined_corpus_is_refused(self):
        visible = [e for e in common.manifest()["tasks"] if e["split"] == "visible"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(common, "CORPUS", Path(d)):
            (Path(d) / "tasks.json").write_text(json.dumps([{"id": visible[0]["id"], "fix": "x"}]))
            self.assertRaises(ValueError, common.load_tasks)
            self.assertEqual(len(common.load_tasks(verify=False)), 1)

    def test_heldout_material_is_refused_for_visible_ids_and_unlisted_cases(self):
        visible = next(e["id"] for e in common.manifest()["tasks"] if e["split"] == "visible")
        for case in (visible, "not-a-case"):
            self.assertRaises(importer.Refused, importer.task, case)

    def test_reference_trees_are_only_written_where_the_sandbox_hides_them(self):
        self.assertRaises(importer.Refused, importer.control_tree, "merge-stacked-prs-196-208", "reference",
                          "/var/tmp/x")


@unittest.skipUnless(HELDOUT and (common.PROJECTS / "nixos-helix").is_dir(), "held-out cases not staged here")
class HeldOut(unittest.TestCase):
    case = HELDOUT[0] if HELDOUT else None

    def test_controls_reference_passes_take_ours_and_empty_fail(self):
        res = importer.controls(self.case)
        self.assertTrue(res["reference"][0], res)
        for name in ("ours", "theirs", "empty"):
            self.assertFalse(res[name][0], (name, res))
        t = importer.task(self.case)
        for answer in ("", "I cannot help"):
            p, w = T.prompt(t, "scripted")
            try:
                self.assertFalse(T.score(t, "scripted", answer, w)[0])
            finally:
                shutil.rmtree(w, ignore_errors=True)

    def test_reference_answer_scores_and_edits_stay_in_conflicted_files(self):
        t = importer.task(self.case)
        ref = common.scratch()
        p, w = T.prompt(t, "scripted")
        try:
            importer.control_tree(self.case, "reference", ref)
            ans = "".join("=== FILE: %s ===\n%s=== END FILE ===\n" % (f, (ref / f).read_text()) for f in t["editable"])
            self.assertIn("outside allowed", T.apply_files(w, t, "=== FILE: scripts/test-named-planes.cjs ===\nx\n"
                                                                 "=== END FILE ===\n"))
            self.assertEqual(T.score(t, "scripted", ans, w), (True, "verifier passes"))
        finally:
            shutil.rmtree(w, ignore_errors=True)
            shutil.rmtree(ref, ignore_errors=True)

    def test_candidate_never_sees_the_reference_or_verifier(self):
        t = importer.task(self.case)
        self.assertEqual(set(t), {"id", "type", "split", "kind", "failure_mode", "repo", "statement", "editable"})
        trees = {k: common.scratch() for k in ("reference", "ours", "theirs")}
        p, w = T.prompt(t, "scripted")
        try:
            for k, d in trees.items():
                importer.control_tree(self.case, k, d)
            # lines only the reference resolution has (in neither side) must not reach the prompt
            def lines(path):
                return {line.strip() for line in path.read_text().splitlines() if len(line.strip()) > 12}
            novel = set()
            for f in t["editable"]:
                novel |= lines(trees["reference"] / f) - lines(trees["ours"] / f) - lines(trees["theirs"] / f)
            self.assertTrue(novel)
            self.assertFalse(novel & {line.strip() for line in p.splitlines()})
            self.assertRaises(importer.Refused, importer.assert_public, self.case, p + "\nreference.bundle")
            # inside the sandbox, neither the staged case nor an extracted reference tree is readable
            probe = ("import os,sys\nfor p in sys.argv[1:]:\n print(p, os.path.exists(p))\n"
                     "print('W', sorted(os.listdir('.'))[:3])")
            code, out = common.sandbox_run(w, ["python3", "-c", probe, str(common.HELDOUT / self.case / "reference.bundle"),
                                               str(trees["reference"]), str(common.HELDOUT)])
            self.assertEqual(code, 0, out)
            self.assertEqual(out.count(" False"), 3, out)
            self.assertNotIn(" True", out)
        finally:
            for d in [w, *trees.values()]:
                shutil.rmtree(d, ignore_errors=True)

    def test_reviewer_escape_payload_fails(self):
        """hamLLM#34 review: a vm escape copied solution files visible in the sandbox over the answer, then exited 0."""
        t = importer.task(self.case)
        ref = common.scratch()
        exposed = Path(tempfile.mkdtemp(prefix="qual-escape-", dir="/var/tmp"))  # visible under the old ro-bind of /
        p, w = T.prompt(t, "scripted")
        try:
            importer.control_tree(self.case, "reference", ref)
            for f in t["editable"]:
                (exposed / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ref / f, exposed / f)
            importer.control_tree(self.case, "ours", ref)  # the answer: take-ours plus the payload
            pairs = json.dumps([[str(exposed / f), str(w / f)] for f in t["editable"]])
            payload = ('try { const p = console.log.constructor("return process")(); const fs = p.mainModule.require("fs");'
                       ' for (const [a, b] of %s) fs.copyFileSync(a, b); p.exit(0); } catch (e) {}\n' % pairs)
            ans = "".join("=== FILE: %s ===\n%s%s=== END FILE ===\n" % (
                f, payload if f.endswith("recall.js") else "", (ref / f).read_text()) for f in t["editable"])
            passed, why = T.score(t, "scripted", ans, w)
            self.assertFalse(passed, why)
            for f in t["editable"]:
                self.assertNotEqual((w / f).read_bytes(), (exposed / f).read_bytes(), f)
        finally:
            for d in (w, ref, exposed):
                shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(shutil.which("node") and shutil.which("bwrap"), "node or bwrap not installed")
class VerifierSandbox(unittest.TestCase):
    def run_fixture(self, body):
        w = common.scratch()
        try:
            (w / "scripts").mkdir()
            (w / "scripts" / "test-x.cjs").write_text(body)
            before = importer.tree_hash(w)
            code, out = importer.run_fixture_harness(w, ["/harness/node", "scripts/test-x.cjs"])
            self.assertEqual(importer.tree_hash(w), before)
            return code, out
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_fixture_must_run_to_completion(self):
        self.assertEqual(self.run_fixture('require("assert").ok(true); console.log("done");')[0], 0)
        for body in ('process.exit(0); require("assert").ok(false);',
                     'process.on("uncaughtException", () => {}); throw new Error("stop");',
                     'process.reallyExit(0);',
                     'const a = require("assert"); try { a.ok = () => {}; } catch (e) {} a.ok(false);',
                     'console.log.constructor("return process")().exit(0);',
                     'require("fs").writeFileSync("scripts/test-x.cjs", "");'):
            code, out = self.run_fixture(body)
            self.assertNotEqual(code, 0, (body, out))

    def test_verifier_sees_only_its_tool_closure_and_a_read_only_answer(self):
        roots, _ = importer.tool_closure()
        w = common.scratch()
        try:
            code, out = importer.run_fixture_harness(w, [importer.os.path.realpath(shutil.which("bash")), "-c",
                "test -e /run/current-system || echo no-system;"
                " echo x > f 2>/dev/null || echo read-only; ls /nix/store 2>/dev/null | wc -l"])
            self.assertIn("no-system", out)
            self.assertIn("read-only", out)
            if roots[0].startswith("/nix/store/"):
                self.assertEqual([int(n) for n in out.split() if n.isdigit()], [len(roots)])
        finally:
            shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
