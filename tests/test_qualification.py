import json
import shutil
import unittest

from qualification import common, tasks as T

TASKS = common.load_tasks() if (common.CORPUS / "tasks.json").exists() else []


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


if __name__ == "__main__":
    unittest.main()
