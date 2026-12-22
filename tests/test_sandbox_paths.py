"""hamLLM#29: host mounts are masked inside the sandbox and candidate paths are normalised before protection checks."""
import os
import shutil
import unittest
from unittest import mock

from tests import _ceiling  # noqa: F401  (outer memory ceiling; see tests/_ceiling.py)
from qualification import common, tasks as T


def edit(path):
    return "FILE: %s\n<<<<<<< SEARCH\n\n=======\nx = 1\n>>>>>>> REPLACE\n" % path


class Masks(unittest.TestCase):
    def cmd(self, exists=lambda p: True, **kw):
        which = {"prlimit": "/bin/prlimit", "nice": "/bin/nice", "bash": "/bin/bash"}.get
        with mock.patch.object(common.shutil, "which", side_effect=which), \
                mock.patch.object(common.os.path, "realpath", side_effect=lambda p: p), \
                mock.patch.object(common.os.path, "lexists", side_effect=exists), \
                mock.patch.object(common.subprocess, "Popen") as popen:
            popen.return_value.wait.return_value = 0
            popen.return_value.stdout.read.return_value = b""
            popen.return_value.stderr.read.return_value = b""
            common.sandbox_run("/tmp/w", ["true"], **kw)
        return popen.call_args[0][0]

    def test_host_mounts_are_masked(self):
        for kw in ({}, {"roots": ["/bin"]}):
            cmd = self.cmd(**kw)
            masked = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--tmpfs"]
            for m in ("/run", "/mnt", "/media", "/srv", "/home", "/tmp"):
                self.assertIn(m, masked, kw)
            self.assertLess(cmd.index("/run"), cmd.index("/tmp/w"))  # the work tree is bound over the masks

    def test_missing_host_paths_are_not_masked_over_a_read_only_root(self):
        cmd = self.cmd(exists=lambda p: p != "/media")
        self.assertNotIn("/media", cmd)
        self.assertIn("/srv", cmd)


class Paths(unittest.TestCase):
    def setUp(self):
        self.w = common.scratch()
        (self.w / "src").mkdir()
        (self.w / "tests").mkdir()

    def tearDown(self):
        shutil.rmtree(self.w, ignore_errors=True)

    def test_normalise(self):
        self.assertEqual(T.normalise("./tests/x.py"), "tests/x.py")
        self.assertEqual(T.normalise("tests//x.py"), "tests/x.py")
        self.assertEqual(T.normalise(" `src/./mod.py` "), "src/mod.py")
        for bad in ("", ".", "./", "/etc/passwd", "../x.py", "src/../../x.py", "src/../tests/x.py", "a\0b"):
            self.assertIsNone(T.normalise(bad), bad)

    def test_protected_paths_are_rejected_in_any_spelling(self):
        for path in ("./tests/test_a.py", "tests//test_a.py", "tests/test_a.py", ".//tests/./test_a.py",
                     "src/conftest.py", "conftest.py", "sitecustomize.py", "src/pkg/sitecustomize.py",
                     "usercustomize.py", "tests", "/proc/self/root/etc/passwd", "../x.py"):
            self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit(path)), path)
        self.assertEqual(sorted(p.name for p in self.w.rglob("*") if p.is_file()), [])

    def test_ordinary_source_is_accepted(self):
        self.assertIsNone(T.apply_edits(self.w, {}, edit("src/mod.py")))
        self.assertIsNone(T.apply_edits(self.w, {}, edit("./src//other.py")))
        self.assertEqual((self.w / "src/mod.py").read_text(), "x = 1\n")
        self.assertTrue((self.w / "src/other.py").is_file())

    def test_a_rejected_edit_writes_nothing(self):
        self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit("src/ok.py") + edit("tests/x.py")))
        self.assertFalse((self.w / "src/ok.py").exists())

    def test_symlinks_in_the_tree_are_not_followed(self):
        outside = common.scratch()
        try:
            os.symlink(outside, self.w / "src" / "link")
            os.symlink("/proc/self/root/etc", self.w / "etc")
            for path in ("src/link/x.py", "etc/x.py"):
                self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit(path)), path)
            self.assertEqual(os.listdir(outside), [])
            t = {"editable": ["src/link/x.py"]}
            self.assertIn("outside allowed", T.apply_files(self.w, t, "=== FILE: src/link/x.py ===\nx\n=== END FILE ===\n"))
        finally:
            shutil.rmtree(outside, ignore_errors=True)

    def test_scripted_paths_are_normalised_against_the_editable_list(self):
        t = {"editable": ["src/a.js"]}
        self.assertIsNone(T.apply_files(self.w, t, "=== FILE: ./src//a.js ===\nok\n=== END FILE ===\n"))
        self.assertEqual((self.w / "src/a.js").read_text(), "ok\n")
        self.assertIn("outside allowed", T.apply_files(self.w, t, "=== FILE: src/b.js ===\nx\n=== END FILE ===\n"))


@unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit"), "bwrap or prlimit not installed")
class LiveMasks(unittest.TestCase):
    def test_private_host_paths_are_unreachable_inside_the_sandbox(self):
        w = common.scratch()
        try:
            os.symlink("/mnt", w / "mnt-link")
            probe = ("import os\nfor p in ('/mnt','/srv','/media','/var/tmp','/proc/self/root/mnt','/proc/1/root/home',"
                     "'mnt-link','/tmp/../mnt','/run/user'):\n"
                     " print(p, sorted(os.listdir(p)) if os.path.isdir(p) else 'absent')\n"
                     "print('run', sorted(os.listdir('/run')))\n")
            code, out = common.sandbox_run(w, ["python3", "-c", probe])
            self.assertEqual(code, 0, out)
            for line in out.splitlines():
                name, rest = line.split(" ", 1)
                if name == "run":
                    self.assertIn(rest, ("[]", "['current-system']"), out)
                else:
                    self.assertIn(rest, ("[]", "absent"), line)
        finally:
            shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
