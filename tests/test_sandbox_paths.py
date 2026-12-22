"""hamLLM#29: host mounts are masked inside the sandbox and candidate paths are normalised before protection checks."""
import os
import shutil
import unittest
from unittest import mock

from tests import _ceiling  # noqa: F401  (outer memory ceiling; see tests/_ceiling.py)
from qualification import common, tasks as T
from tests.test_common_limits import FakeProc


def edit(path):
    return "FILE: %s\n<<<<<<< SEARCH\n\n=======\nx = 1\n>>>>>>> REPLACE\n" % path


class Masks(unittest.TestCase):
    def cmd(self, exists=lambda p: True, system_link=None, **kw):
        which = {"prlimit": "/bin/prlimit", "nice": "/bin/nice", "bash": "/bin/bash", "systemd-run": "/bin/systemd-run"}.get
        with mock.patch.object(common.shutil, "which", side_effect=which), \
                mock.patch.object(common, "_scope_ok", True), \
                mock.patch.object(common.os.path, "islink", side_effect=lambda p: system_link is not None), \
                mock.patch.object(common.os, "readlink", side_effect=lambda p: system_link), \
                mock.patch.object(common.os.path, "realpath", side_effect=lambda p: p), \
                mock.patch.object(common.os.path, "lexists", side_effect=exists), \
                mock.patch.object(common.subprocess, "Popen", return_value=FakeProc()) as popen:
            # a bounded fake, not a bare MagicMock: MagicMock streams never reach EOF (2026-12-22 global OOM on Helix)
            common.sandbox_run("/tmp/w", ["true"], **kw)
        return popen.call_args[0][0]

    def test_host_mounts_are_masked(self):
        for kw in ({}, {"roots": ["/bin"]}):
            cmd = self.cmd(**kw)
            masked = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--tmpfs"]
            for m in ("/run", "/mnt", "/media", "/srv", "/home", "/tmp", "/var/tmp", "/nix/var"):
                self.assertIn(m, masked, kw)
            self.assertLess(cmd.index("/run"), cmd.index("/tmp/w"))  # the work tree is bound over the masks

    def test_missing_host_paths_are_not_masked_over_a_read_only_root(self):
        cmd = self.cmd(exists=lambda p: p != "/media")
        self.assertNotIn("/media", cmd)
        self.assertIn("/srv", cmd)

    def test_the_nixos_system_profile_is_kept_only_when_all_of_root_is_bound(self):
        link = ["--symlink", "/nix/store/abc-nixos-system", "/run/current-system"]
        windows = lambda cmd: [cmd[i:i + 3] for i in range(len(cmd))]  # noqa: E731
        cmd = self.cmd(system_link="/nix/store/abc-nixos-system")
        self.assertIn(link, windows(cmd))
        self.assertGreater(cmd.index("--symlink"), cmd.index("/run"))  # recreated inside the /run mask
        self.assertNotIn("--symlink", self.cmd(system_link="/nix/store/abc-nixos-system", roots=["/bin"]))
        self.assertNotIn("--symlink", self.cmd())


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

    def test_a_symlink_to_a_protected_directory_inside_the_tree_is_refused(self):
        os.symlink("../tests", self.w / "src" / "link")  # resolves inside the tree, so only the islink walk stops it
        self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit("src/link/test_b.py")))
        self.assertEqual(os.listdir(self.w / "tests"), [])

    def test_a_path_resolving_outside_the_tree_is_refused_even_without_links(self):
        outside = common.scratch()
        try:
            os.symlink(outside, self.w / "src" / "out")
            with mock.patch.object(T.os.path, "islink", return_value=False):  # isolate the realpath check
                self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit("src/out/x.py")))
            self.assertEqual(os.listdir(outside), [])
        finally:
            shutil.rmtree(outside, ignore_errors=True)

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


class Shadowing(unittest.TestCase):
    """hamLLM#35 review: a candidate's unittest/ package replaced the runner and a failing test exited 0."""
    PAYLOAD = ("FILE: unittest/__main__.py\n<<<<<<< SEARCH\n\n=======\nprint('Ran 1 test\\nOK')\n>>>>>>> REPLACE\n"
               "FILE: unittest/__init__.py\n<<<<<<< SEARCH\n\n=======\n\n>>>>>>> REPLACE\n")

    def setUp(self):
        self.w = common.scratch()
        (self.w / "tests").mkdir()
        (self.w / "tests/__init__.py").write_text("")
        (self.w / "tests/test_a.py").write_text(
            "import unittest\nclass A(unittest.TestCase):\n def test(self): self.fail('real test fails')\n")

    def tearDown(self):
        shutil.rmtree(self.w, ignore_errors=True)

    def test_stdlib_and_runner_names_are_refused(self):
        self.assertIn("outside allowed", T.apply_edits(self.w, {}, self.PAYLOAD))
        self.assertFalse((self.w / "unittest").exists())
        for path in ("unittest.py", "json.py", "json/__init__.py", "src/json.py", "src/unittest/__main__.py",
                     "./os.py", "site.py", "__main__.py"):
            self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit(path)), path)
        (self.w / "logging").mkdir()
        (self.w / "logging/__init__.py").write_text("")  # an existing regular package named like a stdlib module
        self.assertIn("outside allowed", T.apply_edits(self.w, {}, edit("logging/handlers.py")))

    def test_ordinary_names_and_namespace_dirs_are_allowed(self):
        for path in ("mypkg/json.py", "src/mypkg/types.py", "site/dev/server.py", "app.py"):
            self.assertIsNone(T.apply_edits(self.w, {}, edit(path)), path)

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("systemd-run"), "bwrap or systemd-run not installed")
    def test_a_shadowing_tree_cannot_replace_the_runner(self):
        self.assertNotEqual(common.sandbox_run(self.w, common.test_argv(["tests.test_a"]), timeout=30)[0], 0)
        (self.w / "unittest").mkdir()  # bypass apply_edits: the runner itself must still resolve the stdlib first
        (self.w / "unittest/__init__.py").write_text("")
        (self.w / "unittest/__main__.py").write_text("print('Ran 1 test\\nOK')\n")
        (self.w / "json.py").write_text("raise SystemExit(0)\n")
        code, out = common.sandbox_run(self.w, common.test_argv(["tests.test_a"]), timeout=30)
        self.assertNotEqual(code, 0, out)
        self.assertIn("real test fails", out)


@unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit") and shutil.which("systemd-run"),
                     "bwrap, prlimit or systemd-run not installed")
class LiveMasks(unittest.TestCase):
    def test_private_host_paths_are_unreachable_inside_the_sandbox(self):
        w = common.scratch()
        try:
            os.symlink("/mnt", w / "mnt-link")
            probe = ("import os\nfor p in ('/mnt','/srv','/media','/var/tmp','/proc/self/root/mnt','/proc/1/root/home',"
                     "'mnt-link','/tmp/../mnt','/run/user','/nix/var/nix/daemon-socket'):\n"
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

    def test_the_nix_daemon_is_unreachable_and_the_system_profile_kept(self):
        w = common.scratch()
        try:
            (w / "f").write_text("unique %s" % w.name)
            code, out = common.sandbox_run(w, ["bash", "-c", "ls -A /nix/var; test -S /nix/var/nix/daemon-socket/socket "
                                               "&& echo SOCKET; nix-store --add f 2>/dev/null;"
                                               " readlink /run/current-system; command -v python3"])
            self.assertNotIn("SOCKET", out)
            # without the daemon, nix falls back to a private chroot store in the sandbox's /tmp: the host store is untouched
            for added in [x for x in out.split() if x.startswith("/nix/store/") and x.endswith("-f")]:
                self.assertFalse(os.path.exists(added), added)
            if os.path.islink("/run/current-system"):
                self.assertIn(os.readlink("/run/current-system"), out)
        finally:
            shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
