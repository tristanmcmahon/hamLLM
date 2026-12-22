"""hamLLM#28: every sandbox_run process is resource-limited and its output is bounded (offline; no bwrap needed)."""
import io
import shutil
import subprocess
import unittest
from unittest import mock

from tests import _ceiling  # noqa: F401  (outer memory ceiling; see tests/_ceiling.py)
from qualification import common


class FakeProc:
    def __init__(self, stdout=b"", stderr=b"", code=0, hang=False):
        self.stdout, self.stderr, self.code, self.hang, self.killed = io.BytesIO(stdout), io.BytesIO(stderr), code, hang, False

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("bwrap", timeout)
        return -9 if self.killed else self.code

    def kill(self):
        self.killed = True


def which(name):
    return {"prlimit": "/bin/prlimit", "nice": "/bin/nice", "bash": "/bin/bash"}.get(name)


class Limits(unittest.TestCase):
    def run_sandbox(self, proc, timeout=30, **kw):
        with mock.patch.object(common.shutil, "which", side_effect=which), \
                mock.patch.object(common.os.path, "realpath", side_effect=lambda p: p), \
                mock.patch.object(common.subprocess, "Popen", return_value=proc) as popen:
            result = common.sandbox_run("/tmp/w", ["python3", "-c", "pass"], timeout, **kw)
        return result, popen.call_args[0][0]

    def test_bwrap_runs_under_the_exact_prlimit_prefix(self):
        _, cmd = self.run_sandbox(FakeProc(b"ok"), timeout=30)
        self.assertEqual(cmd[:10], ["/bin/prlimit", "--as=4294967296", "--cpu=40", "--nofile=1024",
                                    "--fsize=268435456", "--", "/bin/nice", "-n", "10", common.BWRAP])
        self.assertEqual((common.LIMIT_AS, common.LIMIT_NPROC, common.LIMIT_FSIZE), (4 << 30, 256, 256 << 20))

    def test_process_count_is_limited_inside_the_sandbox(self):
        _, cmd = self.run_sandbox(FakeProc())
        i = cmd.index("/bin/bash")
        self.assertEqual(cmd[i:], ["/bin/bash", "-c", 'ulimit -u 256 && exec "$@"', "qual-sandbox",
                                   "python3", "-c", "pass"])

    def test_roots_without_bash_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "bash"):
            self.run_sandbox(FakeProc(), roots=["/nix/store/abc-node"])
        self.run_sandbox(FakeProc(), roots=["/bin"])

    def test_oversized_output_is_capped_with_one_marker(self):
        big = b"x" * (common.OUTPUT_CAP + 5000)
        (code, out), _ = self.run_sandbox(FakeProc(big, b"err-tail", code=3))
        self.assertEqual(code, 3)
        self.assertEqual(out.count("[truncated"), 1)
        self.assertIn("[truncated 5000 bytes]", out)
        self.assertTrue(out.endswith("err-tail"))
        self.assertLessEqual(len(out), common.OUTPUT_TAIL)

    def test_drain_keeps_at_most_the_cap(self):
        got = []
        common._drain(io.BytesIO(b"a" * 200000), 1000, got)
        self.assertEqual(got, [b"a" * 1000, 199000])
        common._drain(io.BytesIO(b"short"), 1000, got)
        self.assertEqual(common._text(got), "short")

    def test_small_output_and_return_shape_are_unchanged(self):
        (code, out), _ = self.run_sandbox(FakeProc(b"out\n", b"err\n", code=1))
        self.assertEqual((code, out), (1, "out\nerr\n"))

    def test_timeout_kills_and_reports_124(self):
        proc = FakeProc(b"spin", hang=True)
        (code, out), _ = self.run_sandbox(proc)
        self.assertEqual((code, out), (124, "timeout"))
        self.assertTrue(proc.killed)

    def test_missing_prlimit_is_an_error_not_an_unbounded_run(self):
        with mock.patch.object(common.shutil, "which", return_value=None), \
                mock.patch.object(common.subprocess, "Popen", side_effect=AssertionError("unbounded Popen")) as popen:
            # side_effect, not a bare MagicMock: if the guard is broken, a MagicMock "process" has streams that never
            # reach EOF and sandbox_run's drain threads grow without bound (the 2026-12-22 global OOM on Helix).
            with self.assertRaisesRegex(RuntimeError, "prlimit"):
                common.sandbox_run("/tmp/w", ["true"])
            popen.assert_not_called()


@unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit"), "bwrap or prlimit not installed")
class LiveLimits(unittest.TestCase):
    def test_limits_apply_inside_the_sandbox(self):
        w = common.scratch()
        try:
            probe = ("import resource as r\nfor n in ('AS','CPU','NPROC','NOFILE','FSIZE'):\n"
                     " print(n, r.getrlimit(getattr(r, 'RLIMIT_' + n)))")
            code, out = common.sandbox_run(w, ["python3", "-c", probe], timeout=20)
            self.assertEqual(code, 0, out)
            for n, v in (("AS", common.LIMIT_AS), ("CPU", 30), ("NPROC", 256), ("NOFILE", 1024),
                         ("FSIZE", common.LIMIT_FSIZE)):
                self.assertIn("%s (%d, %d)" % (n, v, v), out)
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_fork_bomb_and_flood_are_contained(self):
        w = common.scratch()
        try:
            bomb = ("import os,time\nn=0\ntry:\n for _ in range(1000):\n  if os.fork()==0:\n   time.sleep(2); os._exit(0)\n"
                    "  n+=1\nexcept OSError: print('capped', n)\n")
            code, out = common.sandbox_run(w, ["python3", "-c", bomb], timeout=20)
            self.assertIn("capped", out)
            self.assertLess(int(out.split()[-1]), 256)
            code, out = common.sandbox_run(w, ["python3", "-c", "import sys\nwhile True: sys.stdout.write('y'*65536)"],
                                           timeout=3)
            self.assertEqual((code, out), (124, "timeout"))
            code, out = common.sandbox_run(w, ["python3", "-c", "print('z'*(3<<20))"], timeout=20)
            self.assertEqual(code, 0)
            self.assertIn("[truncated %d bytes]" % ((3 << 20) + 1 - common.OUTPUT_CAP), out)
        finally:
            shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
