"""hamLLM#28: every sandbox_run process is resource-limited, the sandbox is bounded in aggregate by a cgroup scope,
and its output is bounded. The offline tests mock subprocess (no bwrap or systemd needed)."""
import io
import os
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


TOOLS = {"prlimit": "/bin/prlimit", "nice": "/bin/nice", "ionice": "/bin/ionice", "bash": "/bin/bash",
         "systemd-run": "/bin/systemd-run"}
SCOPE = ["/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
         "-p", "TasksMax=512", "-p", "CPUWeight=20", "-p", "IOWeight=20", "--"]
PRLIMIT = ["/bin/prlimit", "--as=4294967296", "--cpu=40", "--nofile=1024", "--fsize=268435456", "--core=0", "--",
           "/bin/nice", "-n", "10", "/bin/ionice", "-c", "3", common.BWRAP]


def run_sandbox(proc, timeout=30, tools=TOOLS, **kw):
    with mock.patch.object(common.shutil, "which", side_effect=tools.get), \
            mock.patch.object(common, "_scope_ok", True), \
            mock.patch.object(common.os.path, "realpath", side_effect=lambda p: p), \
            mock.patch.object(common.subprocess, "Popen", return_value=proc) as popen:
        result = common.sandbox_run("/tmp/w", ["python3", "-c", "pass"], timeout, **kw)
    return result, popen.call_args[0][0]


class Limits(unittest.TestCase):
    def test_bwrap_runs_in_a_scope_under_the_exact_prlimit_prefix(self):
        _, cmd = run_sandbox(FakeProc(b"ok"), timeout=30)
        self.assertEqual(cmd[:len(SCOPE) + len(PRLIMIT)], SCOPE + PRLIMIT)
        self.assertEqual((common.LIMIT_AS, common.LIMIT_NPROC, common.LIMIT_FSIZE), (4 << 30, 256, 256 << 20))

    def test_ionice_is_optional(self):
        _, cmd = run_sandbox(FakeProc(), tools={k: v for k, v in TOOLS.items() if k != "ionice"})
        self.assertNotIn("/bin/ionice", cmd)
        self.assertEqual(cmd[cmd.index("/bin/nice"):cmd.index("/bin/nice") + 4], ["/bin/nice", "-n", "10", common.BWRAP])

    def test_process_count_and_oom_priority_are_set_inside_the_sandbox(self):
        _, cmd = run_sandbox(FakeProc())
        i = cmd.index("/bin/bash")
        self.assertEqual(cmd[i:], ["/bin/bash", "-c", 'echo 1000 > /proc/self/oom_score_adj && ulimit -u 256 && exec "$@"',
                                   "qual-sandbox", "python3", "-c", "pass"])

    def test_every_tmpfs_is_sized(self):
        _, cmd = run_sandbox(FakeProc())
        for i, a in enumerate(cmd):
            if a == "--tmpfs":
                self.assertEqual(cmd[i - 2], "--size", cmd[i + 1])
                want = {"/tmp": common.TMPFS_SIZE, "/dev/shm": common.SHM_SIZE}.get(cmd[i + 1], common.MASK_SIZE)
                self.assertEqual(int(cmd[i - 1]), want, cmd[i + 1])
        self.assertEqual(common.MASK_SIZE, 1 << 20)
        self.assertIn("/dev/shm", cmd)

    def test_a_writable_work_tree_is_an_overlay_never_a_host_bind(self):
        _, cmd = run_sandbox(FakeProc())
        self.assertIn(["--overlay-src", "/tmp/w", "--tmp-overlay", "/tmp/w"],
                      [cmd[i:i + 4] for i in range(len(cmd))])
        self.assertNotIn("--bind", cmd)
        _, cmd = run_sandbox(FakeProc(), ro_work=True)
        self.assertIn(["--ro-bind", "/tmp/w", "/tmp/w"], [cmd[i:i + 3] for i in range(len(cmd))])
        self.assertNotIn("--tmp-overlay", cmd)

    def test_roots_without_bash_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "bash"):
            run_sandbox(FakeProc(), roots=["/nix/store/abc-node"])
        run_sandbox(FakeProc(), roots=["/bin"])

    def test_oversized_output_is_capped_with_one_marker(self):
        big = b"x" * (common.OUTPUT_CAP + 5000)
        (code, out), _ = run_sandbox(FakeProc(big, b"err-tail", code=3))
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
        (code, out), _ = run_sandbox(FakeProc(b"out\n", b"err\n", code=1))
        self.assertEqual((code, out), (1, "out\nerr\n"))

    def test_timeout_kills_and_reports_124(self):
        proc = FakeProc(b"spin", hang=True)
        (code, out), _ = run_sandbox(proc)
        self.assertEqual((code, out), (124, "timeout"))
        self.assertTrue(proc.killed)

    def test_missing_tools_are_an_error_not_an_unbounded_run(self):
        # side_effect / bounded FakeProc, never a bare MagicMock: if the guard is broken, a MagicMock "process" has
        # streams that never reach EOF and sandbox_run's drain threads grow without bound (the 2026-12-22 global OOM).
        for tool in ("prlimit", "nice", "systemd-run"):
            with mock.patch.object(common.subprocess, "Popen", side_effect=AssertionError("unbounded Popen")) as popen, \
                    self.assertRaisesRegex(RuntimeError, tool):
                run_sandbox(FakeProc(), tools={k: v for k, v in TOOLS.items() if k != tool})
            popen.assert_not_called()

    def test_a_scope_that_cannot_start_fails_closed(self):
        failed = subprocess.CompletedProcess([], 1, "", "Failed to connect to bus: No medium found")
        with mock.patch.object(common.shutil, "which", side_effect=TOOLS.get), \
                mock.patch.object(common, "_scope_ok", None), \
                mock.patch.object(common.subprocess, "run", return_value=failed) as probe, \
                mock.patch.object(common.subprocess, "Popen", side_effect=AssertionError("Popen without a scope")) as popen:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "Failed to connect to bus"):
                    common.sandbox_run("/tmp/w", ["true"])
            self.assertEqual(probe.call_count, 1)  # probed once per process
            self.assertEqual(probe.call_args[0][0], SCOPE[:-1] + ["true"])
            popen.assert_not_called()

    def test_runner_keeps_the_work_tree_behind_the_stdlib(self):
        argv = common.test_argv(["tests.test_a"])
        self.assertEqual(argv[:3], ["python3", "-P", "-c"])
        self.assertEqual(argv[4:], ["tests.test_a", "-q"])
        self.assertIn("sys.path.append('')", argv[3])


LIVE = shutil.which("bwrap") and shutil.which("prlimit") and shutil.which("systemd-run")


@unittest.skipUnless(LIVE, "bwrap, prlimit or systemd-run not installed")
class LiveLimits(unittest.TestCase):
    def setUp(self):
        self.w = common.scratch()

    def tearDown(self):
        shutil.rmtree(self.w, ignore_errors=True)

    def test_limits_apply_inside_the_sandbox(self):
        probe = ("import resource as r\nfor n in ('AS','CPU','NPROC','NOFILE','FSIZE','CORE'):\n"
                 " print(n, r.getrlimit(getattr(r, 'RLIMIT_' + n)))\n"
                 "print('oom', open('/proc/self/oom_score_adj').read().strip())\n")
        code, out = common.sandbox_run(self.w, ["python3", "-c", probe], timeout=20)
        self.assertEqual(code, 0, out)
        for n, v in (("AS", common.LIMIT_AS), ("CPU", 30), ("NPROC", 256), ("NOFILE", 1024),
                     ("FSIZE", common.LIMIT_FSIZE), ("CORE", 0)):
            self.assertIn("%s (%d, %d)" % (n, v, v), out)
        self.assertIn("oom 1000", out)
        if shutil.which("ionice"):
            code, out = common.sandbox_run(self.w, ["ionice"], timeout=20)
            self.assertIn("idle", out)

    @unittest.skipUnless(os.environ.get("HAMLLM_LIVE_OOM") == "1",
                         "deliberately triggers a (scope-confined) kernel OOM kill, which raises a desktop warning; "
                         "set HAMLLM_LIVE_OOM=1 to run it")
    def test_memory_is_bounded_for_the_whole_sandbox(self):
        """Two processes, each under --as, together exceed the scope's MemoryMax (lowered here) and are killed."""
        hog = ("import os,time\nos.fork()\nb = bytearray(200 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1\n"
               "time.sleep(1)\nprint('survived')")
        with mock.patch.dict(common.SCOPE, MemoryMax="256M"):
            code, out = common.sandbox_run(self.w, ["python3", "-c", hog], timeout=30)
        self.assertNotEqual(out.count("survived"), 2, out)
        code, out = common.sandbox_run(self.w, ["python3", "-c", "print(len(bytearray(200 << 20)))"], timeout=30)
        self.assertEqual((code, out.strip()), (0, str(200 << 20)))

    def test_tmpfs_masks_are_sized(self):
        code, out = common.sandbox_run(self.w, ["bash", "-c", "head -c 2M /dev/zero > /run/x; echo run=$?;"
                                                "head -c 2M /dev/zero > /tmp/x; echo tmp=$?;"
                                                "head -c 65M /dev/zero > /dev/shm/x; echo shm=$?"], timeout=20)
        self.assertIn("tmp=0", out)
        self.assertNotIn("run=0", out)
        self.assertNotIn("shm=0", out)

    def test_work_tree_writes_never_reach_the_host(self):
        (self.w / "keep").write_text("host")
        code, out = common.sandbox_run(self.w, ["bash", "-c", "echo sandbox > keep; echo new > made; cat keep made"],
                                       timeout=20)
        self.assertEqual((code, out), (0, "sandbox\nnew\n"))
        self.assertEqual(sorted(os.listdir(self.w)), ["keep"])
        self.assertEqual((self.w / "keep").read_text(), "host")

    def test_fork_bomb_and_flood_are_contained(self):
        bomb = ("import os,time\nn=0\ntry:\n for _ in range(1000):\n  if os.fork()==0:\n   time.sleep(2); os._exit(0)\n"
                "  n+=1\nexcept OSError: print('capped', n)\n")
        code, out = common.sandbox_run(self.w, ["python3", "-c", bomb], timeout=20)
        self.assertIn("capped", out)
        self.assertLess(int(out.split()[-1]), 256)
        code, out = common.sandbox_run(self.w, ["python3", "-c", "import sys\nwhile True: sys.stdout.write('y'*65536)"],
                                       timeout=3)
        self.assertEqual((code, out), (124, "timeout"))
        code, out = common.sandbox_run(self.w, ["python3", "-c", "print('z'*(3<<20))"], timeout=20)
        self.assertEqual(code, 0)
        self.assertIn("[truncated %d bytes]" % ((3 << 20) + 1 - common.OUTPUT_CAP), out)


if __name__ == "__main__":
    unittest.main()
