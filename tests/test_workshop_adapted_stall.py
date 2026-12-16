"""hamLife #80: a native tool call is silent on the wire while Ollama generates its body.

Against a real socket: silence shorter than the stall limit completes, silence longer than it is cut off with the reason
kept in the trial trace, and the hard per-call deadline still holds. Limits are scaled down for speed; the shipped values
are asserted separately.
"""
from __future__ import annotations

import io
import json
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from hamllm.ollama import OllamaClient
from qualification import tasks, v2, workshop_adapted as a

MODEL = "fake:native"
THINK = {"model": MODEL, "message": {"role": "assistant", "content": "", "thinking": "plan"}, "done": False}
CALL = {"model": MODEL, "done": False, "message": {"role": "assistant", "content": "", "tool_calls": [
    {"function": {"name": "run_test", "arguments": {}}}]}}
DONE = {"model": MODEL, "done": True, "done_reason": "stop", "message": {"role": "assistant", "content": ""}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            for step in self.server.script:
                if isinstance(step, (int, float)):
                    time.sleep(step)
                elif step == "forever":
                    while True:
                        self.wfile.write(json.dumps(THINK).encode() + b"\n")
                        self.wfile.flush()
                        time.sleep(0.2)
                else:
                    self.wfile.write(json.dumps(step).encode() + b"\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script):
        super().__init__(("127.0.0.1", 0), Handler)
        self.script = script
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.server_address[1]


class Scaled(unittest.TestCase):
    def setUp(self):
        patches = [mock.patch.object(v2, "wait_idle", lambda: None), mock.patch.object(v2, "ADMIT", lambda: True),
                   mock.patch.object(v2, "MONITOR", lambda: True),
                   mock.patch.dict(v2.PROFILES, {MODEL: {"num_ctx": 4096, "num_predict": 512, "think": None}}),
                   mock.patch.dict(a.MODES, {MODEL: "native"}),
                   mock.patch.object(a, "FIRST_OUTPUT_TIMEOUT", 3), mock.patch.object(a, "STALL_TIMEOUT", 1.5),
                   mock.patch.object(a, "TOTAL_TIMEOUT", 4)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def serve(self, script):
        server = Server(script)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return OllamaClient(server.url, timeout=10)

    def test_silent_tool_call_shorter_than_the_stall_limit_completes(self):
        client = self.serve([THINK, 0.8, CALL, DONE])
        action, calls = a.Session(MODEL, "go", io.StringIO()).ask(client, "x/1")
        self.assertEqual(action, [{"tool": "test"}])
        self.assertEqual(len(calls), 1)

    def trial_with(self, script):
        client = self.serve(script)
        root = Path(tempfile.mkdtemp(prefix="stall-test-"))
        self.addCleanup(shutil.rmtree, root, True)
        (root / "mod.py").write_text("")
        (root / "test_mod.py").write_text("")
        task = {"id": "fake", "src": ["mod.py"], "tests": ["test_mod.py"], "before": {"tail": "failing"}}
        with mock.patch.object(tasks, "_prepared", lambda t: root):
            return a.trial(task, MODEL, client, [], io.StringIO())

    def test_silence_longer_than_the_stall_limit_is_cut_off_and_the_reason_is_kept(self):
        started = time.monotonic()
        status, trace, verification, changes, _ = self.trial_with([THINK, 3, CALL, DONE])
        self.assertLess(time.monotonic() - started, 3, "stall limit did not fire first")
        self.assertEqual(status, "protocol_or_transport_error")
        self.assertEqual(trace[-1]["status"], "protocol_or_transport_error")
        self.assertTrue(trace[-1]["detail"].startswith("OllamaStalled:no output for 1.5s mid-stream"), trace[-1])
        self.assertEqual((verification, changes), ({}, {}))

    def test_the_total_deadline_still_ends_a_stream_that_never_finishes(self):
        started = time.monotonic()
        status, trace, *_ = self.trial_with([THINK, "forever"])
        self.assertGreaterEqual(time.monotonic() - started, 3.5)
        self.assertLess(time.monotonic() - started, 7)
        self.assertEqual(status, "protocol_or_transport_error")
        self.assertIn("4s total deadline", trace[-1]["detail"])


class ShippedLimits(unittest.TestCase):
    def test_stall_limit_covers_the_largest_permitted_write_and_stays_inside_the_deadline(self):
        self.assertEqual((a.FIRST_OUTPUT_TIMEOUT, a.TOTAL_TIMEOUT), (120, 600))
        self.assertGreater(a.STALL_TIMEOUT, 60)                                   # the frozen value cut #80 off
        self.assertLess(a.STALL_TIMEOUT, a.TOTAL_TIMEOUT)                         # a hang is still caught first
        # 16000-byte replacement cap, 4 bytes/token (generous for code), 16.8 tokens/s measured for Qwen 3.6 27B.
        self.assertLessEqual(16000 / 4 / 16.8, a.STALL_TIMEOUT)
        # The deadline covers a full num_predict (10000) budget at the measured rate, and stays under the 840 s work limit.
        self.assertGreaterEqual(a.TOTAL_TIMEOUT, 10000 / 17)
        self.assertLess(a.TOTAL_TIMEOUT, 840)


if __name__ == "__main__":
    unittest.main()
