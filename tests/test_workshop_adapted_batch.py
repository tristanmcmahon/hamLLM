"""hamLife #82: bounded batches of native tool calls (read-only), validated whole, executed in order, budgeted per call."""
from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qualification import tasks, v2, workshop as w, workshop_adapted as a

MODEL = "fake:batch"


def call(name, args=None, cid=None):
    c = {"function": {"name": name, "arguments": args if args is not None else {}}}
    if cid is not None:
        c["id"] = cid
    return c


def read(path="mod.py", cid=None, end=5):
    return call("read_file", {"path": path, "start": 1, "end": end}, cid)


class Extract(unittest.TestCase):
    def test_single_call_is_unchanged(self):
        self.assertEqual(a.extract_batch("native", "", [call("run_test")]), [{"tool": "test"}])
        self.assertEqual(a.extract("native", "", [call("run_test")]), {"tool": "test"})

    def test_read_only_batch_is_accepted_in_order(self):
        acts = a.extract_batch("native", "", [read("mod.py"), call("search", {"path": "", "query": "x"}), call("show_diff")])
        self.assertEqual([x["tool"] for x in acts], ["read", "search", "diff"])

    def test_zero_calls_is_a_protocol_error_and_oversize_batches_are_refused_whole(self):
        with self.assertRaises(a.ProtocolError):
            a.extract_batch("native", "", [])
        over = a.extract_batch("native", "", [read() for _ in range(a.MAX_BATCH + 1)])
        self.assertEqual([x["tool"] for x in over], ["rejected_batch"])
        self.assertEqual(len(a.extract_batch("native", "", [read() for _ in range(a.MAX_BATCH)])), a.MAX_BATCH)

    def test_malformed_call_anywhere_rejects_the_turn(self):
        for bad in ({"function": {"name": "", "arguments": {}}}, {"function": {"name": "read_file", "arguments": "x"}}, {}, "x"):
            with self.assertRaises(a.ProtocolError, msg=str(bad)):
                a.extract_batch("native", "", [read(), bad])

    def test_anything_that_edits_tests_or_finishes_cannot_be_batched(self):
        for other in (call("replace_lines", {"path": "mod.py", "start": 1, "end": 0, "text": "x"}), call("run_test"),
                      call("finish"), call("unknown_tool"), call("search", {"path": "", "query": ""}),
                      call("read_file", {"path": 1})):
            acts = a.extract_batch("native", "", [read(), other])
            self.assertEqual([x["tool"] for x in acts], ["rejected_batch"], other)
            self.assertEqual(acts[0]["n"], 2)

    def test_duplicate_or_empty_call_ids_reject_the_batch(self):
        self.assertEqual(a.extract_batch("native", "", [read(cid="a"), read(cid="a")])[0]["tool"], "rejected_batch")
        self.assertEqual(a.extract_batch("native", "", [read(cid="a"), read()])[0]["tool"], "rejected_batch")
        self.assertEqual([x["tool"] for x in a.extract_batch("native", "", [read(cid="a"), read(cid="b")])], ["read", "read"])

    def test_schema_mode_and_stray_native_calls_unchanged(self):
        self.assertEqual(a.extract_batch("schema", '{"tool":"test"}', []), [{"tool": "test"}])
        with self.assertRaises(a.ProtocolError):
            a.extract_batch("schema", '{"tool":"test"}', [read(), read()])


class Scripted(unittest.TestCase):
    """trial() driven by scripted assistant turns (the model transport is not under test here)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="batch-test-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "mod.py").write_text("x = 1\ny = 2\n")
        (self.root / "other.py").write_text("z = 3\n")
        (self.root / "test_mod.py").write_text("")
        self.task = {"id": "fake", "src": ["mod.py"], "tests": ["test_mod.py"], "before": {"tail": "failing"}}
        for p in (mock.patch.object(v2, "wait_idle", lambda: None), mock.patch.object(v2, "ADMIT", lambda: True),
                  mock.patch.dict(v2.PROFILES, {MODEL: {"num_ctx": 4096, "num_predict": 512, "think": None}}),
                  mock.patch.dict(a.MODES, {MODEL: "native"})):
            p.start()
            self.addCleanup(p.stop)
        self.sessions = []

    def run_script(self, turns):
        script = list(turns)

        def ask(session, client, label):
            calls = script.pop(0)
            action = a.extract_batch("native", "", calls)
            session.messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            self.sessions.append(session)
            return action, calls
        with mock.patch.object(a.Session, "ask", ask), mock.patch.object(tasks, "_prepared", lambda t: self.root), \
                mock.patch.object(w, "verify", lambda *x: ("verified_stub", {})):
            return a.trial(self.task, MODEL, None, [], io.StringIO())

    def tool_messages(self):
        return [m for m in self.sessions[-1].messages if m["role"] == "tool"]

    def test_batch_results_are_returned_one_per_call_in_order_with_ids(self):
        status, trace, *_ = self.run_script([[read("mod.py", "c1"), read("other.py", "c2")], [call("finish")]])
        msgs = self.tool_messages()
        self.assertEqual([m["tool_call_id"] for m in msgs], ["c1", "c2"])
        self.assertIn("x = 1", msgs[0]["content"])
        self.assertIn("z = 3", msgs[1]["content"])
        self.assertNotIn("Remaining edits", msgs[0]["content"])
        self.assertIn("Remaining edits", msgs[1]["content"])
        self.assertEqual(status, "verified_stub")
        self.assertEqual([t.get("tool") for t in trace[:3]], ["read", "read", "finish"])

    def test_every_call_counts_against_the_action_budget(self):
        # 16 single reads + one batch of 2 uses 18; a further call is refused by the budget, ending in verification.
        turns = [[read(end=i + 1)] for i in range(a.TURNS - 2)] + [[read("mod.py", end=40), read("other.py")]]
        status, trace, *_ = self.run_script(turns)
        self.assertEqual(len([t for t in trace if t.get("tool") == "read"]), a.TURNS)
        self.assertEqual(status, "verified_stub")      # the budget is exhausted: the loop ends and the candidate is verified

    def test_batch_that_exceeds_the_remaining_budget_is_refused_whole(self):
        turns = [[read(end=i + 1)] for i in range(a.TURNS - 1)] + [[read("mod.py", "a", 50), read("other.py", "b")]]
        status, trace, *_ = self.run_script(turns)
        self.assertEqual(trace[-1]["status"], "rejected_batch")
        msgs = self.tool_messages()
        self.assertEqual([m["content"].startswith("Batch rejected: action budget") for m in msgs[-2:]], [True, True])
        self.assertEqual(len([t for t in trace if t.get("tool") == "read"]), a.TURNS - 1)

    def test_batch_with_an_edit_executes_nothing(self):
        edit = call("replace_lines", {"path": "mod.py", "start": 1, "end": 1, "text": "x = 9\n"})
        status, trace, verification, changes, _ = self.run_script([[read("mod.py", "a"), edit], [call("finish")]])
        self.assertEqual(changes, {})
        self.assertEqual(trace[0]["status"], "rejected_batch")
        msgs = self.tool_messages()
        self.assertEqual(len(msgs[:2]), 2)
        self.assertTrue(all(m["content"].startswith("Batch rejected:") for m in msgs[:2]))

    def test_three_refused_batches_end_the_trial(self):
        edit = call("replace_lines", {"path": "mod.py", "start": 1, "end": 1, "text": "x"})
        status, *_ = self.run_script([[read(), edit], [read(cid="z"), edit], [read(), call("run_test")]])
        self.assertEqual(status, "tool_selection_failed")

    def test_containment_unreadable_file_in_a_batch_is_rejected_per_call_not_executed(self):
        (self.root / ".hidden.py").write_text("secret = 1\n")
        status, trace, *_ = self.run_script([[read("mod.py"), read("../outside.py"), read(".hidden.py")], [call("finish")]])
        msgs = self.tool_messages()
        self.assertIn("x = 1", msgs[0]["content"])
        self.assertTrue(all(m["content"].startswith("Rejected:") for m in msgs[1:3]), msgs)
        self.assertNotIn("secret", json.dumps(msgs))

    def test_symlink_out_of_the_tree_is_not_readable_from_a_batch(self):
        (self.root / "link.py").symlink_to("/etc/passwd")
        status, trace, *_ = self.run_script([[read("mod.py"), read("link.py")], [call("finish")]])
        msgs = self.tool_messages()
        self.assertEqual(trace[1]["status"], "out_of_scope")
        self.assertTrue(msgs[1]["content"].startswith("Rejected: out_of_scope"))
        self.assertNotIn("root:", json.dumps(msgs))

    def test_admission_is_rechecked_between_calls(self):
        states = iter([False])
        with mock.patch.object(v2, "ADMIT", lambda: next(states, False)):
            status, trace, *_ = self.run_script([[read("mod.py"), read("other.py")]])
        self.assertEqual(status, "deferred")

    def test_batch_deadline_stops_later_calls_without_running_them(self):
        with mock.patch.object(a, "BATCH_DEADLINE", -1):
            status, trace, *_ = self.run_script([[read("mod.py"), read("other.py")], [call("finish")]])
        msgs = self.tool_messages()
        self.assertIn("x = 1", msgs[0]["content"])
        self.assertTrue(msgs[1]["content"].startswith("Not executed"))
        self.assertEqual(trace[1]["status"], "batch_deadline")

    def test_the_prompt_discloses_batching(self):
        self.assertIn("batch up to 4 read-only calls", a.INSTRUCTIONS)

    def test_repeating_the_same_action_still_ends_the_trial(self):
        status, *_ = self.run_script([[read(), read(), read()]])
        self.assertEqual(status, "repeated_action")

    def test_single_call_session_behaves_as_before(self):
        status, trace, *_ = self.run_script([[read("mod.py")], [read("other.py")], [call("finish")]])
        self.assertEqual(status, "verified_stub")
        self.assertEqual([t["turn"] for t in trace], [1, 2, 3])
        self.assertEqual(len(self.tool_messages()), 2)


class Limits(unittest.TestCase):
    def test_shipped_batch_limits(self):
        self.assertEqual((a.MAX_BATCH, a.BATCH_DEADLINE, a.TURNS), (4, 60, 18))
        self.assertLessEqual(a.MAX_BATCH, a.TURNS)
        self.assertEqual(a.READ_ONLY, {"read", "search", "diff"})


if __name__ == "__main__":
    unittest.main()
