"""Offline tests: every Ollama interaction is a mock; nothing here touches a model or the network."""

import json
import unittest
from unittest.mock import MagicMock

from hamllm import qualification as q
from hamllm.ollama import OllamaCancelled, OllamaClient, OllamaError

GOOD = json.dumps({"label": "positive", "confidence": 0.9})
OK = q.AdmissionDecision(admitted=True, reliable=True, cancellation_evidence=True, reason="idle")


def make_client(generate=None, host="http://127.0.0.1:11434", timeout=60.0):
    client = MagicMock(spec=OllamaClient)
    client.host = host
    client.timeout = timeout
    client.installed.return_value = {"m:1": "sha256:abc"}
    client.capabilities.return_value = ["completion"]
    client.generate.side_effect = generate or (lambda *a, **k: GOOD)
    return client


def run(client, **kwargs):
    kwargs.setdefault("admission", lambda: OK)
    return q.qualify(client, "m:1", "classify", **kwargs)


class ValidationTests(unittest.TestCase):
    task = q.TASK_CLASSES["classify"]

    def reason(self, text):
        return q.validate_output(self.task, text)[1]

    def test_accepts_valid(self):
        self.assertIsNone(self.reason(GOOD))

    def test_rejects_empty_and_whitespace(self):
        self.assertEqual(self.reason(""), "empty output")
        self.assertEqual(self.reason("  \n"), "empty output")
        self.assertEqual(self.reason(None), "empty output")

    def test_rejects_malformed_and_fenced(self):
        self.assertIn("malformed", self.reason("{label: positive}"))
        self.assertIn("malformed", self.reason("```json\n" + GOOD + "\n```"))
        self.assertIn("malformed", self.reason('{"label":"positive","confidence":NaN}'))

    def test_rejects_wrong_shape(self):
        self.assertIn("not an object", self.reason("[1]"))
        self.assertIn("missing", self.reason('{"label":"positive"}'))
        self.assertIn("unexpected", self.reason('{"label":"positive","confidence":1,"x":1}'))
        self.assertIn("invalid", self.reason('{"label":"great","confidence":1}'))
        self.assertIn("invalid", self.reason('{"label":"positive","confidence":2}'))
        self.assertIn("invalid", self.reason('{"label":"positive","confidence":true}'))

    def test_rejects_wrong_answer(self):
        self.assertIn("expected", self.reason('{"label":"negative","confidence":0.5}'))

    def test_integer_and_boolean_are_strict(self):
        task = q.TASK_CLASSES["extract"]
        ok = '{"ticket":4821,"subject":"printer","urgent":false}'
        self.assertIsNone(q.validate_output(task, ok)[1])
        self.assertIsNotNone(q.validate_output(task, ok.replace("4821", "true"))[1])
        self.assertIsNotNone(q.validate_output(task, ok.replace("false", "0"))[1])


class PreconditionTests(unittest.TestCase):
    def refused(self, client=None, **kwargs):
        client = client or make_client()
        with self.assertRaises(q.QualificationError) as ctx:
            run(client, **kwargs)
        client.generate.assert_not_called()
        return str(ctx.exception)

    def test_no_probe_fails_closed(self):
        self.assertIn("no admission probe", self.refused(admission=None))

    def test_unreliable_admission_fails_closed(self):
        probe = lambda: q.AdmissionDecision(True, False, True, "stale")  # noqa: E731
        self.assertIn("unreliable", self.refused(admission=probe))

    def test_missing_cancellation_evidence_fails_closed(self):
        probe = lambda: q.AdmissionDecision(True, True, False)  # noqa: E731
        self.assertIn("cancellation", self.refused(admission=probe))

    def test_busy_host_refused(self):
        probe = lambda: q.AdmissionDecision(False, True, True, "game running")  # noqa: E731
        self.assertIn("game running", self.refused(admission=probe))

    def test_probe_exception_and_wrong_type_fail_closed(self):
        def boom():
            raise RuntimeError("no sensor")

        self.assertIn("no sensor", self.refused(admission=boom))
        self.assertIn("no decision", self.refused(admission=lambda: True))

    def test_bounds(self):
        for kwargs in ({"attempts": 0}, {"attempts": 6}, {"timeout": 0}, {"timeout": float("nan")},
                       {"timeout": 601}, {"num_ctx": 100}, {"num_predict": 0}, {"attempts": True}):
            with self.subTest(kwargs=kwargs):
                self.refused(**kwargs)

    def test_non_loopback_host_refused(self):
        self.assertIn("loopback", self.refused(make_client(host="http://example.com:11434")))

    def test_ipv6_and_localhost_loopback_allowed(self):
        for host in ("http://localhost:11434", "http://[::1]:11434"):
            self.assertTrue(run(make_client(host=host))["qualified"])

    def test_client_timeout_must_not_exceed_bound(self):
        self.assertIn("timeout", self.refused(make_client(timeout=300.0), timeout=120.0))

    def test_unknown_task_and_missing_model(self):
        with self.assertRaises(q.QualificationError):
            q.qualify(make_client(), "m:1", "nope", admission=lambda: OK)
        client = make_client()
        with self.assertRaises(q.QualificationError):
            q.qualify(client, "m", "classify", admission=lambda: OK)  # no tag fallback
        client.generate.assert_not_called()

    def test_missing_digest_and_non_generative_model(self):
        client = make_client()
        client.installed.return_value = {"m:1": ""}
        self.assertIn("digest", self.refused(client))
        client = make_client()
        client.capabilities.return_value = ["embedding"]
        self.assertIn("text generation", self.refused(client))

    def test_ollama_unreachable_before_start(self):
        client = make_client()
        client.installed.side_effect = OllamaError("down")
        self.assertIn("down", self.refused(client))


class RunTests(unittest.TestCase):
    def test_success_reports_identity_timing_and_unavailable_usage(self):
        ticks = iter(x * 0.5 for x in range(100))
        report = run(make_client(), attempts=2, clock=lambda: next(ticks))
        self.assertTrue(report["qualified"])
        self.assertEqual((report["model"], report["digest"], report["task_class"]), ("m:1", "sha256:abc", "classify"))
        self.assertEqual(report["passed"], 2)
        self.assertIsNone(report["usage"])
        self.assertIn("unavailable", report["usage_note"])
        self.assertIsNotNone(report["median_seconds"])
        self.assertIsNone(report["fallback"])
        self.assertNotIn("live", report)

    def test_request_is_bounded_and_unloads(self):
        client = make_client()
        run(client, attempts=1, num_ctx=2048, num_predict=64)
        call = client.generate.call_args
        self.assertEqual(call.args[0], "m:1")
        self.assertEqual(call.kwargs["options"], {"num_ctx": 2048, "num_predict": 64, "temperature": 0})
        self.assertEqual(call.kwargs["keep_alive"], "0")
        self.assertTrue(callable(call.kwargs["cancelled"]))

    def test_empty_and_malformed_outputs_fail(self):
        for bad in ("", "not json", "{}"):
            with self.subTest(bad=bad):
                report = run(make_client(lambda *a, bad=bad, **k: bad), attempts=1)
                self.assertFalse(report["qualified"])
                self.assertFalse(report["results"][0]["passed"])

    def test_one_bad_attempt_disqualifies(self):
        outputs = iter([GOOD, "", GOOD])
        report = run(make_client(lambda *a, **k: next(outputs)), attempts=3)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["passed"], 2)

    def test_ollama_failure_does_not_fall_back(self):
        client = make_client(MagicMock(side_effect=OllamaError("HTTP 500")))
        report = run(client, attempts=2)
        self.assertFalse(report["qualified"])
        self.assertIn("HTTP 500", report["results"][0]["reason"])
        self.assertEqual({c.args[0] for c in client.generate.call_args_list}, {"m:1"})
        client.chat.assert_not_called()

    def test_unexpected_exception_is_a_failure_not_a_pass(self):
        report = run(make_client(MagicMock(side_effect=ValueError("boom"))), attempts=1)
        self.assertFalse(report["qualified"])
        self.assertIn("boom", report["results"][0]["reason"])

    def test_timeout_cancels_generation(self):
        now = [0.0]

        def generate(*args, cancelled, **kwargs):
            now[0] += 5.0
            if cancelled():
                raise OllamaCancelled("request cancelled")
            return GOOD

        report = run(make_client(generate, timeout=2.0), attempts=1, timeout=2.0, clock=lambda: now[0])
        self.assertFalse(report["qualified"])
        self.assertEqual(report["results"][0]["reason"], "timeout")

    def test_late_return_past_timeout_fails(self):
        now = [0.0]

        def generate(*args, **kwargs):
            now[0] += 9.0
            return GOOD

        report = run(make_client(generate, timeout=2.0), attempts=1, timeout=2.0, clock=lambda: now[0])
        self.assertEqual(report["results"][0]["reason"], "timeout")

    def test_admission_withdrawn_mid_generation_cancels(self):
        now = [0.0]
        decisions = iter([OK, OK, q.AdmissionDecision(False, True, True, "game started")])

        def generate(*args, cancelled, **kwargs):
            now[0] += 2.0
            if cancelled():
                raise OllamaCancelled("request cancelled")
            return GOOD

        report = run(make_client(generate), attempts=1, admission=lambda: next(decisions), clock=lambda: now[0])
        self.assertFalse(report["qualified"])
        self.assertIn("game started", report["results"][0]["reason"])

    def test_admission_refused_between_attempts_stops_run(self):
        decisions = iter([OK, OK, q.AdmissionDecision(False, True, True, "busy")])
        client = make_client()
        report = run(client, attempts=3, admission=lambda: next(decisions))
        self.assertFalse(report["qualified"])
        self.assertEqual(client.generate.call_count, 1)
        self.assertEqual(report["attempts_run"], 2)
        self.assertIn("admission refused", report["results"][-1]["reason"])

    def test_changed_digest_after_run_disqualifies(self):
        client = make_client()
        client.installed.side_effect = [{"m:1": "sha256:abc"}, {"m:1": "sha256:new"}]
        report = run(client, attempts=1)
        self.assertFalse(report["identity_stable"])
        self.assertFalse(report["qualified"])


if __name__ == "__main__":
    unittest.main()
