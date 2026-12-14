# Local-inference qualification (hamLife #12)

**Status: harness prepared, offline-tested only. No model has been loaded and no model is qualified by this change.** Do not cite this document as evidence that any model qualified.

## What exists

`hamllm qualify --model TAG --task CLASS [--attempts N] [--timeout S] [--num-ctx N] [--num-predict N] [--json]`
(`src/hamllm/qualification.py`) runs a bounded check of **one exact installed tag** on **one task class**.

- Task classes: `classify`, `extract`. Each uses a fixed prompt, a strict JSON schema and expected values.
- Local only: the client host must be loopback (`127.0.0.1`, `::1`, `localhost`). Only the Ollama client is used. There is no alias resolution, profile lookup, other model, or other provider. Any failure is reported as failure.
- Bounds: attempts 1-5 (default 3), timeout at most 600 s (default 120), `num_ctx` 512-32768 (default 4096), `num_predict` 1-2048 (default 256), temperature 0, `keep_alive: 0` so the model is unloaded afterwards. The Ollama client timeout must not exceed the qualification timeout, because the socket timeout is the only bound on a stalled stream.
- Output validation is strict: empty, whitespace, malformed JSON, code fences, NaN/Infinity, non-objects, missing or extra fields, wrong types (booleans are not integers) and wrong expected values are all rejected. A run is `qualified` only if every attempt passes, all attempts ran, and the model digest is unchanged after the run.
- Report: model tag, digest, identity stability, task class, bounds, per-attempt pass/reason/seconds/output length, median and max seconds. **Token usage is `null` ("unavailable")** because `OllamaClient.generate` returns text only; usage is never estimated.
- Exit codes: 0 qualified, 1 ran but not qualified, 3 refused before any generation.

## Admission and cancellation (not integrated: fails closed)

This repository has **no gaming/resource admission mechanism**. Its only related feature is the MCP server's single serialized GPU worker, which does not observe the host (games, VRAM, other GPU users). Cancellation exists in `OllamaClient.generate(cancelled=...)`, which closes the stream and is checked once per streamed line.

So `qualify` requires an `AdmissionProbe` (`Callable[[], AdmissionDecision]`) and refuses to start without one. `cli.admission_probe()` returns `None` today, so the command exits 3 with "no admission probe". Each decision must have `reliable=True` (host state was positively observed), `cancellation_evidence=True` (shown that cancelling stops GPU work, including during a stalled prefill, not just between stream lines) and `admitted=True`. The probe is checked before the run, before every attempt, and at least once a second during generation; a denial cancels the request and fails the attempt. Probe exceptions or malformed results count as refusal.

### Remaining integration (needed before a real run)

1. Implement the hamLife host probe (gaming/resource state) and return it from `cli.admission_probe()`.
2. Demonstrate that a cancel actually frees the GPU on the real stack, then set `cancellation_evidence` from that evidence rather than a constant.
3. Add token usage (`eval_count`, `prompt_eval_count`, durations) to the transport. This needs a change to `ollama.py`, which was outside this change's scope.
4. A stalled prefill produces no stream lines, so cancellation is only checked on lines and the socket timeout; keep the client timeout equal to the bound.
5. Decide where qualification results are stored. Nothing is written to profiles.

## Offline tests

`tests/test_qualification.py` and `QualifyCliTests` in `tests/test_cli.py` mock the client and probe; they need no Ollama. Run with `python3 -m pytest -q tests/test_qualification.py tests/test_cli.py`. (They were written but **not executed** in this change.)

## Attended real-model qualification (later, by the operator)

Only after the integration above, with the operator present at the machine:

1. Confirm no game or other GPU load is running, and `hamllm doctor --model TAG` is healthy.
2. `hamllm qualify --model TAG --task classify --attempts 3 --json > classify.json`, then the same for `extract`. Use the exact tag from `hamllm models`.
3. Watch GPU use; abort (Ctrl-C) if the host becomes busy. Confirm afterwards that the model is unloaded (`ollama ps`).
4. Review the JSON: `qualified`, `digest`, `identity_stable`, timings, and every attempt's `reason`. Three attempts is coarse; use more for any decision that matters.
5. Record results and the operator's decision outside this harness. Passing here covers only that model, digest, task class and bounds.
