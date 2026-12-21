# Engineering qualification harness (#82 Phase I)

Measures what a local model can actually do on real engineering work, not throughput.

- `mine.py` finds commits in Ham repository history that change source and tests together.
- `validate.py` admits a task only if, in a bubblewrap sandbox with no network, the fix commit's tests FAIL on the parent and PASS at the fix. Nothing else enters the corpus.
- `tasks.py` builds prompts and scores three task kinds. The fix diff is never shown to a model.
  - `diagnose`: name the source files that need changing (given failing output, tests, file list).
  - `repair`: produce SEARCH/REPLACE edits to the named source files; scored by running the task's tests in the sandbox.
  - `testgen`: write a unit test that passes on the fixed code and FAILS on the unfixed code (behaviour tasks only).
- `run.py` runs models over the corpus: resumable, one GPU job at a time, and it waits whenever `helix-resources status` is not idle (gaming/interactive priority). Results: `~/.local/state/hamlife/qualification/results-v1/<run>.jsonl`.
- `report.py` summarises per model and task kind with the failure reasons.
- `importer.py` checks held-out evaluation cases against the manifest and runs their controls (below).
- `corpus-v1.manifest.json` is the committed list of every corpus task, its split and its sha256. `load_tasks()` refuses a mined corpus that differs from it in any record, and the importer refuses a held-out case whose files differ.

Corpus and results live outside the repo (private source history). Known limits: the repair prompt names the files the fix touched (oracle localisation, measured separately by `diagnose`); tasks come from repos the models have not trained on, but the corpus is small and single-author; one run at temperature 0 is not a variance estimate; hamLLM itself is held out. Scorer controls (oracle answers pass, empty answers fail) are in `tests/test_qualification.py`.

    python3 -m qualification.mine && python3 -m qualification.validate
    python3 -m qualification.run --models qwen2.5-coder:14b gpt-oss:20b --run v1
    python3 -m qualification.report v1
    python3 -m qualification.importer                       # held-out controls; exit 1 if any control is wrong
    python3 -m qualification.run --models qwen3.6:27b --split heldout --run heldout-v1

## Splits: visible and held out (corpus-v1 increment 1)

- **visible** (92 mined tasks: 50 behaviour, 42 interface-missing). Each fix is a commit in repository history, so anyone with the history can see it. These tasks may be used for training material and few-shot examples. Scores on them measure competence, not generalisation.
- **heldout** (1 case: `merge-stacked-prs-196-208`, the D23 merge). Evaluation only; never train on it or show it. The staged case (`task.json`, `verify.sh`, `reference.bundle`) stays in `$HAMLIFE_HELDOUT` (default `~/.local/state/hamlife/corpus-staging-v1`). The manifest commits only the hashes of these files and the public commits the start tree is built from.

**D23 is held out from this corpus only, not from the public record.** The answer is already public in two places:

- nixos-helix `main` contains commit 7888943 (2026-12-17), the physically exercised #196 resolution. Its four conflicted files are byte-identical to the reference, and its tree passes the verifier (17/17 when measured with this harness).
- hamLife `docs/infrastructure-deficiencies.md` (D23) describes the three discriminating behaviours, and hamLife history is in the visible, may-train split.

Freeze the case before training on that history, the same rule as the hamLights case below. Any training on nixos-helix or hamLife history after 2026-12-17 contaminates D23, and a model trained that way must not be scored on it as an unseen case.

Held-out cases use the **scripted** task kind. The candidate gets the task statement and the conflicted files with their markers. It replies with whole files (`=== FILE: path ===` ... `=== END FILE ===`), and only the conflicted files may change. The case's own verifier (17 checks for D23) then runs against the result.

How the harness keeps held-out material away from the candidate:

- `importer.task()` and `prepare()` use only public fields and the pinned public commits (`start` in the manifest). They do not read the reference bundle.
- The bundle is fetched only on the control path (`control_tree`) and when the manifest is rewritten. It goes into a scratch repository that must be under /tmp or /home, which the sandbox hides; any other `QUAL_TMP` is refused. The scratch repository borrows the local clone's objects through git alternates and writes nothing to the clone.
- `assert_public` refuses any prompt that contains the reference commit or any verifier check.

How the verifier is made hard to game (hamLLM#34 review: a vm escape in recall.js copied deployed solution files over the answer and exited 0, which scored 17/17):

- The answer tree is bound **read-only** and hashed before and after. Any change fails the case.
- The sandbox binds only the closure of the verifier's tools (bash, grep, node, coreutils), not `/`. The deployed system, the rest of `/nix/store`, `/etc`, `/home` and other scratch trees are absent.
- `node` is a harness shim. A fixture (`scripts/test-*.cjs`) passes only with exit 0 **and** a per-run nonce marker. The harness reads the nonce and closes its descriptor before any fixture code runs, and prints the marker only after the fixture's last statement returns. So an early `process.exit`, a swallowed exception or a crash fails.
- The harness also freezes `assert`, and every function's inherited `constructor` throws, which closes the `f.constructor("return process")()` escape.
- Residual risk: node `vm` is not a security boundary. A new escape could still subvert a fixture in-process, but it can no longer write the answer, see a solution outside the tool closure, or exit early unnoticed. Fixtures that run candidate code in a separate process are the next step.

Controls, which `tests/test_qualification.py` also runs:

- the reference passes 17/17;
- take-ours (the unmodified Named Planes stack) fails;
- take-theirs (#196 alone) fails;
- an empty answer (the unresolved start) fails;
- the reviewer's escape payload on a take-ours answer fails.

Known gaps:

- Whole conflicted files make a prompt of about 50k characters, and the answer is as long. `run.py` widens the context to 64k for scripted cases. No local model has been run on this case yet.
- The verifier does not exercise combined `desktopPrimeHamYak` mode (`known_gap` in `task.json`).
- One held-out case is a single measurement, not a rate.

## Next increments: from factory experience to tasks

This section describes sources and rules, with no new counts. Each source becomes a task only with an independent check: a verifier or tests that the resolver did not write (D23). Each task must also carry a negative control that fails.

| Experience | Real example | How it becomes a task, privately | Split |
| --- | --- | --- | --- |
| Successful work | the 92 validated mined fixes; merged commissions such as hamLights#23 | parent tree plus the fix's tests (the existing format); the task records only repository-relative paths and commit ids | visible: the fix is in history |
| Incomplete implementation | #124 (commission p4, quiet hours): the local worker timed out after read/search round trips without a candidate | a routing and decomposition case: given the commission and the contract tests, the expected output is a split into bounded steps, or a refusal to run it in one local pass. Scored by the contract tests on the assembled result | held out until a model passes it, then visible |
| Review failure | hamLife#449 → hamLights PR #20 passed its own string-matching tests and CI. The independent reviewer returned it because the 300 ms drag release and the 1 s throttle race, and a poll resets the slider | the base commit plus the commission text. The verifier must test the timing behaviour, not just the strings, and the returned candidate is the negative control that must fail | held out: the corrected answer (hamLights PR #23) is merged, so freeze the case before training on that history |
| Corrective attempt | hamLife#455 (the correction of #449, merged as hamLights PR #23); D23 (the exercised resolution replaced the first one) | a pair: the first attempt plus the review findings as input; the expected answer is the correction | held out |
| Historical defect | D19–D27 in hamLife `docs/infrastructure-deficiencies.md`. D19: validation on a worktree mutated mid-run. D20: `pkill -f` killed its own shell. D21: a completion notice read as a pass. D23: a merge that dropped behaviour. D26: tests that read the host `kglobalshortcutsrc`/real HOME. D27: tests that read the live arbiter | fixture tasks: hermeticity cases run with an empty HOME and must fail when they touch host state (D26, D27); process-ownership cases must cancel by PID or process group (D20); evidence cases must refuse a log with no exit line (D21) | visible where the fix is in history; held out where the fixing tests are new |

Privacy rules for every import:

- Commit only hashes, ids and repository-relative paths.
- Keep task data, transcripts and references under `~/.local/state`, outside every sandbox.
- Scan an import with hamLife's secretscan before staging.
- Never import owner personal data, tokens or host paths. D26-style cases use a synthetic HOME, never the owner's.
- A held-out case moves to visible only by a manifest change in a reviewed PR, and it is never moved back.
