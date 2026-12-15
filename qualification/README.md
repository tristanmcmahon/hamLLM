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

Corpus and results live outside the repo (private source history). Known limits: the repair prompt names the files the fix touched (oracle localisation, measured separately by `diagnose`); tasks come from repos the models have not trained on, but the corpus is small and single-author; one run at temperature 0 is not a variance estimate; hamLLM itself is held out. Scorer controls (oracle answers pass, empty answers fail) are in `tests/test_qualification.py`.

    python3 -m qualification.mine && python3 -m qualification.validate
    python3 -m qualification.run --models qwen2.5-coder:14b gpt-oss:20b --run v1
    python3 -m qualification.report v1
