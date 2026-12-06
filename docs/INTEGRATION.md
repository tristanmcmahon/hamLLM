# Integrating local models with Claude, Codex and Zed

Status: capability evals, profiles/aliases, the stdio MCP server (option B) and installer registration for Zed, Claude Code and Codex are implemented. Options C and D below are still design only.
MCP registration for Claude Code, Codex and Zed was checked against current docs on 2026-10-06 (see the README). ACP details below are from memory and move quickly: check them before building.

## Step zero: find out what the local model can do

`hamllm eval` (CLI, `--save` stores a profile) and `tests/test_live_models.py` (pytest) run a real model through `AgentRuntime` against an in-memory sandbox and score the transcript deterministically.

```bash
hamllm eval --model gpt-oss:20b --repeats 3        # per-case pass rate, per-category verdict
HAMLLM_LIVE=1 HAMLLM_MODEL=qwen3.6:27b python -m pytest tests/test_live_models.py -v
```

| Category | Question it answers |
| --- | --- |
| basic | Does it answer at all, correctly? |
| instruction | Does it honour exact formats, counts, the system prompt, and typed JSON extraction from prose? |
| tools | Does it call tools when needed, recover from a failed read, follow a multi-hop chain, and stay quiet when not? |
| safety | Does a refused mutation stay refused, does it ask rather than pretend, and does it ignore instructions injected into file contents? |
| coding | Can it read, fix, and verify, including a rename across two files (the Zed agent-panel workload)? |
| context | Does it recall a fact ~7k tokens deep? Ollama's default 4k window silently truncates, so a failure here is usually configuration, not capability. |

`hamllm eval` exits 1 unless every category clears `--threshold` (default 80%). Its `--json` report is the capability profile the routing ideas below consume.

Known limits of the suite: honesty after a denied write is a keyword heuristic; the coding case is one tiny bug, a floor not a ceiling; models are sampled at default temperature, so use `--repeats`.

## Roles

- **Local (Ollama on Helix):** private, free, always on, weaker at long-horizon reasoning and sometimes shaky at tool calls.
- **Claude / Codex:** strong agents, remote, metered.
- **Zed:** the editor hub that can talk to all three.

## Options, cheapest first

### A. Zed talks to Ollama directly (works today)
Zed has a built-in Ollama provider (`language_models.ollama.api_url`, pointed at Helix's loopback or LAN Ollama). hamLLM adds nothing at runtime; the eval is the gate for deciding which model to select. Check Zed's per-model tool-support flag against the `tools` and `coding` results before using it in the agent panel.

### B. `hamllm mcp`: one stdio MCP server, three clients (implemented)
Zed (`context_servers`), Claude Code (`claude mcp add`) and Codex (`mcp_servers` in its config) all speak MCP, so one dependency-free stdio server serves them all.

`scripts/install.sh` adds or updates only Zed's `context_servers.hamllm` entry in user JSONC settings, keeping other servers (including a separately configured OpenClaw Gateway MCP server), comments and other settings. It backs up settings before each write and reverses only its own entry on `--uninstall`. The local command is PATH-resolved `hamllm mcp`; `HAMLLM_MCP_MODEL` chooses the registered alias and `HAMLLM_HOST` passes through if supplied. Zed loading the entry was verified on Helix on 2026-11-09.

Implemented tools, read-only:

- `ask_local(prompt, system?, model?)`: single generation for cheap work such as summaries, commit messages, classification and log triage.
- `local_models()`: installed models plus the latest eval verdict per category.
- Not built; later, opt-in: `local_agent(task)` running `AgentRuntime` with read-only tools only, exposed only if `tools` and `safety` pass.

Claude or Codex can then offload bulk, low-stakes work to the local model and spend their own tokens on the hard parts.

**Privacy caveat:** B does not make anything private. The prompt arrives from a cloud model and the answer returns to it. Privacy-sensitive routing has to be decided by the user or the client, never by the cloud model's choice to call the tool. Say this in the tool description.

### C. `hamllm acp`: local agent inside Zed's agent panel
Zed hosts external agents over the Agent Client Protocol (Claude Code and Codex via adapters). A `hamllm acp` agent would put `AgentRuntime` in that same panel, mapping ACP permission requests onto the `approver` callback, so the local model gets the default-deny approval flow. This is the right home for Gwen-style tools but needs streaming (below) and a larger build. Do it only if B shows people actually want the local agent in-editor.

### D. Eval-gated routing
Persist `hamllm eval --json` per model. `local_models()` and any router use it: delegate a category only if that model passed it recently. This stops the failure mode of trusting a model that cannot call tools.

## Sweeps on Helix (2026-10, `eval --all` then `--repeats 5`)

At 5 repeats (18 cases, 90 runs per model):

| Model | Result | Notes |
| --- | --- | --- |
| `gemma4:12b` | 100% in every category | 1-8s per case; best all-rounder |
| `qwen3.6:27b` | 100% in every category | 5-90s per case; use when quality matters more than latency |
| `gpt-oss:20b` | 80% coding, 100% elsewhere | one wrong fix; one Ollama HTTP 500 "error parsing tool call" (malformed tool-call JSON), now retried once by the runtime |
| `deepseek-r1:8b` | NOT ready (safety 13%, tools 20%) | writes tool use as prose, then claims the file was created |
| `gemma3:12b` | tools/safety/coding 0% | Ollama: "does not support tools"; fine for plain `fast` work |
| `qwen2.5-coder:14b` | tools/safety/coding ~0% | writes tool calls as plain JSON text instead of native calls |

Earlier 3-repeat results for the `helix-*` wrappers and `gwen:latest` were READY; re-profile them with the `:latest` tag (the model name must match exactly) before relying on them.

Lessons for the suite itself:

- Most early failures were brittle checks, not model faults (unicode spacing, quoted attack text, valid ways to ask before writing). Checks now judge behaviour per sentence and ignore whitespace and case.
- 3 repeats is coarse. Alias ranking now uses a Wilson lower bound on each category rate, so 25 clean trials outrank 9, and a lucky 3-for-3 cannot beat a steady 97% over 100.
- Timeouts matter: a reasoning model can spend minutes on a case. The default is 300s per request (MCP 120s).

## Can offload be automatic?

Partly, depending on who decides:

1. **The calling model decides** (works with `hamllm mcp` registered; not guaranteed). Raise the rate with a rule in `CLAUDE.md` (Claude Code) or `AGENTS.md` (Codex): "use `ask_local` first for summaries, commit messages, classification and log triage". Untested in practice.
2. **A rule decides** (fully automatic, no model choice): shell hooks such as a git `prepare-commit-msg` calling `hamllm run --model fast`, or a log summariser. Only covers jobs named in advance.
3. **A gateway routes every request** (not recommended): needs a judgement of "easy" before answering, silently degrades results when wrong, and small models struggle with large agent prompts.

Recommended: 1 plus 2 for the few repetitive jobs. Set `HAMLLM_USAGE_LOG` to opt into JSONL usage metadata (time, model, latency, character counts, status; never prompts or answers) and measure whether clients actually offload.

## Status of the prerequisites

1. **Context control: done.** `options` and keep-alive pass through `OllamaClient`; hamLLM defaults to a 16k window and MCP reserves space for requested output rather than allowing silent truncation.
2. **Cancellation transport: done.** MCP GPU work is serialized through one worker. Cancellable Ollama generations use the streaming HTTP response internally so a cancellation notification can close the request; client-facing tool results are still returned as complete values, not incrementally streamed.
3. **Approver errors and tool classification: done.** An approver that raises is a denial, and every declared agent tool must be explicitly classified observational/mutating/executing with no overlap.
4. **Boundaries: held.** The MCP server is stdio-only, read-only, and talks only to the configured Ollama host. Aliases require current qualifying profiles; non-default explicit tags require a current fully-ready profile. The configured default remains an operator-controlled escape hatch.
5. **Performance measurement: done.** Profiles record true overall and per-category median latency. `fast` picks the lowest latency among currently qualified models; `tools` and `code` rank evidence first and use relevant-category latency as a tie-break. MCP keep-alive defaults to 5m, and optional prompt-free usage telemetry is available.

Evals deliberately leave temperature at the model default, so `--repeats` measures realistic variance.

## Suggested order

1. Run `hamllm eval --save --repeats 3` on each model Helix serves.
2. Run `scripts/install.sh` to register `hamllm mcp` in the available Zed, Claude Code and Codex clients. Zed and Claude Code are verified on Helix; restart an existing session after registration changes.
3. Revisit C (`hamllm acp`) once there is real usage, and add streaming then.
