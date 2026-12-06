# Ham consolidation

The goal is fewer duplicated runtimes without turning unrelated applications into one monolith.

## Ownership map

| Repository | Decision | Durable responsibility |
| --- | --- | --- |
| `hamLLM` | **Anchor / expand** | Capability evals and profiles for local models, alias resolution, MCP front door, shared transport, bounded agent-runtime primitives |
| `hamGwen` | **Thin compatibility/persona layer** | Gwen tools, approval previews, prompts, policy and behavioural evals over `hamLLM` |
| `hamBridge` | **Retire** | Tombstone only; the old mail bridge is not retained |
| `HamSidian` | **Keep separate** | Read-only-source Obsidian analysis, local semantic review, derived-vault publication and safety contract |
| `hamSteam` | **Keep separate** | Steam-library ranking, capacity policy, placement and supported-client actions |
| `hamCintosh` | **Keep separate** | Conservative Apple Silicon user-environment bootstrap |
| `hamKeyDist` | **Keep separate** | Home-LAN SSH public-key distribution and removal |
| `nixos-helix` | **Keep separate infrastructure** | Helix NixOS configuration, mounts, packages, services/timers and machine integration |

## Invariants

1. Domain policy stays with the domain application.
2. Helix machine lifecycle belongs in `nixos-helix`, not application repositories.
3. Local-model mechanics converge in `hamLLM`.
4. Security boundaries may only become stricter during migration.
5. A retired responsibility is removed or tombstoned rather than kept alive as compatibility baggage.
6. Existing application behaviour is migrated only when parity tests prove the shared replacement.

## Completed local-AI slices

### Local-only transport and CLI

`hamLLM` owns dependency-free Ollama transport plus `run`, `models`, `doctor`, `eval`, `resolve` and `mcp`. The interactive `chat` command was removed in 0.2.0 as a duplicate of `ollama run`. The historical Gmail/OAuth/mail-poller implementation is removed rather than preserved as a second integration path.

### Capability layer (0.2.1)

`hamllm eval --save` records per-category pass rates and latency per model; aliases (`fast`, `tools`, `code`) resolve only to installed models that passed. `fast` prioritizes latency across its required categories; `tools` and `code` prioritize evidence strength and use relevant-category latency as the tie-break. `hamllm mcp` exposes read-only `ask_local` and `local_models` to Zed, Claude Code and Codex with a fixed context window, output cap, serialized cancellable GPU work and a shorter MCP-specific keep-alive. `hamllm.agent` and `hamllm.ollama` keep their import paths for Gwen's pinned submodule.

### Bounded agent core

`hamLLM.agent.AgentRuntime` owns model-independent orchestration:

- bounded tool rounds;
- duplicate observation/mutation/execution suppression;
- explicit observational/mutating/executing tool classification, failing closed on missing or conflicting classifications;
- default-deny approval handling;
- state-change cache invalidation;
- deterministic response-policy rewriting;
- evidence-aware final synthesis when the tool budget is exhausted.

### Gwen adapter

Gwen consumes the shared agent core and Ollama transport through a pinned
`hamLLM` submodule. Gwen continues to own its concrete workspace/Git/process/service
tools, approval previews, destructive-command response policy, prompts and evals.

### Helix package adapter

`nixos-helix` packages a provenance-labelled hamLLM source snapshot for its
development profile. It does not own hamLLM behaviour. The editor clients use
Helix's loopback Ollama service directly when configured as an Ollama provider;
MCP offloading goes through hamLLM's own read-only front door.
The running model list and GPU use must be checked on Helix after activation.

An OpenClaw Gateway MCP server remains a separate integration and can coexist
with `context_servers.hamllm` in Zed. hamLLM does not implement OpenClaw's
conversation or channel protocol; Helix owns only host-specific runtime adapters.

## Next possible slice

Reusable tool implementations may move into `hamLLM` only where they can be parameterised without weakening Gwen's boundaries. Application-specific tools remain with Gwen.

HamSidian is not a mandatory consumer: its OpenClaw reviewer and source-vault protections are a distinct security boundary and should remain separate unless a later migration produces a clear safety or maintenance benefit.
