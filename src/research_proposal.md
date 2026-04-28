# Research Proposal

## What we're solving

Right now we can detect when an agent session goes bad. That's not enough — we need to actually do something about it while the session is still running. The hard part isn't picking *what* to do (rewind, reset, spawn a helper, etc.). The hard part is picking *where* to act and not making the same mistake on the retry.

The proposal has three parts: a small fine-tuned model that finds the incorrect step, a versioned execution graph we can rewind to, and a sub-agent that decides what to actually do — with memory of what's already been tried.

## 1. Find the bad step — fine-tuned verifier

Before we used LLM as a judge. That's slow, expensive, and non-deterministic. We replace it with a small open model (4B-ish, LoRA fine-tuned), trained to read a trajectory and output two things at once:

- **Class:** `progressing | looping | drifting | failing`
- **Step index:** which step is the decisive failure point

The training loss is the standard next-token loss over those two outputs:

$$\mathcal{L} = -\sum_i \log P(\text{class}_i, \text{step}_i \mid \text{trajectory}_i)$$

We already have the labels we need: MAST gives us the class, Who&When gives us the step. Both are human-annotated.

## 2. Make rollback possible — versioned execution graph

To rewind to an earlier point we need to actually be able to restore the world to how it was at that point. So every step gets stored as a node with:

- `actor`, `content` — what we already have
- `env_hash` — a hash of the agent's state at that step
- `causal_parents` — which earlier steps' outputs this step actually used

Edges are causal, not temporal. Step B's parent is step A iff B *read* something A produced. Helper agents and parallel tool calls create real branches in this graph (a DAG, not a chain).

For rollback, walk backward from the failing step through its ancestors and pick the most recent one the verifier still calls `progressing`:

$$\text{rollback target} = \text{latest ancestor of bad step that was still healthy}$$

For chat-style agents (what we have right now: MetaGPT, AG2), state is just the conversation transcript, so `env_hash = sha256(transcript so far)`. For agents that touch real systems (file writes, web, tools), we'd extend this to include a Merkle hash of the filesystem and the tool state. v1 is the simple case.

The eight intervention actions in the spec collapse to a clean shape: pick a `(target, kind)` pair. `rewind` means restore-only. `reset_context` drops the conversation-history edges. `spawn_helper` adds a new branch off the target. `decompose` swaps a node for a subgraph. `reroute_tools` and `switch_planning_mode` rewrite metadata before replay.

## 3. Pick the intervention — sub-agent with memory

The sub-agent is just an LLM call. Three things go into its prompt:

1. The graph slice from the rollback target up to the bad step — the immediate context of the failure
2. The verifier's diagnosis (class + step), plus a short "here's the likely root cause" explanation generated on the fly
3. **Memory** — the actual logs of every intervention we've already tried in this session, plus a short rolling summary of "we tried X and Y, here's what failed and why"

When an intervention attempt finishes (either it worked or it didn't), we extend the summary with what just happened. When the summary gets too long, an LLM compresses the older entries — but we keep a **pinned section** listing every `(target, kind)` pair that's already been tried and failed, so that information never gets summarised away. The sub-agent just reads what was tried and what happened, in plain text, before deciding what to try next. That's how we make sure it doesn't suggest the same broken intervention twice.

## Why a graph, not a sequence

If you treat the trajectory as a flat list of steps, three things break:

1. **Branches.** Helper agents run in parallel. Rolling back from step 30 isn't "go back N steps" — it's "find the common ancestor of all the parallel branches at that point." Sequence indexing can't express this.
2. **Causal reasoning.** To ask "would this intervention have prevented the failure?" you need to walk the *ancestors* of the bad step — the things it actually depended on — not all the steps that happened before it in time. That's a graph operation.
3. **Tool routing.** "Reroute tools" isn't reordering messages, it's swapping an edge in the agent-tool relationship. There's no clean way to do that on a flat list.

## Three things that can break this design — and how we catch them

**Rollback oscillation.** The sub-agent rewinds to step 12, picks `reset_context`, fails, gets called again, picks `reset_context` again, fails again, forever. The fix is bounded retry: track `(target, kind)` pairs that already failed in this session and refuse to repeat them. After `k` different interventions all fail at the same target, the target is the problem — move the rollback one ancestor further back. After enough escalations with no success, hand off to a human.

**Side effects we can't undo.** If the agent ran `rm -rf` or sent a real email, rewinding the env doesn't unsend it. The fix is to run risky tools inside a sandbox (overlay filesystem, copy-on-write) so the changes stage instead of committing. For things we genuinely can't sandbox — paid API calls, emails — require human approval before they actually fire.

## References

- Cemri et al. 2025 — *Why Do Multi-Agent LLM Systems Fail?* (MAST taxonomy + dataset we used in Part B)
- Zhang et al. 2025 — *Which Agent Causes Task Failures and When?* (Who&When dataset, gives us the step labels)
- Weng et al. 2025 — *Abduct, Act, Predict* (the counterfactual-reasoning approach we use for "what's the root cause")
- Zhu et al. 2025 — *Where LLM Agents Fail and How They Can Learn From Failures* (failure taxonomy)
- Liu et al. 2026 — *TrajAD: Trajectory Anomaly Detection for Trustworthy LLM Agents* (the verifier architecture we copy)
