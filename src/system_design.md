# Systems Design

## What we built

```
  full_dataset.json
          │
          ▼
  ┌──────────────────┐
  │ build_dataset.py │   filter MetaGPT+AG2 → dedup → label → parse steps
  └────────┬─────────┘
           ▼
   src/data/sessions.jsonl   (200 sessions, 50 per class)
           │
           ▼
  ┌──────────────────┐
  │   solution.py    │   LLM-as-judge (OpenAI) per session
  └────────┬─────────┘
           ▼
   src/predictions.csv  
```

## How it works

**Dataset** (`src/build_dataset.py`)
1. Read raw MAST traces.
2. Keep only MetaGPT + AG2 (similar trace size, chat-style format).
3. Dedup on `(framework, llm, trace_id)`.
4. Label by severity rule on MAST FM annotations: `failing > drifting > looping > progressing`. Drop unmapped.
5. Parse each trajectory into ordered `{step_idx, actor, content}` events.
6. Take first 50 per class.

**Classifier** (`src/solution.py`)
- For each session, send the trajectory + the four-category rubric (defined via MAST FMs) to OpenAI.
- The judge returns one word: `progressing | looping | drifting | failing`.
- Cache every response in `src/data/judge_cache.jsonl` so re-runs are free and deterministic.
- Compare against gold labels → write `predictions.csv` and `training.log` (accuracy, per-class F1, confusion matrix).

## Generating new data

We didn't write a synthetic generator. To get fresh labelled traces, run real multi-agent systems (MetaGPT, AG2, AutoGen, …) in a sandbox against task suites and capture their trajectories — same shape as MAST. Hand-rolled simulators leak features the classifier solves trivially.

> **Note:** Building a real-world dataset means running these simulations ourselves across various task suites (math, coding, QA), exactly as MAST did. For this assignment I am **not** running any LLMs to generate data — I am reusing the labelled dataset already prepared by the MAST authors.

## Tradeoffs

- **LLM judge over hand-engineered features** — slower per call, but matches how MAST gold labels were derived; gives free interpretability.