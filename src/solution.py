import argparse
import csv
import json
import logging
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = SRC / 'data'
TAXONOMY = SRC / 'examples'
CACHE_PATH = DATA / 'judge_cache.jsonl'
PRED_PATH = SRC / 'predictions.csv'
LOG_PATH = SRC / 'training.log'

CLASSES = ['progressing', 'looping', 'drifting', 'failing']
MAX_TRACE_CHARS = 200_000


def build_prompt(trace: str, definitions: str, examples: str) -> str:
    return (
        "You are classifying a multi-agent system trace into exactly ONE of four "
        "behavioural categories. The categories are defined in terms of MAST "
        "(Multi-Agent System Failure Taxonomy) failure modes (FMs). Each FM "
        "definition is given inline below — read them carefully before deciding.\n\n"

        "=== FAILING ===\n"
        "The agents fail at the task in a structural way. Assign FAILING if ANY of:\n"
        "  - Disobey Task Specification: the agents ignore or violate explicit "
        "constraints/requirements of the user task (e.g. wrong output format, "
        "missing required steps, breaks an instruction).\n"
        "  - Disobey Role Specification: an agent acts outside its assigned role "
        "(e.g. the 'reviewer' starts writing code, the 'planner' starts executing).\n"
        "  - Information Withholding: an agent has information needed by another "
        "agent but does not share it, blocking progress.\n"
        "  - Weak Verification: verification step exists but is shallow/incorrect "
        "and lets defects through (tests pass on broken code, reviewer rubber-stamps).\n\n"

        "=== DRIFTING ===\n"
        "The agents lose track of, or wander away from, the original objective. "
        "Assign DRIFTING (only if FAILING does not apply) if ANY of:\n"
        "  - Loss of Conversation History: an agent forgets earlier context "
        "(prior decisions, prior outputs) and acts as if it never happened.\n"
        "  - Conversation Reset: the dialogue restarts mid-task, discarding "
        "accumulated state.\n"
        "  - Task Derailment: agents drift onto a tangent or sub-problem that "
        "is not the original task and never return.\n"
        "  - Action-Reasoning Mismatch: an agent's stated reasoning and the "
        "action it actually takes don't match (says X, does Y).\n\n"

        "=== LOOPING ===\n"
        "The agents get stuck repeating themselves or fail to recognise a stopping "
        "condition. Assign LOOPING (only if FAILING and DRIFTING do not apply) if ANY of:\n"
        "  - Step Repetition: the same step / action / message is repeated "
        "multiple times with no new progress.\n"
        "  - Unaware of Termination Conditions: the system continues even "
        "though the task is already complete, or fails to recognise it should stop.\n\n"

        "=== PROGRESSING ===\n"
        "None of the eight behaviours above are present. The trace shows healthy "
        "forward progress toward the task. Minor inefficiencies may be present "
        "but do NOT change the label.\n\n"

        "=== Precedence rule (strict) ===\n"
        "FAILING > DRIFTING > LOOPING > PROGRESSING. If multiple categories apply, "
        "pick the highest-precedence one. Only mark an FM as present if you can "
        "point to concrete evidence in the trace.\n\n"

        "Reply with exactly one word: progressing, looping, drifting, or failing.\n\n"

        f"=== Trace ===\n{trace}\n\n"
        f"=== Full FM definitions (reference) ===\n{definitions}\n\n"
        f"=== FM examples (reference) ===\n{examples}"
    )


def parse_label(response: str) -> str:
    m = re.search(r"\b(progressing|looping|drifting|failing)\b", response, re.IGNORECASE)
    return m.group(1).lower() if m else ''


def call_judge(client, model: str, prompt: str) -> str:
    kwargs = {'model': model, 'messages': [{'role': 'user', 'content': prompt}]}
    if not (model.startswith('o1') or model.startswith('o3')):
        kwargs['temperature'] = 0
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ''


def load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    cache = {}
    with open(CACHE_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            cache[rec['session_id']] = rec
    return cache


def append_cache(record: dict) -> None:
    with open(CACHE_PATH, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='o1')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--shuffle', action='store_true', help='shuffle sessions before applying --limit')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--stratified', action='store_true', help='sample evenly across classes')
    ap.add_argument('--no-judge', action='store_true')
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(LOG_PATH, mode='w', encoding='utf-8'),
                  logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger()

    definitions = (TAXONOMY / 'definitions.txt').read_text(encoding='utf-8')
    examples = (TAXONOMY / 'examples.txt').read_text(encoding='utf-8')

    sessions = [json.loads(line) for line in open(DATA / 'sessions.jsonl', encoding='utf-8')]
    rng = random.Random(args.seed)
    if args.stratified and args.limit:
        by_class = {c: [s for s in sessions if s['label'] == c] for c in CLASSES}
        for c in CLASSES:
            rng.shuffle(by_class[c])
        per = args.limit // len(CLASSES)
        sessions = [s for c in CLASSES for s in by_class[c][:per]]
        rng.shuffle(sessions)
    elif args.shuffle:
        rng.shuffle(sessions)
        if args.limit:
            sessions = sessions[:args.limit]
    elif args.limit:
        sessions = sessions[:args.limit]
    log.info(f"Model: {args.model}    Sessions: {len(sessions)}")

    cache = load_cache()
    log.info(f"Cached: {len(cache)}")

    client = None
    if not args.no_judge:
        env_path = SRC / '.env'
        if env_path.exists():
            for line in env_path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            log.error("OPENAI_API_KEY not set. Use --no-judge to run on cache only.")
            sys.exit(1)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    rows = []
    t0 = time.time()
    for i, s in enumerate(sessions):
        sid = s['session_id']
        if sid in cache:
            pred = cache[sid]['pred_label']
        elif args.no_judge:
            log.warning(f"  [skip] {sid} not in cache")
            continue
        else:
            prompt = build_prompt(s['trajectory'][:MAX_TRACE_CHARS], definitions, examples)
            response = call_judge(client, args.model, prompt)
            pred = parse_label(response)
            append_cache({'session_id': sid, 'pred_label': pred, 'raw_response': response})
            log.info(f"  [{i + 1}/{len(sessions)}] {sid} -> {pred}")

        rows.append({'session_id': sid, 'true_label': s['label'], 'pred_label': pred})

    log.info(f"Wall time: {time.time() - t0:.1f}s")

    with open(PRED_PATH, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['session_id', 'true_label', 'pred_label'])
        w.writeheader()
        w.writerows(rows)
    log.info(f"Wrote {PRED_PATH}")

    if not rows:
        return

    y_true = [r['true_label'] for r in rows]
    y_pred = [r['pred_label'] for r in rows]
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    log.info("")
    log.info(f"Accuracy: {acc:.3f}  (N={len(y_true)})")

    log.info(f"{'class':<14}{'precision':>11}{'recall':>10}{'f1':>8}{'support':>10}")
    for c in CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        log.info(f"{c:<14}{prec:>11.3f}{rec:>10.3f}{f1:>8.3f}{tp + fn:>10d}")

    log.info("")
    log.info("Confusion matrix (rows=true, cols=pred):")
    log.info(f"  {'':<14}" + ''.join(f"{c:>12}" for c in CLASSES))
    for t in CLASSES:
        log.info(f"  {t:<14}" + ''.join(
            f"{sum(1 for yt, yp in zip(y_true, y_pred) if yt == t and yp == p):>12d}"
            for p in CLASSES))

    log.info("")
    log.info(f"True dist:  {dict(Counter(y_true))}")
    log.info(f"Pred dist:  {dict(Counter(y_pred))}")


if __name__ == '__main__':
    main()
