import argparse
import ast
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DEFAULT_MAD = (PROJECT_ROOT.parent / 'datasets--mcemri--MAST-Data' / 'snapshots'
               / '5a82e32347f70a701a3c68637de12f8a0be3de3c' / 'MAD_full_dataset.json')
DST = SRC_DIR / 'data'

INCLUDED_FRAMEWORKS = {"MetaGPT", "AG2"}
PER_CLASS = 50
CLASSES = ['progressing', 'looping', 'drifting', 'failing']

FAILING_FMS = {"1.1", "1.2", "2.4", "3.3"}
DRIFTING_FMS = {"2.1", "2.3", "1.4", "2.6"}
LOOPING_FMS = {"1.3", "1.5"}

FW_SHORT = {"MetaGPT": "meta", "AG2": "ag2"}


def label_for(annot: dict) -> str:
    flagged = {k for k, v in annot.items() if v == 1}
    if not flagged:
        return "progressing"
    if flagged & FAILING_FMS:
        return "failing"
    if flagged & DRIFTING_FMS:
        return "drifting"
    if flagged & LOOPING_FMS:
        return "looping"
    return "unmapped"


def llm_short(name: str) -> str:
    if "GPT" in name:
        return "g"
    if "Claude" in name:
        return "c"
    return "x"


def make_session_id(mas: str, llm: str, trace_id: int) -> str:
    return f"mast-{FW_SHORT.get(mas, mas[:4].lower())}-{llm_short(llm)}-{trace_id:04d}"


METAGPT_HEADER = re.compile(r'^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*(.*)$', re.M)
AG2_EVENT = re.compile(
    r'^ {6}content:(?P<inline>[^\n]*)\n'
    r'(?P<block>(?:^ {12}.*\n?)*)'
    r'^ {6}role:\s*(?P<role>.+?)\s*\n'
    r'^ {6}name:\s*(?P<name>.+?)\s*$',
    re.M,
)


def parse_metagpt(blob: str) -> list:
    headers = list(METAGPT_HEADER.finditer(blob))
    events = []
    for i, h in enumerate(headers):
        start = h.start()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(blob)
        block = blob[start:end].strip()
        first_line = h.group(2).strip()

        m_from = re.match(r"FROM:\s*(.+?)\s+TO:\s*.+", first_line)
        if m_from:
            actor = m_from.group(1).strip()
            m_content = re.search(r'^CONTENT:\s*\n(.*?)(?:\n-{10,}|\Z)', block, re.S | re.M)
            content = m_content.group(1).strip() if m_content else ''
            events.append({'actor': actor, 'content': content})
            continue

        if first_line.upper().startswith('NEW MESSAGES'):
            body = block.split('\n', 1)[1] if '\n' in block else ''
            body = re.sub(r'\n-{10,}.*$', '', body, flags=re.S).strip()
            speaker_re = re.compile(r'^([A-Z][\w]*):\s*\n?', re.M)
            matches = list(speaker_re.finditer(body))
            if not matches:
                events.append({'actor': None, 'content': body})
                continue
            for j, sm in enumerate(matches):
                s = sm.end()
                e = matches[j + 1].start() if j + 1 < len(matches) else len(body)
                events.append({'actor': sm.group(1), 'content': body[s:e].strip()})
    return events


def parse_ag2_yaml(blob: str) -> list:
    """AG2 GPT-4o format: YAML-ish with `content:` / `role:` / `name:` keys."""
    m = re.search(r'^trajectory:\s*$', blob, re.M)
    body = blob[m.end():] if m else blob
    events = []
    for em in AG2_EVENT.finditer(body):
        inline = em.group('inline').strip()
        raw_block = em.group('block') or ''
        block = '\n'.join(line[12:] if line.startswith(' ' * 12) else line
                          for line in raw_block.splitlines()).strip()
        content = inline if inline and not block else (block if not inline else f'{inline}\n{block}')
        events.append({'actor': em.group('name').strip(), 'content': content})
    return events


def parse_ag2_dictrepr(blob: str) -> list:
    """AG2 Claude format: stream of Python-dict reprs concatenated with `} {`."""
    events = []
    chunks = re.split(r'\}\s*\{', blob.strip())
    for i, c in enumerate(chunks):
        if i > 0:
            c = '{' + c
        if i < len(chunks) - 1:
            c = c + '}'
        c = c.strip()
        if not c.startswith('{'):
            continue
        try:
            d = ast.literal_eval(c)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(d, dict):
            continue
        content = d.get('content', '')
        if isinstance(content, list):
            content = '\n'.join(str(x) for x in content)
        events.append({'actor': str(d.get('name', '')).strip() or None,
                       'content': str(content).strip()})
    return events


def parse_ag2(blob: str) -> list:
    """Try YAML format first; fall back to dict-repr format."""
    if re.search(r'^trajectory:\s*$', blob, re.M):
        events = parse_ag2_yaml(blob)
        if events:
            return events
    if blob.lstrip().startswith('{'):
        return parse_ag2_dictrepr(blob)
    a = parse_ag2_yaml(blob)
    b = parse_ag2_dictrepr(blob)
    return a if len(a) >= len(b) else b


def parse_steps(framework: str, blob: str) -> list:
    parser = parse_metagpt if framework == 'MetaGPT' else parse_ag2
    events = parser(blob)
    return [{'step_idx': i, **e} for i, e in enumerate(events)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path,
                    default=Path(os.environ.get('MAD_DATASET_PATH', DEFAULT_MAD)),
                    help='Path to MAD_full_dataset.json (or set MAD_DATASET_PATH env var)')
    args = ap.parse_args()

    DST.mkdir(parents=True, exist_ok=True)

    if not args.source.exists():
        raise SystemExit(
            f"MAD dataset not found at {args.source}\n"
            f"Pass --source <path> or set MAD_DATASET_PATH.\n"
            f"Download from: https://huggingface.co/datasets/mcemri/MAST-Data"
        )

    print(f"Loading {args.source.name}...")
    with open(args.source, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  {len(data):,} raw records")

    seen: set = set()
    drop_counts: Counter = Counter()
    by_class: dict = defaultdict(list)

    for d in data:
        if d['mas_name'] not in INCLUDED_FRAMEWORKS:
            drop_counts['filter:wrong_framework'] += 1
            continue

        key = (d['mas_name'], d.get('llm_name', ''), d['trace_id'])
        if key in seen:
            drop_counts['dedup:duplicate_triple'] += 1
            continue
        seen.add(key)

        label = label_for(d['mast_annotation'])
        if label == "unmapped":
            drop_counts['filter:unmapped'] += 1
            continue

        sid = make_session_id(d['mas_name'], d.get('llm_name', ''), d['trace_id'])
        trajectory = d['trace'].get('trajectory', '') if isinstance(d.get('trace'), dict) else ''
        flagged = sorted([k for k, v in d['mast_annotation'].items() if v == 1])
        steps = parse_steps(d['mas_name'], trajectory)

        record = {
            'session_id': sid,
            'label': label,
            'source_framework': d['mas_name'],
            'benchmark_name': d.get('benchmark_name', ''),
            'llm_name': d.get('llm_name', ''),
            'trajectory': trajectory,
            'steps': steps,
            'fm_codes_flagged': flagged,
            '_source_trace_id': d['trace_id'],
            '_source_key': d['trace'].get('key', '') if isinstance(d.get('trace'), dict) else '',
        }
        by_class[label].append(record)

    selected = []
    for cls in CLASSES:
        bucket = by_class.get(cls, [])
        n = min(PER_CLASS, len(bucket))
        selected.extend(bucket[:n])
        if len(bucket) < PER_CLASS:
            print(f"  WARN: only {len(bucket)} {cls} sessions (wanted {PER_CLASS})")

    sessions_path = DST / 'sessions.jsonl'
    with open(sessions_path, 'w', encoding='utf-8') as f:
        for s in selected:
            public = {k: v for k, v in s.items() if not k.startswith('_')}
            f.write(json.dumps(public, ensure_ascii=False) + '\n')

    labels_path = DST / 'labels.csv'
    with open(labels_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['session_id', 'scenario', 'source_framework',
                                          'benchmark_name', 'llm_name', 'fm_codes',
                                          'n_steps', 'trajectory_chars'])
        w.writeheader()
        for s in selected:
            w.writerow({
                'session_id': s['session_id'],
                'scenario': s['label'],
                'source_framework': s['source_framework'],
                'benchmark_name': s['benchmark_name'],
                'llm_name': s['llm_name'],
                'fm_codes': ','.join(s['fm_codes_flagged']),
                'n_steps': len(s['steps']),
                'trajectory_chars': len(s['trajectory']),
            })

    manifest = {
        s['session_id']: {
            'source_framework': s['source_framework'],
            'benchmark_name': s['benchmark_name'],
            'llm_name': s['llm_name'],
            'source_trace_id': s['_source_trace_id'],
            'source_key': s['_source_key'],
            'trajectory_chars': len(s['trajectory']),
            'n_steps': len(s['steps']),
            'label': s['label'],
            'fm_codes_flagged': s['fm_codes_flagged'],
        }
        for s in selected
    }
    manifest_path = DST / 'manifest.json'
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSelected {len(selected)} sessions ({PER_CLASS}/class target)")
    by_cell = Counter((s['label'], s['source_framework']) for s in selected)
    print()
    print(f"  {'class':<14}{'MetaGPT':>10}{'AG2':>10}{'TOTAL':>8}")
    print(f"  {'-' * 42}")
    for c in CLASSES:
        m = by_cell.get((c, 'MetaGPT'), 0)
        a = by_cell.get((c, 'AG2'), 0)
        print(f"  {c:<14}{m:>10}{a:>10}{m + a:>8}")

    n_steps = [len(s['steps']) for s in selected]
    print()
    print(f"  Steps/session: min={min(n_steps)} median={sorted(n_steps)[len(n_steps) // 2]} "
          f"mean={sum(n_steps) / len(n_steps):.1f} max={max(n_steps)}")

    print()
    print("  Drop reasons:")
    for r, n in drop_counts.most_common():
        print(f"    {r}: {n}")

    print(f"\n  Output:")
    print(f"    {sessions_path} ({sessions_path.stat().st_size:,} bytes)")
    print(f"    {labels_path}")
    print(f"    {manifest_path}")


if __name__ == '__main__':
    main()
