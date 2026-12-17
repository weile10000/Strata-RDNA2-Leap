#!/usr/bin/env python3
"""ABBA runner for candidate switches on the patched 0.1.83 build.

Baseline is the upstream0183-auto.json profile (patched exe, auto policy,
STRATA_ADAPT_FETCH=1, --adapt-every 1). The flag arm adds --env/--args-json.
Each run goes through bench_readthrough.run_one (same QC and retry).
"""
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bench_readthrough as br

ap = argparse.ArgumentParser()
ap.add_argument('--profile', type=Path, default=HERE / 'upstream0183-auto.json')
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--env', action='append', default=[])
ap.add_argument('--args-json', default='[]')
ap.add_argument('--order', default='base,flag,flag,base')
ap.add_argument('--max-new', type=int, default=384)
ap.add_argument('--timeout', type=int, default=300)
ap.add_argument('--max-attempts', type=int, default=2)
ap.add_argument('--prompt-file', type=Path, default=None)
args = ap.parse_args()
if args.prompt_file is not None:
    br.PROMPT = args.prompt_file
envx = {}
for e in args.env:
    k, _, v = e.partition('=')
    assert k and _ , e
    envx[k] = v
extra_args = json.loads(args.args_json)
br.PROFILES['auto'] = args.profile
br.EXPECTED_ENGINE['auto'] = '0.1.83'
args.out.mkdir(parents=True, exist_ok=True)
records = []
for i, label in enumerate([x.strip() for x in args.order.split(',') if x.strip()]):
    isflag = label == 'flag'
    rec = br.run_one('auto', label, extra_args if isflag else [], envx if isflag else None,
                     args.max_new, args.out, i, args.timeout, args.max_attempts)
    rec['env_extra'] = envx if isflag else {}
    rec['extra_args'] = extra_args if isflag else []
    rec['prompt_file'] = str(br.PROMPT)
    records.append(rec)
    (args.out / 'summary.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
for label in ('base', 'flag'):
    v = [r['tok_s'] for r in records if r['label'] == label and r['valid'] and r['tok_s']]
    print('SUMMARY', label, v, 'median', statistics.median(v) if v else None)