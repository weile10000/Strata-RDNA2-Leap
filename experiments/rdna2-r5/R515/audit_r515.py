"""Audit R5.15 4-arm soak: baseline (l), r513 cold1 (c1), r513 cold2 (c2), r513 fallback (fb)."""
from pathlib import Path
import sys, json, re, csv, gzip, hashlib, statistics as st

d = Path(sys.argv[1])
ARMS = [(0, 'l'), (1, 'c1'), (2, 'c2'), (3, 'fb')]

LONG_TRUTH = {
    'X_6131': f'{(137 * 6131 + 4711) % 100000:05}',
    'X_1790': f'{(137 * 1790 + 4711) % 100000:05}',
    'Y_9731': f'{(319 * 9731 + 4711) % 100000:05}',
    'Y_2441': f'{(319 * 2441 + 4711) % 100000:05}',
    'Y_11002': f'{(319 * 11002 + 4711) % 100000:05}',
}

def load_arm(i, mode):
    tag = f'{i}-{mode}'
    log = (d / f'{tag}.log').read_text(errors='replace')
    slots = re.search(r'pre-filled (\d+) of (\d+)', log).groups()
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad', log, re.I), f'log error in {tag}'
    local_active = 'request-local greedy DF2 policy active' in log
    crows = list(csv.reader((d / f'{tag}.csv').open()))[1:]
    deds = [float(r[1]) for r in crows if len(r) > 3]
    shrs = [float(r[2]) for r in crows if len(r) > 3]
    rams = [float(r[3]) for r in crows if len(r) > 3]
    # Compare early vs late VRAM/RAM (memory drift check)
    n = len(deds)
    early_ded = st.median(deds[max(1, n//10):max(2, n//5)])
    late_ded = st.median(deds[max(1, 4*n//5):])
    early_ram = st.median(rams[max(1, n//10):max(2, n//5)])
    late_ram = st.median(rams[max(1, 4*n//5):])

    files = sorted(d.glob(f'{tag}-[0-9][0-9][0-9]-*.json'))
    assert len(files) == 64, f'{tag}: expected 64, got {len(files)}'
    items = []
    for f in files:
        name = f.stem.split('-', 3)[3]
        r = json.loads(f.read_text('utf8'))
        req_sha = hashlib.sha256(gzip.open(f.with_suffix('.req.gz')).read()).digest()
        msg = r['choices'][0]['message']
        items.append(dict(name=name, msg=msg, text=(msg.get('content') or '').strip(), fin=r['choices'][0]['finish_reason'],
                          wall=r['wall'], ttft=r.get('ttft'), t=r['timings'], sha=req_sha))
    return dict(tag=tag, mode=mode, slots=slots, local_active=local_active,
                ded_peak=max(deds), shr_peak=max(shrs), ram_min=min(rams),
                early_ded=early_ded, late_ded=late_ded, early_ram=early_ram, late_ram=late_ram,
                items=items)

arms = [load_arm(i, m) for i, m in ARMS]

for a in arms:
    items = a['items']
    shj = [x['text'] for x in items if x['name'] == 'src_SHJ']
    plj = [x['text'] for x in items if x['name'] == 'src_PLJ']
    nxt = [x for x in items if x['name'] == 'src_NXT']
    streams = [x for x in items if x['name'].startswith('stream_')]
    mt = [x['text'] for x in items if x['name'].startswith('mt_')]
    tools_call = [x for x in items if x['name'] in ('tool_sq', 'tool_wx', 'tool_fx')]
    tools_ok = sum(bool(x['msg'].get('tool_calls')) for x in tools_call)
    tools_res = [x['text'] for x in items if x['name'].endswith('_res')]
    longs = [x for x in items if x['name'].startswith('long_')]
    long_hit = 0
    for x in longs:
        key = x['name'].removeprefix('long_')
        if LONG_TRUTH[key] in x['text']:
            long_hit += 1
    p60 = items[0]['wall']
    p120 = next(x['wall'] for x in longs if x['name'] == 'long_X_6131')
    p165 = next(x['wall'] for x in longs if x['name'] == 'long_Y_9731')
    ttfts = [round(x['ttft'] * 1000, 1) for x in streams]
    total_wall = sum(x['wall'] for x in items)
    print(f"=== {a['tag']} | slots={a['slots']} | local_active={a['local_active']} | wall={total_wall:.1f}s ===")
    print(f"  VRAM ded_peak={a['ded_peak']:.0f} shr_peak={a['shr_peak']:.0f} RAM_min={a['ram_min']:.0f} | drift ded {a['early_ded']:.0f}->{a['late_ded']:.0f} ram {a['early_ram']:.0f}->{a['late_ram']:.0f}")
    print(f"  SHJ({len(shj)}): ok={sum(x=='8' for x in shj)}/{len(shj)} vals={set(shj)} | PLJ({len(plj)}): ok={sum(x=='40' for x in plj)}/{len(plj)}")
    print(f"  NXT({len(nxt)}): unique={len({x['text'] for x in nxt})} lens={set(len(x['text']) for x in nxt)} fin={set(x['fin'] for x in nxt)}")
    print(f"  stream TTFT ms: {ttfts} | unique={len({x['text'] for x in streams})}")
    print(f"  multi-turn (expect OK/46/89/178): {mt}")
    print(f"  tools called: {tools_ok}/3 | backfill samples: {[x[:30] for x in tools_res]}")
    print(f"  long 120K/165K hits: {long_hit}/{len(longs)} | prefills 60K/120K/165K: {p60:.2f}s / {p120:.2f}s / {p165:.2f}s")
    print(f"  long cache_n: {[x['t'].get('cache_n') for x in longs]}")

# Cross-cold-start parity: c1 vs c2 on all 61 temperature=0 requests
c1, c2 = arms[1]['items'], arms[2]['items']
t0_idx = [j for j, x in enumerate(c1) if not x['name'].startswith('samp_')]
req_eq = all(c1[j]['sha'] == c2[j]['sha'] for j in t0_idx)
cache_diff = sum(c1[j]['t'].get('cache_n') != c2[j]['t'].get('cache_n') for j in t0_idx)
msg_diff = sum(c1[j]['msg'] != c2[j]['msg'] for j in t0_idx)
print(f"\nCROSS-COLD-START PARITY (c1 slots={arms[1]['slots'][0]} vs c2 slots={arms[2]['slots'][0]}, {len(t0_idx)} T=0 requests):")
print(f"  req_eq={req_eq} cache_diff={cache_diff} msg_diff={msg_diff}/{len(t0_idx)}")
if msg_diff:
    for j in t0_idx:
        if c1[j]['msg'] != c2[j]['msg']:
            print('  DIFF:', j, c1[j]['name'], repr(c1[j]['text'][:60]), 'vs', repr(c2[j]['text'][:60]))

# Fallback check: fb should have local_active == False and still pass all functional checks
print(f"\nFALLBACK CHECK (fb): local_active={arms[3]['local_active']} (expected False), slots={arms[3]['slots'][0]}")
