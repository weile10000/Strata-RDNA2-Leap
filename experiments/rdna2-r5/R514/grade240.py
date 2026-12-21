from pathlib import Path
import sys, json, re, csv, gzip, hashlib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite240 import all_items

d = Path(sys.argv[1])
items = all_items()

def check_item(it, r):
    msg = r['choices'][0]['message']
    fin = r['choices'][0]['finish_reason']
    trunc = (fin == 'length')
    if it['cat'] == 'tool':
        tcs = msg.get('tool_calls') or []
        if len(tcs) != 1:
            return False, False, trunc, str(msg)[:80]
        fn = tcs[0].get('function', {})
        name = fn.get('name')
        try:
            args = json.loads(fn.get('arguments', '{}')) if isinstance(fn.get('arguments'), str) else fn.get('arguments')
        except Exception:
            args = None
        ok = (name == it['ans']['name'] and args == it['ans']['args'])
        return ok, ok, trunc, f"{name}({args})"
    text = (msg.get('content') or '').strip()
    ans = it['ans']
    strict = (text == ans)
    # Extracted match: strip markdown bold/backticks, or last integer/word match
    cleaned = re.sub(r'^[*`"\'\s]+|[*`"\'\s.]+$', '', text)
    if re.fullmatch(r'-?\d+', ans):
        nums = re.findall(r'-?\d+', text)
        extracted = (cleaned == ans) or (bool(nums) and nums[-1] == ans)
    else:
        extracted = (cleaned == ans) or (ans in re.findall(r'[A-Za-z0-9_-]+', text)[-2:])
    return strict, extracted, trunc, text

def eval_arm(i, mode):
    tag = f'{i}-{mode}'
    log = (d / f'{tag}.log').read_text(errors='replace')
    slots = re.search(r'pre-filled (\d+) of (\d+)', log).groups()
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad', log, re.I)
    crows = list(csv.reader((d / f'{tag}.csv').open()))[1:]
    ded = max(float(r[1]) for r in crows if len(r) > 3)
    shr = max(float(r[2]) for r in crows if len(r) > 3)
    ram = min(float(r[3]) for r in crows if len(r) > 3)
    res = []
    for j, it in enumerate(items):
        case = f"{j:03d}-{it['cat']}"
        f = d / f'{tag}-{case}.json'
        r = json.loads(f.read_text('utf8'))
        req_sha = hashlib.sha256(gzip.open(f.with_suffix('.req.gz')).read()).digest()
        strict, extr, trunc, raw = check_item(it, r)
        t = r['timings']
        res.append(dict(cat=it['cat'], strict=strict, extr=extr, trunc=trunc, raw=raw, sha=req_sha,
                        wall=r['wall'], pn=t['predicted_n'], pms=t['predicted_ms'], pref=t['prompt_ms'], cn=t['cache_n']))
    print(f"=== {tag} | slots={slots} | VRAM ded={ded:.0f} shr={shr:.0f} RAM_min={ram:.0f} ===")
    cats = ['arith', 'logic', 'json', 'long_lookup', 'long_calc', 'tool', 'code', 'ALL']
    for c in cats:
        sub = res if c == 'ALL' else [x for x in res if x['cat'] == c]
        s_ok = sum(x['strict'] for x in sub)
        e_ok = sum(x['extr'] for x in sub)
        tr = sum(x['trunc'] for x in sub)
        wall = sum(x['wall'] for x in sub)
        pn = sum(x['pn'] for x in sub)
        pms = sum(x['pms'] for x in sub)
        tps = pn / (pms / 1000.0) if pms > 0 else 0.0
        print(f"  {c:12s} n={len(sub):3d} strict={s_ok:3d} extr={e_ok:3d} trunc={tr:2d} wall={wall:6.2f}s pred_n={pn:5d} tok/s={tps:6.2f}")
    print(f"  40K first prefill (item 120): {res[120]['pref']:.1f} ms")
    return res

a = eval_arm(0, 'l')
b = eval_arm(1, 'r513')
assert all(x['sha'] == y['sha'] for x, y in zip(a, b)), 'request mismatch!'
cache_diff = sum(x['cn'] != y['cn'] for x, y in zip(a, b))
raw_diff = sum(x['raw'] != y['raw'] for x, y in zip(a, b))
s_gain = sum(not x['strict'] and y['strict'] for x, y in zip(a, b))
s_loss = sum(x['strict'] and not y['strict'] for x, y in zip(a, b))
e_gain = sum(not x['extr'] and y['extr'] for x, y in zip(a, b))
e_loss = sum(x['extr'] and not y['extr'] for x, y in zip(a, b))
print(f"DIFF (l -> r513): cache_diff={cache_diff} raw_diff={raw_diff}/240 strict=+{s_gain}/-{s_loss} extr=+{e_gain}/-{e_loss}")
