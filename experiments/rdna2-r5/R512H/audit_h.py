from pathlib import Path
import sys, json, re, csv, gzip, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "R512E"))
from constants import keys, fixture

truth = {**keys, **fixture('V', 300, 2741)[1], **fixture('W', 900, 5723)[1]}
d = Path(sys.argv[1])

def load_arm(i, mode):
    tag = f'{i}-{mode}'
    log = (d / f'{tag}.log').read_text(errors='replace')
    m_slots = re.search(r'pre-filled (\d+) of (\d+)', log)
    slots = (int(m_slots.group(1)), int(m_slots.group(2))) if m_slots else None
    rt_checks = re.findall(r'read-through check: (\d+) windows?, (\d+) bad', log)
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad', log, re.I), f'log error in {tag}'
    files = sorted(d.glob(f'{tag}-[0-9][0-9][0-9]-*.json'))
    assert len(files) == 75, f'expected 75, got {len(files)}'
    V = 248320
    arr = np.stack([np.frombuffer((d / f'row{i}.{j}').read_bytes(), dtype=np.float32) for j in range(75)])
    assert arr.shape == (75, V) and np.all(np.isfinite(arr)), f'bad logits in {tag}'

    # Parse trace
    trace_lines = (d / f'trace{i}').read_text(errors='replace').splitlines()

    # Parse CSV
    crows = list(csv.reader((d / f'{tag}.csv').open()))[1:]
    ded = max(float(r[1]) for r in crows if len(r) > 3)
    shr = max(float(r[2]) for r in crows if len(r) > 3)
    ram = min(float(r[3]) for r in crows if len(r) > 3)

    items = []
    for idx, f in enumerate(files):
        k = f.stem.split('-', 3)[3]
        r = json.loads(f.read_text('utf8'))
        msg = r['choices'][0]['message']['content']
        req_sha = hashlib.sha256(gzip.open(f.with_suffix('.req.gz')).read()).digest()
        items.append((k, msg, r['timings'], r['wall'], r['choices'][0]['finish_reason'], req_sha))
    return dict(tag=tag, slots=slots, rt=rt_checks[-1] if rt_checks else None, arr=arr, items=items, trace=trace_lines, ded=ded, shr=shr, ram=ram)

arms = [load_arm(0, 'l'), load_arm(1, 'gb'), load_arm(2, 'h')]

for a in arms:
    items = a['items']
    ref = items[6:50:2]
    queries = items[7:51:2]
    newq = items[51:]
    shj = [x for x in items if x[0] == 'SHJ']
    nxt = [x for x in items if x[0] == 'NXT']
    q_ok = sum(x[1].strip() == str(truth[x[0]]) for x in queries)
    q_fail = [(x[0], x[1].strip()[:30]) for x in queries if x[1].strip() != str(truth[x[0]])]
    r_ok = sum(x[1].strip() == str(truth[x[0]]) for x in ref)
    n_ok = sum(x[1].strip() == str(truth[x[0]]) for x in newq)
    shj_ans = [x[1].strip() for x in shj]
    print(f"=== {a['tag']} | slots={a['slots']} | rt={a['rt']} | VRAM ded={a['ded']:.0f} shr={a['shr']:.0f} RAM_min={a['ram']:.0f} ===")
    print(f"  ref(PLJ): {r_ok}/{len(ref)} | queries(22): {q_ok}/{len(queries)} | new(24): {n_ok}/{len(newq)}")
    print(f"  SHJ(4): {shj_ans} (truth={truth['SHJ']})")
    print(f"  failed queries: {q_fail}")
    print(f"  NXT unique answers: {len({x[1] for x in nxt})}, lens: {[len(x[1]) for x in nxt]}, walls: {[round(x[3],3) for x in nxt]}")

def compare(a, b):
    req_eq = all(x[5] == y[5] for x, y in zip(a['items'], b['items']))
    cache_diff = sum(x[2]['cache_n'] != y[2]['cache_n'] for x, y in zip(a['items'], b['items']))
    msg_diff = sum(x[1] != y[1] for x, y in zip(a['items'], b['items']))
    u_a = a['arr'].view(np.uint32)
    u_b = b['arr'].view(np.uint32)
    bit_diff = int(np.count_nonzero(u_a != u_b))
    row_diff = int(np.count_nonzero(np.any(u_a != u_b, axis=1)))
    max_abs = float(np.max(np.abs(a['arr'] - b['arr'])))
    trace_eq = (a['trace'] == b['trace'])
    print(f"COMPARE {a['tag']} vs {b['tag']}: req_eq={req_eq} cache_diff={cache_diff} msg_diff={msg_diff}/75 row_diff={row_diff}/75 bit_diff={bit_diff}/{u_a.size} max_abs={max_abs:.6g} trace_eq={trace_eq}")

compare(arms[1], arms[2])
compare(arms[0], arms[2])
