import pathlib, json, csv, re, sys, statistics as st

d = pathlib.Path(sys.argv[1])
for i, mode in [(0, 'l'), (1, 'h')]:
    tag = f'{i}-{mode}'
    log = (d / f'{tag}.log').read_text(errors='replace')
    slots = re.search(r'pre-filled (\d+) of (\d+)', log).groups()
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad', log, re.I)
    crows = list(csv.reader((d / f'{tag}.csv').open()))[1:]
    ded = max(float(r[1]) for r in crows if len(r) > 3)
    shr = max(float(r[2]) for r in crows if len(r) > 3)
    ram = min(float(r[3]) for r in crows if len(r) > 3)
    files = sorted(d.glob(f'{tag}-[0-9][0-9][0-9]-*.json'))
    assert len(files) == 34
    items = [(f.stem.split('-', 3)[3], json.loads(f.read_text('utf8'))) for f in files]
    plj = [r['choices'][0]['message']['content'].strip() for k, r in items if k == 'PLJ']
    shj = [r['choices'][0]['message']['content'].strip() for k, r in items if k == 'SHJ']
    nxt = [r for k, r in items if k == 'NXT']
    streams = [r for k, r in items if k == 'stream']
    code = [r['choices'][0]['message']['content'].strip() for k, r in items if k == 'code']
    tool = [r for k, r in items if k in ('tool', 'result')]
    longs = [(k, r['choices'][0]['message']['content'].strip(), r['choices'][0]['finish_reason'], r['timings'].get('cache_n'), round(r['wall'], 2)) for k, r in items if k[0] in 'XY']
    ttfts = [round(r['ttft'] * 1000, 1) for r in streams]
    nxt_toks = [r['timings']['predicted_n'] for r in nxt]
    nxt_ms = [r['timings']['predicted_ms'] for r in nxt]
    nxt_tps = [round(n / (m / 1000), 1) for n, m in zip(nxt_toks, nxt_ms)]
    nxt_uniq = len({r['choices'][0]['message']['content'] for r in nxt})
    st_uniq = len({r['choices'][0]['message']['content'] for r in streams})
    print(f'=== {tag} | slots={slots} | VRAM ded={ded:.0f} shr={shr:.0f} RAM_min={ram:.0f} ===')
    print(f'  PLJ({len(plj)}): {plj}')
    print(f'  SHJ({len(shj)}): {shj}')
    print(f'  NXT({len(nxt)}): unique={nxt_uniq} toks={nxt_toks} tps={nxt_tps} med_tps={st.median(nxt_tps):.1f}')
    print(f'  stream TTFT ms: {ttfts} | stream unique={st_uniq}')
    print(f'  code({len(code)}): unique={len(set(code))} sample={code[0]!r}')
    print(f'  tool finish={tool[0]["choices"][0]["finish_reason"]} result={tool[1]["choices"][0]["message"]["content"].strip()!r}')
    print('  longs(8):')
    for x in longs:
        print('   ', x)
