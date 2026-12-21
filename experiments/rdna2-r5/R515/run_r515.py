"""R5.15 Full-Stack A/B, Cross-Cold-Start Determinism, Fallback & Long-Context Soak."""
import sys, os, re, json, time, subprocess, socket, urllib.request, gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[0] / "R512E"))
sys.path.append(str(HERE.parents[0] / "R512B"))
sys.path.append(str(HERE.parents[0] / "R512A"))

P = Path(os.environ['R5_PROFILE'])
PY = os.environ['R5_PYTHON']
CLI = os.environ['R5_CLI']
D = Path(sys.argv[2]) if len(sys.argv) > 2 else (HERE / time.strftime('soak-%Y%m%d-%H%M%S'))
D.mkdir(parents=True, exist_ok=True)

def engine():
    out = subprocess.check_output(['tasklist', '/NH']).lower()
    return any(x in out for x in (b'strata.exe', b'xc2.exe', b'xc2_boot.exe', b'r512l.exe', b'r513.exe', b'r512h.exe', b'r512gb.exe'))

TOOLS_3 = [
    {
        "type": "function",
        "function": {
            "name": "square",
            "description": "Return n*n for an integer.",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an integer amount between currencies.",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "integer"}, "from_cur": {"type": "string"}, "to_cur": {"type": "string"}},
                "required": ["amount", "from_cur", "to_cur"],
            },
        },
    },
]

def run_suite(ask):
    sys.path.insert(0, os.environ['R5_EXPERIMENTS'])
    from fixture import request as fx_request
    d0 = fx_request('test', 'PLJ')
    PREFIX = d0['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
    seq = 0
    def step(name, msgs, n=128, **opts):
        nonlocal seq
        case = f"{seq:03d}-{name}"
        seq += 1
        return ask(case, msgs, n, **opts)

    def src_ask(sym, n=48, **opts):
        return step(f"src_{sym}", [dict(role='user', content=PREFIX + f'Return {sym} as a decimal integer only.')], n, strata_prefix=d0['strata_prefix'], **opts)

    # 1. 60K Source-Code Prefix + SHJ/PLJ/NXT + 3 streaming TTFT (16 requests)
    src_ask('PLJ', 48)
    src_ask('NXT', 128)
    src_ask('SHJ', 48)
    for sym in ['P_STOP', 'NP', 'RXJ', 'PRJ', 'LN', 'LC', 'PFW', 'STALE']:
        src_ask(sym, 48)
    for k in range(3):
        step(f"stream_{k}", [dict(role='user', content=PREFIX + 'Return NXT as a decimal integer only.')], 128, stream=True, strata_prefix=d0['strata_prefix'])
    src_ask('SHJ', 48)
    src_ask('NXT', 128)

    # 2. Multi-Turn Stateful Conversation (4 turns)
    hist = [dict(role='user', content='Remember these three numbers: A=17, B=29, C=43. Reply with OK only.')]
    m1 = step('mt_1', hist, 32)
    hist.append(dict(role='assistant', content=m1.get('content', '')))
    hist.append(dict(role='user', content='What is A + B? Reply with only the integer.'))
    m2 = step('mt_2', hist, 32)
    hist.append(dict(role='assistant', content=m2.get('content', '')))
    hist.append(dict(role='user', content='Now add C to that sum. Reply with only the integer.'))
    m3 = step('mt_3', hist, 32)
    hist.append(dict(role='assistant', content=m3.get('content', '')))
    hist.append(dict(role='user', content='Finally multiply your previous answer by 2. Reply with only the integer.'))
    step('mt_4', hist, 32)

    # 3. Tool-Calling + Result Backfill (6 requests)
    tool_tests = [
        ('tool_sq', 'Use the square tool to compute 37 squared.', 'square', '{"result": 1369}'),
        ('tool_wx', 'Call get_weather for Tokyo in celsius.', 'get_weather', '{"temp_c": 14, "condition": "clear"}'),
        ('tool_fx', 'Convert 250 EUR to USD using convert_currency.', 'convert_currency', '{"converted": 272.5, "currency": "USD"}'),
    ]
    for tname, prompt, expect_fn, fake_res in tool_tests:
        msgs = [dict(role='user', content=prompt)]
        tm = step(tname, msgs, 128, tools=TOOLS_3)
        tcs = tm.get('tool_calls') or []
        tc_id = tcs[0]['id'] if tcs else 'call_0'
        msgs2 = msgs + [tm, dict(role='tool', tool_call_id=tc_id, name=expect_fn, content=fake_res)]
        step(tname + '_res', msgs2, 64, tools=TOOLS_3)

    # 4. Long-Context 120K & 165K Parked-Session Soak + Mixed T=0/T=0.7 (20 requests)
    doc120 = 'Ledger X\n' + ''.join(f'R{i:05}={(137 * i + 4711) % 100000:05}\n' for i in range(9300))
    doc165 = 'Ledger Y\n' + ''.join(f'R{i:05}={(319 * i + 4711) % 100000:05}\n' for i in range(12700))
    def lq(doc, tag, idx, n=32):
        qtext = f"Return the five digits after R{idx:05}= only."
        return step(f"long_{tag}_{idx}", [dict(role='user', content=doc + qtext)], n, strata_prefix=dict(message=0, chars=len(doc)))

    lq(doc120, 'X', 6131)
    lq(doc165, 'Y', 9731)
    for cyc in range(3):
        lq(doc120, 'X', 6131)
        step(f"samp_{cyc}a", [dict(role='user', content='Write one short sentence about autumn leaves.')], 48, temperature=0.7)
        lq(doc165, 'Y', 9731)
        src_ask('PLJ', 48)
        step(f"code_{cyc}", [dict(role='user', content="What does Python print? Reply with only the string.\nprint('abcdefg'[1:6:2])")], 32)
    lq(doc120, 'X', 1790)
    lq(doc165, 'Y', 2441)
    lq(doc165, 'Y', 11002)

    # 5. End-of-Soak Stability & Drift Check (18 requests: 6 x (SHJ, NXT, PLJ))
    for cyc in range(6):
        src_ask('SHJ', 48)
        src_ask('NXT', 128)
        src_ask('PLJ', 48)

    assert seq == 64, f"expected 64 steps, got {seq}"

def arm(i, mode):
    import psutil
    if psutil.virtual_memory().available < 48 * 2**30: sys.exit('insufficient free RAM')
    if any((x.info['name'] or '').lower().startswith(('xc2', 'strata.exe', 'r51', 'r59', 'llama', 'ollama')) for x in psutil.process_iter(['name'])): sys.exit('other process')
    if engine(): sys.exit('another engine')
    assert mode in ('l', 'c1', 'c2', 'fb')
    p = json.loads(P.read_text(encoding='utf-8-sig'))
    p['exe'] = os.path.join(os.environ['R5_BUILD'], ('r512l' if mode == 'l' else 'r513') + '.exe')
    if mode == 'fb':
        # Fallback mode: optional flags OFF
        p['env'].update(STRATA_RT='1', STRATA_SPEC_FIXED='1')
        for k in ('STRATA_R57_KEEP', 'STRATA_R512D_LOCAL', 'STRATA_SPEC_TRACE', 'STRATA_RT_CHECK', 'STRATA_DUMP_FIRST_LOGITS'):
            p['env'].pop(k, None)
    else:
        p['env'].update(STRATA_R57_KEEP='2', STRATA_RT='1', STRATA_R512D_LOCAL='1', STRATA_SPEC_FIXED='1')
        for k in ('STRATA_SPEC_TRACE', 'STRATA_RT_CHECK', 'STRATA_DUMP_FIRST_LOGITS'):
            p['env'].pop(k, None)

    from meter511 import Meter, threading
    meter = Meter()
    assert 0 < meter.read()[0] < 3800
    assert p['args'][p['args'].index('--vram-reserve-mib') + 1] == '1536'
    assert p['args'][p['args'].index('--expert-cache') + 1] == 'auto'
    p['args'] += ['--conversation-cache-mib', '18432']
    p['env']['PYTHONDONTWRITEBYTECODE'] = '1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    tag = f'{i}-{mode}'
    p.update(port=port, log=str(D / (tag + '.log')))
    cfg = D / (tag + '.json')
    cfg.write_text(json.dumps(p), encoding='utf8')

    def http(path, body=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/' + path, data=json.dumps(body).encode() if body else None, headers={'Content-Type': 'application/json'})
        start = time.perf_counter()
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=480 if body else 3) as res:
            if not body or not body.get('stream'):
                return json.load(res)
            chunks = []; first = None; reason = None; timings = {}
            for line in res:
                if not line.startswith(b'data:'): continue
                data = line[5:].strip()
                if data == b'[DONE]': break
                obj = json.loads(data)
                if 'error' in obj: raise RuntimeError('stream failure')
                timings = obj.get('timings') or timings
                for choice in obj.get('choices', []):
                    piece = choice.get('delta', {}).get('content')
                    if piece:
                        if first is None: first = time.perf_counter() - start
                        chunks.append(piece)
                    reason = choice.get('finish_reason') or reason
            assert first and reason
            return dict(ttft=first, timings=timings, choices=[dict(message=dict(role='assistant', content=''.join(chunks)), finish_reason=reason)])

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('STRATA_')}
    env['STRATA_DF2_ALLOW_HIP'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PATH'] = os.pathsep.join(p['lib_dirs'] + [env['PATH']])
    for attempt in range(3):
        if attempt > 0:
            time.sleep(8)
        if (D / (tag + '.log')).exists(): (D / (tag + '.log')).unlink()
        if (D / (tag + '.csv')).exists(): (D / (tag + '.csv')).unlink()
        retry_arena = False
        with (D / (tag + '.console')).open('wb') as f:
            proc = subprocess.Popen([PY, CLI, 'serve', '--profile', str(cfg), '--port', str(port)], cwd=D, env=env, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            try:
                monitor = threading.Thread(target=meter.run, args=(proc, D / (tag + '.csv')), daemon=True)
                monitor.start()
                for _ in range(180):
                    if proc.poll() is not None:
                        lg = Path(p['log']).read_text(errors='replace') if Path(p['log']).exists() else ''
                        if 'needs every expert in one pinned arena' in lg:
                            retry_arena = True
                            break
                        raise RuntimeError('server exited')
                    try:
                        if p['model_name'] in str(http('models')): break
                    except OSError: pass
                    time.sleep(1)
                else: raise RuntimeError('startup')
                if not retry_arena:
                    logtext = Path(p['log']).read_text(errors='replace')
                    if '--draft-model' not in logtext or '--draft-conf 0.35' not in logtext: raise RuntimeError('missing DFlash2')
                    def ask(case, msgs, n=128, **opts):
                        body = dict(model=p['model_name'], messages=msgs, max_tokens=n, temperature=opts.pop('temperature', 0), reasoning_effort='none', **opts)
                        with gzip.open(D / f'{tag}-{case}.req.gz', 'wt', encoding='utf8') as fw:
                            json.dump(body, fw, ensure_ascii=False)
                        ts = time.time(); start = time.perf_counter()
                        r = http('chat/completions', body)
                        r.update(wall=time.perf_counter() - start, ts=ts)
                        (D / f'{tag}-{case}.json').write_text(json.dumps(r, ensure_ascii=False), encoding='utf8')
                        t = r['timings']
                        if int(case[:3]) % 8 == 0 or 'long_X_6131' in case or 'long_Y_9731' in case or case.startswith('063-'):
                            print(tag, case, round(r['wall'], 2), t.get('cache_n'), t.get('prompt_n'), r['choices'][0]['finish_reason'], flush=True)
                        log = Path(p['log']).read_text(errors='replace')
                        if re.search(r'\b[1-9]\d* bad\b|watchdog triggered|non-finite|\bNaN\b|out of memory|hipError', log, re.I):
                            raise RuntimeError('check log')
                        return r['choices'][0]['message']
                    run_suite(ask)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=15)
                for _ in range(20):
                    if not engine(): break
                    time.sleep(1)
        monitor.join(5)
        if not retry_arena:
            break
    else:
        raise RuntimeError('pinned arena failed 3 times')
    s = Path(p['log']).read_text(errors='replace')
    assert all(k in s for k in ['NG=60,', 'large pages (2097152 B)', 'DFlash2 drafter round runs as one resident program', 'WDDM 1.3s watchdog', '--expert-cache auto', '--draft-conf 0.35'])

start_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
for offset, mode in enumerate(sys.argv[1].split(',')):
    time.sleep(5)
    arm(start_idx + offset, mode)
