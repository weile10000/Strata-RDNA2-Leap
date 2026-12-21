import sys, os, re, json, time, subprocess, socket, urllib.request, gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[0] / "R512E"))
sys.path.append(str(HERE.parents[0] / "R512B"))

P = Path(os.environ['R5_PROFILE'])
PY = os.environ['R5_PYTHON']
CLI = os.environ['R5_CLI']
D = HERE / time.strftime('auto-%Y%m%d-%H%M%S')
D.mkdir()

def engine():
    out = subprocess.check_output(['tasklist', '/NH']).lower()
    return any(x in out for x in (b'strata.exe', b'xc2.exe', b'xc2_boot.exe', b'r512l.exe', b'r512gb.exe', b'r512h.exe', b'r512ga.exe', b'r512b.exe'))

def arm(i, mode):
    import psutil
    if psutil.virtual_memory().available < 48 * 2**30: sys.exit('insufficient free RAM')
    if any((x.info['name'] or '').lower().startswith(('xc2', 'strata.exe', 'r51', 'r59', 'llama', 'ollama')) for x in psutil.process_iter(['name'])): sys.exit('other process')
    if engine(): sys.exit('another engine')
    assert mode in ('l', 'h')
    p = json.loads(P.read_text(encoding='utf-8-sig'))
    exe_name = {'l': 'r512l.exe', 'h': 'r512h.exe'}[mode]
    p['exe'] = os.path.join(os.environ['R5_BUILD'], exe_name)
    # Clean production-like env: no trace/dump/rt_check overhead
    p['env'].update(
        STRATA_R57_KEEP='2',
        STRATA_RT='1',
        STRATA_R512D_LOCAL='1',
        STRATA_SPEC_FIXED='1',
    )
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
    with (D / (tag + '.console')).open('wb') as f:
        proc = subprocess.Popen([PY, CLI, 'serve', '--profile', str(cfg), '--port', str(port)], cwd=D, env=env, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            monitor = threading.Thread(target=meter.run, args=(proc, D / (tag + '.csv')), daemon=True)
            monitor.start()
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError('server exited')
                try:
                    if p['model_name'] in str(http('models')): break
                except OSError: pass
                time.sleep(1)
            else: raise RuntimeError('startup')
            logtext = Path(p['log']).read_text(errors='replace')
            if '--draft-model' not in logtext or '--draft-conf 0.35' not in logtext: raise RuntimeError('missing DFlash2')
            def ask(case, msgs, n=512, **opts):
                body = dict(model=p['model_name'], messages=msgs, max_tokens=n, temperature=opts.pop('temperature', 0), reasoning_effort='none', **opts)
                with gzip.open(D / f'{tag}-{case}.req.gz', 'wt', encoding='utf8') as fw:
                    json.dump(body, fw, ensure_ascii=False)
                ts = time.time(); start = time.perf_counter()
                try: r = http('chat/completions', body)
                except urllib.error.HTTPError as e:
                    (D / f'{tag}-{case}.err').write_bytes(e.read()); raise
                r.update(wall=time.perf_counter() - start, ts=ts)
                (D / f'{tag}-{case}.json').write_text(json.dumps(r, ensure_ascii=False), encoding='utf8')
                msg = r['choices'][0]['message']; t = r['timings']
                print(tag, case, round(r['wall'], 2), t.get('cache_n'), t.get('prompt_n'), r['choices'][0]['finish_reason'], len(str(msg)), flush=True)
                log = Path(p['log']).read_text(errors='replace')
                if re.search(r'\b[1-9]\d* bad\b|watchdog triggered|non-finite|\bNaN\b|out of memory|hipError', log, re.I):
                    raise RuntimeError('check log')
                return msg
            from documents import suite
            suite(ask, mode, "")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            for _ in range(20):
                if not engine(): break
                time.sleep(1)
    monitor.join(5)
    s = Path(p['log']).read_text(errors='replace')
    assert all(k in s for k in ['NG=60,', 'large pages (2097152 B)', 'DFlash2 drafter round runs as one resident program', 'WDDM 1.3s watchdog', '--expert-cache auto', '--draft-conf 0.35'])

for i, mode in enumerate(sys.argv[1].split(',')):
    time.sleep(5)
    arm(i, mode)
