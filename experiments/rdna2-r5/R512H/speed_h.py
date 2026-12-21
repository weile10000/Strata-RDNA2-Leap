"""Isolated CLI follow run for R5.12H: r512l vs r512gb vs r512h."""
import sys, os, subprocess, time, json, hashlib, re, psutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "R512B"))
from meter511 import Meter

B = Path(os.environ['R5_BENCH'])
P = Path(os.environ['R5_PROFILE'])
build = Path(os.environ['R5_BUILD'])
D = Path.cwd() / time.strftime('follow-%Y%m%d-%H%M%S')
D.mkdir()
meter = Meter()

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def busy():
    return any((p.info['name'] or '').lower().startswith(('strata.exe', 'xc2', 'r5', 'llama', 'ollama')) for p in psutil.process_iter(['name']))

p = json.loads(P.read_text(encoding='utf-8-sig'))
env = {k: v for k, v in os.environ.items() if not k.upper().startswith('STRATA_')}
env.update(p['env'])
env.update(STRATA_DF2_ALLOW_HIP='1', PATH=os.pathsep.join(p['lib_dirs'] + [env['PATH']]))
a = p['args'].copy()
for key, val in [('--expert-cache', '3500'), ('--kv-resident', '32768'), ('--vram-reserve-mib', '1536')]:
    a[a.index(key) + 1] = val
a[a.index('auto:16384')] = 'auto:14000'
prompt = B / 'prompt_agent_multi.txt'
follow = B / 'follow_agent_multi_320.txt'
a += ['--greedy', '--max-new', '320', '--tokens-file', str(prompt), '--spec-follow', str(follow), '--suffix-draft', '0', '--adapt-every', '0', '--deterministic']

for idx, name in enumerate(sys.argv[1:]):
    assert name in ('r512l', 'r512gb', 'r512h')
    exe = build / (name + '.exe')
    for attempt in range(3):
        time.sleep(5)
        if busy() or psutil.virtual_memory().available < 48 * 2**30 or not 0 < meter.read()[0] < 3500:
            sys.exit('busy')
        log = D / f'{idx}-{name}-{attempt}.log'
        with log.open('wb') as f, (D / 'samples.csv').open('a') as out:
            proc = subprocess.Popen([str(exe)] + a, env=env, cwd=D, stdout=f, stderr=subprocess.STDOUT)
            start = time.monotonic()
            try:
                while proc.poll() is None:
                    if time.monotonic() - start > 180: raise TimeoutError
                    xc = any((q.info['name'] or '').lower().startswith('xc2') for q in psutil.process_iter(['name']))
                    print(idx, time.time(), *meter.read(), psutil.virtual_memory().available, xc, file=out, sep=',', flush=True)
                    if xc: raise RuntimeError('xc2')
                    time.sleep(.25)
            finally:
                if proc.poll() is None: proc.terminate(); proc.wait()
        s = log.read_text(errors='replace')
        if proc.returncode and 'needs every expert in one pinned arena' in s: continue
        break
    assert proc.returncode == 0 and all(v in s for v in ('NG=60,', 'pre-filled 4097 of', 'large pages (2097152 B)', 'WDDM 1.3s watchdog', 'draft-conf 0.00', 'min draft probability 0.50', '32768 of 262144', '320 tokens in', 'DFlash2 drafter round runs as one resident program'))
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError', s, re.I)
    r = {k: next(x for x in s.splitlines() if x.startswith(k)) for k in ['decode ', 'dflash2 ', 'speculation ', 'window sizes ', 'read-through ']}
    print(name, r, flush=True)
    if float(re.search(r'([\d.]+) tok/s', r['decode '])[1]) < 70: sys.exit('slow check')
    with (D / 'results.jsonl').open('a') as f:
        print(json.dumps(dict(r, log=log.name, sha=list(map(digest, [exe, P, prompt, follow])), args=a)), file=f)
