"""Isolated CLI follow run. No HTTP draft confidence override."""
import sys,os,subprocess,time,json,hashlib,re,psutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]/"R512B"))
from meter511 import Meter
B=Path(os.environ['R5_BENCH'])
P=Path(os.environ['R5_PROFILE'])
build=Path(os.environ['R5_BUILD'])
D=Path.cwd()/time.strftime('probe-%Y%m%d-%H%M%S')
D.mkdir()
meter=Meter()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def busy():
    return any((p.info['name'] or '').lower().startswith(('strata.exe','xc2','r5','llama','ollama')) for p in psutil.process_iter(['name']))
p=json.loads(P.read_text(encoding='utf-8-sig'))
env={k:v for k,v in os.environ.items() if not k.upper().startswith('STRATA_')}
env.update(p['env'])
env.update(STRATA_DF2_ALLOW_HIP='1',PATH=os.pathsep.join(p['lib_dirs']+[env['PATH']]))
a=p['args'].copy()
for key,val in [('--expert-cache','3500'),('--kv-resident','32768'),('--vram-reserve-mib','1536')]:
    a[a.index(key)+1]=val
a[a.index('auto:16384')]='auto:14000'
prompt=B/'prompt_agent_multi.txt'
follow=B/'follow_agent_multi_320.txt'
a+=['--greedy','--max-new','320','--tokens-file',str(prompt),'--spec-follow',str(follow),'--suffix-draft','0','--adapt-every','0','--deterministic']
resident=sys.argv[1]
assert resident in ('16384','32768','24576','16512')
a[a.index('--kv-resident')+1]=resident
env.update(STRATA_LAUNCH_PROBE='1',STRATA_VERIFY_DEBUG='1')
if sys.argv[2:] not in ([],['guard']) or (resident=='16384' and sys.argv[2:]!=['guard']):
    sys.exit('Use the guard build at 16384')
(D/'mode.txt').write_text(str(sys.argv[1:]))
for idx,name in enumerate(['r512g' if 'guard' in sys.argv else 'r59d']):
    assert name in ('r59d','r512a','r512b','r512k','r512g')
    exe=build/(name+'.exe')
    for attempt in range(3):
        time.sleep(5)
        if busy() or psutil.virtual_memory().available<48*2**30 or not 0<meter.read()[0]<3500:sys.exit('busy')
        log=D/f'{idx}-{name}-{attempt}.log'
        with log.open('wb') as f,(D/'samples.csv').open('a') as out:
            proc=subprocess.Popen([str(exe)]+a,env=env,cwd=D,stdout=f,stderr=subprocess.STDOUT)
            start=last=time.monotonic();size=0
            try:
                while proc.poll() is None:
                    if log.stat().st_size!=size:
                        size=log.stat().st_size;last=time.monotonic()
                        print(round(last-start,2),size,flush=True)
                    if time.monotonic()-start>115 or (time.monotonic()-last>15 and 'captured the 1-token window' in log.read_text(errors='replace')):raise TimeoutError
                    xc=any((q.info['name'] or '').lower().startswith('xc2') for q in psutil.process_iter(['name']))
                    print(idx,time.time(),*meter.read(),psutil.virtual_memory().available,xc,file=out,sep=',',flush=True)
                    if xc:raise RuntimeError('xc2')
                    time.sleep(.25)
            finally:
                if proc.poll() is None:proc.terminate();proc.wait()
        s=log.read_text(errors='replace')
        if proc.returncode and 'needs every expert in one pinned arena' in s:continue
        break
    if name=='r512g' and resident=='16384':
        assert proc.returncode and 'got 4096' in s and 'refusing a graph' in s and 'launch call returned' not in s
        print('expected rejection',proc.returncode);continue
    assert proc.returncode==0 and all(v in s for v in ('NG=60,','pre-filled 4097 of','large pages (2097152 B)','WDDM 1.3s watchdog','draft-conf 0.00','min draft probability 0.50',resident+' of 262144','320 tokens in','DFlash2 drafter round runs as one resident program'))
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError',s,re.I)
    r={k:next(x for x in s.splitlines() if x.startswith(k)) for k in ['decode ','dflash2 ','speculation ','window sizes ']}
    print(name,r,flush=True)
    with (D/'results.jsonl').open('a') as f:print(json.dumps(dict(r,log=log.name,sha=list(map(digest,[exe,P,prompt,follow])),args=a)),file=f)
