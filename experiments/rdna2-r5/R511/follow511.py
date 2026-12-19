from pathlib import Path
import os, re, subprocess, sys, time, json, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from meter511 import Meter
B=Path(os.environ['R5_BENCH'])
P=Path(os.environ['R5_PROFILE'])
p=json.loads(P.read_text(encoding='utf-8-sig'))
D=Path(os.environ['R511_OUT']) / time.strftime('runs-%Y%m%d-%H%M%S')
D.mkdir()
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def run(i,m,case,t=0):
    exe=Path(p['exe'])
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('STRATA_')}
    env.update(p['env'])
    env['PATH']=os.pathsep.join(p['lib_dirs']+[env['PATH']])
    a=p['args'].copy()
    a[a.index('--vram-reserve-mib')+1]=str(m)
    a+=['--greedy','--max-new','320','--tokens-file',str(B/f'prompt_{case}.txt'),'--spec-follow',str(B/f'follow_{case}_320.txt'),'--suffix-draft','0','--adapt-every','0','--deterministic']
    for attempt in range(3):
        if any(x in subprocess.check_output(['tasklist','/NH']).lower() for x in (b'strata.exe',b'r52.exe',b'r52fast.exe',b'r55.exe',b'r55b.exe',b'r53.exe',b'r511.exe',b'r511w.exe',b'r512.exe',b'r511a.exe',b'xc2_boot.exe',b'xc2.exe')):sys.exit('another engine running')
        log=D/f'{i}-{case}-{m}-{attempt}.log'
        print(log.name,flush=True)
        with log.open('wb') as out:
            r=subprocess.run([str(exe)]+a,env=env,cwd=D,stdout=out,stderr=subprocess.STDOUT,timeout=360)
        s=log.read_text(errors='replace')
        if r.returncode and 'needs every expert in one pinned arena' in s:continue
        break
    def find(pattern):
        x=re.search(pattern,s,re.M)
        return x[1] if x else ''
    rec=dict(log=log.name,case=case,reserve=m,rc=r.returncode,slots=find(r'pre-filled (\d+) of'),speed=find(r'^decode.*?([\d.]+) tok/s'),spec=find(r'^speculation\s+(.+)$'),rt=find(r'^read-through\s+(.+)$'),draft=find(r'^dflash2\s+([\d.]+)'),large='PORTABLE ok; large pages' in s)
    print(rec,flush=True)
    rec.update(exe=str(exe),sha=digest(exe),profile=digest(P))
    with (D/'results.jsonl').open('a',encoding='utf8') as out:print(json.dumps(rec),file=out)
    if r.returncode or 'NG=60,' not in s or not rec['speed'] or not rec['slots'] or re.search(r'watchdog triggered|non-finite|\bNaN\b|falling back to the non-resident',s,re.I) or (t and 'LP_PROF summary' not in s):sys.exit('check '+str(log))

os.environ['R5_FOLLOW']='1'
p['env'].update(STRATA_DF2_ALLOW_HIP='1',STRATA_R511_GDN='all')
p['args'][p['args'].index('--expert-cache')+1]='3500'
p['args'][p['args'].index('auto:16384')]='auto:14000'
modes=['r511w','r512','r512','r511w'] if os.environ.get('R512_ORDER')=='1' else ['r511a','r511','r511','r511a']
for i,mode in enumerate(modes):
    import time,psutil
    time.sleep(3)
    assert psutil.virtual_memory().available>48*2**30
    assert 0<Meter().read()[0]<3800
    p['exe']='F:/strata-r5-lp-build/'+mode+'.exe'
    run(f'{i}_{mode}',1536,'agent_multi')
