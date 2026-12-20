"""Compare arms B, A, F. Arguments: one or more serve folders, in order."""
from pathlib import Path
import numpy as np,sys,json,gzip,re,statistics as st,hashlib
from collections import Counter
def read(f):return json.loads(f.read_text('utf8'))
arms={}
for arg in sys.argv[1:]:
 d=Path(arg)
 for cfg in sorted(d.glob('?-1536.json')):
    i=cfg.name[0]
    env=read(cfg)['env']
    m={('0','1'):'A',('1','1'):'B',('1','0'):'F'}[env['STRATA_R512D_LOCAL'],env['STRATA_SPEC_FIXED']]
    assert m not in arms
    log=cfg.with_suffix('.log').read_text(errors='replace')
    assert all(x in log for x in ['NG=60,','pre-filled 4097 of 4097','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','--kv int8','--spec 6','--vram-reserve-mib 1536'])
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
    assert ('request-local greedy DF2 policy active' in log)==(m!='A')
    trace=(d/f'trace{i}').read_text().split('# request')[1:]
    assert len(list(d.glob(f'{i}-1536-pair*.json')))==161
    rows=[]
    for j in range(161):
        path=next(d.glob(f'{i}-1536-pair{j}-*.json'))
        q=gzip.open(path.with_suffix('.req.gz')).read()
        t=json.loads(q)['temperature']
        assert t==(0.7 if j in (145,148,151,154) else 0)
        res=read(path);msg=res['choices'][0]['message']['content']
        v=(d/f'row{i}.{j}').read_bytes()
        assert len(v)==248320*4 and np.isfinite(np.frombuffer(v,'f')).all()
        if j<145:assert res['timings']['cache_n']==(60327 if j else 0)
        seq=None
        if j+1<len(trace):
            seq=tuple(tuple(map(int,l.split()[1:5])) for l in trace[j].splitlines() if l.startswith('R '))
        rows.append((hashlib.sha256(q).digest(),hashlib.sha256(v).digest(),msg,seq,path.stem.split('-')[-1],t,res['wall']))
    arms[m]=rows
    nx=[r for r in rows[:145] if r[4]=='NXT']
    more=[r for r in rows if r[4]=='NXT' and not r[5]]
    assert len(nx)==12 and all(sum(a+1 for p,t,a,s in r[3])==127 for r in nx)
    print(m,len(trace),re.findall(r'rt check: .*',log))
    print('NXT message lengths',Counter(len(r[2]) for r in nx),'distinct',len({r[2] for r in nx}),'plans',len({r[3] for r in nx}),'median',round(st.median(r[6] for r in nx),3),'max',max(r[6] for r in nx))
    print('all greedy NXT',len(more),'msgs',len({r[2] for r in more}),'plans complete',len({r[3] for r in more if r[3]}),'missing',sum(r[3] is None for r in more),'rows',len({r[1] for r in more}))
    hot=[r for r in rows if r[5]]
    print('hot variants',len({r[2] for r in hot}))
    for sub in (nx,rows[:145]):
        a=[x for r in sub for x in r[3]]
        print('rounds',len(a),'suffix',sum(s for p,t,k,s in a), 'accepted',sum(k for p,t,k,s in a if s),'of',sum(t-1 for p,t,k,s in a if s))
    print('SHJ5',sum(r[2]=='5' and r[4]=='SHJ' for r in rows[:145]),'PLJ40',sum(r[2]=='40' and r[4]=='PLJ' for r in rows[:145]))
for m in ('A','F'):
 if m not in arms:continue
 pairs=list(zip(arms['B'],arms[m]))
 assert all(a[0]==b[0] for a,b in pairs)
 for k in (1,2,3):
    print(m,'vs B',k,[j for j,(a,b) in enumerate(pairs) if not a[5] and a[k]!=b[k] and (k!=3 or (a[3] and b[3]))][:30])
