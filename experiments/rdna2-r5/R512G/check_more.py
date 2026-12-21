from pathlib import Path
import sys,gzip,re,json,hashlib,numpy as np
d=Path(sys.argv[1])
def digest(b):return hashlib.sha256(b).digest()
def arm(i):
 log=(d/f'{i}-1536.log').read_text(errors='replace')
 assert all(k in log for k in ['NG=60,','pre-filled 4097 of 4097','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','request-local greedy DF2 policy active'])
 assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
 tr=(d/f'trace{i}').read_text().split('# request')[1:]
 print('process',i,'requests',len(tr))
 for k in range(3):
    base=None
    for offset,cap in enumerate([8,1,2,3,4,5,6,7,8]):
        j=1+18*k+2*offset
        f=next(d.glob(f'{i}-1536-{j//2+1:03}-*.json'),None)
        if not f:return
        r=json.loads(f.read_text('utf8'))
        req=digest(gzip.open(f.with_suffix('.req.gz')).read())
        rows=[l for l in tr[j].splitlines() if l.startswith('R ')]
        plans=[tuple(map(int,l.split()[1:5])) for l in rows]
        tok=[int(v) for l in rows for v in l.split('|')[-1].split()]
        first=np.fromfile(d/f'row{i}.{j}','<f4')
        raw=np.memmap(d/f'dump{i}/seq{j}',dtype='<f4',mode='r').reshape(-1,248320)
        assert len(raw)==len(tok) and max(p[1] for p in plans)<=cap
        assert np.isfinite(first).all()
        hashes=[digest(first.tobytes())]
        for n,v in enumerate(raw):
            assert np.isfinite(v).all() and v.argmax()==tok[n],(i,j,n,v.argmax(),tok[n])
            hashes.append(digest(v.tobytes()))
        ids=[int(first.argmax())]+tok
        msg=r['choices'][0]['message']['content']
        end=r['choices'][0]['finish_reason']
        count=r['timings']['predicted_n']
        assert len(ids)>=count
        if not base:base=(req,ids,hashes,msg,plans)
        assert req==base[0]
        def fork(a,b):return next((n for n,(x,y) in enumerate(zip(a,b),1) if x!=y),min(len(a),len(b))+1 if len(a)!=len(b) else 0)
        print(j,cap,r['timings']['cache_n'],end,count,len(ids),len(plans),max(p[1] for p in plans),sum(p[3] for p in plans),'fork id/logit',fork(ids,base[1]),fork(hashes,base[2]),msg==base[3],plans==base[4])
for i in sys.argv[2:]:arm(int(i))
