"""Compare matching requests; never export inputs, output text, or logits."""
from pathlib import Path
import sys,json,gzip,re,csv
import numpy as np
def load(path):
    d=Path(path)
    cfg=json.loads((d/'0-1536.json').read_text())
    seq=cfg['env']['R511_TEST']
    s=(d/'0-1536.log').read_text(errors='replace')
    assert all(x in s for x in ['expert cache 4097 slots','NG=60,','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--spec 6','--kv int8','--draft-conf 0.35','--vram-reserve-mib 1536'])
    assert not re.search(r'watchdog triggered|non-finite|\b[1-9]\d* bad\b|hipError|out of memory|rt check:.*dup=',s,re.I)
    assert len(seq)==56
    print(d.name,'RT',cfg['env']['STRATA_RT'],'peak',max(int(r[1]) for r in list(csv.reader(open(d/'0-1536.csv')))[1:]))
    a=[]
    for j in range(len(seq)):
        r=json.loads((d/f'0-1536-old{j}.json').read_text('utf8'))
        assert r['timings']['cache_n']==(60327 if j else 0)
        q=json.load(gzip.open(d/f'0-1536-old{j}.req.gz'))
        if j<2:
            if j==0:prompts=[]
            prompts.append(q)
        assert q==prompts[j%2]
        z=np.fromfile(d/f'logit.{j}','<f4')
        assert z.shape==(248320,) and np.isfinite(z).all()
        a.append(z)
    print('SHJ unequal repeat indices',[j for j in range(1,28,2) if not np.array_equal(a[j],a[56-j])])
    print('PLJ after initial read: distinct rows',len({x.tobytes() for x in a[2::2]}))
    return np.stack(a),seq,prompts
a,seq,pr=load(sys.argv[1])
for f in sys.argv[2:]:
    b,q,p=load(f)
    assert p==pr and q==seq
    ix=np.flatnonzero(np.any(a!=b,axis=1))
    print('rows different vs first',len(ix),ix.tolist(),'argmax differences',np.count_nonzero(a.argmax(1)!=b.argmax(1)),'max abs',float(np.max(np.abs(a-b))))
