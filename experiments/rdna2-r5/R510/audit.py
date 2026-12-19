from pathlib import Path
import json,numpy as np,re,hashlib,csv
def ref(name,i):
 return np.fromfile(Path('serve-20261219-'+name)/'dump0'/f'logit.{i}','<f4')
sets={'B':ref('194000',1),'V':ref('194000',3),'C':ref('194308',3),'D':ref('194426',5)}
for d in sorted(Path('.').glob('serve-*')):
 cfg=json.loads((d/'0-1536.json').read_text());env=cfg['env'];code=Path(cfg['exe']).stem
 s=(d/'0-1536.log').read_text(errors='replace')
 assert not re.search(r'watchdog triggered|non-finite|\b[1-9]\d* bad\b|hipError|out of memory',s,re.I)
 assert all(k in s for k in ['NG=60,','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--draft-conf 0.35','--vram-reserve-mib 1536','expert cache 4097 slots','--spec 6','--kv int8','--kv-resident 32768'])
 assert env['STRATA_RT']=='0'
 seq=env['STRATA_R510']; phase=env.get('STRATA_R510_PHASE',env.get('STRATA_R510_PRECISE','0'*len(seq)))
 print(code,d,seq,phase)
 seen={}
 for i,(r,m) in enumerate(zip(seq,phase)):
    z=np.fromfile(d/f'dump0/logit.{i}','f')
    assert len(z)==248320 and np.isfinite(z).all()
    result=json.loads((d/f'0-1536-step{i}.json').read_text('utf8'))
    assert result['timings']['cache_n']==(60327 if i else 0)
    tag=(i%2,r,m)
    prev=seen.setdefault(tag,z)
    assert np.array_equal(z,prev),(i,r,m,abs(z-prev).max())
    if i%2:
        print(i,r,m,result['choices'][0]['message']['content'],round(float(z[23]-z[20]),6),[k for k,q in sets.items() if np.array_equal(q,z)])
