from pathlib import Path
import sys,numpy as np,gzip,json,re
d=Path(sys.argv[1])
for i in range(2):
 s=(d/f'{i}-1536.log').read_text(errors='replace')
 assert all(x in s for x in ['pre-filled 4097 of 4097','--draft-conf 0.35','NG=60,','WDDM 1.3s watchdog','large pages (2097152 B)','--kv-resident 32768','DFlash2 drafter round runs as one resident program','--kv int8','--spec 6'])
 assert not re.search(r'prog2 error|watchdog triggered|non-finite|hipError|\b[1-9]\d* bad',s,re.I)
 print(i,re.findall(r'rt check: .*',s))
 assert len(list(d.glob(f'row{i}.*')))==145
diff=[];text=[];mx=0;cnt=0
for j in range(145):
 a,b=[next(d.glob(f'{i}-1536-pair{j}-*.json')) for i in range(2)]
 assert gzip.open(a.with_suffix('.req.gz')).read()==gzip.open(b.with_suffix('.req.gz')).read()
 u,v=[json.loads(f.read_text('utf8')) for f in (a,b)]
 assert u['timings']['cache_n']==v['timings']['cache_n']==(60327 if j else 0)
 if u['choices'][0]['message']!=v['choices'][0]['message']:text.append(j)
 x,y=[np.fromfile(d/f'row{i}.{j}',dtype='<f4') for i in range(2)]
 assert x.size==y.size==248320 and np.isfinite(x).all() and np.isfinite(y).all()
 n=np.count_nonzero(x.view('u4')!=y.view('u4'))
 if n:diff.append(j);cnt+=n;mx=max(mx,float(abs(x-y).max()))
print('different rows',diff,'different words',cnt,'max',mx,'text',text)
