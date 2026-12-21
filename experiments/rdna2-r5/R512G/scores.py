from pathlib import Path
import json,sys,statistics as st,re,hashlib,gzip,collections
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from independent import cases,records
d=Path(sys.argv[1])
keys=[(k,x) for k,_,x in cases()]+[(k,x) for k,_,_,x in records()]
def read(i):
 log=(d/f'{i}-1536.log').read_text(errors='replace')
 assert all(k in log for k in ['NG=60,','pre-filled 4097 of 4097','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','request-local greedy DF2 policy active'])
 assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
 data=[]
 for j,(k,x) in enumerate(keys):
    f=d/f'{i}-1536-{j:03}-{k}.json'
    if not f.exists():break
    r=json.loads(f.read_text('utf8'))
    m=r['choices'][0]['message']['content'].strip()
    tt=r['timings']
    nums=re.findall(r'[-+]?\d+',m)
    data.append((k,m==str(x),nums==[str(x)],bool(nums) and nums[-1]==str(x),r['choices'][0]['finish_reason']=='length',m,hashlib.sha256(gzip.open(f.with_suffix('.req.gz')).read()).digest(),r['wall'],tt['predicted_n'],tt['predicted_ms'],tt['cache_n']))
 print('arm',i,len(data))
 for name in ['math','code','state','field','diff','sum','all']:
    a=[r for r in data if r[0]==name or name=='all']
    if a:print(name,*[sum(x[i] for x in a) for i in (1,2,3,4)],*[round(sum(x[i] for x in a),3) for i in (7,8,9)])
 return data
a=read(0)
for i in (1,2):
 if not (d/f'{i}-1536.log').exists():continue
 b=read(i)
 assert all(x[6]==y[6] for x,y in zip(a,b))
 print('changed answers, strict gains, losses, cache differences',sum(x[5]!=y[5] for x,y in zip(a,b)),sum(not x[1] and y[1] for x,y in zip(a,b)),sum(x[1] and not y[1] for x,y in zip(a,b)),sum(x[10]!=y[10] for x,y in zip(a,b)))
