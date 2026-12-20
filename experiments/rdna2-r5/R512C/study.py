from pathlib import Path
import sys, json, re, numpy as np, gzip
from collections import defaultdict
d=Path(sys.argv[1])
log=(d/'0-1536.log').read_text(errors='replace')
assert all(x in log for x in ['NG=60,','pre-filled 4097 of 4097','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program'])
assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
ctl=re.findall(r'C512 reset=(\d) fixed=1 pos=60341 before=(.*)',log)
assert len(ctl)==16 and len(set(x[1] for x in ctl))==1
print('anchor',ctl[0][1])
trace=(d/'trace0').read_text()
tr=trace.split('# request')[1:]
modes=dict((int(i),m) for i,m in re.findall(r'^Q (\d+) (.)$',trace,re.M))
groups=defaultdict(list)
base=len(tr)-40
assert base in (21,67)
def rounds(j):
 return [(tuple(map(int,l.split()[1:5])),tuple(map(int,l.split('|')[-1].split()))) for l in tr[j].splitlines() if l.startswith('R ')]
def tap(j,p):
 f=next(d.glob(f'{j}-{p}-*.bin'))
 return np.fromfile(f,dtype='<f4').reshape(40,int(f.stem.split('-')[-1]),22528)
def delta(a,b):
 return (int(np.count_nonzero(a.view('u4')!=b.view('u4'))),float(abs(a-b).max()))
def aligned(j):
 out={}
 for (p,t,a,s),ids in rounds(j):
    if not 60355<=p<=60415:continue
    mat=tap(j,p)
    for i in range(a+1):out[p+i]=(mat[:,i],p,t,i)
 return out
msgs=[];inputs=set();first=set()
for j in range(base,len(tr),2):
 f=next(d.glob(f'*-pair{j}-NXT.json'))
 inputs.add(gzip.open(f.with_suffix('.req.gz')).read())
 first.add((d/f'row0.{j}').read_bytes())
 row=json.loads(f.read_text('utf8'))
 assert row['timings']['cache_n']==60327
 msg=row['choices'][0]['message']['content']
 if msg not in msgs:msgs.append(msg)
 seq=rounds(j)
 assert sum(len(ids) for _,ids in seq)==127
 groups[modes[j]].append((tuple(seq),msgs.index(msg)))
assert len(inputs)==len(first)==1
for m,rows in groups.items():
 assert len(set(rows))==1
 seq,mid=rows[0]
 print(m,len(rows),mid,len(seq),[p for (p,t,a,s),ids in seq if s])
u=base+32;v=u+2
for j,jj in [(u,u+6),(v,v+2)]:
 for f in d.glob(f'{j}-*.bin'):
    p=int(f.stem.split('-')[1])
    assert tap(j,p).tobytes()==tap(jj,p).tobytes()
a,b=([x for _,ids in rounds(j) for x in ids] for j in (u,v))
print('first token',next((i for i,(x,y) in enumerate(zip(a,b),2) if x!=y),None))
A,B=aligned(u),aligned(v)
assert sorted(A.keys()&B.keys())[:11]==list(range(60358,60369))
for p in range(60358,60369):
 a,b=A[p][0],B[p][0]
 if base==67:a,b=[np.delete(x,np.arange(9392,9393),axis=1) for x in (a,b)]
 assert a.tobytes()==b.tobytes(),p
a,b=A[60369][0],B[60369][0]
for i,k in [(0,2048),(2048,4096),(4096,8192),(12288,16384),(16384,20480),(20480,22528)]:
 print(i,delta(a[0,i:k],b[0,i:k]))
if base==67:
 for j,p in [(u,60363),(v,60363),(u,60369)]:print('P',j,p,tap(j,p)[0,0,9392])
 x,y=[z[0,8192:9344].view('i1').reshape(128,36) for z in (a,b)]
 print('different scales/sums',np.sum(x[:,:2].view('u2')!=y[:,:2].view('u2')),np.sum(x[:,2:4].view('u2')!=y[:,2:4].view('u2')))
 print('different codes',np.sum(x[:,4:]!=y[:,4:]),'max',abs(x[:,4:].astype(int)-y[:,4:]).max())
