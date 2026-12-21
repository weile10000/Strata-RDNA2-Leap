from pathlib import Path
import sys,numpy as np,json,gzip,re
d=Path(sys.argv[1])
log=(d/'0-1536.log').read_text(errors='replace')
assert all(x in log for x in ['NG=60,','pre-filled 4097 of 4097','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program'])
assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
tr=(d/'trace0').read_text().split('# request')[1:]
def rounds(j):
 return [(tuple(map(int,l.split()[1:5])),tuple(map(int,l.split('|')[-1].split()))) for l in tr[j].splitlines() if l.startswith('R ')]
def tap(j,p):
 f=next(d.glob(f'{j}-{p}-*.bin'))
 return np.fromfile(f,dtype='<f4').reshape(40,int(f.stem.split('-')[2]),22528)
def msg(j):
 return json.loads(next(d.glob(f'*-pair{j}-NXT.json')).read_text('utf8'))['choices'][0]['message']['content']
def diff(a,b):
 return (int(np.count_nonzero(a.view('u4')!=b.view('u4'))),float(abs(a-b).max()))
def vec(j,pos):
 p,ids=next((p,ids) for (p,t,a,s),ids in rounds(j) if p<=pos<p+len(ids))
 v=np.fromfile(d/f'v{j}-{p}-{pos-p}',dtype='<f4')
 assert v.size==248320 and np.isfinite(v).all() and v.argmax()==ids[pos-p]
 return v
def row(j):
 p=next(p for (p,t,a,s),ids in rounds(j) if p<=60369<p+len(ids))
 return tap(j,p)[:,60369-p]
def tokens(j):return [x for _,ids in rounds(j) for x in ids]
def cmp(j,k):
 x,y=row(j),row(k)
 q=(x[:,8192:9344].copy().view('u1')!=y[:,8192:9344].copy().view('u1')).reshape(40,128,36)
 def peak(l,a,b):return '%.4g'%diff(x[l,a:b],y[l,a:b])[1]
 print(chr(65+j//2)+chr(65+k//2),peak(1,0,2048),peak(1,16384,20480),q[1].sum(),q[1,:,4:].sum(),peak(1,2048,4096),next((i for i in range(40) if q[i].any()),'-'),peak(39,20480,22528),*[('%.5g'%diff(vec(j,p),vec(k,p))[1]) for p in (60369,60460)],next((i for i,(a,b) in enumerate(zip(tokens(j),tokens(k)),2) if a!=b),'-'),msg(j)==msg(k),len(rounds(k)))
assert len({gzip.open(next(d.glob(f'*-pair{j}-NXT.req.gz'))).read() for j in range(1,60,2)})==1
assert len({(d/f'row0.{j}').read_bytes() for j in range(1,60,2)})==1
for j in range(1,30,2):
 k=60-j
 assert rounds(j)==rounds(k) and msg(j)==msg(k)
 assert all(np.array_equal(vec(j,p),vec(k,p)) for p in (60369,60460))
 assert row(j).tobytes()==row(k).tobytes()
print('pair input1 y1 qbytes1 codes1 ffn1 firstQ down39 logits69 logits60 fork equal rounds2')
for k in range(3,18,2):
 assert tap(3,60363)[:,:6].tobytes()==tap(k,60363)[:,:6].tobytes()
 cmp(1,k)
for j,k in [(3,7),(5,9),(7,9),(19,21),(23,25),(27,29)]:cmp(j,k)
for j,k in [(1,17),(5,9),(1,9),(19,21),(23,25),(27,29)]:
 x,y=row(j),row(k)
 q=(x[:,8192:9344].copy().view('u1')!=y[:,8192:9344].copy().view('u1')).reshape(40,128,36)
 print(j,k,'first scale/sum/code',*[next((l for l in range(40) if l%4!=3 and q[l,:,i:z].any()),None) for i,z in [(0,2),(2,4),(4,36)]],
 'windows',*[next((p,t,a,s) for (p,t,a,s),ids in rounds(n) if p<=60369<p+len(ids)) for n in (j,k)])
for j,k in [(1,17),(5,9),(19,21),(23,25),(27,29)]:
 print(j,k,'before 60369',tokens(j)[:27]==tokens(k)[:27], 'rounds',len(rounds(j)),len(rounds(k)), 'codes',int(np.sum(row(j)[1,8192:9344].view('u1')!=row(k)[1,8192:9344].view('u1'))))
