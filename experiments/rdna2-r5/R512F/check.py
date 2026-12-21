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
labels='ABCDEGHIJKMNOPQ'
assert len(tr)>=60
assert len({gzip.open(next(d.glob(f'*-pair{j}-NXT.req.gz'))).read() for j in range(1,60,2)})==1
assert len({(d/f'row0.{j}').read_bytes() for j in range(1,60,2)})==1
def ids(j):return [v for _,seq in rounds(j) for v in seq]
for base,cut in [(0,6),(5,6),(10,5)]:
 pos=60363+cut
 def read(j):
    p,t,a,s=next(k for k,seq in rounds(j) if k[0]<=pos<k[0]+len(seq))
    expect=j in (1+2*base,59-2*base)
    assert (p==pos if expect else p==60363 and t==8 and s)
    pre=tap(j,60363)
    assert np.all(pre[::4,0,9392]==22)
    row=tap(j,p)[:,pos-p]
    return pre[:,:cut].copy(),row,vec(j,pos),ids(j)[:pos-60342]
 ref=read(1+2*base)
 print('case y0 delta0 first_y first_Q first_code last_Down logit_count max')
 for idx in range(base,base+5):
    j=1+2*idx
    a=read(j)
    b=read(60-j)
    for i in range(3):assert a[i].tobytes()==b[i].tobytes()
    assert ref[0].tobytes()==a[0].tobytes() and ref[3]==a[3]==b[3]
    x,y=ref[1],a[1]
    q=(x[:,8192:9344].copy().view('u1')!=y[:,8192:9344].copy().view('u1')).reshape(40,128,36)
    def first(z):return next((i for i in range(40) if i%4!=3 and z[i].any()),'-')
    print(labels[idx],*[diff(x[0,i:k],y[0,i:k])[1] for i,k in [(16384,20480),(12288,16384)]],first(x[:,16384:20480]!=y[:,16384:20480]),first(q),first(q[:,:,4:]),diff(x[39,20480:],y[39,20480:])[1],*diff(ref[2],a[2]))
    if idx%5==2: print('all sampled bytes match',x.tobytes()==y.tobytes())
for j,k,cut in [(1,5,6),(11,15,6),(21,25,5)]:
 a,b=tap(j,60363+cut)[:,0],tap(k,60363)[:,cut]
 print(j,k,'layer0 input FFN y Down',*[diff(a[0,i:z],b[0,i:z]) for i,z in [(0,2048),(2048,4096),(16384,20480),(20480,22528)]])
