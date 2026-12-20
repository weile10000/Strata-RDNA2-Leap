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
assert len({gzip.open(next(d.glob(f'*-pair{j}-NXT.req.gz'))).read() for j in range(1,12,2)})==1
assert len({(d/f'row0.{j}').read_bytes() for j in range(1,12,2)})==1
for j in (1,3,5):
 assert rounds(j)==rounds(12-j) and msg(j)==msg(12-j)
 for f in d.glob(f'{j}-*.bin'):
    p=int(f.stem.split('-')[1])
    assert tap(j,p).tobytes()==tap(12-j,p).tobytes()
 print(j,len(msg(j)),len(rounds(j)),[p for (p,t,a,s),ids in rounds(j) if s])
def tokens(j):return [x for _,ids in rounds(j) for x in ids]
for j,k in [(1,3),(1,5),(3,5)]:
 assert len(tokens(j))==len(tokens(k))==127
 print('first',j,k,next((i for i,(x,y) in enumerate(zip(tokens(j),tokens(k)),2) if x!=y),None),msg(j)==msg(k))
a,b,c=tap(1,60369)[:,0],tap(3,60363)[:,6],tap(5,60363)[:,6]
assert tap(3,60363)[:,:6].tobytes()==tap(5,60363)[:,:6].tobytes()
for label,x,y in [('AB',a,b),('AC',a,c),('BC',b,c)]:
 print(label)
 for i,k in [(0,2048),(12288,16384),(16384,20480),(4096,8192),(2048,4096),(20480,22528)]:
    print(i,diff(x[0,i:k],y[0,i:k]))
 q,r=[z[0,8192:9344].view('i1').reshape(128,36) for z in (x,y)]
 print('scales sums codes',np.sum(q[:,:2].view('u2')!=r[:,:2].view('u2')),np.sum(q[:,2:4].view('u2')!=r[:,2:4].view('u2')),np.sum(q[:,4:]!=r[:,4:]))
 print('last layer',diff(x[39,20480:],y[39,20480:]))
if len(sys.argv)>2:
 import runpy

 sys.argv[1]=sys.argv[2]
 shadow=runpy.run_path(str(Path(__file__).with_name('replay.py')))
 for v,o in [(a,'a'),(b,'b'),(c,'bp')]:
    assert v[0,12288:20480].tobytes()==shadow[o].transpose(1,0,2).copy().tobytes()
 print('all GPU recurrences match replay')

for layer in [0,1,2]:
 print('AC layer',layer, [diff(a[layer,i:k],c[layer,i:k]) for i,k in [(0,2048),(16384,20480),(2048,4096),(20480,22528)]], 'Q81 unequal bytes',np.sum(a[layer,8192:9344].view('u1')!=c[layer,8192:9344].view('u1')))
