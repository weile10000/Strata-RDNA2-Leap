from pathlib import Path
import re,json,sys,gzip,statistics as st
def parse(d):
 s=(d/'trace').read_text()
 parts=s.split('# request')[1:]
 for j,part in enumerate(parts):
    r=[];z={}
    for l in part.splitlines():
        if l.startswith('R ') and l.count('|')==4:
            data=l.split('|');p,t,a,src=map(int,data[0].split()[1:5])
            ids=tuple(map(int,data[4].split()))
            if len(ids)==a+1:r.append((p,t,a,src,ids))
        if l.startswith('Z '):
            _,p,t,i,u,v,x,y=l.split()
            z[int(p),int(i)]=(int(u),int(v),float(x),float(y))
    yield j,r,z
def msg(f):return json.loads(f.read_text('utf8'))['choices'][0]['message']['content']
def analyze(d,old):
 ref=[msg(next(old.glob(f'*-pair{i}-0-NXT.json'))) for i in (21,111)]
 assert ref[0]!=ref[1]
 anchor=None
 for j,r,z in parse(d):
    f=list(d.glob(f'*-pair{j}-*-NXT.json'))
    if not f or not r:continue
    f=f[0]
    assert json.load(gzip.open(f.with_suffix('.req.gz')))==json.load(gzip.open(next(old.glob('*-pair21-0-NXT.req.gz'))))
    text=msg(f)
    ids=[i for w in r for i in w[-1]]
    if len(ids)!=127:continue
    if anchor is None: anchor=ids
    diff=next((k for k,(x,y) in enumerate(zip(anchor,ids)) if x!=y),-1)
    rows=[z[p,i] for p,t,a,src,kept in r for i in range(a+1)] if z else []
    if rows:assert ids==[v[0] for v in rows]
    out='AB'[ref.index(text)] if text in ref else '?'
    print(j,f.stem.split('-')[-2],out,diff,len(r),sum(w[3] for w in r),rows[118] if rows else '')
if __name__=='__main__':analyze(*map(Path,sys.argv[1:3]))
