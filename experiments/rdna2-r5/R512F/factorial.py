"""Pass the fold-only folder then the row-order folder."""
from pathlib import Path
import numpy as np,sys
a,b=map(Path,sys.argv[1:])
def row(d,j,p,t):
 f=next(d.glob(f'{j}-{p}-*.bin'))
 return np.fromfile(f,'<u4').reshape(40,-1,22528)[:,t].copy()
def logits(d,j,p,t):
 data=(d/f'v{j}-{p}-{t}').read_bytes()
 assert len(data)==248320*4
 return data
for j,cut in [(1,6),(11,6),(21,5)]:
 p=60363+cut
 for ref in [j,60-j]:
    sign=1 if ref==j else -1
    y=row(a,ref,p,0)
    assert np.array_equal(y,row(b,ref,p,0))
    r=logits(a,ref,p,0)
    assert r==logits(b,ref,p,0)
    z=ref+4*sign
    v=row(b,z,60363,cut)
    where=np.nonzero(y!=v)
    assert set(where[1])=={9392} and len(where[1])==30
    assert r==logits(b,z,60363,cut)
    print(ref,'different logits, neither / only fold / only rank / both',*[np.sum(np.frombuffer(r,'u4')!=np.frombuffer(logits(d,ref+sign*offset,60363,cut),'u4')) for d,offset in [(a,2),(a,4),(b,2),(b,4)]])
