"""Offline width sensitivity of saved R510B/C mixed activations."""
from pathlib import Path
import numpy as np,re,sys
def load(d):
    data={}
    for line in (d/'0-1536.log').read_text(errors='replace').splitlines():
        if not line.startswith('R510 V request'):continue
        j,pos,t=map(int,re.findall(r'=(\d+)',line)[:3])
        if pos<60327 or j not in (3,9,11,13,15,17):continue
        path=d/'dump0'/f'v-{j}-{pos}-{t}.bin'
        a=np.fromfile(path,'<f4',count=80*8*2048).reshape(80,8,2048)[:,:t]
        assert np.isfinite(a).all()
        data.setdefault(j,[]).append(a)
    return {j:np.concatenate(v,1).astype('float64') for j,v in data.items()}
def norm(x):return np.linalg.norm(x,axis=2)
for stamp in ['194000','194308']:
    a=load(Path(sys.argv[1])/('serve-20261219-'+stamp))
    ref=a[3]
    assert ref.shape==(80,15,2048) and np.array_equal(ref,a[17])
    for j,w in [(9,1),(11,2),(13,4),(15,6)]:
        r=norm(a[j]-ref)/norm(ref)
        assert np.all(r[:,:w]==0)
        first=int(np.flatnonzero(r[:,w])[0])
        threshold=np.argwhere(r>1e-4)
        k,t=threshold[0]
        print(stamp,w,first,'%.3g'%r[first,w],k,t,'%.3g'%r[k,t],'%.3g'%np.median(r[-1,w:]),'%.3g'%r[-1,-1])
