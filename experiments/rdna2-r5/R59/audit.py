import numpy as np
from pathlib import Path
for d in sorted(Path('.').glob('serve-*/dump*')):
 files=sorted(d.glob('rows.*'),key=lambda x:int(x.suffix[1:]))
 if len(files)<3 or files[0].stat().st_size!=4*(409600+1280*4880):continue
 X=np.stack([np.fromfile(f,'<u4') for f in files])
 R=X[:,409600:].reshape(-1,40,32,4880)
 M=R[:,:,:,:80].reshape(-1,40,32,8,10)
 o=M[...,0]!=0;e=M[...,1]<M[...,2]
 print(d,len(files),'waves',o.size,'open',o.sum(),'early',e.sum(),'xor',np.count_nonzero(o!=e))
 for l,r in [(80,120),(120,264),(784,2832)]:
    z=np.any(R[:,:,:,l:r]!=R[:,:,:1,l:r],axis=-1)
    print(l,'layers with disagreement',np.any(z,axis=2).sum())
 for u in (0,1):
    y=R[u::2]
    print(u,'plan,hs,partial,x,w unequal words',*[np.count_nonzero(y[1:,:,:,a:b]!=y[:1,:,:,a:b]) for a,b in [(80,120),(120,264),(264,776),(784,2832),(2832,4880)]])
