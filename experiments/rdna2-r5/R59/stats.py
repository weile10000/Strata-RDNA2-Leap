from pathlib import Path
import numpy as np,itertools
for d in sorted(Path('.').glob('serve-*/dump*')):
 files=sorted(d.glob('rows.*'))
 if not files or files[0].stat().st_size!=4*(409600+1280*4880):continue
 print(d)
 X=np.array([np.fromfile(f,'<u4') for f in files])
 A=X[:,:409600].reshape(-1,200,2048)
 R=X[:,409600:].reshape(-1,40,32,4880)
 M=R[:,:,:,:80].reshape(-1,40,32,8,10)
 print('open',np.count_nonzero(M[...,0]),'early',np.count_nonzero(M[...,1]<M[...,2]),'E fr fmt',[(np.unique(M[...,k],return_counts=True)) for k in (3,4,9)])
 for i,j in itertools.combinations(range(len(X)),2):
    if (i-j)%2:continue
    print(i,j)
    for t in range(40):
        a,b=R[[i,j],t]
        jobs=np.unique(np.flatnonzero(A[i,t+160]!=A[j,t+160])//64)
        if len(jobs):
            for k in jobs[:3]:
                print('L job',t,k,'shared',np.count_nonzero(A[i,t+120]!=A[j,t+120]),'meta',M[[i,j],t,k,0].tolist())
                for tag,l,r,n in [('plan',80,120,1),('hs',120,264,1),('acc',264,776,8),('x',784,2832,8),('w',2832,4880,8)]:
                    z=(a[k,l:r]!=b[k,l:r]).reshape(n,-1)
                    print(tag,z.sum(axis=1).tolist(),'first',np.flatnonzero(z)[:6])
                for h in (i,j):
                    q=R[h,t]
                    print(h,'vs peers',[(q[:,l:r]!=q[k,l:r]).any(axis=1).sum().item() for l,r in [(80,120),(120,264),(784,2832)]])
            break
