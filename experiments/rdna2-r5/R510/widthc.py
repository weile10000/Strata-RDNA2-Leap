from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from profile510 import load,np
d=Path('serve-20261219-194308')
data=load(d)
for i in (5,7,9,11,13,15,17,19,21,23):
 r=1 if i in (7,19) else 3
 x=data[i];y=data[r]
 print(i,'vs',r,'first',np.argmax((x!=y).any(-1),axis=0),'equal tokens',np.all(x==y,axis=(0,2)).sum())
 for j in (0,1,2,8,10):
    t=np.flatnonzero((x[:,j]!=y[:,j]).any(-1))
    if not len(t):continue
    k=t[0];a,b=x[k,j],y[k,j]
    print(j,k,np.count_nonzero(a!=b),abs(a-b).max(),np.linalg.norm(a-b)/np.linalg.norm(b))
