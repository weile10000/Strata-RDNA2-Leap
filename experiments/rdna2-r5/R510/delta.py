from pathlib import Path
import numpy as np,sys
sys.path.insert(0,str(Path.cwd()))
from profile510 import load
def run(name):return Path('serve-20261219-'+name)
b=run('194000');c=run('194308');d=run('194426')
def compare(a,i,b,j):
 x=load(a)[i];y=load(b)[j]
 print(a,i,b,j)
 for t in range(15):
    k=np.flatnonzero(np.any(x[:,t]!=y[:,t],axis=1))
    if len(k):
        q=k[0];r=x[q,t];s=y[q,t]
        print('token',t,'half',q,'diff',np.count_nonzero(r!=s),'max',abs(r-s).max(),'relative',np.linalg.norm(r-s)/np.linalg.norm(r))
    else:print('token',t,'equal')
compare(b,3,c,3)
compare(b,3,d,5)
