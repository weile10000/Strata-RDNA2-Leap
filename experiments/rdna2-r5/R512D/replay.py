import numpy as np,ctypes as c,sys
from pathlib import Path
d=Path(sys.argv[1])
f=c.CDLL(str(Path(__file__).with_name('fma.dll').resolve())).madd
f.argtypes=[c.c_void_p]*4+[c.c_int]
f.restype=None
def madd(a,b,z):
 a,b,z=[np.ascontiguousarray(v,dtype='f') for v in np.broadcast_arrays(a,b,z)]
 out=np.empty_like(z)
 assert out.size%8==0
 f(a.ctypes.data,b.ctypes.data,z.ctypes.data,out.ctypes.data,out.size)
 return out
def read(j,p):
 return np.fromfile(next(d.glob(f'{j}-{p}-*.raw')),dtype='f').reshape(32,45056)
A=read(1,60369);B=read(3,60363)
assert (A[:,40486]==28).all() and (B[:,40486]==22).all()
def eq(x,y):
 return x.tobytes()==y.tobytes()
for r,i,p in [(A,7,60369),(B,5,60363)]:
 rr=read(i,p)
 assert eq(r[:,:16384],rr[:,:16384]) and all(eq(r[:,lo:hi],rr[:,lo:hi]) for lo,hi in [(40100,40487),(40500,40550 if p==60369 else 40562),(40600,40856)]+([(32768,39936),(40000,40029)] if p==60369 else [(16384,32768),(41000,41768)]))
def mat(x,i):return x[:,i:i+16384].reshape(32,128,128)
sf=mat(A,0);sh=mat(B,0);sp=mat(B,16384)
lg=A[:,32768:39936].reshape(32,28,256)
D=lg[:,:,128:]
def diff(x,y):
 return int((x.view('u4')!=y.view('u4')).sum()),float(abs(x-y).max()),float(np.linalg.norm((x-y).astype('d')))
print('base',diff(sh,sp),'cast',diff(sh,sp.astype('e').astype('f')))
print('inputs',diff(A[:,40100:40485],B[:,40100:40485]),'delta6',diff(D[:,22:],B[:,41000:41768].reshape(32,6,128)))
def fold(s,reverse=False):
 v=s*A[:,40028,None,None]
 for i in (reversed(range(28)) if reverse else range(28)):
    v=madd(lg[:,i,:128,None],(D[:,i]*A[:,40000+i,None])[:,None,:],v)
 return v
print('fold',diff(fold(sp),sf))
def calc(r,state,inlog,reverse=False,swap=False):
 t=6 if inlog else 0
 kq=r[:,40100:40356].reshape(32,2,128)
 w=r[:,40500:40564].reshape(32,32,2)
 z=[]
 for h in range(2):
    v=np.zeros((32,2,128),'f')
    for i in range(64):
        j=h*64+(63-i if reverse else i)
        v=madd(kq[:,:,j,None],state[:,None,j,:],v)
    v*=r[:,40485,None,None]
    if inlog:
        for i in range(11):
            j=h+2*(10-i if swap else i)
            v=madd(w[:,j,:,None],D[:,None,j,:],v)
    z.append(v)
 xy=z[0]+z[1]
 for i in range(t):
    j=5-i if swap else i
    xy=madd(w[:,24+j,:,None],D[:,None,22+j,:],xy)
 delta=(r[:,40356:40484]-xy[:,0])*r[:,40484,None]
 y=madd(w[:,24+t,1,None],delta,xy[:,1])*np.float32(0.08838834764831845)
 return np.stack((delta,y),axis=1)
a=calc(A,sf,False);b=calc(B,sh,True);bp=calc(B,sp,True)
for r,o in [(A,a),(B,b)]:
 print('replay',diff(r[:,40600:40856],o.reshape(32,256)))
assert eq(fold(sp),sf) and eq(a,A[:,40600:40856]) and eq(b,B[:,40600:40856])
assert eq(A[:,40100:40485],B[:,40100:40485]) and eq(D[:,22:],B[:,41000:41768])
for k,x,y in [('original',b,a),('base',b,bp),('fold path',bp,a),('fold at half',b,calc(A,fold(sh),False)),('base folded',calc(A,fold(sh),False),a),('reverse fold',calc(A,fold(sp,True),False),a),('reverse dot',calc(B,sp,True,True),bp),('reverse log',calc(B,sp,True,False,True),bp)]:
 print(k,*[diff(x[:,i],y[:,i]) for i in range(2)])


# Hold the same base, log, scalar gates, current input and self-term for both
# factorizations. In FP64 the algebraic rearrangement should nearly commute.
def bridge(dtype,materialize):
 cast=lambda x: x.astype(dtype)
 key=cast(lg[:,:,:128]);deltas=cast(D)
 weights=cast(A[:,40000:40028])
 base=cast(sp)*cast(A[:,40028,None,None])
 query=cast(A[:,40100:40356]).reshape(32,2,128)
 if materialize:
    state=base+key.transpose(0,2,1)@(deltas*weights[:,:,None])
    xy=query@state
 else:
    xy=query@base+((query@key.transpose(0,2,1))*weights[:,None,:])@deltas
 xy*=cast(A[:,40485,None,None])
 delta=(cast(A[:,40356:40484])-xy[:,0])*cast(A[:,40484,None])
 y=(xy[:,1]+cast(A[:,40549,None])*delta)*dtype(0.08838834764831845)
 return np.stack((delta,y),axis=1)
for dtype in [np.float64,np.float32]:
 m=bridge(dtype,True);z=bridge(dtype,False)
 print('common factorization',dtype,abs(m-z).max(axis=(0,2)), 'vs GPU A',abs(m-a).max(axis=(0,2)))
 if dtype==np.float64:assert abs(m-z).max()<1e-12
