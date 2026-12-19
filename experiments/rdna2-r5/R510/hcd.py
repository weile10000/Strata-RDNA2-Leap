from pathlib import Path
import numpy as np,sys,re
d=Path(sys.argv[1]);p=d/'dump0'
def verify(i):
 rows=[]
 for f in sorted(p.glob('v-%d-*.bin'%i)):
    n=int(f.stem.split('-')[-1])
    a=np.fromfile(f,'<f4',offset=80*8*2048*4)
    rows.append([a[j*8192:(j+8)*8192].reshape(8,-1)[:n] for j in [0,8]]+[a[16*8192:16*8192+2048].reshape(8,256)[:n]])
 return [np.concatenate(g) for g in zip(*rows)]
def batch(f):
 n=int(f.stem.split('-')[-1])
 with f.open('rb') as h:
    def r(t,c):return np.fromfile(h,t,c)
    R=r('f',n*8192).reshape(n,-1);x=r('u2',n*8192).reshape(n,-1)
    z=r('f',n*256).reshape(n,-1);g=r('f',8192)
    w=r('i1',8192*256).reshape(256,256,32);s=r('f',256*256).reshape(256,256)
    assert not h.read()
 return R,x,z,g,w,s
def bf(a):
 b=a.astype('f').view('u4')
 return ((b+0x7fff+((b>>16)&1))&0xffff0000).view('f')
def fp(a):return a.astype('f2').astype('f')
def diff(label,a,b):
 a=a.astype(float);b=b.astype(float)
 print(label,'max %.8g relative %.8g count %d'%(abs(a-b).max(),np.linalg.norm(a-b)/np.linalg.norm(a),np.count_nonzero(a!=b)))
log=(d/'0-1536.log').read_text(errors='replace')
print(re.findall('HC510 .*',log)[:2])
eps=float(re.search(r'HC510 .*?eps=(\S+)',log)[1])
r,x,z=verify(5);r,x,z=[q[:11] for q in (r,x,z)]
u,b,y,g,w,s=batch(p/'hc-0-11.bin')
diff('R Verify vs B',r,u)
xn=(u.astype(float).reshape(-1,4,2048)/np.sqrt((u.astype(float).reshape(-1,4,2048)**2).mean(-1,keepdims=True)+eps)).reshape(-1,8192)*g
diff('norm ref vs V',xn,x)
xb=b.view('f2').astype('f');bb=(b.astype('u4')<<16).view('f')
for typ,q in [('FP16',xb),('BF16',bb)]:
 if np.isfinite(q).all() and abs(q).max()<1e6:diff('norm ref vs B '+typ,xn,q)
if not np.isfinite(xb).all() or abs(xb).max()>1e6:xb=bb
W=(w*s[:,:,None]).reshape(256,-1)
ref=xn@W.astype(float).T
diff('down ref vs V',ref,z);diff('down ref vs B',ref,y);diff('down V vs B',z,y)
xx=x.reshape(-1,256,32)
scale=abs(xx).max(-1,keepdims=True)/127
xi=np.rint(xx/np.where(scale==0,1,scale))
q8=(xi*scale).reshape(-1,8192)
diff('V vs Q8 reconstructed',z,q8.astype(float)@W.astype(float).T)
for wt in (bf(W),fp(bf(W))):
 t=xb.astype(float)@wt.astype(float).T
 diff('B vs matmul',y,t);diff('B vs matmul rounded',y,fp(t))
diff('B vs FP16(norm ref)',xb,fp(xn))
diff('V and B normalized',x,xb)
print('max reference',abs(ref).max())
print('V exact representation',np.count_nonzero(fp(x)==x),'out of',x.size)
