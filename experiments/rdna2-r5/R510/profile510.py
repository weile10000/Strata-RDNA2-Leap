from pathlib import Path
import numpy as np,json,re,sys,gzip
def load(d):
 p=d/'0-1536.log'
 dump=d/'dump0'
 text=p.read_text(errors='replace')
 req=-1;data={}
 for line in text.splitlines():
    if line.startswith('R510 request='):req=int(line.split('=')[1].split()[0])
    elif line.startswith(('R510 B seq','R510 V request')):
        v=line.startswith('R510 V')
        seq,pos,t=map(int,re.findall(r'=(\d+)',line)[:3])
        if pos<60327:continue
        f=dump/f'{"v" if v else "b"}-{seq}-{pos}-{t}.bin'
        a=np.fromfile(f,'f',count=80*(8 if v else t)*2048).reshape(80,-1,2048)[:,:t]
        assert np.isfinite(a).all()
        data.setdefault(req,[]).append(a)
 return {i:np.concatenate(v,1) for i,v in data.items()}
def profile(d):
 data=load(d)
 route=json.loads((d/'0-1536.json').read_text())['env']['STRATA_R510']
 def logits(i):return np.fromfile(d/f'dump0/logit.{i}','f')
 for i in data:
    a=data[i];r=json.loads((d/f'0-1536-step{i}.json').read_text('utf8'))
    l=logits(i)
    print(i,route[i],r['timings']['cache_n'],a.shape[1],r['choices'][0]['message']['content'],int(l.argmax()),'8-5',round(float(l[23]-l[20]),5),'top',l.argsort()[-3:][::-1].tolist())
    if i%2:
        assert all(json.loads(gzip.decompress((d/f'0-1536-step{j}.req.gz').read_bytes()))==json.loads(gzip.decompress((d/'0-1536-step1.req.gz').read_bytes())) for j in [i])
        if a.shape[1]==15:
            for j in (1,3):
                y=data[j]
                print('vs',j,'logit',abs(logits(j)-l).max(),'mixed',np.count_nonzero(a!=y),'first row',np.count_nonzero(a[0,0]!=y[0,0]))
 a,b=data[1],data[3]
 with (d/'errors.csv').open('w') as f:
    print('layer,half,pos,neq,max,relL2,cos',file=f)
    for k in range(80):
        for t in range(15):
            x,y=a[k,t].astype(float),b[k,t].astype(float)
            norm=np.linalg.norm
            print(k//2,k%2,t+60327,np.count_nonzero(x!=y),abs(x-y).max(),norm(x-y)/norm(x),x@y/(norm(x)*norm(y)),sep=',',file=f)
            if not t and k in [0,1,2,7,19,39,79]:print(k,'first token max/relative',abs(x-y).max(),norm(x-y)/norm(x))
if __name__=='__main__':profile(Path(sys.argv[1]))
