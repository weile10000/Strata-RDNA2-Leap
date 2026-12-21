from pathlib import Path
import sys,json,gzip,hashlib,re,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from tasks import cases
def digest(x):return hashlib.sha256(x).digest()
def read(d,i):
    log=(d/f'{i}-1536.log').read_text(errors='replace')
    assert all(k in log for k in ['NG=60,','large pages (2097152 B)','--kv-resident 32768','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--expert-cache auto','--draft-conf 0.35','request-local greedy DF2 policy active','--spec 6','--kv int8'])
    assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
    print(i,re.findall(r'pre-filled (\d+) of (\d+)',log))
    trace=(d/f'trace{i}').read_text().split('# request')[1:]
    windows=collections.defaultdict(list)
    for j,c,p,t,f in re.findall(r'widthF (\d+) (\w) (\d+) (\d+) (\d+)',log):
        windows[int(j)].append((c,int(p),int(t),int(f)))
    data=[]
    for j,(c,k,_,_,truth) in enumerate(cases()):
        path=d/f'{i}-1536-{j:03}-{k}.json'
        if not path.exists():break
        r=json.loads(path.read_text('utf8'))
        t=r['timings'];m=r['choices'][0]['message']['content']
        q=gzip.open(path.with_suffix('.req.gz')).read()
        v=(d/f'row{i}.{j}').read_bytes()
        assert len(v)==248320*4 and np.isfinite(np.frombuffer(v,'<f4')).all()
        seq=None
        if j+1<len(trace):
            seq=tuple(tuple(map(int,l.split()[1:5])) for l in trace[j].splitlines() if l.startswith('R '))
        if c!='0':
            cap=int(c) if c.isdigit() else ord(c)-96
            w=windows[j]
            assert len(w) and all(ch==c and 0<width<=cap and f==int(c.isalpha()) for ch,p,width,f in w),(j,c,w)
            assert max(x[2] for x in w)==cap and sum(x[2] for x in w)==t['prompt_n']-1 and w[0][1]==t['cache_n'] and all(y[1]==x[1]+x[2] for x,y in zip(w,w[1:])),(j,c,w,t)
        data.append((c,k,digest(q),digest(v),m,seq,m.strip()==str(truth),re.findall(r'\d+',m)==[str(truth)],windows[j]))
    print('requests',len(data),'trace',len(trace),'windows',sum(map(len,windows.values())))
    for c in '12345678abcdefgh':
        a=[r for r in data[:81] if r[0]==c]
        if len(a)==5:print(c,''.join('+' if x[6] else '-' for x in a),a[0][4][:8])
    for c in '8h4d':
        a=[r for r in data[82:] if r[0]==c]
        if a:print(c,len(a),*[sum(x[n] for x in a) for n in (6,7)],*[sum(x[6] for x in a if x[1]==k) for k in ('field','diff','sum')])
    return data
if __name__=='__main__':
 d=Path(sys.argv[1])
 a=read(d,0)
 if (d/'1-1536.log').exists():
    b=read(d,1)
    print('cold changes request logits message widths',*[sum(x[n]!=y[n] for x,y in zip(a,b)) for n in (2,3,4,8)])
    pairs=[(x,y) for x,y in zip(a,b) if x[5] and y[5]]
    print('plans',len(pairs),sum(x[5]!=y[5] for x,y in pairs))
