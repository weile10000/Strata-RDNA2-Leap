from pathlib import Path
import re,sys,json,hashlib,statistics as st,collections,numpy as np
def read(p):return json.loads(p.read_text('utf8'))
def arm(d,i):
 cfg=d/f'{i}-1536.json'
 log=cfg.with_suffix('.log').read_text(errors='replace')
 env=read(cfg)['env']
 assert all(x in log for x in ['NG=60,','WDDM 1.3s watchdog','--draft-conf 0.35','--kv-resident 32768','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','--kv int8','--spec 6','--vram-reserve-mib 1536','--expert-cache auto'])
 assert not re.search(r'prog2 error|non-finite|watchdog triggered|hipError|\b[1-9]\d* bad',log,re.I)
 assert ('request-local greedy DF2 policy active' in log)==(env['STRATA_R512D_LOCAL']=='1')
 trace=(d/f'trace{i}').read_text().split('# request')[1:]
 files=sorted(d.glob(f'{i}-1536-???-*.json'))
 print(d.name,i,len(files),re.findall(r'pre-filled (\d+) of (\d+)',log),re.findall(r'rt check: .*',log))
 meter=np.loadtxt(cfg.with_suffix('.csv'),delimiter=',',skiprows=1)
 print('dedicated/shared peak, available min',*meter[:,1:3].max(axis=0),meter[:,3].min())
 rows=[]
 for j,f in enumerate(files):
    name=f.stem.split('-')[-1]
    r=read(f); t=r['timings']; m=r['choices'][0]['message'].get('content') or ''
    v=(d/f'row{i}.{j}').read_bytes()
    assert len(v)==248320*4 and np.isfinite(np.frombuffer(v,'f')).all()
    seq=tuple(tuple(map(int,l.split()[1:5])) for l in trace[j].splitlines() if l.startswith('R ')) if j+1<len(trace) else ()
    rows.append((name,m,hashlib.sha256(v).digest(),seq,r))
    if name.startswith(('X','Y')):
        answer=f"{(int(name[1:])*(137 if name[0]=='X' else 319)+4711)%100000:05}"
        print(name,t['cache_n'],round(r['wall'],3),m.strip()==answer,re.findall(r'\d+',m)==[answer],answer in re.findall(r'\d+',m))
 for name in ['NXT','stream','PLJ','SHJ','result','code']:
    a=[x for x in rows if x[0]==name]
    if not a:continue
    print(name,len(a),'messages rows plans',*[len({x[n] for x in a}) for n in (1,2,3)],'wall median/max',*[round(fn(x[4]['wall'] for x in a),3) for fn in (st.median,max)])
    if name in ('PLJ','SHJ','result','code'):print(collections.Counter(x[1] for x in a))
    if name=='stream':print('TTFT',*[round(x[4]['ttft'],3) for x in a])
    if name=='NXT':
        assert all(sum(z[2]+1 for z in x[3])==x[4]['timings']['predicted_n']-1 for x in a)
        z=[v for x in a for v in x[3] if v[3]]
        print('suffix windows per request',[sum(v[3] for v in x[3]) for x in a])
        print('total wall',sum(x[4]['wall'] for x in a),'generated',sum(x[4]['timings']['predicted_n'] for x in a))
        print('rounds suffix accepted proposed',sum(len(x[3]) for x in a),len(z),sum(v[2] for v in z),sum(v[1]-1 for v in z),'median tok/s',st.median(x[4]['timings']['predicted_per_second'] for x in a))
 return rows
if __name__=='__main__':
 arms=[arm(Path(arg),p.name.split('-')[0]) for arg in sys.argv[1:] for p in sorted(Path(arg).glob('?-1536.json'))]
 for a in arms[1:]:
    print('changed vs first',[(j,x[0],x[1]!=y[1],x[2]!=y[2]) for j,(x,y) in enumerate(zip(arms[0],a)) if x[1:3]!=y[1:3]])
