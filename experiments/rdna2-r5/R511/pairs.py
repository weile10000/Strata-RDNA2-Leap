from pathlib import Path
import sys,json,statistics as st,re,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import plan
d=Path(sys.argv[1])
s=(d/'0-1536.log').read_text(errors='replace')
assert all(k in s for k in ['NG=60,','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--draft-conf 0.35','--vram-reserve-mib 1536','--spec 6','--kv int8','--kv-resident 32768','expert cache 4097 slots'])
assert not re.search(r'watchdog triggered|non-finite|\b[1-9]\d* bad\b|hipError|out of memory',s,re.I)
print('peak',max(int(r[1]) for r in list(csv.reader(open(d/'0-1536.csv')))[1:]))
gold=dict(PLJ=40,SHJ=8,NP=32,RXJ=5,PRJ=256,LN=24,LC=32,PFW=2,P_STOP=26,STALE=65536,ZW=9224,NXT=9225)
a={}
for j,(m,k) in enumerate(plan):
    r=json.loads((d/f'0-1536-pair{j}-{m}-{k}.json').read_text('utf8'))
    assert r['timings']['cache_n']==(60327 if j else 0),(j,r['timings']['cache_n'])
    v=r['choices'][0]['message']['content']
    a.setdefault('reset' if k=='PLJ' else m,[]).append((k,v,v==str(gold[k]),r['wall'],r['timings']['prompt_ms']))
for m,z in a.items():
    print(m,len(z),sum(x[2] for x in z),'median wall ms',round(st.median(x[3] for x in z)*1000,1),'prompt',st.median(x[4] for x in z))
    if m!='reset':
        print('disagree',sum(l[1]!=r[1] for l,r in zip(z[:11],z[11:][::-1])))
    print([k for k,v,ok,*_ in z if not ok])
