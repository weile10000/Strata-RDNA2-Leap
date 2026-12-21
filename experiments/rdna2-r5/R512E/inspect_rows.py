from pathlib import Path
import json,sys,numpy as np,statistics as st
sys.path.insert(0,str(Path(__file__).resolve().parent))
from constants import keys,fixture
truth={**keys,**fixture('V',300,2741)[1],**fixture('W',900,5723)[1]}
def results(d,i):
 files=sorted(d.glob(f'{i}-1536-???-*.json'))
 if len(files)!=75:return
 a=[]
 for j,p in enumerate(files):
    r=json.loads(p.read_text('utf8'))
    name=p.stem.split('-')[-1]
    t=r['timings']
    v=np.fromfile(d/f'row{i}.{j}','<f4')
    a.append((name,r['choices'][0]['message']['content'].strip(),v,t['cache_n'],r['wall'],t['predicted_per_second'],t['predicted_n'],t['prompt_n']))
 print(i,'cache',sorted(set(x[3] for x in a[:51])),'doc total',sorted(set(x[3]+x[7] for x in a[51:])))
 for s in [a[7:51:2],a[51:63],a[63:]]:
    print('correct',sum(x[1]==str(truth[x[0]]) for x in s),'/',len(s),'failed',[x[0] for x in s if x[1]!=str(truth[x[0]])])
 for key in ['SHJ','NXT']:
    s=[x for x in a if x[0]==key]
    print(key,'msg/row',len({x[1] for x in s}),len({x[2].tobytes() for x in s}), 'top',[int(x[2].argmax()) for x in s], 'margin',[round(float(np.diff(np.sort(x[2])[-2:])[0]),5) for x in s], 'tokens',[x[6] for x in s], 'median wall/tps',round(st.median(x[4] for x in s),3),st.median(x[5] for x in s))
 return a
d=Path(sys.argv[1])
arms=[results(d,i) for i in range(4)]
for i,j in [(0,1),(0,3),(1,2),(2,3)]:
 a,b=arms[i],arms[j]
 if a and b:
    print(i,j,'row changes',sum(x[2].tobytes()!=y[2].tobytes() for x,y in zip(a,b)),'answer changes',[n for n,(x,y) in enumerate(zip(a,b)) if x[1]!=y[1]],'cache changes',sum(x[3]!=y[3] for x,y in zip(a,b)))
for i,j in [(0,3),(1,2)]:
 if not arms[i] or not arms[j]:continue
 def ids(n):
    trace=(d/f'trace{n}').read_text().split('# request')[2]
    return [int(t) for line in trace.splitlines() if line.startswith('R ') for t in line.split('|')[-1].split()]
 x,y=ids(i),ids(j)
 print(i,j,'NXT committed after first',len(x),len(y),'fork',next((t for t,(a,b) in enumerate(zip(x,y),2) if a!=b),None))
