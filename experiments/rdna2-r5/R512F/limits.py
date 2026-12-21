from pathlib import Path
import collections,sys,json,re,numpy as np
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from tasks import cases
d=Path(sys.argv[1])
for i in range(int(sys.argv[2])):
 meter=np.loadtxt(d/f'{i}-1536.csv',delimiter=',',skiprows=1)
 print(i,'memory',meter[:,1].max(),meter[:,2].max(),meter[:,3].min())
 log=(d/f'{i}-1536.log').read_text(errors='replace')
 print(re.findall(r'rt check: (\d+) windows checked, (\d+) bad',log))
 scores=collections.defaultdict(list)
 for j,(control,k,doc,text,v) in enumerate(cases()):
    if not j or j==81:continue
    r=json.loads((d/f'{i}-1536-{j:03}-{k}.json').read_text('utf8'))
    a=r['choices'][0];ans=a['message']['content'].strip()
    nums=re.findall(r'\d+',ans)
    s=('src' if j<81 else 'inventory',control)
    scores[s].append([int(ans==str(v)),int(nums==[str(v)]),int(bool(nums) and nums[-1]==str(v)),int(a['finish_reason']=='length')])
 for k,x in scores.items():print(*k,*np.sum(x,axis=0))
