from pathlib import Path
import sys,json,numpy as np,re
d=Path(sys.argv[1])
i=int(sys.argv[2])
total=0
for j in (1,19,37):
 def matrix(k):
    return np.memmap(d/f'dump{i}/seq{k}',dtype='<u4',mode='r').reshape(-1,248320)
 x=matrix(j)
 f=(d/f'row{i}.{j}').read_bytes()
 for k in range(j+2,j+18,2):
    assert (d/f'row{i}.{k}').read_bytes()==f
    y=matrix(k)
    assert x.shape==y.shape
    assert all(np.array_equal(a,b) for a,b in zip(x,y))
    total+=len(x)+1
 print(j,len(x)+1)
print(total,total*248320)
for j in range(10,19):
 r=json.loads(next(d.glob(f'{i}-1536-{j:03}-*.json')).read_text('utf8'))
 print('sequence exact numbers',list(map(int,re.findall(r'\d+',r['choices'][0]['message']['content'])))==list(range(7,281,7)))
