"""Locate a pair differing only in policy pick at its first different round."""
from pathlib import Path
import sys,json,itertools
d=Path(sys.argv[1])
for arm in range(3):
    traces=(d/f'trace{arm}').read_text().split('# request')[1:]
    rows={}
    for j,s in enumerate(traces[:-1]):
        f=d/f'{arm}-1536-pair{j}-NXT.json'
        if not f.exists():continue
        rounds=[]
        for row in s.splitlines():
            if not row.startswith('R '):continue
            hdr,*parts=row.split('|')
            _,pos,T,a,src,ms,k,match=hdr.split()
            rounds.append(((pos,T,a,src),(k,match,*parts[:3]),parts[-1].split()))
        if sum(len(r[2]) for r in rounds)==127:rows[j]=rounds
    pairs=[]
    for j,k in itertools.combinations(rows,2):
        x,y=rows[j],rows[k]
        a,b=([t for r in z for t in r[2]] for z in (x,y))
        if a==b:continue
        first=next(i for i,(l,r) in enumerate(zip(x,y)) if l!=r)
        l,r=x[first],y[first]
        if l[0][0]!=r[0][0] or l[1]!=r[1] or l[0][3]==r[0][3]:continue
        tok=next(i for i,(p,q) in enumerate(zip(a,b),2) if p!=q)
        pairs.append((j,k,first+1,l[0],r[0],l[1][:2],tok))
    print(arm,len(rows),len(pairs),pairs[:1])
