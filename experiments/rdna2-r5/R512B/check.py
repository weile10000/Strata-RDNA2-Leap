"""Exhaust token counts and RT capacities with random and boundary masks."""
from random import Random
r=Random(51202)
n=0
for t in range(1,9):
 for j in range(64):
    picks=list(range(8*t)) if j==0 else sum((r.sample(range(8+j*3),8) for _ in range(t)),[])
    masks={}
    for i,e in enumerate(picks):
        masks[e]=masks.get(e,0)|(1<<i)
    owned={e:m for e,m in masks.items() if j<2 or r.random()>.15}
    host={e:m for e,m in owned.items() if j==0 or r.random()<.6}
    L=sum(m&-m for m in owned.values())
    LR=sum(m&-m for m in host.values())
    for cap in range(64):
        rec=[None]*193
        c=min(cap,len(host))
        E=len(owned)
        for e,m in owned.items():
            low=(m&-m)-1
            ot=(L&low).bit_count()
            ir=(LR&low).bit_count()
            moved=e in host and ir<c
            at=E-c+ir if moved else ot-min(ir,c)
            item=(e,m,ir if moved else -1)
            assert rec[at] is None
            rec[at]=item
            if c:rec[129+ot]=item
        moved=list(host)[:cap]
        ref=[(e,m,moved.index(e) if e in moved else -1) for e,m in owned.items()]
        assert (rec[129:129+E] if c else rec[:E])==ref
        assert rec[:E]==sorted(ref,key=lambda x:x[2])
        n+=1
print(n,'plans passed')
