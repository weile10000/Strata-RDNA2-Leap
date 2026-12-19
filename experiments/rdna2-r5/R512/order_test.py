"""Check the first-occurrence permutation against the host plan model."""
from random import Random
r=Random(512)
count=0
for t in range(1,9):
    for it in range(256):
        universe=r.randrange(8,257)
        picks=sum((r.sample(range(universe),8) for _ in range(t)),[])
        seen={}
        for i,e in enumerate(picks):
            seen[e]=seen.get(e,0)|(1<<i)
        ram=[e for e in seen if r.randrange(2)]
        if it==0:ram=list(seen)
        for cap in sorted({0,1,r.randrange(64),63}):
            moved=set(ram[:cap])
            plan=[v for e,v in seen.items() if e not in moved]+[seen[e] for e in ram[:cap]]
            mask=sum(x&-x for x in plan)
            out=[None]*len(plan)
            for v in plan:
                rank=(mask&((v&-v)-1)).bit_count()
                assert out[rank] is None
                out[rank]=v
            assert out==list(seen.values())
            count+=1
print(count,'plans OK')
