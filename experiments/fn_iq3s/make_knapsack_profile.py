import collections, struct
from pathlib import Path
ROOT = Path(r'E:\Strata-leap-upstream')
rt = (ROOT/'bench-fn'/'route-base.txt').read_text().splitlines()
nl, ne = 48, 512
by = collections.defaultdict(list); freq = collections.Counter(); winhit = collections.Counter()
for ln in rt:
    a,b = ln.split(' |',1); layer = int(a.split()[0])
    ents=[]
    for t in b.split():
        e,rows,res = map(int,t.split(':')); ents.append((e,rows)); freq[(layer,e)] += rows; winhit[(layer,e)] += 1
    by[layer].append(ents)
lb=[]
for ln in Path(r'E:\Strata-data\packs\sc117_iq3_s\native_experts.txt').read_text().splitlines():
    if ln.startswith('#') or not ln.strip(): continue
    lb.append(int(ln.split()[4]))
old = Path(r'E:\Strata-0225\data\expert-profile.bin').read_bytes()
n_old = struct.unpack_from('<I', old, 20)[0]
oldpairs = [struct.unpack_from('<HH', old, 24+4*i) for i in range(n_old)]
base_rank = {p:i for i,p in enumerate(oldpairs)}
allpairs = [(l,e) for l in range(nl) for e in range(ne)]
def write(pairs, out):
    table = [-1]*(nl*ne)
    for r,(l,e) in enumerate(pairs): table[l*ne+e] = r
    with open(out,'wb') as f:
        f.write(b'STRP' + struct.pack('<5I',1,nl,ne,len(pairs),len(pairs)))
        for l,e in pairs: f.write(struct.pack('<HH',l,e))
        f.write(struct.pack('<%di'%(nl*ne), *table))
kn = sorted(allpairs, key=lambda p: (-(freq.get(p,0)/lb[p[0]]), -freq.get(p,0), base_rank.get(p,10**9), p))
knw = sorted(allpairs, key=lambda p: (-(winhit.get(p,0)/lb[p[0]]), -winhit.get(p,0), base_rank.get(p,10**9), p))
write(kn, ROOT/'bench-fn'/'expert-profile-knapsack.bin')
write(knw, ROOT/'bench-fn'/'expert-profile-knapsack-win.bin')
print('wrote', len(kn), 'sizes ok')
# quick top-30 sanity
print('top10:', [(p, freq.get(p,0), lb[p[0]]) for p in kn[:10]])
print('zeros in trace:', sum(1 for p in allpairs if freq.get(p,0)==0))
