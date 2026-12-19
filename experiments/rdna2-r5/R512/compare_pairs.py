from pathlib import Path
import gzip,json,sys
a,b=map(Path,sys.argv[1:3])
names=sorted(p.name for p in a.glob('0-1536-pair*.json'))
assert len(names)==133
changed=[]
for name in names:
    q=name.replace('.json','.req.gz')
    assert json.load(gzip.open(a/q))==json.load(gzip.open(b/q))
    if json.loads((a/name).read_text('utf8'))['choices'][0]['message']!=json.loads((b/name).read_text('utf8'))['choices'][0]['message']:changed.append(name)
print(len(changed),'changed',changed[:5])
