from pathlib import Path
import sys,json,csv,re
d=Path(sys.argv[1])
rows=[json.loads(l) for l in (d/'results.jsonl').read_text().splitlines()]
assert len(rows)==5
counts=[]
for i,r in enumerate(rows):
    s=(d/r['log']).read_text(errors='replace')
    assert r['args']==rows[0]['args'] and r['sha'][1:]==rows[0]['sha'][1:]
    assert next(x for x in s.splitlines() if x.startswith('output '))==next(x for x in (d/rows[0]['log']).read_text(errors='replace').splitlines() if x.startswith('output '))
    counts.append(float(re.search(r'([\d.]+) ms',r['decode '])[1]))
    print(r['log'],counts[-1],re.findall(r'([\d.]+) tok/s',r['decode '])[0],r['dflash2 '].split()[1],re.findall(r'capturing the 1-token window \((\d+)',s),r['speculation '].split()[1],r['read-through '].split()[1])
    if i<4:
        for key in ('speculation ','read-through ','window sizes '):assert rows[0][key]==r[key]
assert all(r[-1]=='False' for r in csv.reader((d/'samples.csv').open()))
for a,b in [(0,3),(1,2)]:print('pooled',640000/(counts[a]+counts[b]))
