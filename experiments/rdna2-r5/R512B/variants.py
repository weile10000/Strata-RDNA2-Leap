from pathlib import Path
from collections import Counter
import json,sys
d=Path(sys.argv[1])
variants={}
for i in range(3):
    paths=list(d.glob(f'{i}-1536-pair*.json'))
    def read(f):return json.loads(f.read_text('utf8'))
    def msg(f):return read(f)['choices'][0]['message']['content']
    print(i,len(paths),Counter(variants.setdefault(msg(f),len(variants)) for f in paths if f.stem.endswith('NXT')),Counter((read(f)['timings']['cache_n'],read(f)['timings']['prompt_n']) for f in paths if f.stem.endswith('NXT')))
    print('SHJ5',sum(msg(f)=='5' for f in paths if f.stem.endswith('SHJ')))
    print('all unique by key', {k:len({msg(f) for f in paths if f.stem.endswith('-'+k)}) for k in sorted({f.stem.split('-')[-1] for f in paths})})
