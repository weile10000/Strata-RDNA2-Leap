from pathlib import Path
import sys,json,gzip,hashlib
root=Path(sys.argv[1]);old=Path(sys.argv[2])
def item(d,i,j):
 p=next(d.glob(f'{i}-1536-pair{j}-*.json'))
 return (gzip.open(p.with_suffix('.req.gz')).read(),(d/f'row{i}.{j}').read_bytes(),json.loads(p.read_text('utf8'))['choices'][0]['message'])
bad=[0,0,0]
for j in range(145):
 a=item(root,0,j);b=item(old,1,j)
 for k in range(3):bad[k]+=a[k]!=b[k]
print('off vs prior B: different requests, logits, messages',bad)
