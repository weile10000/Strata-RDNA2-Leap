from pathlib import Path
import sys,collections
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from grade import read
def compare(x,y):
 assert len(x)==len(y)
 assert all(a[2]==b[2] for a,b in zip(x,y))
 print(x[0][0],y[0][0],'row/text changes',*[sum(a[n]!=b[n] for a,b in zip(x,y)) for n in [3,4]],'strict gain/loss',sum(not a[6] and b[6] for a,b in zip(x,y)),sum(a[6] and not b[6] for a,b in zip(x,y)))
for i in range(int(sys.argv[2])):
 d=Path(sys.argv[1])
 rows=read(d,i)
 assert len(rows)==226
 src=rows[1:81]; inv=rows[82:]
 for k in ('SHJ','P_STOP','NXT','ZW','PLJ'):
    a=[r for r in src if r[1]==k]
    print(k,'distinct answers/logits',len(set(r[4] for r in a)),len(set(r[3] for r in a)))
 for w in range(8):
    compare([x for x in src if x[0]==str(w+1)],[x for x in src if x[0]==chr(97+w)])
 for x,y in ['8h','4d','48','dh']:
    compare([r for r in inv if r[0]==x],[r for r in inv if r[0]==y])
 print('ledger text lengths',collections.Counter(sum(t[2] for t in x[8]) for x in inv))
 print('plan rows',sum(bool(x[5]) for x in rows))
