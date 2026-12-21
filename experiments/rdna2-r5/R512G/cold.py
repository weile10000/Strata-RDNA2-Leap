from pathlib import Path
import sys
a,b=map(Path,sys.argv[1:])
for x,y in [(1,1),(9,19),(17,37)]:
 for d in ('row','seq'):
    p=a/(f'row1.{x}' if d=='row' else f'dump1/seq{x}')
    q=b/(f'row0.{y}' if d=='row' else f'dump0/seq{y}')
    assert p.stat().st_size==q.stat().st_size
    with p.open('rb') as f,q.open('rb') as g:
        while data:=f.read(2**20):assert data==g.read(len(data))
 print(x,y,'cross process equal')
