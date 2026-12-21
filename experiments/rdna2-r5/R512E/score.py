from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stats import arm,np,st
from constants import keys,fixture
truth={**keys,**fixture('V',300,2741)[1],**fixture('W',900,5723)[1]}
def grade(rows):
 for label,part in [('ref',rows[6:50:2]),('queries',rows[7:51:2]),('new',rows[51:])]:
    print(label,len(part),sum(m.strip()==str(truth[k]) for k,m,*_ in part),[k for k,m,*_ in part if m.strip()!=str(truth[k])])
 for k in ['SHJ','NXT']:
    a=[x for x in rows if x[0]==k]
    print(k,len({x[1] for x in a}),len({x[2] for x in a}),len({x[3] for x in a}),[len(x[1]) for x in a], [x[4]['timings']['cache_n'] for x in a])
def main():
 groups={}
 for arg in sys.argv[1:]:
    d=Path(arg)
    for p in sorted(d.glob('?-1536.json')):
        import json
        env=json.loads(p.read_text('utf8'))['env']
        name=(env['STRATA_R511_GDN'],env['STRATA_R512E_DECODE'])
        print(name)
        a=arm(d,p.name[0])
        assert len(a)==75
        grade(a)
        groups[name]=a
 for k,a in groups.items():
    for h,b in groups.items():
        if k>=h:continue
        print(k,h,'changed messages rows',*[sum(x[n]!=y[n] for x,y in zip(a,b)) for n in (1,2)])
if __name__=='__main__':main()
