from pathlib import Path
def schedules(d):
    seq=(Path(d)/'trace').read_text().split('# request')[1:]
    def rounds(i):
        x=[list(map(int,l.split()[1:5])) for l in seq[i].splitlines() if l.startswith('R ')]
        return {p:t for p,t,a,sfx in x if sfx}
    a,b=rounds(21),rounds(65)
    mid=sorted(set(a)&set(b))[0]
    def join(u,v):
        return {p:t for r,first in [(u,True),(v,False)] for p,t in r.items() if (p<mid)==first}
    modes=dict(A=a,B=b,C=join(a,b),D=join(b,a),E=join({},a),F=join({},b),G={},H=join(a,{}),I=join(b,{}))
    return {'STRATA_R512_PICK_'+k:','.join(f'{p}/{t}' for p,t in r.items()) for k,r in modes.items() if r}
