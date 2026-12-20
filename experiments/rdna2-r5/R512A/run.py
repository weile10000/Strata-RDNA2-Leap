from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'R511')]
from paired import plan
from schedules import schedules
variant=sys.argv[1]
assert variant in ('a','t','r')
if variant=='a':plan.extend([('0','NXT'),('0','PLJ')]*6)
elif variant=='t':
    plan[:]=[('0',k) for m,k in plan]
    for f in '00NN00LLDDDDLLNN00':plan.extend([(f,'NXT'),('0','PLJ')])
else:
    plan[:]=[('0','PLJ')]
    for f in 'ABCDABCDEFGHIIHGFEDCBADCBA':plan.extend([(f,'NXT'),('0','PLJ')])
def configure(p,d):
    p['exe']='F:/strata-r5-lp-build/r512'+variant+'.exe'
    p['env'].update(STRATA_RT='1',STRATA_RT_CHECK='1',STRATA_SPEC_TRACE=str(d/'trace'))
    if variant!='a':p['env']['STRATA_R512_MODES']=''.join(m for m,k in plan)
    if variant=='r':p['env'].update(schedules(os.environ['R512A_TRACE']))
    p['args'][p['args'].index('auto')]='3500'
sys.argv[1]='P'
s=(here.parent/'R511/http511.py').read_text('utf8')
i=s.index("    if mode in 'WRP':")
j=s.index("    p['env']['PYTHONDONTWRITEBYTECODE']",i)
s=s[:i]+"    configure(p,D)\n    schedule=''\n"+s[j:]
s=s.replace("b'r512.exe'","b'r512.exe',b'r512a.exe',b'r512t.exe',b'r512r.exe'")
exec(compile(s,'http511.py','exec'))
