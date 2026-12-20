import sys,pathlib,os
sys.path.insert(0,os.environ.get('R5_EXPERIMENTS',str(pathlib.Path(__file__).resolve().parents[1])))
from fixture import request
def suite(ask,mode,schedule):
    symbols='SHJ NP RXJ PRJ LN LC PFW P_STOP STALE ZW NXT'.split()
    plan=['PLJ']
    for group in range(6):
        for k in (symbols if group<3 else symbols[::-1]):
            plan.extend([k,'PLJ'])
    plan+=['NXT','PLJ']*6
    plan+=['NXT','NXT','PLJ']*4+['PLJ']*4
    d=request('test','PLJ')
    prefix=d['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
    for j,k in enumerate(plan):
        d['messages'][0]['content']=prefix+f'Return {k} as a decimal integer only.'
        ask(f'pair{j}-{k}',d['messages'],128,temperature=0.7 if j in (145,148,151,154) else 0,strata_prefix=d['strata_prefix'])
