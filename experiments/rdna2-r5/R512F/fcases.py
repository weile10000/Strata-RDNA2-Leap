import sys,pathlib,os
sys.path.insert(0,os.environ.get('R5_EXPERIMENTS',str(pathlib.Path(__file__).resolve().parents[1])))
from fixture import request
arms='ABCDEGHIJKMNOPQ'
arms+=arms[::-1]
modes="-"*1+"".join(x+"-" for x in arms)
def suite(ask,mode,schedule):
    plan=['PLJ']+['NXT','PLJ']*len(arms)
    d=request('test','PLJ')
    prefix=d['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
    for j,k in enumerate(plan):
        d['messages'][0]['content']=prefix+f'Return {k} as a decimal integer only.'
        ask(f'pair{j}-{k}',d['messages'],48,strata_prefix=d['strata_prefix'])
