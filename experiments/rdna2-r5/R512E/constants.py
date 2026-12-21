import os,sys
if 'R5_EXPERIMENTS' in os.environ:sys.path.insert(0,os.environ['R5_EXPERIMENTS'])

keys=dict(PLJ=40,SHJ=8,NP=32,RXJ=5,PRJ=256,LN=24,LC=32,PFW=2,P_STOP=26,STALE=65536,ZW=9224,NXT=9225)
def suite(ask,mode,schedule):
 from fixture import request
 d=request('test','PLJ')
 stable=d['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
 plan=['PLJ','NXT','SHJ','PLJ','NXT','SHJ']
 for seq in (list(keys),list(keys)[::-1]):
    for k in seq:
        if k!='PLJ':plan.extend(['PLJ',k])
 plan+=['PLJ']
 for j,k in enumerate(plan):
    d['messages'][0]['content']=stable+f'Return {k} as a decimal integer only.'
    ask(f'{j:03}-{k}',d['messages'],128,strata_prefix=d['strata_prefix'])
 for label,n,seed in [('V',300,2741),('W',900,5723)]:
    text,tests=fixture(label,n,seed)
    for k in tests:
        j+=1
        ask(f'{j:03}-{k}',[dict(role='user',content=text+f'Return {k} as a decimal integer only.')],64,strata_prefix={'message':0,'chars':len(text)})
def fixture(label,n,seed):
 import random
 rng=random.Random(seed)
 table={f'{label}{i:04}':rng.randrange(100,10000) for i in range(n)}
 text='Read this source file.\n'+''.join(f'constexpr int {k} = {v};\n' for k,v in table.items())+'End of source.\n'
 return text,{k:table[k] for k in rng.sample(list(table),12)}
