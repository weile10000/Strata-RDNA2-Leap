from suite import request
import json,gzip
symbols='SHJ NP RXJ PRJ LN LC PFW P_STOP STALE ZW NXT'.split()
plan=[('0','PLJ')]
for m in '0BCCB0':
    for k in (symbols if len(plan)<67 else symbols[::-1]):
        plan.extend([(m,k),('0','PLJ')])
def suite(ask,mode,schedule):
    for j,(m,k) in enumerate(plan):
        d=request('fixture','PLJ')
        t=d['messages'][0]['content']
        assert t.endswith('Return PLJ as a decimal integer only.')
        d['messages'][0]['content']=t[:-len('Return PLJ as a decimal integer only.')]+f'Return {k} as a decimal integer only.'
        ask(f'pair{j}-{m}-{k}',d['messages'],d['max_tokens'],strata_prefix=d['strata_prefix'])
