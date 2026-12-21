import sys,os
def plan():
    return [('warm',0)]+[(k,w) for k in ('NXT','sequence','code') for w in (8,1,2,3,4,5,6,7,8)]
def suite(ask,mode,schedule):
    sys.path.insert(0,os.environ['R5_EXPERIMENTS'])
    from fixture import request
    d=request('test','PLJ')
    prefix=d['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
    for j,(k,w) in enumerate(plan()):
        if k in ('warm','NXT'):
            text=prefix+'Return '+('PLJ' if not w else 'NXT')+' as a decimal integer only.'
            opts=dict(strata_prefix=d['strata_prefix'])
        else:
            text={'sequence':'List the positive multiples of 7 from 7 to 280, inclusive. Use a comma and space between values. Output only the list.','code':'Write a Python function named merge_ranges(intervals) to merge overlapping closed integer intervals. Include three assert examples. Return only Python.'}[k]
            opts={}
        ask(f'{j:03}-{k}',[dict(role='user',content=text)],192 if w else 16,**opts)
        if w:
            ask(f'gap{j}',[dict(role='user',content=prefix+'Return PLJ as a decimal integer only.')],16,strata_prefix=d['strata_prefix'])
def caps():
    return '0'+''.join(str(w)+'0' for _,w in plan()[1:])
