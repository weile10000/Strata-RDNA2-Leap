import sys,os,json
sys.path.insert(0,os.environ['R5_EXPERIMENTS'])
from fixture import request
def suite(ask,mode,schedule):
 d=request('test','PLJ')
 prefix=d['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
 j=0
 def run(k,text,n=128,**kw):
    nonlocal j
    msg=ask(f'{j:03}-{k}',[dict(role='user',content=text)] if isinstance(text,str) else text,n,**kw)
    j+=1
    return msg
 def src(k):
    run(k,prefix+f'Return {k} as a decimal integer only.',strata_prefix=d['strata_prefix'])
 src('PLJ')
 for i in range(6):
    src('NXT')
    src('SHJ' if i%2 else 'PLJ')
    if i in (1,4):run('sample','Give a short analogy for recursion.',64,temperature=.7)
 code='Return just the Python expression for reversing a string s using slicing.'
 run('code',code)
 tool=dict(type='function',function=dict(name='square',description='Return square of integer',parameters=dict(type='object',properties=dict(x=dict(type='integer')),required=['x'])))
 hist=[dict(role='user',content='Call square on 37 then report the result as digits only.')]
 m=run('tool',hist,tools=[tool])
 calls=m.get('tool_calls') or []
 if len(calls)==1 and calls[0]['function']['name']=='square' and json.loads(calls[0]['function']['arguments'])=={'x':37}:
    hist.extend([m,dict(role='tool',tool_call_id=calls[0]['id'],content=str(37**2))])
    run('result',hist,tools=[tool])
 src('NXT')
 for _ in range(3):
    run('stream',prefix+'Return NXT as a decimal integer only.',stream=True,strata_prefix=d['strata_prefix'])
 def doc(label,count,seed):
    text=f'Ledger {label}\n'+''.join(f'R{i:05}={(seed*i+4711)%100000:05}\n' for i in range(count))
    def query(i):
        run(label+str(i),text+f'Return the five digits after R{i:05}= only.',32,strata_prefix=dict(message=0,chars=len(text)))
    return query
 a=doc('X',9300,137)
 b=doc('Y',12700,319)
 a(6131)
 b(9731)
 for i in range(2):
    a(6131)
    run('sample','Write a haiku about rain.',48,temperature=.7)
    b(9731)
    run('code',code)
 a(1790)
 b(2441)
