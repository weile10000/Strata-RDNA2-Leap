import sys,os,random
def cases(load=False):
    src=''
    if load:
        sys.path.insert(0,os.environ['R5_EXPERIMENTS'])
        from fixture import request
        src=request('test','PLJ')['messages'][0]['content'].removesuffix('Return PLJ as a decimal integer only.')
    yield '0','warm',src,'Return PLJ as a decimal integer only.',40
    for w in range(1,9):
        for c in ([str(w),chr(96+w)] if w%2 else [chr(96+w),str(w)]):
            for k,v in [('SHJ',8),('P_STOP',26),('NXT',9225),('ZW',9224),('PLJ',40)]:
                yield c,k,src,f'Return {k} as a decimal integer only.',v
    rng=random.Random(512006)
    rows=[(rng.randrange(1000,10000),rng.randrange(1000,10000),rng.randrange(10,99)) for _ in range(1500)]
    doc='Inventory records. Columns are ID, issued, returned, fee.\n'+''.join(f'K{i:04} | {a} | {b} | {c}\n' for i,(a,b,c) in enumerate(rows))+'End records.\n'
    yield '0','warm',doc,'Return the fee for K0000 as digits only.',rows[0][2]
    tests=[]
    for j,i in enumerate(rng.sample(range(len(rows)),36)):
        a,b,c=rows[i]
        k,text,answer=[('field',f'What is the returned field of K{i:04}?',b),('diff',f'For K{i:04}, what is the absolute difference between issued and returned?',abs(a-b)),('sum',f'Add the fee of K{i:04} to the fee of K{(i+731)%1500:04}.',c+rows[(i+731)%1500][2])][j%3]
        tests.append((k,doc,text+' Output only the decimal integer.',answer))
    for c in '8h4d':
        for test in tests:yield (c,*test)
def suite(ask,mode,schedule):
    for j,(c,k,doc,text,answer) in enumerate(cases(True)):
        ask(f'{j:03}-{k}',[dict(role='user',content=doc+text)],128 if k=='NXT' else 48,strata_prefix=dict(message=0,chars=len(doc)))
