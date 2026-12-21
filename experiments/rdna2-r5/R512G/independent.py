import sys,os,random
def cases():
    rng=random.Random(51207)
    for j in range(12):
        a,b,c,d=rng.sample(range(11,86),4)
        yield 'math',f'Evaluate ({a}*{b}-{c}) % {d} using integer arithmetic. Return only the decimal result.',(a*b-c)%d
        x=rng.sample(range(1,54),9)
        m=j%4+3
        yield 'code',f'What does this Python print? Reply with just the integer.\nx={x}\nprint(sum(v-i for i,v in enumerate(x[::-1]) if (v+i)%{m}!=0))',sum(v-i for i,v in enumerate(x[::-1]) if (v+i)%m!=0)
        x=rng.sample(range(12,100),5)
        y=rng.choice([1,2,3])
        yield 'state',f'A queue initially contains {x} from front to back. Move the front element to the back {y} times, then delete the front and reverse the remaining queue. Return just the second value from the front.',(x[y:]+x[:y])[1:][::-1][1]
def records():
    rng=random.Random(70121)
    rows=[(rng.randrange(1000,10000),rng.randrange(1000,10000),rng.randrange(10,99)) for _ in range(1630)]
    doc='Inventory records. Columns are ID, issued, returned, fee.\n'+''.join(f'K{i:04} | {a} | {b} | {c}\n' for i,(a,b,c) in enumerate(rows))+'End records.\n'
    for j,i in enumerate(rng.sample(range(len(rows)),36)):
        a,b,c=rows[i]
        k,text,answer=[('field',f'What is the returned field of K{i:04}?',b),('diff',f'For K{i:04}, what is the absolute difference between issued and returned?',abs(a-b)),('sum',f'Add the fee of K{i:04} to the fee of K{(i+731)%len(rows):04}.',c+rows[(i+731)%len(rows)][2])][j%3]
        yield k,doc,text+' Output only the decimal integer.',answer
def suite(ask,mode,schedule):
    for j,(k,q,value) in enumerate(cases()):
        ask(f'{j:03}-{k}',[dict(role='user',content=q)],192)
    for j,(k,doc,q,value) in enumerate(records(),36):
        ask(f'{j:03}-{k}',[dict(role='user',content=doc+q)],192,strata_prefix=dict(message=0,chars=len(doc)))
