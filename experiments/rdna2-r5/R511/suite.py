import json,gzip,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fixture import request, shared_text
import subprocess
kernel=subprocess.check_output(['git','show','971d8d0a1:engine/src/kernels/cuda/rdna_prog2.cuh'],cwd=Path(__file__).resolve().parent).decode('utf8').replace('\r\n','\n')
def user(s):return dict(role='user',content=s)
tools=[dict(type='function',function=dict(name='read_project',description='Read a local Strata research artifact in full.',parameters=dict(type='object',properties={'asset':dict(type='string',enum=['kernel','transfer'])},required=['asset'])))]
def quality(ask,label):
    qs=[
        ('sql','Write exactly one SQLite SELECT query for table events(team TEXT, ok INTEGER) where ok is 0 or 1. Return team, total event count, failure count for each team including those with zero failures. Sort by failure count descending then team ascending. SQL only, no Markdown.'),
        ('json','Read the log and return exactly a JSON object with keys errors (array of failed IDs, including duplicates, in order), last (object mapping every ID to final status), attempts (integer). No markdown.\nA OK\nB FAIL\nA FAIL\nC OK\nB FAIL\nB OK'),
        ('zh','请用中文给新同事写一份约 500 字的 SQLite 事务说明，必须包含 BEGIN、COMMIT、ROLLBACK、SAVEPOINT，用一个转账例子解释如何在第二次更新失败时避免只扣款。'),
        ('code','Write a complete Python function merge_ranges(items) for half-open nonempty integer intervals. Merge touching and overlapping ranges, return sorted list of tuples, do not mutate input, handle empty input. Include at least five standalone assert tests. Output only Python source, no Markdown.')]
    for k,q in qs:ask(label+k,[user(q)],2048)
def suite(ask,mode,schedule=""):
    for i in range(0 if schedule else 2):
        ask('speed'+str(i),[user(str(i)+' hello'*2500+'\nCount upwards from one in English until stopped.')],64)
    def old(j):
        d=request('fixture','SHJ' if j%2 else 'PLJ')
        assert d['temperature']==0 and d['reasoning_effort']=='none'
        return ask('old'+str(j),d['messages'],d['max_tokens'],strata_prefix=d['strata_prefix'])
    if schedule:
        for j in range(len(schedule)):old(j)
        return
    for j in range(4):old(j)
    if os.getenv('QUICK'):return
    for i,size in enumerate([3200,33000]):
        stable='Read the code.\n'+kernel[:size]+'\nconstexpr int BUF_N=37, BUF_M=19, BUF_K=71, BUF_T=29;\n'+kernel[-size:]+'\nEnd.\n'
        for j,k in enumerate('NMKT'+'TKMN'):
            h=[user(stable+'Return BUF_'+k+' as a decimal integer only.')]
            ask('new%d%d'%(i,j),h,24,**shared_text(h,0,stable))
    h=[user('Call read_project once with asset "kernel". Do not answer from memory.')]
    m=ask('tool',h,128,tools=tools)
    calls=m.get('tool_calls') or []
    if len(calls)==1 and calls[0]['function']['name']=='read_project' and json.loads(calls[0]['function']['arguments'])=={'asset':'kernel'}:
        h+=[m,dict(role='tool',name='read_project',tool_call_id=calls[0]['id'],content=kernel),user('Return PLJ, NP, SHJ and RXJ in a JSON object. No Markdown.')]
        h.append(ask('source',h,128,tools=tools))
        quality(ask,'q')
        ask('resume',h+[user('Return only the integer value of SHJ.')],32,tools=tools)
    else:quality(ask,'q')
    for j in [5,4,7,6]:old(j)
