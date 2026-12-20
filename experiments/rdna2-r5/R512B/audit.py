"""Compare responses and complete NXT timed traces, ignoring a partial tail."""
from pathlib import Path
from collections import Counter
import sys,json,re,gzip,statistics
d=Path(sys.argv[1])
allrows=[]
for i in range(3):
    log=(d/f'{i}-1536.log').read_text(errors='replace')
    assert all(x in log for x in ('--draft-conf 0.35','NG=60,','large pages (2097152 B)','32768 of 262144','WDDM 1.3s watchdog','--expert-cache auto','DFlash2 drafter round runs as one resident program'))
    assert not re.search(r'\b[1-9]\d* bad\b|watchdog triggered|non-finite|prog2 error|hipError',log,re.I)
    rows=sorted(d.glob(f'{i}-1536-pair*.json'),key=lambda p:int(p.stem.split('pair')[1].split('-')[0]))
    trace=(d/f'trace{i}').read_text().split('# request')[1:]
    print(i,len(rows),re.findall(r'pre-filled (\d+) of',log),len(trace))
    answers=[];plans=[];times=[];counts=Counter()
    for j,path in enumerate(rows):
        key=path.stem.split('-')[-1]
        if i:assert gzip.open(path.with_suffix('.req.gz')).read()==gzip.open((d/('0'+path.name[1:])).with_suffix('.req.gz')).read()
        row=json.loads(path.read_text('utf8'))
        ans=row['choices'][0]['message']['content']
        answers.append(ans)
        if key=='NXT':
            times.append(row['wall'])
            if j+1<len(trace):
                seq=tuple(tuple(map(int,l.split()[1:5])) for l in trace[j].splitlines() if l.startswith('R '))
                if sum(x[2]+1 for x in seq)==127:plans.append(seq)
        if key in ('SHJ','PLJ'):counts[key,len(ans),ans=='8',ans=='40']+=1
    print(counts, 'NXT',len(times),'unique',len({a for a,p in zip(answers,rows) if p.stem.endswith('-NXT')}),'median',statistics.median(times),'plans',len(plans),len(set(plans)),Counter((len(s),sum(x[3] for x in s)) for s in plans))
    if i:print('different from arm 0',[j for j,(a,b) in enumerate(zip(allrows[0],answers)) if a!=b])
    allrows.append(answers)
    assert len(rows)==145
