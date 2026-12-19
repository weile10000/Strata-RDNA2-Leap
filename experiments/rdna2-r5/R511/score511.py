import os,json,re,sys,csv,statistics as st,gzip
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from suite import request
from grade511 import score,strip
def get(f):return json.loads(f.read_text('utf8'))
def grade(d,tag):
    cfg=get(d/(tag+'.json'))
    s=(d/(tag+'.log')).read_text(errors='replace')
    assert all(k in s for k in ['NG=60,','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--draft-conf 0.35','--vram-reserve-mib 1536','--spec 6','--kv int8','--kv-resident 32768'])
    assert not re.search(r'watchdog triggered|non-finite|\b[1-9]\d* bad\b|hipError|out of memory',s,re.I)
    peak=max(int(r[1]) for r in list(csv.reader(open(d/(tag+'.csv'))))[1:])
    print(d,tag,Path(cfg['exe']).stem,cfg['env']['STRATA_R511_GDN'],'slots',re.search(r'expert cache (\d+) slots',s)[1],'peak',peak,'margin',16368-peak)
    def result(k):return get(d/(tag+'-'+k+'.json'))
    def msg(k):return result(k)['choices'][0]['message']
    def text(k):return msg(k)['content']
    seq=cfg['env'].get('R511_TEST','')
    if seq and not (d/'logit.0').exists():
        raise ValueError('Use pairs.py for P')
    if seq:
        def ref(name,i):return np.fromfile(Path(os.environ['R510_OUT'])/('serve-20261219-'+name)/'dump0'/f'logit.{i}','<f4')
        refs={'batch':ref('194000',1),'V':ref('194000',3),'FP':ref('194308',3)}
        seen={}
        for j,m in enumerate(seq):
            z=np.fromfile(d/f'logit.{j}','<f4')
            assert z.size==248320 and np.isfinite(z).all()
            k='old'+str(j)
            assert result(k)['timings']['cache_n']==(60327 if j else 0)
            if j%2:
                print(j,m,text(k),round(float(z[23]-z[20]),6),[t for t,v in refs.items() if np.array_equal(v,z)],'repeat',np.count_nonzero(z!=seen.setdefault(m,z)))
        return
    old=['old'+str(i) for i in range(8)]
    new=['new%d%d'%(i,j) for i in range(2) for j in range(8)]
    for j,k in enumerate(old):
        assert json.load(gzip.open(d/(tag+'-'+k+'.req.gz')))==request(cfg['model_name'],'SHJ' if j%2 else 'PLJ')
    print('old',[(text(k),result(k)['timings']['cache_n']) for k in old])
    print('new correct',sum(text(k)==v for k,v in zip(new,['37','19','71','29','29','71','19','37']*2)))
    print('median old 60327',st.median(result(k)['wall'] for k in old if result(k)['timings']['cache_n']==60327))
    print('prefill',[(k,result(k)['timings']['prompt_ms']) for k in ['speed1','old0','new00','new10','source']])
    print('tool',len(msg('tool').get('tool_calls',[])),text('source'),text('resume'),result('resume')['timings']['cache_n'])
    for k in ['qjson','qcode','qsql','qzh']:
        print(k,score(k,text(k)),'fence',text(k)!=strip(text(k)))
for arg in sys.argv[1:]:
    d,i=arg.rsplit('/',1)
    grade(Path(d),i+'-1536')
