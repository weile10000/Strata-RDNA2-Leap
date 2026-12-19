import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from pathlib import Path

import os, re, json, time, subprocess, socket, urllib.request, sys
P=Path(os.environ['R5_PROFILE'])
PY=os.environ['R5_PYTHON']
CLI=os.environ['R5_CLI']
D=Path(os.environ['R511_OUT'])/time.strftime('serve-%Y%m%d-%H%M%S')
D.mkdir()
def engine():
    return any(x in subprocess.check_output(['tasklist','/NH']).lower() for x in (b'strata.exe',b'r52.exe',b'r52fast.exe',b'r53.exe',b'r55.exe',b'r55b.exe',b'xc2_boot.exe',b'xc2.exe',b'r57.exe',b'r57d.exe',b'r57e.exe',b'r58.exe',b'r58f.exe',b'r59a.exe',b'r59b.exe',b'r59c.exe',b'r59d.exe',b'r511.exe',b'r511a.exe',b'r511w.exe',b'r512.exe'))
def arm(i,m):
    if engine():sys.exit('another engine')
    p=json.loads(P.read_text(encoding='utf-8-sig'))
    mode=sys.argv[1].split(',')[i]
    if mode in 'WRP' and i:raise ValueError('Run diagnostic arms separately to avoid replacing logits')
    assert mode in ['A','B','C','O','W','R','P']
    p['exe']='F:/strata-r5-lp-build/'+('r511a' if mode=='A' else 'r511')+'.exe'
    p['env'].update(STRATA_R57_KEEP='2',STRATA_R511_GDN=dict(B='all',C='later').get(mode,'off'))
    from meter511 import Meter,threading
    meter=Meter()
    import psutil
    time.sleep(3)
    assert psutil.virtual_memory().available>48*2**30
    assert 0<meter.read()[0]<3800
    assert p['args'][p['args'].index('--vram-reserve-mib')+1]=='1536'
    assert p['args'][p['args'].index('--expert-cache')+1]=='auto'
    p['args']+=['--conversation-cache-mib','18432']
    if mode in 'WRP':
        ordered=os.environ.get('R512_ORDER')=='1'
        p['exe']='F:/strata-r5-lp-build/'+('r512.exe' if ordered else 'r511w.exe')
        schedule=''.join('0'+c for c in 'X0BC12468abdfhhfdba86421CB0X')
        p['env'].update(R511_TEST=schedule,STRATA_RT='0',STRATA_RT_CHECK='1',STRATA_DUMP_FIRST_LOGITS=str(D/'logit'))
        if mode=='R':p['env']['STRATA_RT']='1'
        if mode=='P':
            from paired import plan
            schedule=''.join(m for m,k in plan)
            p['env']['R511_TEST']=schedule
            del p['env']['STRATA_DUMP_FIRST_LOGITS']
            if ordered:p['env']['STRATA_RT']='1'
            else:del p['env']['STRATA_RT_CHECK']
        p['args'][p['args'].index('auto')]='3500'
    p['env']['PYTHONDONTWRITEBYTECODE']='1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    tag=f'{i}-{m}'
    p.update(port=port,log=str(D/(tag+'.log')))

    cfg=D/(tag+'.json')
    cfg.write_text(json.dumps(p),encoding='utf8')
    def http(path,body=None):
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/'+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=480 if body else 3) as res:return json.load(res)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('STRATA_')}
    env['STRATA_DF2_ALLOW_HIP']='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PATH']=os.pathsep.join(p['lib_dirs']+[env['PATH']])
    if engine():sys.exit('another engine')
    with (D/(tag+'.console')).open('wb') as f:
        proc=subprocess.Popen([PY,CLI,'serve','--profile',str(cfg),'--port',str(port)],cwd=D,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            monitor=threading.Thread(target=meter.run,args=(proc,D/(tag+'.csv')),daemon=True)
            monitor.start()
            for _ in range(180):
                if proc.poll() is not None:raise RuntimeError('server exited')
                try:
                    if p['model_name'] in str(http('models')):break
                except OSError:pass
                time.sleep(1)
            else:raise RuntimeError('startup')
            logtext=Path(p['log']).read_text(errors='replace')
            if '--draft-model' not in logtext or '--draft-conf 0.35' not in logtext:raise RuntimeError('missing DFlash2')
            def ask(case,msgs,n=512,**opts):
                body=dict(model=p['model_name'],messages=msgs,max_tokens=n,temperature=0,reasoning_effort='none',**opts)
                import gzip
                with gzip.open(D/f'{tag}-{case}.req.gz','wt',encoding='utf8') as fw:json.dump(body,fw,ensure_ascii=False)
                ts=time.time();start=time.perf_counter()
                try:r=http('chat/completions',body)
                except urllib.error.HTTPError as e:
                    (D/f'{tag}-{case}.err').write_bytes(e.read());raise
                r.update(wall=time.perf_counter()-start,ts=ts)
                (D/f'{tag}-{case}.json').write_text(json.dumps(r,ensure_ascii=False),encoding='utf8')
                msg=r['choices'][0]['message'];t=r['timings']
                print(tag,case,round(r['wall'],2),t['cache_n'],t['prompt_n'],r['choices'][0]['finish_reason'],str(msg)[:80],flush=True)
                log=Path(p['log']).read_text(errors='replace')
                if re.search(r'\b[1-9]\d* bad\b|watchdog triggered|non-finite|\bNaN\b|out of memory|hipError',log,re.I):raise RuntimeError('check log')
                return msg
            import gzip
            if mode=="P":from paired import suite
            else:from suite import suite
            suite(ask,mode,schedule if mode in "WRP" else "")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            for _ in range(20):
                if not engine():break
                time.sleep(1)
    monitor.join(5)
    s=Path(p['log']).read_text(errors='replace')
    assert all(k in s for k in ['NG=60,','large pages (2097152 B)','DFlash2 drafter round runs as one resident program','WDDM 1.3s watchdog','--expert-cache '+p['args'][p['args'].index('--expert-cache')+1],'--draft-conf 0.35'])
for i in range(len(sys.argv[1].split(","))):arm(i,1536)
