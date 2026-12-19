"""Windows-only replay of a separately built R5.10 diagnostic executable."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import request
import os, re, json, time, subprocess, socket, urllib.request
P=Path(os.environ["R5_PROFILE"]).resolve(strict=True)
PY=str(Path(os.environ["R5_PYTHON"]).resolve(strict=True))
CLI=str(Path(os.environ["R5_CLI"]).resolve(strict=True))
exe=Path(os.environ["R5_BUILD"]).resolve(strict=True)/(os.environ["EXE"]+".exe")
if not exe.is_file() or exe.stem not in {"r510"+x for x in "abcde"}:
    raise RuntimeError("Expected r510a.exe through r510e.exe")
D=Path(__file__).resolve().parent/time.strftime("serve-%Y%m%d-%H%M%S")
D.mkdir()
def engine():
    return any(x in subprocess.check_output(['tasklist','/NH']).lower() for x in (b'strata.exe',b'r52.exe',b'r52fast.exe',b'r53.exe',b'r55.exe',b'r55b.exe',b'xc2.exe',b'r57.exe',b'r57d.exe',b'r57e.exe',b'r58.exe',b'r58f.exe',b'r59a.exe',b'r59b.exe',b'r59c.exe',b'r59d.exe',b'r510a.exe',b'r510b.exe',b'r510c.exe',b'r510d.exe',b'r510e.exe'))
def arm(i,m):
    if engine():sys.exit('another engine')
    p=json.loads(P.read_text(encoding='utf-8-sig'))
    route=os.environ["ROUTE"]
    dump=D/"dump0"
    dump.mkdir()
    p["exe"]=str(exe)
    p["env"].update(STRATA_DUMP_TOKENS_DIR=str(dump),STRATA_DUMP_FIRST_LOGITS=str(dump/"logit"),
                    STRATA_RT="0",STRATA_R57_KEEP="2",STRATA_R510=route,
                    STRATA_R510_TAP=str(dump),STRATA_SPEC_TRACE=str(dump/"trace"))
    for key,val in json.loads(os.environ.get('EXTRA','{}')).items():
        assert key.startswith('STRATA_')
        p['env'][key]=str(val)
    from meter import Meter,threading
    meter=Meter()
    if meter.read()[0]>2800:raise RuntimeError('check GPU availability')
    p['args'][p['args'].index('--vram-reserve-mib')+1]=str(m)
    assert p['args'][p['args'].index('--expert-cache')+1]=='auto'
    p["args"][p["args"].index("auto")]="3500"
    p["args"]+=["--conversation-cache-mib","18432"]
    p['env']['PYTHONDONTWRITEBYTECODE']='1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    tag=f'{i}-{m}'
    p.update(port=port,log=str(D/(tag+'.log')))
    p['env']['STRATA_RT_CHECK']='1'
    cfg=D/(tag+'.json')
    cfg.write_text(json.dumps(p),encoding='utf8')
    def http(path,body=None):
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/'+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=480 if body else 3) as res:return json.load(res)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('STRATA_')}
    env['STRATA_DF2_ALLOW_HIP']='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PATH']=os.pathsep.join(p['lib_dirs']+[env['PATH']])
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
            for j in range(len(route)):
                body=request(p["model_name"],"SHJ" if j%2 else "PLJ")
                case="step"+str(j)
                ask(case,body["messages"],body["max_tokens"],strata_prefix=body["strata_prefix"])
                for f in dump.glob("*.txt"):
                    f.rename(dump/(case+"-"+f.stem+".ids"))
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            for _ in range(20):
                if not engine():break
                time.sleep(1)
    monitor.join(5)
    s=Path(p["log"]).read_text(errors="replace")
    assert all(k in s for k in ["NG=60,", "large pages (2097152 B)", "DFlash2 drafter round runs as one resident program", "WDDM 1.3s watchdog", "expert cache 4097 slots", "--draft-conf 0.35"])
arm(0,1536)
