import ast,sqlite3,json,re,random,sys,subprocess
from pathlib import Path
def strip(s):
    f=re.fullmatch(r'\s*\x60{3}\w*\s*\n(.*?)\n\s*\x60{3}\s*',s,re.S)
    return f[1] if f else s
def sql(q):
    if not re.match('(?is)^\\s*select\\b',q):return False
    db=sqlite3.connect(':memory:')
    try:
        db.execute('create table events(team text,ok integer)')
        db.execute("insert into events values('x',1),('z',0),('a',0),('a',1),('y',0),('y',0),('y',1),('m',1),('m',1)")
        db.execute('pragma query_only=on')
        db.set_progress_handler(lambda:1,20000)
        db.set_authorizer(lambda code,a,b,c,d: sqlite3.SQLITE_OK if code in (sqlite3.SQLITE_READ,sqlite3.SQLITE_SELECT) or (code==sqlite3.SQLITE_FUNCTION and b in ('sum','count','coalesce','ifnull','iif','total')) else sqlite3.SQLITE_DENY)
        return db.execute(q).fetchall()==[('y',3,2),('a',2,1),('z',1,1),('m',2,0),('x',1,0)]
    finally:db.close()
def code(s):
    tree=ast.parse(s)
    # Only evaluate a small, checked subset in the isolated worker.
    funcs={'test_merge_ranges','sorted','max','min','list','tuple','len','range','enumerate','merge_ranges','reversed','ValueError','isinstance','int','bool','set','iter'}
    methods={'append','copy','sort','extend','pop'}
    allowed='Module FunctionDef arguments arg Return If For Assign AugAssign AnnAssign Subscript Load Store Expr Constant Compare Not Eq NotEq Gt GtE Lt LtE In Is IsNot BoolOp And Or BinOp Add Sub UnaryOp USub Attribute Call keyword Tuple List Name Lambda Assert Slice IfExp ListComp GeneratorExp comprehension Continue Break Pass Raise JoinedStr FormattedValue Try ExceptHandler'.split()
    for n in ast.walk(tree):
        if type(n).__name__ not in allowed:raise ValueError(type(n).__name__)
        if isinstance(n,ast.Name) and n.id.startswith('__') and n.id!='__name__':raise ValueError('name')
        if isinstance(n,ast.Attribute) and n.attr not in methods:raise ValueError('attr '+n.attr)
        if isinstance(n,ast.Call) and not (isinstance(n.func,ast.Attribute) or isinstance(n.func,ast.Name) and n.func.id in funcs|{'print'}):raise ValueError('call')
        if isinstance(n,ast.FunctionDef) and (n.name not in ('merge_ranges','test_merge_ranges') or n.decorator_list):raise ValueError('function')
    scope={'print':lambda *a:None,'__builtins__':{k:getattr(__import__('builtins'),k) for k in funcs-{'merge_ranges','test_merge_ranges'}},'__name__':'__main__'}
    func,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='merge_ranges']
    exec(compile(ast.Module(body=[func],type_ignores=[]),'<checked>','exec'),scope)
    count=sum(isinstance(n,ast.Assert) for n in ast.walk(tree))
    rng=random.Random(56)
    for i in range(201):
        v=[(a:=rng.randint(-30,30),a+rng.randint(1,10)) for _ in range(i%21)]
        cells=sorted(set(j for l,r in v for j in range(l,r)))
        expected=[]
        for j in cells:
            if expected and expected[-1][1]==j:expected[-1]=(expected[-1][0],j+1)
            else:expected.append((j,j+1))
        old=v.copy()
        if scope['merge_ranges'](v)!=expected or old!=v:return 'failed'
    try:exec(compile(tree,'<checked>','exec'),scope)
    except AssertionError:return 'function pass; bad assertion'
    return 'pass' if count>=5 else 'tests<5'
def score(k,s):
    t=strip(s)
    try:
        if k.endswith('sql'):return 'pass' if sql(t) else 'failed'
        if k.endswith('code'):return subprocess.run([sys.executable,'-X','utf8',__file__,'worker'],input=t.encode(),stdout=subprocess.PIPE,timeout=3).stdout.decode().strip() or 'worker error'
        if k.endswith('json'):return 'pass' if json.loads(t)==dict(errors=['B','A','B'],last=dict(A='FAIL',B='OK',C='OK'),attempts=6) else 'failed'
        if k.endswith('zh'):return 'terms' if all(x in s.upper() for x in ('BEGIN','COMMIT','ROLLBACK','SAVEPOINT')) else 'missing'
    except Exception as e:return str(e)[:60]
if __name__=='__main__' and sys.argv[-1]=='worker':
    try:print(code(sys.stdin.buffer.read().decode()))
    except Exception as e:print(type(e).__name__,str(e)[:65])
