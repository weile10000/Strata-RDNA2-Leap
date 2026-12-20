import ctypes as c,psutil,time,threading,csv
from ctypes import wintypes as w
p=c.WinDLL('pdh')
class Value(c.Structure):
    _fields_=[('status',w.DWORD),('val',c.c_longlong)]
class Row(c.Structure):
    _fields_=[('key',w.LPWSTR),('value',Value)]
class Meter:
 def __init__(self):
    self.h=c.c_void_p();assert not p.PdhOpenQueryW(None,0,c.byref(self.h))
    self.cs=[]
    for path in [r'\GPU Adapter Memory(*)\Dedicated Usage',r'\GPU Adapter Memory(*)\Shared Usage']:
        ctr=c.c_void_p();assert not p.PdhAddEnglishCounterW(self.h,path,0,c.byref(ctr));self.cs.append(ctr)
 def read(self):
    assert not p.PdhCollectQueryData(self.h)
    def count(h):
        n=w.DWORD();size=w.DWORD()
        p.PdhGetFormattedCounterArrayW(h,0x400,c.byref(size),c.byref(n),None)
        buf=c.create_string_buffer(size.value)
        if p.PdhGetFormattedCounterArrayW(h,0x400,c.byref(size),c.byref(n),buf):return -1
        rows=c.cast(buf,c.POINTER(Row))
        return sum(rows[i].value.val for i in range(n.value) if rows[i].value.status<=1)//1048576
    return [count(h) for h in self.cs]
 def run(self,proc,path):
    with path.open('w',newline='',buffering=1) as f:
        wr=csv.writer(f);wr.writerow(['ts','gpuDedicatedMiB','gpuSharedMiB','availableMiB','rssMiB','privateMiB'])
        while proc.poll() is None:
            try:
                m=next((x.memory_info() for x in psutil.Process(proc.pid).children(recursive=True) if x.name().lower() in ('strata.exe','r57.exe','r57d.exe','r57e.exe','r58.exe','r58f.exe','r59a.exe','r59b.exe','r59c.exe','r59d.exe','r510a.exe','r510b.exe','r510c.exe','r510d.exe','r510e.exe','r511.exe','r511a.exe','r512a.exe','r512b.exe','r512t.exe','r512r.exe','r511w.exe')),None)
                wr.writerow([round(time.time(),3),*self.read(),psutil.virtual_memory().available//1048576,m.rss//1048576 if m else 0,m.private//1048576 if m else 0])
            except psutil.Error:pass
            time.sleep(1)
    p.PdhCloseQuery(self.h)
if __name__=='__main__':print(Meter().read())
