from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from profile510 import load,np
d=Path('serve-20261219-194620')
x=load(d)
q=load(Path('serve-20261219-194308'))[3]
for i in [3,5,7,9,11,13,15,17,19,21]:
 a=x[i];b=x[3]
 print(i,'vs V',np.count_nonzero(a!=b),'vs C',np.count_nonzero(a!=q),'first8',np.count_nonzero(a[:,:8]!=b[:,:8]))
 assert np.array_equal(a,b if i in [3,7,17,21] else q)
s=(d/'0-1536.log').read_text(errors='replace')
import re
for i in (11,13):
 z=re.findall(r'P510 request='+str(i)+r' q=(\d+) precise=(\d+)',s)
 print(i,z)
 assert z==[('60327','0'),('60335','1'),('60338','0')]
 assert ('R510 V request=%d pos=60335 T=3'%i) in s
