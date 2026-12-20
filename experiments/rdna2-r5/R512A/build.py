from pathlib import Path
import subprocess
b=Path('F:/strata-r5-lp-build')
src=Path('E:/Strata/leap-r5')
k='engine/src/kernels/cuda/rdna_prog2.cuh'
for path,ext in [(k,'.cuh'),('engine/src/core/verify.cpp','_verify.cpp'),('engine/src/program/generate.cpp','_generate.cpp')]:
 assert (b/('r511a'+ext)).read_text('utf8')==subprocess.check_output(['git','show','fc106643c:'+path],cwd=src).decode().replace('\r\n','\n')
exec(Path('../R512/order.py').read_text().split("s=(Path('E:")[0])
(b/'r512a.cuh').write_bytes(canonical((b/'r511a.cuh').read_text('utf8')).encode())
(b/'r512a.cu').write_bytes((b/'r511a.cu').read_bytes().replace(b'r511a.cuh',b'r512a.cuh'))
t=(b/'r511a.ninja').read_text().replace('r511a.exe','r512a.exe').replace('r511a_kernels','r512a_kernels').replace('r511a_mmvq','r512a_mmvq').replace(' r511a.cu ',' r512a.cu ')
(b/'r512a.ninja').write_text(t)
