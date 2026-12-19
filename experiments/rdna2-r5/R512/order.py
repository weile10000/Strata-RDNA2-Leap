from pathlib import Path
import difflib
b=Path('F:/strata-r5-lp-build')
k='engine/src/kernels/cuda/rdna_prog2.cuh'
def canonical(s):
    a='    if (fr) fetched(run, step + P_FE - P_DN, 2 * fr, tid);'
    assert s.count(a)==1
    s=s.replace(a,a+'''
    // Restore first-occurrence order for the reduction only. RT places fetched
    // experts last in the GU plan. Each active expert owns a disjoint token mask.
    if (fr) {
        u32* leaders = reinterpret_cast<u32*>(lds);
        if (tid < 2) leaders[tid] = 0;
        lbar();
        uint4 item = make_uint4(0, 0, 0, 0);
        int bit = 0;
        if (tid < E) {
            item = ld<uint4>(a.rec, tid * 16);
            bit = __builtin_ctzll(item.z | ((unsigned long long) item.w << 32));
            (void) __hip_atomic_fetch_or(leaders + (bit >> 5), 1u << (bit & 31),
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        lbar();
        if (tid < E) {
            const unsigned long long mask = leaders[0] | ((unsigned long long) leaders[1] << 32);
            lr[__builtin_popcountll(mask & ((1ull << bit) - 1))] = item;
        }
        lbar();
    }''')
    assert s.count('r4 = rfl4(ld<uint4>(a.rec, 0));') == 1
    return s.replace('r4 = rfl4(ld<uint4>(a.rec, 0));','r4 = fr ? rfl4(lr[0]) : rfl4(ld<uint4>(a.rec, 0));').replace('if (tid < 65) lr[tid] =','if (!fr && tid < 65) lr[tid] =')
s=(Path('E:/Strata/leap-r5')/k).read_text('utf8')
Path('order.patch').write_bytes(''.join(difflib.unified_diff(s.splitlines(True),canonical(s).splitlines(True),'a/'+k,'b/'+k)).encode())
(b/'r512.cuh').write_bytes(canonical((b/'r511.cuh').read_text('utf8')).encode())
(b/'r512.cu').write_bytes((b/'r511.cu').read_bytes().replace(b'r511.cuh',b'r512.cuh'))
t=(b/'r511w.ninja').read_text('utf8').replace('r511w.exe','r512.exe').replace('r511_kernels','r512_kernels').replace('r511_mmvq','r512_mmvq').replace(' r511.cu ',' r512.cu ')
(b/'r512.ninja').write_text(t)
