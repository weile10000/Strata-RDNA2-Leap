from pathlib import Path
import difflib,re
b=Path('F:/strata-r5-lp-build')
root=Path('E:/Strata/leap-r5/engine/src')
for n in ['r511a','r511']:
 patch=''
 def save(k,name,s):
    global patch
    src=(root/k).read_text('utf8')
    if n=='r511a':s=src
    patch+=''.join(difflib.unified_diff(src.splitlines(True),s.splitlines(True),'a/engine/src/'+k,'b/engine/src/'+k))
    p=b/(n+name)
    if not p.exists() or p.read_bytes()!=s.encode():p.write_bytes(s.encode())
 k='core/verify.cpp'
 s=(root/k).read_text('utf8').replace('namespace strata::core {','namespace strata::core {\nthread_local bool short_gdn_fp32 = false;',1)
 s=s.replace('mapped(T * strata::kernels::kStepCount * 4','mapped((T * strata::kernels::kStepCount + 4) * 4').replace('step_ = b.take<int32_t>(T * strata::kernels::kStepCount);','step_ = b.take<int32_t>(T * strata::kernels::kStepCount + 4);')
 s=s.replace('m_step_, (int64_t) T * kStepCount,','m_step_, (int64_t) T * kStepCount + 4,')
 for key,val in [('pos0 + t','short_gdn_fp32'),('pos[t]','false')]:
    a='        qsa_step_fill(h_step_ + t * kStepCount, '+key+', s);'
    assert s.count(a)==1
    s=s.replace(a,a+'''
        // Append one aligned flag vector to the existing graph input copy.
        if (!t) {
            int32_t* tail = h_step_ + ''' + ("T" if val!="false" else "S") + ''' * kStepCount;
            tail[0] = '''+val+''';
            tail[1] = tail[2] = tail[3] = 0;
        }''')
 save(k,'_verify.cpp',s)
 k='program/generate.cpp'
 s='namespace strata::core { extern thread_local bool short_gdn_fp32; }\n'+(root/k).read_text('utf8')
 a='                    int T = (int) std::min<int64_t>(S, b - q);'
 assert s.count(a)==1
 s=s.replace(a,a+'''
                    static const int precision = [] {
                        const char* v = std::getenv("STRATA_R511_GDN");
                        return v && !std::strcmp(v, "all") ? 1 : v && !std::strcmp(v, "later") ? 2 : 0;
                    }();
''')
 a='                    if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {'
 assert s.count(a)==1
 s=s.replace(a,'''                    const bool ok_short = [&] {
                        bool& flag = strata::core::short_gdn_fp32;
                        struct Restore { bool& dst; bool old; ~Restore() { dst = old; } } restore{flag, flag};
                        flag = precision == 1 || (precision == 2 && q > a);
                        return ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e);
                    }();
                    if (!ok_short || drive.d.failed) {''')
 save(k,'_generate.cpp',s)
 k='kernels/cuda/rdna_prog2.cuh'
 s=(root/k).read_text('utf8')
 i=s.index('#pragma unroll\n    for (int k = 0; k < 8; ++k) hf[k]')
 j=s.index('    const uint16_t* wr',i)
 s=s[:i]+'''    const bool precise = run.T && sld4(run.step + 4 * T).x;
    if (!precise) {
'''+s[i:j]+'    }\n'+s[j:]
 i=s.index('#pragma unroll\n        for (int k = 0; k < 8; ++k) { const u32 w[4] = {hf[k]')
 j=s.index('#pragma unroll',s.index('s[8 * k + 2 * i + 1]',i))
 s=s[:i]+'''        if (precise) {
#pragma unroll
            for (int r = 0; r < RP; ++r) s[r] = ld<float>(sp, so + r * HVN * S * 4);
        } else {
'''+s[i:j]+'        }\n'+s[j:]
 save(k,'.cuh',s)
 if patch:assert Path('candidate.patch').read_text('utf8')==patch
 cu=(root/'kernels/cuda/rdna_mmvq.cu').read_text('utf8').replace('"rdna_prog2.cuh"','"'+n+'.cuh"')
 if not (b/(n+'.cu')).exists() or (b/(n+'.cu')).read_bytes()!=cu.encode(): (b/(n+'.cu')).write_bytes(cu.encode())
 t=(b/'r59d.ninja').read_text('utf8').replace('r59d',n).replace('r57_generate',n+'_generate').replace('strata_engine.lib',n+'_engine.lib').replace('verify.cpp.obj',n+'_verify.cpp.obj').replace(' E$:/Strata/leap-ng/engine/src/core/verify.cpp ',' '+n+'_verify.cpp ')
 blocks=t.split('\n\n')
 for i,x in enumerate(blocks):
    if any(' '+n+y+' ||' in x for y in ['.cu','_generate.cpp','_verify.cpp']):
        blocks[i]=x.replace('-IF:/strata-r5-lp-build/r57inc','-IE:/Strata/leap-r5/engine/src/kernels/cuda').replace('leap-ng','leap-r5').replace('FLAGS = --rocm','FLAGS = -Rpass-analysis=kernel-resource-usage --rocm')
 (b/(n+'.ninja')).write_text('\n\n'.join(blocks))
