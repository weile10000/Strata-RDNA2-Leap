// rdna_df_skel.cuh - minimal RDNA2 wave32 resident-program skeleton for rdna_side_dfprog.cuh (STRATA_SIDE & 64).
// Extracted from Stickman803/Strata rdna_prog.cuh (MIT) without GDN layer code.
// Include after rdna_side.cuh.
#pragma once

namespace strata::kernels::side::lp {

constexpr int NG = 40;
struct Ctl { u32 next, done, pad[14]; };

__device__ __forceinline__ unsigned long long sld2(const void* p) {
    unsigned long long v;
    asm volatile("s_load_dwordx2 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
__device__ __forceinline__ u32 sld1(const void* p) {
    u32 v;
    asm volatile("s_load_dword %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
__device__ __forceinline__ void inv() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
// LDS-only group barrier: outstanding vector loads stay in flight
__device__ __forceinline__ void lbar() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
// the group's stores are in L2
__device__ __forceinline__ void sbar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }

template <int B> __device__ __forceinline__ float dx(float v) {   // the value of lane ^ B
    if constexpr (B == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + B, 0xf, 0xf, false));
}

template <int B, int N> __device__ __forceinline__ void lev(float* v, bool o) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) {
        const float a = v[i], b = v[i + B];
        v[i] = (o ? b : a) + dx<B>(o ? a : b);
    }
}
template <int N> __device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (N > 1) lev<1, N>(v, (lane & 1) != 0);
    if constexpr (N > 2) lev<2, N>(v, (lane & 2) != 0);
    if constexpr (N > 4) lev<4, N>(v, (lane & 4) != 0);
    if constexpr (N > 8) lev<8, N>(v, (lane & 8) != 0);
    if constexpr (N > 16) lev<16, N>(v, (lane & 16) != 0);
    float r = v[0];
    if constexpr (N <= 1) r += dx<1>(r);
    if constexpr (N <= 2) r += dx<2>(r);
    if constexpr (N <= 4) r += dx<4>(r);
    if constexpr (N <= 8) r += dx<8>(r);
    if constexpr (N <= 16) r += dx<16>(r);
    return r;
}

__device__ __forceinline__ unsigned long long rtc() {
    unsigned long long v;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory");
    return v;
}

struct Cx {
    unsigned long long t0;
    Ctl* ctl;
    u32* err;
    int* sd;
    int tid, lane, wave, q, Jq;
    bool open;
    int steal;
};

}  // namespace strata::kernels::side::lp
