// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/rdna_prog.hpp"
#include "strata/kernels/dflash2.hpp"   // Df2Prog (STRATA_SIDE & 64)
#include <cstddef>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "rdna_side.cuh"
#include "rdna_prog.cuh"
#define LP_FQ 8
#define LP_FO 8
#define LP_FP 8
#define LP_FD 8
#define LP_FH 0
#include "rdna_prog2.cuh"
#include "rdna_side_dfprog.cuh"   // STRATA_SIDE & 64: DFlash2 resident program
#include "rdna_side_dq.cuh"       // STRATA_DQ=1: DFlash2 second resident program (half the time)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_side_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_side_on();
bool rdna_side_on_bit(int bit);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K")) return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC")) return f[0] == '1' ? 2 : 0;
        return 0;
    }();
    if (env == 0) return false;
    return env == 1 ? true : arch_is_rdna3_or_4();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && side::mmvq(type, w, xq, y, n_in, n_out, ncols, stream)) return true;   // STRATA_SIDE & 1
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && side::mmvq(14, w, xq, y, n_in, n_out, ncols, stream)) return true;   // STRATA_SIDE & 1
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_side_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return side::mmvq(type, w, xq, y, n_in, n_out, ncols, stream);
}
bool rdna_side_on() { return side::on(); }
bool rdna_side_on_bit(int bit) { return side::on(bit); }

namespace {
struct DfProgState {
    side::dp::LW lw[side::dp::NL];
    side::dp::Ctl ctl[side::dp::P_COUNT];
    uint32_t err[4];
    side::dp::Seg seg[64];
    uint32_t pfs[side::dp::P_COUNT + 1];
};
struct DqState { side::dq::LW lw[side::dq::NL]; side::dq::Ctl ctl[side::dq::NPH + 4]; uint32_t err[16]; side::dq::Seg seg[96]; side::dq::Pf pfs[side::dq::NPH + 1]; int32_t ns[16]; alignas(4096) long long mtag[2064]; alignas(4096) float ps[512]; float pc[512], fu[512], xd[512], yd[512], md[1536], cd[2560]; alignas(4096) int8_t c8[8 * side::dq::TN]; alignas(4096) int8_t x8[8 * side::dq::N]; int8_t y8[8 * side::dq::N], m8[8 * side::dq::I]; alignas(4096) int8_t q8[8 * side::dq::N]; alignas(4096) float4 qf[128]; alignas(4096) float2 pm[side::dq::NCH * 128]; alignas(4096) uint32_t po[side::dq::NCH * 128 * 64]; };
struct DfHost { DfProgState* d; DqState* q; side::dq::Run r; };
constexpr size_t kDqK8 = (2 * side::dq::KEYS * 128 + 4096) & ~4095, kDqKf = (2 * side::dq::KEYS * 16 + 4096) & ~4095, kDqV16 = (side::dq::KEYS * 512 + 4096) & ~4095;
DqState* dq_alloc(const Df2ProgLayer* w, const void* fc, const float* g_in0, side::dq::Run& r) {
    using namespace side::dq; const size_t own = (sizeof(DqState) + 4095) & ~(size_t) 4095, all = own + NL * (kDqK8 + kDqKf + kDqV16); DqState* d = nullptr; if (cudaMalloc((void**) &d, all) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; } char* c = (char*) d + own;
    DqState* h = new DqState{}; for (int l = 0; l < NL; ++l) { const Df2ProgLayer& s = w[l]; LW& t = h->lw[l]; auto u8 = [](const void* p) { return (const uint8_t*) p; };
        t.kp[0] = u8(s.akp); t.kp[1] = u8(s.mkp); t.q = u8(s.q); t.k = u8(s.k); t.v = u8(s.v); t.o = u8(s.o); t.gate = u8(s.gate); t.up = u8(s.up); t.down = u8(s.down); t.base[0] = s.base_a; t.base[1] = s.base_m; t.g_in = l ? w[l - 1].g_next : g_in0; t.g_post = s.g_post; t.g_next = s.g_next; t.gq = s.gq; t.gk = s.gk; t.kring = s.kring; t.vring = s.vring;
        t.k8 = (int8_t*) c; c += kDqK8; t.kf = (float4*) c; c += kDqKf; t.v16 = (uint32_t*) c; c += kDqV16; }
    r = Run{}; r.pfe = segments(h->lw, (const uint8_t*) fc, h->seg, h->pfs); for (int i = 0; i < 16; ++i) h->ns[i] = i;
    const bool ok = cudaMemset(d, 0, all) == cudaSuccess && cudaMemcpy(d, h, offsetof(DqState, mtag), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset((char*) d + offsetof(DqState, mtag), 0xff, sizeof(h->mtag)) == cudaSuccess; delete h; if (!ok) { cudaFree(d); return nullptr; }
    r.lw = d->lw; r.ctl = d->ctl; r.err = d->err; r.bad = d->err + 4; r.mtag = d->mtag; r.ps = d->ps; r.pc = d->pc; r.fu = d->fu; r.xd = d->xd; r.yd = d->yd; r.md = d->md; r.cd = d->cd; r.c8 = d->c8; r.x8 = d->x8; r.y8 = d->y8; r.m8 = d->m8; r.q8 = d->q8; r.qf = d->qf; r.pm = d->pm; r.po = d->po; r.seg = d->seg; r.pfs = d->pfs; r.nl = NL; r.fc = (const uint8_t*) fc; r.fn = w[NL - 1].xn_next;
    const char* e = std::getenv("STRATA_DQ_LOOK"); const int mb = e ? std::atoi(e) : 48; r.look = (uint32_t) mb * 256u / (NG * PFW); if (mb <= 0) r.seg = nullptr;
    std::fprintf(stderr, "strata side: ... and its second program (STRATA_DQ; %.1f MB of its own, weights read up to %d MB ahead)\n", all / 1048576.0, mb); return d;
}
}  // namespace

bool df2_prog_on() { return side::on(64); }
namespace { struct P2Tail { const void* p = nullptr; size_t n = 0; } g_p2tail; }
void rdna_prog2_tail(const void* p, size_t n) { g_p2tail.p = p; g_p2tail.n = n; }
void* df2_prog_alloc(const Df2ProgLayer* layers, int n_layers, const void* fc, const void* head, size_t head_bytes, const float* g_in0) {
    static_assert(sizeof(Df2ProgLayer) == sizeof(side::dp::LW));
    if (n_layers != side::dp::NL) return nullptr;
    DfProgState* d = nullptr;
    if (cudaMalloc((void**) &d, sizeof(DfProgState)) != cudaSuccess) return nullptr;
    if (cudaMemset(d, 0, sizeof(DfProgState)) != cudaSuccess ||
        cudaMemcpy((char*) d + offsetof(DfProgState, lw), layers, sizeof(side::dp::LW) * side::dp::NL, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    {
        using namespace side::dp;
        DfProgState* h = new DfProgState{};
        int n = 0; uint32_t at = 0, st[P_COUNT + 1];
        for (uint32_t& x : st) x = ~0u;
        auto add = [&](int p, const void* w, size_t b) {
            if (!w || !b) return;
            if (st[p] == ~0u) st[p] = at;
            h->seg[n++] = {(unsigned long long) w, at, (uint32_t) b};
            at += (uint32_t) ((b + 4095) / 4096);
        };
        auto q4 = [](int r, int c) { return (size_t) r * c / 2 + (size_t) r * c / 16; };
        add(P_FC, fc, q4(N, TAPN));
        for (int l = 0; l < NL; ++l) { add(P_KV0 + 2 * l, layers[l].k, q4(NKV * HDM, N)); add(P_KV0 + 2 * l, layers[l].v, q4(NKV * HDM, N)); }
        for (int l = 0; l < NL; ++l) {
            const Df2ProgLayer& w = layers[l]; const int p = P_L0 + PL * l;
            add(p, w.akp, q4(DYN, N)); add(p + 2, w.q, q4(N, N)); add(p + 2, w.k, q4(NKV * HDM, N)); add(p + 2, w.v, q4(NKV * HDM, N));
            add(p + 6, w.o, q4(N, N)); add(p + 8, w.mkp, q4(DYN, N)); add(p + 10, w.gate, q4(I, N)); add(p + 10, w.up, q4(I, N)); add(p + 12, w.down, q4(N, I));
        }
        add(P_COUNT, g_p2tail.p ? g_p2tail.p : head, g_p2tail.p ? g_p2tail.n : head_bytes);
        h->seg[n] = {0, at, 0};
        if (st[P_COUNT] == ~0u) st[P_COUNT] = at;
        for (int p = P_COUNT - 1; p >= 0; --p) if (st[p] == ~0u) st[p] = st[p + 1];
        for (int p = 0; p < P_COUNT; ++p) h->pfs[p] = st[p] / (NG * 2);
        h->pfs[P_COUNT] = at / (NG * 2);
        cudaMemcpy((char*) d + offsetof(DfProgState, seg), (const char*) h + offsetof(DfProgState, seg), sizeof(DfProgState) - offsetof(DfProgState, seg), cudaMemcpyHostToDevice);
        delete h;
    }
    std::fprintf(stderr, "strata side: DFlash2 drafter round runs as one resident program (STRATA_SIDE & 64, WDDM 1.3s watchdog)\n");
    DfHost* s = new DfHost{d, nullptr, {}};
    static const bool dq = [] { const char* e = std::getenv("STRATA_DQ"); return e && e[0] == '1'; }();
    if (dq) s->q = dq_alloc(layers, fc, g_in0, s->r);
    return s;
}
void df2_prog_free(void* state) { if (DfHost* s = (DfHost*) state) { cudaFree(s->d); if (s->q) cudaFree(s->q); delete s; } }
bool df2_prog_two(const void* state) { return state && ((const DfHost*) state)->q; }
void df2_prog_fresh(void* state, const int32_t* pos, int n, void* stream) { if (DfHost* s = (DfHost*) state; s && s->q) side::dq::dq_fresh_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(s->r.mtag, pos, n); }
unsigned df2_prog_error(void* state) {
    unsigned e = 0;
    if (DfHost* s = (DfHost*) state) {
        cudaMemcpy(&e, s->d->err, 4, cudaMemcpyDeviceToHost);
        if (s->q) { uint32_t q[8] = {}; cudaMemcpy(q, s->q->err, 32, cudaMemcpyDeviceToHost); if (!e) e = q[0]; }
    }
    return e;
}
void df2_prog_reset(void* state) {
    if (DfHost* s = (DfHost*) state) {
        cudaMemset(s->d->err, 0, sizeof(s->d->err));
        cudaMemset(s->d->ctl, 0, sizeof(s->d->ctl));
        if (s->q) { cudaMemset(s->q->err, 0, sizeof(s->q->err)); cudaMemset(s->q->ctl, 0, sizeof(s->q->ctl)); }
    }
}
void df2_prog_inject_error(void* state, unsigned code) {   // test hook (STRATA_DF2_WATCHDOG_INJECT)
    if (DfHost* s = (DfHost*) state) cudaMemcpy(s->d->err, &code, 4, cudaMemcpyHostToDevice);
}
void df2_prog(const Df2Prog& p, int first, int last, void* stream) {
    DfHost* hs = (DfHost*) p.state; char* d = (char*) hs->d;
    const bool whole = hs->q && first == 0 && last == kDf2ProgLast && p.ring_slots == side::dq::SLOT && p.window <= 2048;
    side::dp::Args a{};
    a.lw = (const side::dp::LW*) (d + offsetof(DfProgState, lw));
    a.ctl = (side::dp::Ctl*) (d + offsetof(DfProgState, ctl));
    a.err = (uint32_t*) (d + offsetof(DfProgState, err));
    a.taps = p.taps; a.n = p.n; a.xqc = p.xqc; a.xdc = p.xdc; a.fc = (const uint8_t*) p.fc; a.fcy = p.fcy; a.g_hidden = p.g_hidden; a.kc = p.kc; a.vc = p.vc;
    a.pos_ctx = p.pos_ctx; a.rt_ctx = p.rt_ctx; a.tag = p.tag; a.epoch = p.epoch; a.ring_slots = p.ring_slots;
    a.h = p.h; a.xn = p.xn; a.xqp = p.xqp; a.xdp = p.xdp; a.dyn = p.dyn; a.q = p.q; a.k = p.k; a.v = p.v; a.qn = p.qn; a.kblk = p.kblk; a.o = p.o;
    a.gate = p.gate; a.up = p.up; a.mlp = p.mlp; a.part = p.part; a.rt_blk = p.rt_blk; a.anchor_pos = p.anchor_pos; a.window = p.window; a.g_in0 = p.g_in0;
    a.eps = p.eps; a.first = first; a.last = last; a.np = p.np; a.only = nullptr;
    a.seg = (const side::dp::Seg*) (d + offsetof(DfProgState, seg));
    a.pfs = (const uint32_t*) (d + offsetof(DfProgState, pfs));
    static const uint32_t ahead = [] { const char* e = std::getenv("STRATA_PF_DF"); return e ? (uint32_t) std::atoi(e) * 256u / (side::dp::NG * 2) : 0u; }();
    a.ahead = ahead;
    static const int look = [] { const char* e = std::getenv("STRATA_DF2_ATTN_MODE"); return e && e[0] == 'n' ? 8 : 0; }();
    a.look = look;
    if (whole) {
        side::dq::Run r = hs->r; r.taps = p.taps; r.np = p.np ? p.np : hs->q->ns + p.n; r.f8 = p.xqc; r.fd = p.xdc; r.g_hidden = p.g_hidden; r.pos_ctx = p.pos_ctx; r.anchor_pos = p.anchor_pos; r.epoch = p.epoch; r.rt_ctx = p.rt_ctx; r.rt_blk = p.rt_blk; r.tag = (long long*) p.tag; r.h = p.h; r.eps = p.eps; r.window = p.window; r.look_blk = look; r.seen = p.seen;
        side::dq::launch(r, (cudaStream_t) stream); a.only = r.bad;
    }
    side::dp::reset(a.ctl, first, last, (cudaStream_t) stream);
    side::dp::launch(a, (cudaStream_t) stream);
    if (hs->q && !whole && first == 0) df2_prog_fresh(hs, p.pos_ctx, p.n, stream);
}

// STRATA_SIDE & 32: the resident GDN layer program
namespace { struct ProgWs { side::lp::Ctl* ctl = nullptr; uint32_t* err = nullptr; float *xn = nullptr, *xnd = nullptr, *lo = nullptr; int8_t* xnq = nullptr; side::Q81* yq = nullptr; } g_prog[64]; }
bool rdna_prog_ready() { int d = 0; return side::on(32) && cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64 && g_prog[d].ctl != nullptr; }
static void prog2_init(int d);
void rdna_prog_init() {
    int d = 0; if (!side::on(32) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64 || g_prog[d].ctl != nullptr) return;
    const size_t nctl = sizeof(side::lp::Ctl) * side::lp::P_COUNT * 64, sz[7] = {nctl, 64, 8 * 8192 * 4, 8 * 512 * 4, 8 * 256 * 4, 8 * 8192, 8 * 128 * 36}; size_t tot = 0; for (size_t s : sz) tot += (s + 255) & ~(size_t) 255;
    char* p = nullptr; if (cudaMalloc((void**) &p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return;
    char* q[7]; for (int i = 0; i < 7; ++i) { q[i] = p; p += (sz[i] + 255) & ~(size_t) 255; }
    ProgWs& w = g_prog[d]; w.err = (uint32_t*) q[1]; w.xn = (float*) q[2]; w.xnd = (float*) q[3]; w.lo = (float*) q[4]; w.xnq = (int8_t*) q[5]; w.yq = (side::Q81*) q[6]; w.ctl = (side::lp::Ctl*) q[0];
    std::fprintf(stderr, "strata side: GPU %d: GDN layers run as one resident program (STRATA_SIDE & 32, Q8_0)\n", d);
    prog2_init(d);
}
void rdna_prog_reset(void* stream) { int d = 0; cudaGetDevice(&d); cudaMemsetAsync(g_prog[d].ctl, 0, sizeof(side::lp::Ctl) * side::lp::P_COUNT * 64, (cudaStream_t) stream); }
unsigned rdna_prog_error() { int d = 0; unsigned e = 0; if (rdna_prog_ready() && cudaGetDevice(&d) == cudaSuccess) cudaMemcpy(&e, g_prog[d].err, 4, cudaMemcpyDeviceToHost); return e; }
void rdna_prog_launch(const LayerProg& p, int T, void* stream) {
    int d = 0; cudaGetDevice(&d); const ProgWs& w = g_prog[d]; side::lp::Args a{};
    for (int h = 0; h < 2; ++h) { a.hc[h].norm = p.hc[h].norm; a.hc[h].down = p.hc[h].down; a.hc[h].sd = p.hc[h].sd; a.hc[h].up = p.hc[h].up; a.hc[h].su = p.hc[h].su; a.hc[h].inj = p.hc[h].inj; }
    a.R = p.R; a.bo_prev = a.bo = p.bo; a.inj_prev = p.inj1; a.inj[0] = p.inj0; a.inj[1] = p.inj1; a.mixed = p.mixed; a.tap = p.tap; a.tap_stride = p.tap_stride; a.xq[0] = (side::Q81*) p.xq_mixer; a.xq[1] = (side::Q81*) p.xq_ffn;
    a.wqkv = (const uint8_t*) p.wqkv; a.wz = (const uint8_t*) p.wz; a.wout = (const uint8_t*) p.wout; a.qkv = p.qkv; a.z = p.z; a.hist = p.hist; a.wconv = p.wconv; a.h = p.h; a.wa = p.wa; a.wb = p.wb; a.dt = p.dt; a.ssa = p.ssa; a.gate = p.gate; a.beta = p.beta; a.state = p.state; a.gamma = p.gamma;
    a.yq = w.yq; a.xn = w.xn; a.xnq = w.xnq; a.xnd = w.xnd; a.lo = w.lo; a.ctl = w.ctl + (size_t) p.layer * side::lp::P_COUNT; a.err = w.err; a.eps = p.eps; a.apply0 = p.apply0; a.commit = p.commit;
    a.first = p.part == 2 ? side::lp::P_N1 : side::lp::P_N0; a.last = p.part == 1 ? side::lp::P_U0 : side::lp::P_U1;
    side::lp::launch(a, T, (cudaStream_t) stream);
}

// STRATA_SIDE & 128: whole layers as resident programs (single-card + UD-Q4_K_M + STRATA_RR=2)
namespace { constexpr int kTabs = 40, kTabL = 64; struct Prog2Ws { side::lp2::Seg* seg = nullptr; bool segs = false; side::lp2::Args* tab = nullptr; side::lp2::Ctl* ctl = nullptr; uint32_t* err = nullptr; float *logits, *sg, *w, *acc, *hs; uint4* rec; side::Q81 *hq, *hqs; uint2* hl; float *scores, *part, *pm, *pl; uint32_t *sel, *inv; int* lgp; float *lg, *lgc; int8_t* w8 = nullptr; float* s8 = nullptr; _Float16* sh = nullptr; unsigned long long i8 = 0; unsigned long long* prof = nullptr; int used = 0; std::vector<side::lp2::Args> host[kTabs]; bool dirty[kTabs] = {}; } g_prog2[64]; }
bool rdna_prog2_on() { return side::on(128) && rdna_prog_ready(); }
static uint32_t prog2_pfw() { static const uint32_t w = [] { const char* e = std::getenv("STRATA_PF_WAVES"); const int v = e ? std::atoi(e) : 1; return (uint32_t) (v < 1 ? 1 : v > side::lp2::PFW ? side::lp2::PFW : v); }(); return w; }
static int prog2_look() { static const int mb = [] { const char* e = std::getenv("STRATA_PF"); return e ? std::atoi(e) : 0; }(); return mb; }
static uint32_t prog2_ng(int d = -1, int* out_mp = nullptr, int* out_cu = nullptr) {
    static const struct NgInfo { uint32_t ng; int mp, cu; } info = [&] {
        int dev = d;
        if (dev < 0) (void) cudaGetDevice(&dev);
        int mp = 20, cu = 40;
        cudaDeviceProp prop{};
        if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0) {
            mp = prop.multiProcessorCount;
            // RDNA2 (gfx10xx, major == 10) reports WGP count in multiProcessorCount (2 CUs per WGP).
            cu = (prop.major == 10) ? mp * 2 : mp;
        }
        // Tier selection by physical CU count (RX 6700 XT 40 CU -> 40; RX 6800 60 CU / RX 6800 XT 72 CU -> 60; RX 6900/6950 XT 80 CU -> 72).
        // On 72-CU RX 6800 XT, NG=60 beats NG=72 (+2.4 tok/s on Protocol C) by dividing P_QA=120 into 2 exact waves and leaving 12 WGP-halves uncontended.
        uint32_t def_ng = cu <= 40 ? 40u : (cu <= 76 ? 60u : 72u);
        const char* e = std::getenv("STRATA_NG");
        uint32_t ng = (e && e[0]) ? (uint32_t) std::atoi(e) : def_ng;
        if (ng < 40u) ng = 40u;
        if (ng > 80u) ng = 80u;
        return NgInfo{ng, mp, cu};
    }();
    if (out_mp) *out_mp = info.mp;
    if (out_cu) *out_cu = info.cu;
    return info.ng;
}
static size_t prog2_rows8(int l) { return (size_t) l * 257 + (size_t) (l / 4) * 640; }
static void prog2_init(int d) {
    using namespace side::lp2; Prog2Ws& w = g_prog2[d]; if (!side::on(128) || w.tab != nullptr) return;
    const size_t sz[18] = {sizeof(Args) * kTabs * kTabL, sizeof(Ctl) * NP * kTabL, 64, 8 * 256 * 4, 64, 256, 8 * 2048 * 4, 8 * 2048 * 4, 129 * 16, 64 * 16 * 36, 8 * 16 * 36, 65 * 8,
                           ((size_t) 8 * kProg2MaxBlocks + 512) * 4, (size_t) 128 * 8 * PST * 32 * 4, 128 * PST * 4, 128 * PST * 4, 8 * SELS * 4, 128}; size_t tot = 0; for (size_t s : sz) tot += (s + 255) & ~(size_t) 255;
    char* p = nullptr; if (cudaMalloc((void**) &p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return;
    char* q[18]; for (int i = 0; i < 18; ++i) { q[i] = p; p += (sz[i] + 255) & ~(size_t) 255; }
    uint32_t inv[32]; for (int i = 0; i < 32; ++i) inv[i] = (uint32_t) std::llround(4294967296.0 * std::pow(1e7, -i / 32.0) / 6.283185307179586);
    if (cudaMemcpy(q[17], inv, 128, cudaMemcpyHostToDevice) != cudaSuccess) return;
    constexpr size_t GL = 48, LGB = GL * 32 * LC * 256 * 4; char* lb = nullptr; if (cudaMalloc((void**) &lb, 30 * (LGB / GL) + GL * 32 * LC * 4 + 256) != cudaSuccess || cudaMemset(lb, 0, 30 * (LGB / GL) + GL * 32 * LC * 4 + 256) != cudaSuccess) return;
    w.lgp = (int*) lb; w.lgc = (float*) (lb + 256); w.lg = (float*) (lb + 256 + GL * 32 * LC * 4); { const int stale = STALE; if (cudaMemcpy(w.lgp, &stale, 4, cudaMemcpyHostToDevice) != cudaSuccess) return; }
    { const size_t R = prog2_rows8(40); char* g = nullptr; if (cudaMalloc((void**) &g, ((size_t) 30 << 20) + R * 2052) != cudaSuccess) return; w.sh = (_Float16*) g; w.w8 = (int8_t*) (g + ((size_t) 30 << 20)); w.s8 = (float*) (w.w8 + R * 2048); }
    w.scores = (float*) q[12]; w.part = (float*) q[13]; w.pm = (float*) q[14]; w.pl = (float*) q[15]; w.sel = (uint32_t*) q[16]; w.inv = (uint32_t*) q[17];
    w.ctl = (Ctl*) q[1]; w.err = (uint32_t*) q[2]; w.logits = (float*) q[3]; w.sg = (float*) q[4]; w.w = (float*) q[5]; w.acc = (float*) q[6]; w.hs = (float*) q[7]; w.rec = (uint4*) q[8]; w.hq = (side::Q81*) q[9]; w.hqs = (side::Q81*) q[10]; w.hl = (uint2*) q[11]; w.tab = (Args*) q[0];
    if (prog2_look() > 0 && (cudaMalloc((void**) &w.seg, 1024 * sizeof(Seg)) != cudaSuccess || cudaMemset(w.seg, 0, 1024 * sizeof(Seg)) != cudaSuccess)) w.seg = nullptr;
#ifdef LP_PROF
    if (const char* pe = std::getenv("STRATA_LP_PROF"); pe && pe[0] == '1') {
        const size_t pb = (size_t) 40 * NP * PRJ * 2 * sizeof(unsigned long long);
        if (cudaMalloc((void**) &w.prof, pb) == cudaSuccess) cudaMemset(w.prof, 0, pb);
        else w.prof = nullptr;
    }
#endif
    int mp = 0, cu = 0; const uint32_t ng = prog2_ng(d, &mp, &cu);
    std::fprintf(stderr, "strata side: GPU %d: whole layers run as resident programs (STRATA_SIDE & 128, single-card Q8_0+mixed-MoE, NG=%u, %d WGP / %d CU)\n", d, ng, mp, cu);
}
void rdna_prog2_formats(int* f) { f[0] = LP_FQ; f[1] = LP_FO; f[2] = LP_FP; f[3] = LP_FD; f[4] = LP_FH; }
int rdna_prog2_begin(void* stream) {
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.tab == nullptr || w.used >= kTabs) { std::fprintf(stderr, "strata side: no layer table left for a whole-layer program (%d used)\n", w.used); return -1; }
    const int t = w.used++; w.host[t].assign(kTabL, side::lp2::Args{}); w.dirty[t] = true; if (stream) side::lp2::reset(w.ctl, kTabL, (cudaStream_t) stream); return t;
}
void rdna_prog2_layer(int tab, const LayerProg& p, const LayerFfn& f, const LayerQsa* q) {
    int d = 0; cudaGetDevice(&d); const ProgWs& v = g_prog[d]; Prog2Ws& w = g_prog2[d]; side::lp2::Args& a = w.host[tab][(size_t) p.layer];
    for (int h = 0; h < 2; ++h) { a.hc[h].norm = p.hc[h].norm; a.hc[h].down = p.hc[h].down; a.hc[h].sd = p.hc[h].sd; a.hc[h].up = p.hc[h].up; a.hc[h].su = p.hc[h].su; a.hc[h].inj = p.hc[h].inj; }
    a.R = p.R; a.bo = p.bo; a.inj[0] = p.inj0; a.inj[1] = p.inj1; a.mixed = p.mixed; a.tap = p.tap; a.tap_stride = p.tap_stride; a.xq[0] = (side::Q81*) p.xq_mixer; a.xq[1] = (side::Q81*) p.xq_ffn;
    a.wqkv = (const uint8_t*) p.wqkv; a.wz = (const uint8_t*) p.wz; a.wout = (const uint8_t*) p.wout; a.qkv = p.qkv; a.z = p.z; a.hist = p.hist; a.wconv = p.wconv; a.h = p.h; a.wa = p.wa; a.wb = p.wb; a.dt = p.dt; a.ssa = p.ssa; a.gate = p.gate; a.beta = p.beta; a.state = p.state; a.gamma = p.gamma;
    a.yq = v.yq; a.xn = v.xn; a.xnq = v.xnq; a.xnd = v.xnd; a.lo = v.lo; a.eps = p.eps; a.apply0 = f.apply0; a.ring = f.ring;
    a.wrt = f.router; a.wsg = f.sh_gate; a.w8 = w.w8 + prog2_rows8(p.layer) * 2048; a.s8 = w.s8 + prog2_rows8(p.layer); a.shg = (const uint8_t*) f.shg; a.shu = (const uint8_t*) f.shu; a.shd = (const uint8_t*) f.shd; a.logits = w.logits; a.sg = w.sg; a.w = w.w; a.rec = w.rec; a.hq = w.hq; a.hqs = w.hqs; a.acc = w.acc; a.hs = w.hs; a.hl = w.hl;
    a.res = f.res; a.base = (const uint8_t*) f.base; a.slot_off = f.slot_off; a.blob = f.blob; a.up_off = f.up_off; a.down_off = f.down_off; a.hx = f.hx; a.hxq = (side::Q81*) f.hxq; a.hids = f.hids; a.hw = f.hw; a.seq = f.seq; a.fpeer = f.fpeer; a.fcpu = f.fcpu; a.herr = f.herr; a.ymiss = f.ymiss; a.ram = f.ram; a.rstride = f.ram_stride; a.loc = f.loc; a.hlog = f.hlog; a.fsl = f.fsl; a.rtl = f.rtl;
    a.gu_type = (uint32_t) f.gu_type; a.d_type = (uint32_t) f.d_type; a.rt_band = f.rt_band;
    a.qsa = q != nullptr; if (q == nullptr) { const size_t g = (size_t) (p.layer - (p.layer + 1) / 4); a.lgp = w.lgp; a.sh = w.sh + (g << 19); a.lg = w.lg + g * 32 * side::lp2::LC * 256; a.lgc = w.lgc + g * 32 * side::lp2::LC; return; }
    side::lp2::Qsa& o = a.q; o.wq = (const uint8_t*) q->wq; o.wk = (const uint8_t*) q->wk; o.wv = (const uint8_t*) q->wv; o.scores = w.scores; o.sel = w.sel; o.part = w.part; o.pm = w.pm; o.pl = w.pl; o.inv = w.inv;
#define LQ(x) o.x = q->x;
    LQ(wik) LQ(wiq) LQ(gq) LQ(gk) LQ(giq) LQ(gik) LQ(qfull) LQ(kcur) LQ(vcur) LQ(iraw) LQ(qidx) LQ(qcur) LQ(tail) LQ(dead) LQ(pooled) LQ(snap) LQ(bpos) LQ(kq) LQ(vq) LQ(ks) LQ(vs) LQ(table) LQ(hkq) LQ(hvq) LQ(hks) LQ(hvs)
    LQ(sblock) LQ(sstamp) LQ(sref) LQ(mctl) LQ(mblock) LQ(mslot) LQ(mtab) LQ(n_slots) LQ(max_blocks) LQ(max_cells)
#undef LQ
}
unsigned rdna_prog2_error() {
    int d = 0; unsigned e[6] = {}; if (!side::on(128) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64 || !g_prog2[d].err) return 0;
    cudaMemcpy(e, g_prog2[d].err, sizeof e, cudaMemcpyDeviceToHost);
    if (e[0]) cudaMemset(g_prog2[d].err, 0, 4);
#ifdef LP_PROF
    if (g_prog2[d].prof) {
        using namespace side::lp2;
        static int win_cnt = 0;
        static double sum_span_us[P_COUNT] = {}, sum_wg_us[P_COUNT] = {}, sum_jobs[P_COUNT] = {}, sum_tot_us = 0.0;
        static int sample_wins = 0, phase_layers[P_COUNT] = {};
        ++win_cnt;
        if (win_cnt >= 6) {
            constexpr size_t N = (size_t) 40 * NP * PRJ * 2;
            static std::vector<unsigned long long> hp(N);
            if (cudaMemcpy(hp.data(), g_prog2[d].prof, N * sizeof(unsigned long long), cudaMemcpyDeviceToHost) == cudaSuccess) {
                unsigned long long wmin = ~0ull, wmax = 0;
                double w_span[P_COUNT] = {}, w_wg[P_COUNT] = {}, w_jobs[P_COUNT] = {};
                int w_ly[P_COUNT] = {};
                for (int l = 0; l < 40; ++l) {
                    for (int p = 0; p < P_COUNT; ++p) {
                        const size_t base = ((size_t) (l * NP + p) * PRJ) * 2;
                        unsigned long long pmin = ~0ull, pmax = 0, pwg = 0;
                        int jobs = 0;
                        for (int j = 0; j < 200; ++j) {
                            const unsigned long long t0 = hp[base + j * 2], t1 = hp[base + j * 2 + 1];
                            if (t0 && t1 && t1 >= t0) {
                                if (t0 < pmin) pmin = t0;
                                if (t1 > pmax) pmax = t1;
                                pwg += (t1 - t0);
                                ++jobs;
                            }
                        }
                        if (jobs > 0) {
                            w_span[p] += (double) (pmax - pmin) * 0.01;
                            w_wg[p] += (double) pwg * 0.01;
                            w_jobs[p] += (double) jobs;
                            w_ly[p] += 1;
                            if (pmin < wmin) wmin = pmin;
                            if (pmax > wmax) wmax = pmax;
                        }
                    }
                }
                if (wmax > wmin) {
                    ++sample_wins;
                    sum_tot_us += (double) (wmax - wmin) * 0.01;
                    for (int p = 0; p < P_COUNT; ++p) {
                        sum_span_us[p] += w_span[p];
                        sum_wg_us[p] += w_wg[p];
                        sum_jobs[p] += w_jobs[p];
                        if (w_ly[p] > phase_layers[p]) phase_layers[p] = w_ly[p];
                    }
                    if (sample_wins == 10 || sample_wins == 25 || sample_wins == 50) {
                        static const char* kNames[P_COUNT] = {"P_N0","P_D0","P_U0","P_QZ","P_REC","P_QA","P_QP","P_QS","P_QT","P_QR","P_AT","P_MG","P_OUT","P_N1","P_D1","P_U1","P_RT","P_BELL","P_GU","P_WAIT","P_DN","P_CB"};
                        std::fprintf(stderr, "LP_PROF summary (NG=%u, wins=%d, avg_prog_wall=%.1f us):\n", prog2_ng(d), sample_wins, sum_tot_us / sample_wins);
                        std::fprintf(stderr, "  %-6s %4s %8s %9s %8s %7s\n", "PHASE", "LYR", "WALL_us", "WG_SUM_us", "AVG_J", "EFF_WG");
                        double tot_span = 0;
                        for (int p = 0; p < P_COUNT; ++p) tot_span += sum_span_us[p] / sample_wins;
                        for (int p = 0; p < P_COUNT; ++p) {
                            if (phase_layers[p] == 0) continue;
                            const double sp = sum_span_us[p] / sample_wins;
                            const double wg = sum_wg_us[p] / sample_wins;
                            const double jb = sum_jobs[p] / (sample_wins * phase_layers[p]);
                            const double eff = sp > 0 ? wg / sp : 0.0;
                            std::fprintf(stderr, "  %-6s %4d %8.1f %9.1f %8.1f %7.1f (%.1f%%)\n", kNames[p], phase_layers[p], sp, wg, jb, eff, tot_span > 0 ? 100.0 * sp / tot_span : 0.0);
                        }
                        std::fprintf(stderr, "  %-6s %4s %8.1f\n", "SUM", "", tot_span);
                    }
                }
            }
        }
    }
#endif
    return e[0];
}
void rdna_prog2_run(int tab, int T, int s0, int s1, bool commit, const int32_t* step, void* stream) {
    int d = 0; cudaGetDevice(&d); const Prog2Ws& w = g_prog2[d]; const uint32_t ng = prog2_ng(d); side::lp2::Run r{}; r.tab = w.tab + (size_t) tab * kTabL; r.ctl = w.ctl; r.err = w.err; r.step = step; r.s0 = s0; r.s1 = s1; r.commit = commit; r.prof = w.prof; r.seg = w.seg; r.pfw = prog2_pfw(); r.ng = ng; r.look = (uint32_t) ((size_t) prog2_look() * 256 / (ng * r.pfw));
#ifdef LP_PROF
    if (w.prof) cudaMemsetAsync(w.prof, 0, (size_t) 40 * side::lp2::NP * side::lp2::PRJ * 2 * sizeof(unsigned long long), (cudaStream_t) stream);
#endif
    static const uint32_t near_ = [] { const char* e = std::getenv("STRATA_PF_NEAR"); return e ? (uint32_t) std::atoi(e) : 0u; }(), mask = [] { const char* e = std::getenv("STRATA_PF_MASK"); return e ? (uint32_t) std::strtoul(e, nullptr, 0) : ~0u; }(); r.near = near_; r.pfm = mask; r.crew = 0u; static const uint32_t deep_ = [] { const char* e = std::getenv("STRATA_PF_DEEP"); return e ? (uint32_t) std::atoi(e) : 0u; }(); r.deep = deep_;
    r.T = T; r.any = nullptr; side::lp2::launch(r, (cudaStream_t) stream);
}
struct TailArgs { const float* raw; long long stride; const int32_t* keep; const float* snap[16]; float* tail[16]; };
__global__ void tail_commit_kernel(TailArgs a) { const int s = blockIdx.x, l = blockIdx.y, d = threadIdx.x, n = a.keep[0], p0 = a.keep[2], pe = p0 + n, c = (pe & ~3) + s; if (n < 1 || c >= pe) return; a.tail[l][s * 128 + d] = c >= p0 ? (float) (_Float16) a.raw[l * a.stride + (c - p0) * 128 + d] : a.snap[l][s * 128 + d]; }
void rdna_tail_commit(const float* raw, long long stride, const int32_t* keep, const float* const* snap, float* const* tail, int n, void* stream) {
    TailArgs a{}; a.raw = raw; a.stride = stride; a.keep = keep; for (int i = 0; i < n; ++i) { a.snap[i] = snap[i]; a.tail[i] = tail[i]; } tail_commit_kernel<<<dim3(3, n), 128, 0, (cudaStream_t) stream>>>(a);
}
void rdna_prog2_keep(const int32_t* keep, void* stream) { int d = 0; cudaGetDevice(&d); side::lp2::log_keep(g_prog2[d].lgp, keep, (cudaStream_t) stream); }
void rdna_prog2_fold(void* stream) { int d = 0; cudaGetDevice(&d); const Prog2Ws& w = g_prog2[d]; if (w.tab != nullptr && w.used > 0) side::lp2::fold_all(w.tab, 40, w.lgp, (cudaStream_t) stream); }
static void prog2_segs(Prog2Ws& w, std::vector<side::lp2::Args>& h) {
    using namespace side::lp2; std::vector<Seg> v; uint32_t at = 0; const uint32_t S = prog2_ng() * prog2_pfw(); auto add = [&](const void* p, size_t n) { if (p) { v.push_back({(unsigned long long) p, at, (uint32_t) n}); at += (uint32_t) ((n + 4095) / 4096); } };
    for (int l = 0; l < 40; ++l) { Args& a = h[(size_t) l]; if (!a.hc[0].down) return; a.sg0 = (int) v.size(); uint32_t* q = a.pfs; constexpr size_t M2 = (size_t) 2 << 20, K256 = (size_t) 256 << 10, HB = M2, R8 = 8 * BB(LP_FO), RP = 8 * BB(LP_FP), R5 = 8 * BB(LP_FQ);
        auto hc = [&](int k, int n, int dn, int up) { q[n] = at / S; add(a.hc[k].down, HB); add(a.hc[k].sd, K256); add(a.hc[k].inj, 65536); q[dn] = at / S; add(a.hc[k].up, HB); add(a.hc[k].su, K256); q[up] = at / S; };
        hc(0, P_N0, P_D0, P_U0);
        if (a.qsa) { q[P_QA] = (at + 128) / S; add(a.w8 + 257 * 2048, (size_t) 640 * 2048); add(a.q.wq, (size_t) 8192 * RP); add(a.q.wk, (size_t) 512 * RP); add(a.q.wv, (size_t) 512 * RP); q[P_QP] = q[P_QS] = q[P_QT] = q[P_QR] = q[P_AT] = q[P_MG] = at / S; }
        else { q[P_QZ] = (at + 128) / S; add(a.wqkv, (size_t) 8192 * R5); add(a.wz, (size_t) 4096 * R5); add(a.sh, (size_t) 1 << 20); q[P_REC] = at / S; }
        q[P_OUT] = (at + 170) / S; add(a.wout, (size_t) 2048 * 2 * R8);
        hc(1, P_N1, P_D1, P_U1);
        add(a.w8, (size_t) 512 << 10); q[P_RT] = q[P_BELL] = at / S; add(a.shg, (size_t) 512 * R8); add(a.shu, (size_t) 512 * R8); add(a.shd, (size_t) 2048 * 2 * BB(LP_FD)); q[P_GU] = q[P_WAIT] = q[P_DN] = q[P_CB] = at / S; }
    add(g_p2tail.p, g_p2tail.n);
    v.push_back({0, at, 0}); for (int l = 0; l < 41; ++l) h[(size_t) l].pfe = v.size() <= 1024 ? at / S : 0;
    if (!w.segs && v.size() <= 1024) { w.segs = true; cudaMemcpy(w.seg, v.data(), v.size() * sizeof(Seg), cudaMemcpyHostToDevice); std::fprintf(stderr, "strata side: waiting waves read up to %d MB ahead (%.0f MB of fixed weights a window, %zu tensors; STRATA_PF)\n", prog2_look(), at / 256.0, v.size() - 1); }
}
void rdna_prog2_sync() {
    int d = 0; if (!side::on(128) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return; Prog2Ws& w = g_prog2[d];
    for (int t = 0; t < w.used; ++t) if (w.dirty[t]) { const unsigned long long was = w.i8;
        for (int l = 0; l < 40; ++l) if (const side::lp2::Args& a = w.host[t][(size_t) l]; a.wrt && a.wsg && !((w.i8 >> l) & 1)) { int8_t* q = const_cast<int8_t*>(a.w8); float* s = const_cast<float*>(a.s8); w.i8 |= 1ull << l; side::lp2::to_i8<<<256, 256>>>(a.wrt, q, s); side::lp2::to_i8<<<1, 256>>>(a.wsg, q + 256 * 2048, s + 256); if (a.qsa) { side::lp2::to_i8<<<128, 256>>>(a.q.wik, q + 257 * 2048, s + 257); side::lp2::to_i8<<<512, 256>>>(a.q.wiq, q + 385 * 2048, s + 385); } }
        if (w.i8 != was) cudaDeviceSynchronize();
        if (prog2_look() > 0) prog2_segs(w, w.host[t]); cudaMemcpy(w.tab + (size_t) t * kTabL, w.host[t].data(), sizeof(side::lp2::Args) * kTabL, cudaMemcpyHostToDevice); w.dirty[t] = false; }
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_side_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_side_on() { return false; }
bool rdna_side_on_bit(int) { return false; }
bool df2_prog_on() { return false; }
namespace { struct P2Tail { const void* p = nullptr; size_t n = 0; } g_p2tail; }
void rdna_prog2_tail(const void* p, size_t n) { g_p2tail.p = p; g_p2tail.n = n; }
void* df2_prog_alloc(const Df2ProgLayer*, int, const void*, const void*, size_t, const float*) { return nullptr; }
void df2_prog_free(void*) {}
bool df2_prog_two(const void*) { return false; }
void df2_prog_fresh(void*, const int32_t*, int, void*) {}
unsigned df2_prog_error(void*) { return 0; }
void df2_prog_reset(void*) {}
void df2_prog_inject_error(void*, unsigned) {}
void df2_prog(const Df2Prog&, int, int, void*) {}
bool rdna_prog_ready() { return false; }
void rdna_prog_init() {}
void rdna_prog_reset(void*) {}
void rdna_prog_launch(const LayerProg&, int, void*) {}
unsigned rdna_prog_error() { return 0; }
bool rdna_prog2_on() { return false; }
int rdna_prog2_begin(void*) { return -1; }
void rdna_prog2_layer(int, const LayerProg&, const LayerFfn&, const LayerQsa*) {}
void rdna_prog2_run(int, int, int, int, bool, const int32_t*, void*) {}
void rdna_prog2_keep(const int32_t*, void*) {}
void rdna_tail_commit(const float*, long long, const int32_t*, const float* const*, float* const*, int, void*) {}
void rdna_prog2_fold(void*) {}
unsigned rdna_prog2_error() { return 0; }
void rdna_prog2_formats(int* f) { for (int i = 0; i < 5; ++i) f[i] = 0; }
void rdna_prog2_sync() {}
void rdna_prog2_tail(const void*, size_t) {}

#endif

}  // namespace strata::kernels
