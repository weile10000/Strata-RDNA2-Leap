// FN (Flash-Next) Q8_0 sideways GEMV for RDNA2 (gfx103x), STRATA_SIDE bit 1.
//
// The Qwen4 prototype in the archive accepted only 512/1024/2048/4096/8192 columns.
// Flash-Next dense matrices use 640/2560/6144 inputs, so this version walks the
// input in ceil(n_in / 1024) slabs of 32 Q8_0 blocks, with the last slab partial.
// It keeps the same principle: block activations stay in registers while a wave
// walks its assigned rows, and every lane takes one 32-weight GGUF Q8_0 block
// through two 16-byte loads (no repack).  Supported only on gfx103x and opt-in.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::kernels::side {
typedef uint32_t u32;
struct Q81 { _Float16 d, s; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36, "Q81 layout must match native q8_1");
#define STRATA_SIDE_DPP(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))
__device__ __forceinline__ float wsum32(float v) {
    v += STRATA_SIDE_DPP(v, 0x161); v += STRATA_SIDE_DPP(v, 0x162); v += STRATA_SIDE_DPP(v, 0x164); v += STRATA_SIDE_DPP(v, 0x168);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    return v;
}
__device__ __forceinline__ int dot4(int w, int a, int acc) { return __builtin_amdgcn_sdot4(w, a, acc, false); }
__device__ __forceinline__ uint4 ld16(const void* p) { return *reinterpret_cast<const uint4*>(p); }
inline int bits() { static const int env = [] { const char* v = std::getenv("STRATA_SIDE"); return v ? std::atoi(v) : 0; }(); return env; }
inline bool on(int bit = 1) {
    if ((bits() & bit) == 0) return false;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) { cudaDeviceProp p{}; ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0) ? 2 : 1; }
    return ok[dev] == 2;
}

// Each block covers 4 rows for each (slots) row team; a row team has S waves, one per 1024-column slab.
// blockDim = slots * S * 32 (<= 256), so all waves are active and every wave participates in wsum32.
template <int T, int R>
__global__ void __launch_bounds__(256) side_q8_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_out, int nb, int S, int slots) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int slab = wave % S, slot = wave / S;
    const int blk = slab * 32 + lane;
    const bool valid = blk < nb;
    uint4 xa[T], xb[T]; float xd[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        if (valid) {
            const Q81* xc = x + (size_t) c * nb + blk;
            xa[c] = ld16(xc->qs); xb[c] = ld16(xc->qs + 16); xd[c] = (float) xc->d;
        } else {
            xa[c] = make_uint4(0, 0, 0, 0); xb[c] = make_uint4(0, 0, 0, 0); xd[c] = 0.f;
        }
    }
    __shared__ float part[8][R][T];
    const size_t rb = (size_t) nb * 34;
    const int row0 = (blockIdx.x * slots + slot) * R;
    for (int r0 = 0; r0 < R; r0 += 4) {
    uint4 wa[4], wb[4]; float wd[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int row = row0 + r0 + u;
        if (valid && row < n_out) {
            const uint8_t* p = w + (size_t) row * rb + (size_t) blk * 34;
            wd[u] = (float) *reinterpret_cast<const _Float16*>(p);
            wa[u] = ld16(p + 2); wb[u] = ld16(p + 18);
        } else {
            wd[u] = 0.f; wa[u] = make_uint4(0, 0, 0, 0); wb[u] = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int row = row0 + r0 + u;
#pragma unroll
        for (int c = 0; c < T; ++c) {
            int s = 0;
            if (valid && row < n_out) {
                s = dot4(wa[u].x, xa[c].x, 0); s = dot4(wa[u].y, xa[c].y, s); s = dot4(wa[u].z, xa[c].z, s); s = dot4(wa[u].w, xa[c].w, s);
                s = dot4(wb[u].x, xb[c].x, s); s = dot4(wb[u].y, xb[c].y, s); s = dot4(wb[u].z, xb[c].z, s); s = dot4(wb[u].w, xb[c].w, s);
            }
            const float v = wsum32((float) s * (wd[u] * xd[c]));
            if (lane == 0) part[wave][r0 + u][c] = v;
        }
    }
    }
    __syncthreads();
    const int total = slots * R * T;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const int c = i % T, rr = i / T, u = rr % R, sl = rr / R;
        const int row = (blockIdx.x * slots + sl) * R + u;
        if (row >= n_out) continue;
        float sum = 0.f;
        for (int s = 0; s < S; ++s) sum += part[sl * S + s][u][c];
        y[(size_t) c * n_out + row] = sum;
    }
}

template <int T, int R>
inline void go_q8r(const uint8_t* w, const Q81* x, float* y, int n_out, int nb, int S, int slots, cudaStream_t s) {
    const int blocks = (n_out + slots * R - 1) / (slots * R);
    side_q8_kernel<T, R><<<blocks, (unsigned) (slots * S * 32), 0, s>>>(w, x, y, n_out, nb, S, slots);
}
template <int T>
inline void go_q8(const uint8_t* w, const Q81* x, float* y, int n_out, int nb, int S, int slots, cudaStream_t s) {
    if (S > 1 && n_out > 1024) go_q8r<T, 16>(w, x, y, n_out, nb, S, slots, s);
    else go_q8r<T, 4>(w, x, y, n_out, nb, S, slots, s);
}
inline bool mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (type != 8 || !on() || n_out <= 0 || ncols < 1 || ncols > 16 || n_in <= 0 || (n_in % 32) != 0) return false;
    const int nb = n_in / 32;
    const int S = (nb + 31) / 32;
    if (S < 1 || S > 8) return false;
    const int slots = 8 / S;
    static bool said[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !said[dev]) {
        said[dev] = true;
        std::fprintf(stderr, "strata side: GPU %d: FN Q8_0 sideways GEMV active (STRATA_SIDE=%d, 256-col blocks)\n", dev, bits());
    }
    const auto* wb = static_cast<const uint8_t*>(w);
    cudaStream_t s = (cudaStream_t) stream;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        const Q81* xc = static_cast<const Q81*>(xq) + (size_t) c0 * nb;
        float* yc = y + (size_t) c0 * n_out;
        switch (nc) {
            case 1: go_q8<1>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 2: go_q8<2>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 3: go_q8<3>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 4: go_q8<4>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 5: go_q8<5>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 6: go_q8<6>(wb, xc, yc, n_out, nb, S, slots, s); break;
            case 7: go_q8<7>(wb, xc, yc, n_out, nb, S, slots, s); break;
            default: go_q8<8>(wb, xc, yc, n_out, nb, S, slots, s); break;
        }
    }
    return true;
}
}  // namespace strata::kernels::side
