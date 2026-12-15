// rdna_gemm_asm.cuh - scalar-broadcast int8 dot-product inner loops for rg_dense / rg_gu / rg_dn on RDNA2 (gfx1030).
// rg_tok16: 4 scale groups x 64 cols (16 sdot4 per group, 1 float scale per 64 cols)
// rg_tok8:  8 scale groups x 32 cols ( 8 sdot4 per group, 1 float scale per 32 cols)
#pragma once

RG_FI void rg_tok16(s8i ix, const uint8_t* xb, const uint8_t* xs, int k, int stride, u32 lds_addr,
                    float z0, float z1, const s16i (&w)[2][4]) {
    auto* lds = reinterpret_cast<__attribute__((address_space(3))) float*>((uintptr_t) lds_addr);
    for (int i = 0; i < k; ++i) {
        const size_t off = (size_t) rg_rfl(ix[i]) * (size_t) stride;
        const auto* xp = reinterpret_cast<const RG_CST int*>((uintptr_t) (xb + off));
        const auto* sp = reinterpret_cast<const RG_CST float*>((uintptr_t) (xs + off));
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int d0 = 0, d1 = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int xv = xp[g * 16 + j];
                d0 = __builtin_amdgcn_sdot4(w[0][g][j], xv, d0, false);
                d1 = __builtin_amdgcn_sdot4(w[1][g][j], xv, d1, false);
            }
            const float sc = sp[g];
            a0 = fmaf((float) d0, sc, a0);
            a1 = fmaf((float) d1, sc, a1);
        }
        lds[i * 512 + 0] = a0 * z0;
        lds[i * 512 + 32] = a1 * z1;
    }
}

RG_FI void rg_tok8(s8i ix, const uint8_t* xb, const uint8_t* xs, int k, int stride, u32 lds_addr,
                   float z0, float z1, const s16i (&w)[2][4]) {
    auto* lds = reinterpret_cast<__attribute__((address_space(3))) float*>((uintptr_t) lds_addr);
    for (int i = 0; i < k; ++i) {
        const size_t off = (size_t) rg_rfl(ix[i]) * (size_t) stride;
        const auto* xp = reinterpret_cast<const RG_CST int*>((uintptr_t) (xb + off));
        const auto* sp = reinterpret_cast<const RG_CST float*>((uintptr_t) (xs + off));
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int d0a = 0, d1a = 0, d0b = 0, d1b = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int xv = xp[g * 16 + j];
                d0a = __builtin_amdgcn_sdot4(w[0][g][j], xv, d0a, false);
                d1a = __builtin_amdgcn_sdot4(w[1][g][j], xv, d1a, false);
            }
#pragma unroll
            for (int j = 8; j < 16; ++j) {
                const int xv = xp[g * 16 + j];
                d0b = __builtin_amdgcn_sdot4(w[0][g][j], xv, d0b, false);
                d1b = __builtin_amdgcn_sdot4(w[1][g][j], xv, d1b, false);
            }
            const float sca = sp[2 * g], scb = sp[2 * g + 1];
            a0 = fmaf((float) d0a, sca, a0);
            a1 = fmaf((float) d1a, sca, a1);
            a0 = fmaf((float) d0b, scb, a0);
            a1 = fmaf((float) d1b, scb, a1);
        }
        lds[i * 512 + 0] = a0 * z0;
        lds[i * 512 + 32] = a1 * z1;
    }
}
