// A GDN layer's dense half (STRATA_SIDE & 32) and whole layers (STRATA_SIDE & 128) as resident programs on RDNA2.
#pragma once
#include <cstdint>
namespace strata::kernels {
struct LayerProg {
    struct Hc { const float* norm; const int8_t* down; const float* sd; const int8_t* up; const float* su; const uint16_t* inj; } hc[2];
    float *R, *bo, *inj0, *inj1, *mixed; void *xq_mixer, *xq_ffn;   // T rows each; bo / inj1 also carry the pending FFN write in
    const void *wqkv, *wz, *wout; float *qkv, *z, *hist; const float* wconv; float* h; const uint16_t *wa, *wb; const float *dt, *ssa; float *gate, *beta, *state; const float* gamma;
    float* tap; int tap_stride;                                     // DFlash2's block-input tap: row t of the first read goes to tap + t * tap_stride (or null)
    float eps; bool apply0, commit; int layer, part;                // part 0: the whole GDN layer; 1: the first read alone; 2: the second read alone
};
bool rdna_prog_ready();             // STRATA_SIDE & 32 and this card's workspace exists
void rdna_prog_init();              // once a card, outside any stream capture
void rdna_prog_reset(void* stream); // a window's first node
void rdna_prog_launch(const LayerProg& p, int T, void* stream);
unsigned rdna_prog_error();         // nonzero: a program gave up at a gate (reads the card; diagnostics only)

// STRATA_SIDE & 128 (with 32): whole layers as resident programs (rdna_prog2.cuh)
struct LayerFfn {
    const uint16_t *router, *sh_gate; const void *shg, *shu, *shd;
    const int32_t* res; const void* base; const unsigned long long* slot_off; long long blob, up_off, down_off;
    float* hx; void* hxq; int32_t* hids; float* hw; uint32_t* seq; const uint32_t *fpeer, *fcpu; uint32_t* herr; const float* ymiss; uint32_t ring; int apply0;
    const uint8_t* ram; long long ram_stride; const uint32_t* loc; int32_t* hlog; const uint32_t* fsl; uint32_t* rtl;
    int gu_type, d_type;   // per-layer expert quant types (23=IQ4_XS, 12=Q4_K, 13=Q5_K, 14=Q6_K)
    uint32_t rt_band;      // STRATA_RT: free-slot size band (0..2)
};
struct LayerQsa {
    const void *wq, *wk, *wv; const uint16_t *wik, *wiq; const float *gq, *gk, *giq, *gik;
    float *qfull, *kcur, *vcur, *iraw, *qidx, *qcur, *tail, *dead, *pooled, *snap; int32_t* bpos;
    int8_t *kq, *vq; uint16_t *ks, *vs; int32_t* table; int8_t *hkq, *hvq; uint16_t *hks, *hvs;
    int32_t *sblock, *sstamp, *sref, *mctl, *mblock, *mslot; const int32_t* mtab; int n_slots, max_blocks, max_cells;
};
constexpr int kProg2N0 = 0, kProg2U0 = 2, kProg2CB = 21, kProg2Step = 32, kProg2MaxBlocks = 65538;   // 262,144 cells
bool rdna_prog2_on();
int rdna_prog2_begin(void* stream);
void rdna_prog2_layer(int tab, const LayerProg& p, const LayerFfn& f, const LayerQsa* q);
void rdna_prog2_run(int tab, int T, int s0, int s1, bool commit, const int32_t* step, void* stream);
void rdna_prog2_keep(const int32_t* keep, void* stream);
void rdna_tail_commit(const float* raw, long long stride, const int32_t* keep, const float* const* snap, float* const* tail, int n, void* stream);
void rdna_prog2_fold(void* stream);
unsigned rdna_prog2_error();
void rdna_prog2_formats(int* f);
void rdna_prog2_sync();
void rdna_prog2_tail(const void* p, size_t n);
}  // namespace strata::kernels
