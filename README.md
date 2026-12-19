# Strata-RDNA2-Leap (`gfx1030` / RX 6800 XT)

> **Round 5 research branch** · [中文交接与复现 / R5.1–R5.10](experiments/rdna2-r5/README.md)
> This branch includes the optional parked-prefix protection limit and the Down scheduling fix. GDN precision variants are diagnostic patches only. The historical accuracy claims below apply to the original benchmark scope.

> Unofficial single-card AMD RDNA2 (`gfx1030`) performance fork based on [**Niko1221/Strata**](https://github.com/Niko1221/Strata) (v0.1.73, MIT License).  
> For official releases, multi-vendor GPU support, documentation, or sponsoring the original author, please visit the [upstream Strata repository](https://github.com/Niko1221/Strata).

This repository ports and extends the **RDNA2 Leap** resident-program stack to run **Qwen4-35B-A3B** (Q8_0 dense projections + 18.8 GiB mixed-quant MoE experts streamed from pinned RAM + DFlash2 Q4_0 drafter) on a **single 16 GB AMD Radeon RX 6800 XT (Windows HIP)** with **zero top-1 accuracy degradation** and full **1.3 s WDDM watchdog** recovery.

---

## What Changed vs. Upstream Baseline (`0.1.73`)

1. **Single-Card Resident Programs (`STRATA_SIDE=229`) + Direct RAM Reads (`STRATA_RR=2`)**
   - Ported `rdna_prog.cuh` (bit 32, Q8_0 GDN) and a single-card `rdna_prog2.cuh` (bit 128, Q8_0 dense + int8 HC + mixed-quant `L0-7(23,13) / L8-31(12,13) / L32-39(13,14)` experts + GPU-direct pinned-RAM reads).
   - Fixed unallocated `slot_off_d_` on single-card `STRATA_RR=2` that caused NaN / slow-path fallbacks on variable-size cache slots.
2. **Single-Card 4-Band LRU Read-Through (`STRATA_RT=1`, CLI & `--serve`)**
   - Removed the dual-GPU peer requirement and added 4 size bands (`L0-7 / L8-19 / L20-31 / L32-39`, up to `48/60/60/48 = 216` free slots/window) with isolated 4-group `fetch()` and Q6_K unaligned-tail protection.
   - Wired into `--serve` (covering window warm-up, short-read prompt windows, decode windows, prompt slot borrow/refill `host_res` → `h_rt_res_` resync, and per-window `STRATA_RT_CHECK=1` auditing).
3. **2-Bit Coarse + Exact Refine Search Output Head (`STRATA_H2=1`)**
   - Added **Q8_0 (`type 8`)** exact refine (`h2_exact_q8_0`) alongside Q6_K (`type 14`), verified bit-exact via `STRATA_H2_CHECK=1` (**0/381 top-1 picks differ, 0.0000 max logit error**).
   - Merged the 2,048 always-computed rows (`STRATA_H2_ALWAYS`) into a **single Q8_0 weight load across all `T` tokens** (4–8× less bandwidth at `T=4..8`).
   - Added `h2_alias()` so full-vocab (248,320-token) native DFlash2 **shares the 121 MiB 2-bit plane** for only `+0.5 MiB` VRAM, cutting DFlash2 from **2.12 → 1.24 ms/round (-41%)**, plus `rdna_prog2_tail` Infinity Cache prefetching.
4. **Second DFlash2 Resident Program (`STRATA_DQ=1`) & Broadcast Int8 Prefill (`STRATA_RG=15`)**
   - Ported `rdna_side_dq.cuh` with Windows **1.3 s WDDM watchdog** detection, fallback, and automatic next-request re-enable (`STRATA_DF2_WATCHDOG_INJECT=13` verified).
   - Ported `STRATA_RG=15` (RDNA2 scalar-broadcast int8 prefill GEMM, HC read, routed experts, and int8 QSA prompt attention) with a `L32-39` Q6_K down-projection guard in `native_expert_i8_supported`.

---

## Verified Benchmarks (Single RX 6800 XT 16 GB, Windows HIP, `--kv int8`)

| Workload | Mode | DFlash2 | Throughput | Verification |
|---|---|---:|---:|---|
| Long Code (`--spec 6`, 320 tok) | CLI | **1.241 ms/round** | **216.38 tok/s** | 75.6% accept, 3.67 tok/round |
| Multi-turn Agent (`1,454`-tok prompt) | `--serve` HTTP | — | **213.4 tok/s** | 2,958-slot borrow/refill, `0 BAD` (`STRATA_RT_CHECK=1`) |
| LRU Code (`160` tok) | `--serve` HTTP | — | **188.2 tok/s** | `0 BAD` / `0 ERR` |
| Chinese (`--spec 6`, 320 tok) | CLI | **1.248 ms/round** | **171.72 tok/s** | 62.4% accept, 2.26 tok/round |
| Agent Multi (`--spec 6 / 8`, 320 tok) | CLI | **1.240–1.261 ms/round** | **169.5–174.0 tok/s** | 64.4–74.0% accept |
| Protocol C (`T=1,2,3,4`, 320 tok) | CLI | **1.236 ms/round** | **176.98 tok/s** | **T1 9.97 ms**, follow 16/320 |
| 4,096-token Prefill (`STRATA_RG=15`) | CLI | — | **2,554.2 tok/s** | +18.3% vs `RG=0` (TTFT -236 ms) |
| Watchdog Fault Injection | `--serve` HTTP | — | Phase 13 fallback + auto-recovery | `WD_MATCH=True` |

---

## Recommended Runtime Flags (Single-Card RX 6800 XT)

```bash
STRATA_SIDE=229 STRATA_RR=2 STRATA_RT=1 STRATA_DQ=1 STRATA_H2=1 STRATA_RG=15 \
STRATA_HC_REQ8=1 STRATA_PF=24 STRATA_PF_WAVES=2 STRATA_PF_DF=24 \
STRATA_DENSE_I8=1 STRATA_DENSE_I8_UPMIX=1 STRATA_DF2_HEAD=native STRATA_DF2_ALLOW_HIP=1 \
strata --spec 6 --kv int8 --kv-resident 32768 --max-context 262144 --adapt-swaps 0 \
       --draft dflash2 --draft-tap block-input --draft-fallback none ...
```

Full engineering report, commit log, and troubleshooting notes: [docs/RDNA2_LEAP_RX6800XT_REPORT.md](docs/RDNA2_LEAP_RX6800XT_REPORT.md).

---

## License & Credits

- Licensed under the **MIT License** — see [LICENSE](LICENSE).
- All original engine architecture and upstream RDNA2 Leap designs belong to [Niko1221/Strata](https://github.com/Niko1221/Strata) and its contributors.
