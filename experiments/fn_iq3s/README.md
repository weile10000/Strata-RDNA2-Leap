# FN IQ3_S read-through experiments (upstream-anchored)

This directory is the isolated experiment asset set for Qwen3.8-Flash-Next IQ3_S on
RX 6800 XT (gfx1030, Windows HIP), anchored directly on official Strata `v0.2.33`
(`4f07a6b1821ddb9f367ed113d68341d7761b1ceb`). It is not part of the production install.

## Files

- `upstream0183.json` — target profile: isolated official engine 0.1.83 from
  `E:\Strata\upstream-probe\artifacts\engine0183\strata.exe`, `STRATA_RDNA2_PERF=0`,
  `STRATA_ADAPT_FETCH=1`, `--adapt-every 1`, `--pcie-frac 0.40` and the rest of the
  verified read-through strong config (MTP spec4, int8 KV, 262144 context, ...).
- `readthrough-0158.json` — the old official 0.1.58 control profile, same args/env
  except the 0.1.83-only `STRATA_RDNA2_PERF=0`.
- `run_upstream0183.cmd` / `run_readthrough_0158.cmd` — Terminal serve launchers.
- `bench_readthrough.py` — stdlib-only benchmark runner: `pair` (0.1.58 vs 0.1.83),
  `matrix` (STRATA_ADAPT_FETCH x --adapt-every), `pcie` (--pcie-frac sweep),
  `flag` (ABBA for one env flag on the new arm).
- `smoke_serve.py` — Terminal serve smoke: reads the engine child env via psutil,
  sends one short /v1/chat/completions request, checks logs, stops the server tree.
  It accepts the auto policy log lines when `STRATA_FN_IQ3S_AUTO=1` is in the profile.
- `quality_multiturn.py` — 8K-token four-turn quality check (needle retrieval -> memory ->
  arithmetic -> Python function), rule-scored, thinking off, temperature 0.
- `upstream0183-auto.json` — **canonical base profile (promoted 2026-12-17, §0.34)**: patched
  `build-fn-iq3s` engine, `STRATA_FN_IQ3S_AUTO=1`, no explicit `STRATA_RDNA2_PERF` /
  `--pcie-frac`. Adopted shared gains: `--vram-reserve-mib 400`, `--expert-profile
  experiments/fn_iq3s/expert-profile-knapsack.bin`, `STRATA_TSUM=1`, `STRATA_FUSE_CONVAB=1`
  (old→new 384 ABBA +8.4%; 8K four-turn quality 4/4; Terminal serve smoke ok).
  Resident/claim/DENSE_I8/QSA_FUSE_GQ/megakernel/HC_PERSIST stay opt-in and are NOT in it.
- `bench_auto_policy.py` — explicit official 0.1.83 profile vs the auto profile ABBA.
- `build_fn_iq3s_upstream.cmd` — Windows HIP build of the patched engine (gfx1030,
  flash_next, same flags as the 0.1.83 release build). The local build also includes
  the chunked 512 MiB large-page commit (upstream PR #9504 idea) that works around
  Windows `VirtualAlloc error 1450` fragmentation; the log keeps `large pages (2097152 B)`
  and adds `large-page arena: committed ... in 94 x 512 MiB pieces`.
- `prompt_long_code.txt` — fixed 75-token prompt used by the reported numbers.

## Reproduce

Run from the repository root (`E:\Strata\leap-upstream`). Use the installed Control
Python (it has the Terminal server dependencies); bench_readthrough.py itself only
needs the standard library.

```powershell
$py = 'C:\Users\weile\AppData\Local\Strata\components\control\0.1.58\python\python.exe'

# Terminal serve smoke (private port 8090, evidence in bench-fn/serve-smoke-0183.json)
& $py experiments/fn_iq3s/smoke_serve.py

# Small paired old/new check (default order old,new,new,old,old,new; 384 tokens)
& $py experiments/fn_iq3s/bench_readthrough.py pair --max-new 384

# Optional read-through matrix / pcie sweep on the old 0.1.58 arm
& $py experiments/fn_iq3s/bench_readthrough.py matrix --arm old --repeats 2
& $py experiments/fn_iq3s/bench_readthrough.py pcie --arm old --fracs 0.30,0.35,0.40

# Optional ABBA for a positive flag on the new 0.1.83 arm
& $py experiments/fn_iq3s/bench_readthrough.py flag --env STRATA_B6_MMVQ_ROWS=1

# 8K four-turn quality check (use readthrough-0158.json for the old arm)
& $py experiments/fn_iq3s/quality_multiturn.py --profile experiments/fn_iq3s/upstream0183.json --port 8091

# Build the patched auto-policy engine, then its smoke and explicit-vs-auto ABBA
cmd /c experiments\fn_iq3s\build_fn_iq3s_upstream.cmd
& $py experiments/fn_iq3s/smoke_serve.py --profile experiments/fn_iq3s/upstream0183-auto.json --out bench-fn/serve-smoke-auto-0183.json --ready-file bench-fn/serve-ready-auto-0183.json --server-log bench-fn/serve-smoke-auto-0183.console.log
& $py experiments/fn_iq3s/bench_auto_policy.py --max-new 384
# optional: same-build explicit control (temporary profile) via
#   --explicit-profile bench-fn\upstream0183-patched-explicit.json
```

`STRATA_FN_IQ3S_AUTO=1` (opt-in, default off) turns on the target-specific policy in
`generate.cpp` only for the flash_next geometry + Qwen3.8-Flash-Next/IQ3_S name +
discrete gfx103x: RDNA2 preset off and `--pcie-frac 0.40` default. Explicit
`STRATA_RDNA2_PERF` / `--pcie-frac` still win.

Terminal serve manually:

```powershell
& $py terminal/strata.py serve --profile experiments/fn_iq3s/upstream0183.json --port 8090
```

## QC gate (enforced by bench_readthrough.py)

A run is valid only when its log contains `cudaHostRegister PORTABLE ok` and
`large pages (2097152 B)`, does not contain `cudaHostRegister of the whole arena FAILED`,
contains the expected engine version (0.1.58 / 0.1.83), and for 0.1.83 does not contain
`RDNA2 perf preset ON` (the profile sets `STRATA_RDNA2_PERF=0`; the script refuses to
run the new arm without it). Invalid pinned-arena attempts are retried as a fresh
process (default 4 attempts) and excluded from medians. Each record includes
`invalid_attempts` and `leftover_strata`.

## Guard rails

Never modify `E:\Strata\0225`, the official 0.1.58 binary/profile, `E:\Strata-data` or
Qwen4 q4_lite. The 0.1.83 engine exists only under `E:\Strata\upstream-probe\artifacts`.
Do not port the old fork's RG / lease / resident code here without per-item validation.
`bench-fn/` is ignored by git (logs stay local).
