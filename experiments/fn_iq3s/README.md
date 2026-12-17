# FN IQ3_S read-through experiments (upstream-anchored)

This directory is the isolated experiment asset set for Qwen3.8-Flash-Next IQ3_S on
RX 6800 XT (gfx1030, Windows HIP), anchored directly on official Strata `v0.2.33`
(`4f07a6b1821ddb9f367ed113d68341d7761b1ceb`). It is not part of the production install.

## Files

- `upstream0183.json` — target profile: isolated official engine 0.1.83 from
  `E:\Strata-upstream-probe\artifacts\engine0183\strata.exe`, `STRATA_RDNA2_PERF=0`,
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
- `prompt_long_code.txt` — fixed 75-token prompt used by the reported numbers.

## Reproduce

Run from the repository root (`E:\Strata-leap-upstream`). Use the installed Control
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
```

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

Never modify `E:\Strata-0225`, the official 0.1.58 binary/profile, `E:\Strata-data` or
Qwen4 q4_lite. The 0.1.83 engine exists only under `E:\Strata-upstream-probe\artifacts`.
Do not port the old fork's RG / lease / resident code here without per-item validation.
`bench-fn/` is ignored by git (logs stay local).
