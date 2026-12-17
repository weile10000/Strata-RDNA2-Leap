# FN IQ3_S 下一会话交接（2026-12-17 下午）

## 0. 先读哪些

- 主记录：[FN_IQ3S_EXPERIMENT.md](FN_IQ3S_EXPERIMENT.md)，尤其 **§0.6（最新：上游锚定分支、serve 冒烟、配对复核）**；§0.3–0.5 是旧 fork 的历史实验。
- 当前工作树：`E:\Strata-leap-upstream`，分支 `exp/fn-iq3s-upstream`，直接锚定官方 tag `v0.2.33` / `4f07a6b1821ddb9f367ed113d68341d7761b1ceb`。
- 旧分支档案：`E:\Strata-leap-round3`，`exp/fn-iq3s-leap`（Qwen4-Leap，保留不删；最新 6a7ca76）。
- 原始日志在各工作树的忽略目录 `bench-fn/`（未入库）。早期评估文档：`C:\Users\weile\Documents\deepseek-harness\default-workspace\Strata-RDNA2-Leap_迁移评估_Qwen3.8-Flash-Next-IQ3_S.md`（结论已被 §0.3–0.5 更新）。
- 上游只读探针/隔离件：`E:\Strata-upstream-probe\artifacts\engine0183\strata.exe`（官方 0.1.83，未安装、未替换 0.1.58）。

## 1. 当前状态（exp/fn-iq3s-upstream）

- 分支从官方 v0.2.33 干净树建立，只加文档/实验资产和 `.gitignore` 的 `/bench-fn/`。**未移植** fork 的 RG、租约、常驻/内核代码；engine/terminal 源码与 v0.2.33 一致。
- 目标 profile：`experiments/fn_iq3s/upstream0183.json`（隔离 0.1.83 exe + `STRATA_RDNA2_PERF=0` + `STRATA_ADAPT_FETCH=1` + `--adapt-every 1 --pcie-frac 0.40`；其余强配置沿用旧 readthrough.json：route tail skip 0、rocBLAS tuning、HIP prompt f16、HC_Q8、PIN_BY_NEED=0、MTP spec4、int8 KV、262144 context 等）。旧 0.1.58 对照：`experiments/fn_iq3s/readthrough-0158.json`。
- 复现脚本：`experiments/fn_iq3s/bench_readthrough.py`（pair/matrix/pcie/flag，QC + 重试）；`smoke_serve.py`；固定 75-token prompt；`run_upstream0183.cmd` / `run_readthrough_0158.cmd`；说明见 `experiments/fn_iq3s/README.md`。
- Terminal serve 冒烟（通过）：上游 Terminal 0.2.33（用 Control 0.1.58 Python）serve 成功；psutil 读回引擎子进程 env 含 `STRATA_RDNA2_PERF=0`；日志有 `cudaHostRegister PORTABLE ok; large pages (2097152 B)`、`session is up (engine 0.1.83)`，无 `RDNA2 perf preset ON`；短请求 HTTP 200 返回“正常”（22 generated / 58 prompt）。无残留 strata.exe。
- 0.1.58 vs 0.1.83 小型配对（384 token，10 轮有效）：old 中位 63.48，new 中位 61.28 tok/s（-3.5%，小样本、有宿主噪声）；与上一轮“关预设约持平”一致，未见净增益。0.1.83 必须 `STRATA_RDNA2_PERF=0`，否则默认自动 RDNA2 预设约 28% 回退（§0.5）。
- 旧 0.1.58 强配置历史结果：FETCH1 + adapt-every 1 + pcie-frac 0.40 约 62–65 tok/s（相对默认 50 左右提升）；非 bit-exact；审计 0 差异。见 §0.3–0.4。

## 2. 不要做 / 约束

- 不改 `E:\Strata-0225`、官方 0.1.58 二进制/profile、`E:\Strata-data`、Qwen4 q4_lite；官方 0.1.83 仅在隔离目录。
- 不默认移植旧 fork 的 RG/租约/常驻代码（未逐项验证）。
- 锁页 QC：有效轮必须有 `cudaHostRegister PORTABLE ok` 与 `large pages (2097152 B)`；出现 `cudaHostRegister of the whole arena FAILED` 的轮次作废，用新进程重试。
- 后台基准结束确认 `Get-Process strata` 无残留；`bench_readthrough.py` 每轮记录 `leftover_strata`。
- 不把 bench-fn 日志提交；它已在 `.gitignore`。

## 3. 下一步可选实验

1. 正向小开关正式 ABBA：`bench_readthrough.py flag --env STRATA_B6_MMVQ_ROWS=1`（Q80/FUSE_WAIT/FUSE_HITS 同）；不加 SH_STREAM/SIDE_MIXER=2/HIP_MMVQ_IL/GR_RDNA。没有稳定收益不加。
2. 更长多轮/质量评测（读穿非 bit-exact），固定问题集对比。
3. 目标专属自动 PCIe / 负 preset 规避策略（在 0.1.83 上游分支上做小补丁）。
4. 若继续做上游升级，保持 `exp/fn-iq3s-upstream` 小增量，方便 rebase。
