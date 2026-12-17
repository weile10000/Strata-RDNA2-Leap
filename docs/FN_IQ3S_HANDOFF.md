# FN IQ3_S 下一会话交接（2026-12-17）

## 0. 先读哪些

- 主记录：[FN_IQ3S_EXPERIMENT.md](FN_IQ3S_EXPERIMENT.md)，尤其 **§0.3（ADAPT_FETCH 突破）、§0.4（第二轮 RT 调参/租约）、§0.5（官方 0.2.33 评估与分支决策，最新）**。
- 评估分析（工作区默认目录）：`C:\Users\weile\Documents\deepseek-harness\default-workspace\Strata-RDNA2-Leap_迁移评估_Qwen3.8-Flash-Next-IQ3_S.md`（早期评估，结论已被 §0.3–0.5 更新：不写 lp2）。
- 代码仓库：`E:\Strata-leap-round3`，分支 `exp/fn-iq3s-leap`；最新代码提交 `d9c9dc2`（本次文档更新在其后），已推送 GitHub `weile10000/Strata-RDNA2-Leap`。
- 未跟踪的原始基准日志/脚本在 `E:\Strata-leap-round3\bench-fn\`（由 `.gitignore` 忽略，未入库，可作为复跑参考）。

## 1. 当前结论与资产

### 已验证有效的 RT 配置（官方 0.1.58，生产二进制不动）

```text
STRATA_ADAPT_FETCH=1
--adapt-every 1
--pcie-frac 0.40
```

- 基础环境 `STRATA_ROUTE_TAIL_SKIP=0`、`STRATA_ROCBLAS_TUNING=E:\Strata-0225\rocblas-tables-flash`、`STRATA_HIP_PROMPT_F16=1`、`STRATA_HC_Q8=1`；MTP `E:\Strata-data\mtp\rt`、`--spec 4 --spec-min-p 0.5`、`--kv int8 --kv-resident 32768 --max-context 262144 --vram-reserve-mib 1600 --prefill auto:16384`。
- 独立可用 profile：`experiments/fn_iq3s/readthrough.json`（已更新含 `--pcie-frac 0.40`），启动器 `experiments/fn_iq3s/run_readthrough.cmd`，实测 serve 返回 `OK`。
- 384-token `prompt_long_code` 矩阵（官方0.1.58，2轮）：默认 50.36；FETCH1+adapt4 60.28；FETCH1+adapt1 **62.12**；FETCH2 各组约60–61未胜出。
- 512-token：默认间隔控制53.83，FETCH1 60.71（+12.8%）。原始默认约50，强配置约62–65 tok/s（不同轮次/CPU状态有波动）。pcie-frac 0.40 在确认组64.57/65.73/63.65/63.64最稳；0.35有更高峰但不稳；0.75/1.0显著慢。
- 正确性审计（官方0.1.58，FETCH1 adapt1）：4149准入槽读回0差异，22窗口residency0 mismatch；非bit-exact，需质量评测。

### 自编工程状态（`exp/fn-iq3s-leap`，基于 fork engine0.1.73）

- `build-fn-iq3s/`：自编 flash_next engine0.1.73，可载 IQ3_S；构建脚本 `build_fn_iq3s.cmd`。旧 `build-r3` 为 q4_lite。
- `rdna_mmvq.cu`/`rdna_gemm.cu`：FN安全门（旧 Qwen4 常驻位在 flash_next 禁用；RG 只留 bit1）。RG=1 实测命中48个 Q8_0 输出投影但误差偏大（最大token约12.8%），未默认启用。
- 租约原型：`STRATA_ADAPT_FETCH_LEASE=N`（默认0关闭，上限255）已实现并编译审计（4295槽0差异），但性能仅噪声边缘（lease2中位62.18 vs lease0 61.52，约+1%不显著），**不进推荐 profile**。
- **未实现自写 `lp2/RR=2/RT=1` 内核**；事实证明现成 `ADAPT_FETCH` 读穿已取得主要收益，不再优先写内核。

### 官方 v0.2.33 / engine 0.1.83 评估（已完成，见 §0.5）

- 官方隔离探针：`E:\Strata-upstream-probe`（partial clone），最新 `origin/main`=`4f07a6b1821ddb9f367ed113d68341d7761b1ceb`，tag `v0.2.33`。
- 已下载解压但**未安装**：`E:\Strata-upstream-probe\artifacts\engine0183\strata.exe`（官方0.1.83，gfx1030/31/32，ROCM10.2）。
- 结果（同一强配置384 token）：旧官方0.1.58 66.53/64.58；新0.1.83默认自动RDNA2预设 48.74/45.64/47.50（回退~28%）；新0.1.83 `STRATA_RDNA2_PERF=0` 65.06/65.30（与旧持平）。
- 负项：`STRATA_SH_STREAM=1` 约55、`STRATA_SIDE_MIXER=2` 约52.5。正向单项 B6/Q80/FUSE 等最高67.57但组合复测65–66，未稳定证明增益；`STRATA_HIP_MMVQ_IL=1` 无益（63.01/65.4）。新引擎若跑IQ3_S必须显式 `STRATA_RDNA2_PERF=0`。
- 官方卖点 AMD one engine 是把官方 Qwen4 `.strata` 档位在RDNA2等移到主引擎（官方RX6700XT Compact大幅提升，答案不变）；不适用自定义q4_lite pack或已在主引擎的IQ3_S。WMMA新tile仅gfx11/gfx12，gfx1030不支持。DFlash2在RX6000比MTP慢1–9%，不用。

## 2. 已决定的分支策略（下一步执行）

1. **不 literal rebase 当前 `exp/fn-iq3s-leap` 到上游。** fork根`4b33305`是isolated copy，无共同祖先；fork master 17个自提交；上游main 5708提交且没有`rdna_prog*.cuh`/`rdna_gemm.cu`等定制文件。保留当前分支为 Qwen4-Leap 实验档案与回退。
2. **新建 `exp/fn-iq3s-upstream`，直接锚定官方 `v0.2.33`（`4f07a6b`）。** 从上游干净树开分支，只移植 FN/IQ3_S 需要的文档、复现脚本、profile 和极小补丁；以后 rebase 上游只重放很小增量。
3. 上游分支目标 profile：官方0.1.83（或规范安装路径）+ `STRATA_RDNA2_PERF=0` + `STRATA_ADAPT_FETCH=1 --adapt-every 1 --pcie-frac 0.40`。不要照搬旧 fork 的代码改动/RG/租约，除非逐项有需要且复测。

## 3. 下一会话建议任务顺序

1. 在官方 v0.2.33 新分支 `exp/fn-iq3s-upstream`（上游完整代码）移植本交接/实验文档、独立profile、基准脚本。若用现有 `E:\Strata-upstream-probe`，注意它只是sparse probe且未配置为开发工作树；优先在 fork 中fetch tag或另建完整worktree。
2. 先用隔离官方0.1.83可执行文件验证新profile（Terminal serve能启动、日志有 `STRATA_RDNA2_PERF=0` 无preset ON、大页成功、返回正常），再决定是否把官方升级/自编更新。生产 `E:\Strata-0225`、旧0.1.58、`E:\Strata-data`、Qwen4 q4_lite 不动。
3. 可选：在安静环境对正向开关 `B6_MMVQ_ROWS=1`/`Q80_ROWS1=1`/`FUSE_WAIT=1`/`FUSE_HITS=1`（不加SH_STREAM、SIDE_MIXER2、HIP_MMVQ_IL、GR_RDNA）做正式ABBA多轮；没稳定收益则不加。
4. 继续做更长多轮/质量评测（RT非bit-exact）、更新profile；未来可将pcie自动份额/负预设自动规避写入上游分支小补丁。

## 4. 复现/实验注意

- **锁页QC**：有效日志必须有 `cudaHostRegister PORTABLE ok` / `large pages (2097152 B)`；出现 `cudaHostRegister of the whole arena FAILED` 该轮作废并新进程重试。历史上47–52的多个异常低值源于此。
- **进程管理**：后台基准 kill wrapper 后可能遗留 `strata.exe` 子进程；开下一组前确认 `Get-Process strata` 无自己残留，否则会抢46GB内存/GPU导致假慢。
- **CPU宿主噪声**：同配置 decode可差数tps；查日志 `pool multi gate/up` 正常约22–24ms/round，受扰可到31ms（decode掉到52）。关键比较用随机顺序多轮、中位数，不拿单轮下定论。
- 参考基准脚本位于 `bench-fn\`：`bench_rt_matrix.py`（配置矩阵）、`bench_pcie.py`/`bench_pcie_low.py`/`bench_pcie_confirm.py`、`bench_lease.py`/`bench_lease_confirm.py`、`bench_0183.py`/`bench_0183_perf.py`/`bench_rdna2_flags.py`/`bench_rdna2_good.py`。均可用 ComfyUI Python `E:\ComfyUI-ROCm\python_env\python.exe` 跑；含路径假设E盘。
- 原始日志在 `bench-fn\rt-matrix\`、`rt-pcie\`、`rt-pcie-low\`、`rt-pcie-confirm\`、`rt-lease\`、`rt-lease-confirm\`、`rt-routewin\`、`official0183\`、`official0183-perf\`、`rdna2-flags\`、`rdna2-combo\`。
- 当前忽略目录 `bench-fn/` 仍是未跟踪状态，勿误提交日志；新增文档/配置要正常commit/push。
