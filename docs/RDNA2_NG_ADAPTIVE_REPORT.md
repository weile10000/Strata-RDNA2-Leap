# 第四轮 RDNA2 多 CU 自适应优化与验收报告（RX 6000 系列 / `gfx1030`）

- **时间**：2026-12-15
- **分支**：`exp/rdna2-ng-adaptive`（基于 `3f2929b` / `rx6800xt-leap-r3-final`）
- **测试平台**：单卡 AMD Radeon RX 6800 XT 16 GB（`gfx1030`，36 WGP / 72 CU，128 MB Infinity Cache，512 GB/s GDDR6，Windows HIP）
- **独立产物**：`E:\Strata-leap-round3\dist-r3-leap\strata-windows-x64-hip\strata.exe`
- **红线遵守**：未改动 `E:\Strata-0225\qwen4-abl*.json`、`E:\Strata-data`、`E:\Strata-0225\dist`、`dist`、`dist-r3`；保留 1.3s WDDM Watchdog，未改 TDR。

---

## 1. 关键硬件发现：ROCm HIP `multiProcessorCount` 在 RDNA2 上回报 WGP 数

在 Windows HIP / ROCm 上查询 `cudaDeviceProp::multiProcessorCount`（或 `cudaDevAttrMultiProcessorCount`）时，RDNA2（`gfx10xx`，`prop.major == 10`）回报的是 **WGP 数（每 WGP 含 2 个 CU）**，而非物理 CU 数：

| 型号 | 物理 CU | `multiProcessorCount` (WGP) | 计算公式 (`major == 10`) | `h2_scan` WG | `rdna_prog2` 自适应 `NG` |
|---|---:|---:|---|---:|---:|
| RX 6700 XT (`gfx1031`) | 40 | 20 | `mp * 2 = 40` | 40 | **40**（与上游完全一致） |
| RX 6800 (`gfx1030`) | 60 | 30 | `mp * 2 = 60` | 60 | **60** |
| **RX 6800 XT (`gfx1030`)** | **72** | **36** | `mp * 2 = 72` | **72** | **60**（实测优于 72，支持 `STRATA_NG` 覆盖） |
| RX 6900 / 6950 XT (`gfx1030`) | 80 | 40 | `mp * 2 = 80` | 80 | **72**（90% CU，留 8 个半 WGP 隔离） |

> 若直接按 `multiProcessorCount` 判定而不乘 2，RX 6800 XT 会被误判为 36 CU 而落入 `<=40` 档位。本改动在 `prop.major == 10` 时统一换算为物理 CU 数 `cu = mp * 2`，并在启动日志中明确打印 `WGP / CU`。

---

## 2. Step 1a：`rdna_head.cu` 动态 CU 启动（Commit `36c02ef`）

- **改动**：将 `h2_scan`、`h2_scan_any`、`h2_top16` 的启动网格从写死 `<<<40, 256>>>` 改为 `h2_scan_wg()` 动态读取物理 CU 数（RX 6800 XT 自动启动 `72 WG`，支持 `STRATA_H2_SCAN_WG` 环境变量覆盖做 A/B 对照）。
- **零偏差验收（`STRATA_H2_CHECK=1`，自动 72 WG）**：
  - `strata h2: scan grid 72 WG (device 36 WGP / 72 CU)`
  - `strata h2 check: 123 rows: 0 picks differ, 1 top-20 lists miss a token (6.22e-05 of the mass a row), logits off by 0.0000 at most`
- **协议 C 同口径 A/B（2 轮均值，`NG=40` 下仅切换 `STRATA_H2_SCAN_WG=40` vs `72`）**：
  - `40 WG`：T1 10.17 / T2 12.96 / T3 14.39 / T4 17.72 ms，DFlash2 1.256 ms，**174.35 tok/s**
  - `72 WG`：T1 10.15 / T2 12.92 / T3 14.24 / T4 17.67 ms，DFlash2 1.259 ms，**175.38 tok/s (+0.6%)**，0 Watchdog、0 退化。

---

## 3. Step 1b：`LP_PROF` 微秒级逐 Phase 拆账（RX 6800 XT，`NG=40` 基线）

在 `rdna_mmvq.cu` 中补充 `#ifdef LP_PROF` 主机侧聚合（稳态 25 窗口均值，`s_memrealtime` 100 MHz = 0.01 μs/tick），对 `T = 1, 2, 4, 6, 8` 逐 Phase 拆账如下（`WALL_us` 为 39 层累计端到端墙钟，`WG_SUM_us` 为全部活跃 WG 耗时之和，`EFF_WG = WG_SUM / WALL`）：

| Phase | 层数 | T=1 WALL (μs) | T=2 WALL (μs) | T=4 WALL (μs) | T=6 WALL (μs) | T=8 WALL (μs) | 作业数 `J` | 瓶颈属性判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`P_GU`** | 39 | **3,621** (16.3 WG) | **5,155** (19.3 WG) | **8,989** (22.3 WG) | **12,887** (18.4 WG) | **17,251** (16.3 WG) | 74–196 | **头号大头（43–65%）**：驻留专家算力/IC + PCIe `fetch()` |
| **`P_DN`** *(实际 `down`)* | 39 | ~690 (`WG/32`) | ~1,093 (`WG/32`) | ~1,925 (`WG/32`) | ~2,830 (`WG/32`) | ~4,261 (`WG/32`) | 32 + 8 | **二号大头（8–16%）**：T=4..8 有效带宽 149–235 GB/s |
| **`P_QZ`** | 29 | **1,441** (34.9 WG) | **1,394** (34.4 WG) | **1,274** (33.9 WG) | **1,174** (33.0 WG) | **1,196** (31.1 WG) | `NG` (40) | **IC 命中（~608 GB/s > GDDR6 512）**，扩 `NG` 直接受益 |
| **`P_OUT`** | 39 | **564** (30.3 WG) | **549** (28.9 WG) | **499** (30.1 WG) | **510** (30.6 WG) | **507** (28.8 WG) | `NG` (40) | **IC 命中（~695 GB/s > GDDR6 512）**，扩 `NG` 直接受益 |
| **`P_QA`** | 10 | **438** (31.7 WG) | **423** (31.0 WG) | **416** (30.2 WG) | **425** (29.3 WG) | **433** (28.3 WG) | **120** | 120 作业：`NG=40` 跑 3 波，**`NG=60` 恰好 2 满波** |
| `P_REC` | 29 | 174 | 264 | 412 | 547 | 702 | 32 | 模型固定 32 个 GDN head |
| `P_D0/U0/D1/U1` | 39 | 415 | 501 | 672 | 935 | 1,132 | 36/32 | 已贴近 512 GB/s GDDR6 带宽墙（~520 GB/s），**不盲目拆分** |
| 其余 (`N0/N1/RT/BELL/QSA*`) | — | ~800 | ~800 | ~850 | ~920 | ~1,000 | — | 占比 <6%，无需改造 |
| **整程序墙钟 `avg_prog_wall`** | 40 | **8,333 μs** | **10,337 μs** | **15,178 μs** | **20,380 μs** | **26,690 μs** | — | — |

> 注：`LP_PROF` 原始日志中 `P_DN` 的 `pmax - pmin` 包含提前启动的 8 个 `helped` 空作业（在 `P_GU` 之前就触发），因此上表按 `WG_SUM_us / 32` 还原实际 `down` 计算时长（与 `avg_prog_wall` 严丝合缝）。

---

## 4. Step 2：`rdna_prog2.cuh` 运行时 `NG` 参数化与实测止损结论（Commit `e5e364c`）

### 4.1 架构设计（零代码膨胀）
- 将 `NG` 从编译期写死 `40` 改为 `Run::ng` 运行时标量参数（仍仅实例化 8 个 `prog_kernel<1..8>`，编译时间与 32 KB WGP 指令缓存零膨胀）：
  - `P_PL`（PLE n-gram 块）保持 `PLJ = 40` 固定作业（8 value + 32 key），防止越界；
  - `P_QZ` 与 `P_OUT` 的作业数与行切分公式改为按 `run.ng` 等分（`ng = 40` 时与上游 `div5` 完全等价）；
  - `rahead` 预取步幅与 `prog2_segs` / `r.look` 同步按 `prog2_ng()` 缩放；
  - 4-group `fetch()` 隔离与 1.3s Watchdog 机制保持不变。

### 4.2 诚实止损：为什么放弃 `P_DN` 64-job（`down64`, `U=2`）拆分
- 曾实现并实测将 `P_DN` 从 32 jobs（64 dims/job, `U=4`）细化为 64 jobs（32 dims/job, `U=2`）：
  - **实测结果**：在 RX 6800 XT 上，`NG=72 + down64 (U=2)` 协议 C 仅 **183.97 tok/s**；移除 `down64` 恢复单波 `U=4` 后，`NG=72` 立刻升至 **186.43 tok/s (+2.46 tok/s)**，而 **`NG=60`（单波 `U=4`）达到 188.83 tok/s (+4.86 tok/s)**。
  - **根因**：`dn_walk` 中每次加载 `a.rec`、`a.hq` 隐藏层激活以及计算 K-quant `ms`（`dot16(ones, ...) + ilev`）均摊在 `U` 个输出行上；将 `U` 从 4 减半至 2 会使激活读取量与 `ms` 算力开销翻倍，同时增大 32 KB ICache 压力。因此果断止损回退 `down64`，保留最干净的 `U=4` 实现。

### 4.3 为什么 72-CU RX 6800 XT 上 `NG=60` 优于 `NG=72`
在同为 `U=4` 单波 `P_DN` 的条件下，协议 C 实测对比：
- `NG=40`：T1 9.89 / T2 12.64 / T3 13.83 / T4 17.23 ms，**179.53 tok/s**
- **`NG=60`**：T1 **9.31** / T2 **11.97** / T3 **13.20** / T4 **16.47** ms，**188.83 tok/s (+5.2%)**
- `NG=72`：T1 9.44 / T2 12.13 / T3 13.38 / T4 16.72 ms，**186.43 tok/s (+3.8%)**

`NG=60` 胜出的三点硬件原因：
1. **`P_QA`（120 作业）完美整除**：`120 / 60 = 2.0` 满波，无 `NG=72` 第二波仅 48 作业、24 WG 闲置的尾波失衡；
2. **WGP 对内争用与 `fetch()` 隔离**：RX 6800 XT 共 36 个 WGP，`NG=60` 留出 12 个仅跑单 WG 的 WGP，降低同 WGP 双 WG 的 ALU/LDS/L1/ICache 争用，并减少 4 个 PCIe `fetch()` 组与计算组同 WGP 碰撞的概率；
3. **Barrier 原子争用更低**：每窗口 40 层 × 22 Phase = 880 次栅栏，60 WG 比 72 WG 减少 17% 的 `ctl.next / ctl.done` 原子与 `inv()` 刷新压力。

据此设定 RX 6000 全系自适应默认档位（支持 `STRATA_NG` 随时覆盖）：
- `cu <= 40`（RX 6700 XT）→ `40`
- `41 <= cu <= 76`（RX 6800 / RX 6800 XT）→ **`60`**
- `cu >= 77`（RX 6900 / 6950 XT）→ **`72`**

---

## 5. Step 3：同口径全栈 A/B 验收（`NG=40` vs 自动 `NG=60`，全量日志位于 `F:\本地大模型优化\bench\runs_round4\`）

公共全栈配置：`STRATA_SIDE=229 STRATA_RR=2 STRATA_RT=1 STRATA_DQ=1 STRATA_H2=1 STRATA_RG=15 STRATA_HC_REQ8=1 STRATA_PF=24 STRATA_PF_WAVES=2 STRATA_PF_DF=24 --kv int8 --kv-resident 32768 --max-context 262144 --adapt-swaps 0`。

### 5.1 协议 C（320 tokens，确定性 `STRATA_SPEC_T_CYCLE=1,2,3,4`）

| 批次 | 臂 | T1 (ms) | T2 (ms) | T3 (ms) | T4 (ms) | DFlash2 | **Decode (tok/s)** | follow 差异 | 对比 `NG=40` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 批次 1 (`step2`) | `STRATA_NG=40` | 9.89 | 12.64 | 13.83 | 17.23 | 1.238 | 179.53 | 16/320 | 基线 |
| 批次 1 (`step2`) | **`NG=60`** | **9.31** | **11.97** | **13.20** | **16.47** | 1.232 | **188.83** | 17/320 | **+9.30 tok/s (+5.2%)** |
| 批次 1 (`step2`) | `STRATA_NG=72` | 9.44 | 12.13 | 13.38 | 16.72 | 1.214 | 186.43 | 16/320 | +6.90 tok/s (+3.8%) |
| 批次 2 (`step3`) | `STRATA_NG=40` | 10.12 | 12.86 | 14.06 | 17.52 | 1.236 | 176.65 | 13/320 | 基线 |
| 批次 2 (`step3`) | **自动 (`NG=60`)** | **9.89** | **12.50** | **13.73** | 17.65 | 1.291 | **179.33** | 16/320 | **+2.68 tok/s (+1.5%)** |
| 批次 2 (`step3`) | `STRATA_NG=72` | 9.76 | 12.52 | 13.79 | 17.38 | 1.243 | 180.29 | 18/320 | +3.64 tok/s (+2.1%) |
| **双批均值** | **`NG=40` → `NG=60`** | **10.01 → 9.60** | **12.75 → 12.24** | **13.95 → 13.47** | **17.38 → 17.06** | — | **178.09 → 184.08** | 无退化 | **+5.99 tok/s (+3.4%)** |

### 5.2 真实贪心 `--spec 6 / 8`（320 tokens，无 oracle，`--vram-reserve-mib 1536`）

| 场景 | 模式 | `STRATA_NG=40` | **自动 `NG=60`** | 提升 | 稳定性 |
|---|---|---:|---:|---:|---|
| `prompt_long_code.txt` | `--spec 6` | 212.03 tok/s | **217.16 tok/s** | **+5.13 tok/s (+2.4%)** | 0 崩溃 / 0 NaN / 0 WD |
| `prompt_chinese.txt` | `--spec 6` | 149.07 tok/s | **150.61 tok/s** | **+1.54 tok/s (+1.0%)** | 0 崩溃 / 0 NaN / 0 WD |
| `prompt_agent_multi.txt` | `--spec 6` | 161.33 tok/s | **165.27 tok/s** | **+3.94 tok/s (+2.4%)** | 0 崩溃 / 0 NaN / 0 WD |
| `prompt_agent_multi.txt` | `--spec 8` | 149.71 tok/s | **156.88 tok/s** | **+7.17 tok/s (+4.8%)** | 0 崩溃 / 0 NaN / 0 WD |

### 5.3 `--serve` 多请求链路（`STRATA_RT_CHECK=1` 逐窗审计）

| 请求 | Prompt / Gen | `STRATA_NG=40` | **自动 `NG=60`** | 提升 | 审计结果 |
|---|---|---:|---:|---:|---|
| `math1` | 41 / 26–30 tok | 106.9 tok/s (`410`) | **118.6 tok/s** (`410`) | **+10.9%** | `0 BAD / 0 non-finite / 0 WD` |
| `long_agent` | 1,665 / 200 tok | 126.9 tok/s (2.89 s) | **135.4 tok/s** (2.74 s) | **+6.7%** | `0 BAD / 0 non-finite / 0 WD` |
| `lru_code` | 50 / 200 tok | 126.1 tok/s (1.83 s) | **135.5 tok/s** (1.70 s) | **+7.5%** | `0 BAD / 0 non-finite / 0 WD` |
| `math2` | 41 / 26 tok | 100.0 tok/s (`410`) | **104.4 tok/s** (`410`) | **+4.4%** | `0 BAD / 0 non-finite / 0 WD` |

---

## 6. 本轮 Git 提交记录（`exp/rdna2-ng-adaptive`）

| Commit | 内容 | 涉及文件 |
|---|---|---|
| `36c02ef` | `rdna_head.cu`：`h2_scan` / `h2_scan_any` / `h2_top16` 按物理 CU 数动态启动（RDNA2 `2 * WGP`），支持 `STRATA_H2_SCAN_WG` 覆盖 | `engine/src/kernels/cuda/rdna_head.cu` |
| `e5e364c` | `rdna_prog2.cuh` + `rdna_mmvq.cu`：运行时 `Run::ng` 参数化（40 / 60 / 72）、RX 6000 物理 CU 自动选档（`STRATA_NG` 可覆盖）、可选 `#ifdef LP_PROF` 主机侧逐 Phase 汇总 | `engine/src/kernels/cuda/rdna_prog2.cuh`, `engine/src/kernels/cuda/rdna_mmvq.cu` |
