# 第三轮 RDNA2 Leap 主干移植与验收报告（单卡 RX 6800 XT / gfx1030）

- **时间**：2026-12-15
- **仓库**：`E:\Strata-leap-round3`（基线 `ffc233f` → 最新提交 `31a3b96`）
- **独立产物**：`E:\Strata-leap-round3\dist-r3-leap\strata-windows-x64-hip\strata.exe`
- **红线遵守情况**：未改动 `E:\Strata-0225\qwen4-abl.json`、`run-qwen4*.bat`、`E:\Strata-data`、`E:\Strata-0225\dist`、`dist`、`dist-r3`；生产 Q8_0 pack 与候选 Q4_0 pack 严格隔离；保留 1.3s Watchdog、未改 TDR。

---

## 1. 本轮落地改动与 Git 提交

| Commit | 内容 | 关键文件 |
|---|---|---|
| `212fcea` | 移植 **bit 32**（`rdna_prog.cuh` Q8_0 GDN 常驻）+ **bit 128**（单卡裁剪版 `rdna_prog2.cuh`，适配 Q8_0 稠密 + int8 HC + SC117 UD-Q4_K_M 混合专家 `L0-7(23,13)/L8-31(12,13)/L32-39(13,14)` + 单卡 `STRATA_RR=2` GPU 直读 18.77 GiB 连续 pinned RAM 专家）；修复 `slot_off_d_` 未分配导致的 `-nan` 与 73–110 ms 慢路径 | `rdna_prog.hpp`, `rdna_prog.cuh`, `rdna_prog2.cuh`, `rdna_mmvq.cu`, `verify.hpp/cpp`, `verify_kernels.cu`, `generate.cpp` |
| `8e57d2d` | 移植单卡 **`STRATA_RT=1`**（LRU 读穿缓存）：非 crew 模式下在 `P_GU` 内调度 4 个隔离 `fetch()` group 将 RAM 专家整块搬入空闲 VRAM 槽，支持变长 `down_off / rstride` 边界保护（含 L32-39 Q6_K 非 16 KB 对齐尾块） | `rdna_prog.hpp`, `rdna_prog2.cuh`, `rdna_mmvq.cu`, `verify.hpp/cpp`, `generate.cpp` |
| `2023133` | 移植 **`STRATA_DQ=1`**（`rdna_side_dq.cuh` 第二版 DFlash2 常驻程序），保留 1.3s Watchdog 复位与错误注入钩子 | `rdna_side_dq.cuh`, `rdna_mmvq.cu`, `dflash2.hpp`, `dflash2.cpp` |
| `1bc69eb` | 升级 **`STRATA_RT=1` 为 4-Band**（`L0-7 / L8-19 / L20-31 / L32-39`，复用 `ctl[P_RTC]` 全部 4 word 原子计数，空闲槽上限提升至 48/60/60/48 = 216 槽/轮，消除 `--spec 6/8` 下 Band 1 频繁打满瓶颈） | `rdna_prog2.cuh`, `verify.hpp/cpp`, `generate.cpp` |
| `1115a6b` | 单卡 4-Band **`STRATA_RT=1` 接入 `--serve` 模式**：补齐 warm-up / short-read / decode 三处 `rt_note(T)`、`pre_launch` `host_res`→`h_rt_res_` 同步（覆盖 prompt 借槽归还）以及逐窗 `STRATA_RT_CHECK=1` 审计 | `generate.cpp` |
| `4c216a3` | 移植 **`STRATA_H2=1` 搜索输出头**（2-bit 粗筛 + Q8_0/Q6_K 精排）：新增 `h2_exact_q8_0` 适配原生 Q8_0 248,320 输出头，并通过 `h2_alias()` 让 DFlash2 共享 121 MiB 2-bit 平面（仅 +0.5 MiB 独立 `Work` 缓冲） | `rdna_head.hpp/cu`, `native_head.hpp/cpp`, `verify.hpp/cpp`, `dflash2.hpp/cpp`, `strata_gpu_engine.cmake` |
| `db1541a` | 移植 **`STRATA_RG=15`**（RDNA2 标量广播 int8 prefill GEMM + HC + 路由专家 + int8 QSA 注意力），并对 `L32-39` Q6_K 下投影加 `native_expert_i8_supported` 安全隔离避免越界 | `rdna_gemm.hpp/cu/cuh`, `rdna_gemm_asm.cuh`, `rdna_attn*.cuh`, `iq_kernels.cu`, `qsa_prompt_attn.cu`, `prefill.cpp`, `strata_gpu_engine.cmake` |
| `31a3b96` | **`h2_exact_q8_0` 共享行多 token 合并读取 + `rdna_prog2_tail` 预取**：2,048 共享高频行单次读权重完成全 `T` token 点积（带宽降 4–8×），主程序尾段与 DFlash2 尾段统一预取 121 MiB 2-bit 平面 | `rdna_prog.hpp`, `rdna_mmvq.cu`, `rdna_head.cu` |

### 关键排障记录（bit 128 `-nan` 根因）
1. 使用 `STRATA_P2_STOP_L` + `STRATA_P2_STOP_P` 二分：Layer 0 `P_N0..P_N1`（整个 GDN mixer + HC read）完全正常，NaN 首次出现在 FFN 段 `gu_job`。
2. Dump FFN 张量发现 `logits/sg/w/hqs_d(0x1e0d)` 均正常，但 routed hidden `hq_d=0x7bff`（FP16 满量程溢出）且 `slot_off=0x0`。
3. 根因：`verify.cpp:1469` 仅在 `all_resident_ || device_plan_ || device_hits_` 下分配拷贝 `slot_off_d_`；单卡 `STRATA_RR=2` 下三者均为 `false`，`bell()` 退化为 `sl * max_blob(2.30 MiB)` 寻址变长槽位，直接越界读到随机字节/VRAM 末尾。放宽分配条件加入 `route_resident() || strata::kernels::rdna_prog2_on()` 后全 40 层一次消除 NaN。

---

## 2. 协议 C 320-token 固定续写对比（`--kv int8`，`STRATA_SPEC_T_CYCLE=1,2,3,4`，`follow_320.txt`）

| 臂 | T1 (ms) | T2 (ms) | T3 (ms) | T4 (ms) | DFlash2 (ms/轮) | Decode (tok/s) | follow 差异 | 日志 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `side69` (`--kv int8` 基线) | 16.74 | 20.71 | 23.15 | 31.35 | 3.927 | 104.40 | 18/320 | `bench/runs_round3/leap_bit128_rr2/side69_int8.log` |
| `side101` (bit 32) | 15.89 | 19.52 | 21.88 | 30.05 | ~3.9 | ~110 | 15/320 | `bench/runs_round3/leap_bit32/` |
| `side229 + RR=2` (无 RT) | 19.24 | 26.10 | 32.70 | 38.98 | 2.413 | 85.09 | 15/320 | `bench/runs_round3/leap_bit128_rr2/side229_rr2_pf24_fixed.log` |
| `side229 + RR=2 + RT=1` (3-band) | 11.59 | 13.64 | 14.83 | 16.91 | 2.405 | 168.86 | 18/320 | `bench/runs_round3/leap_bit128_rr2/side229_rr2_rt1_pf24.log` |
| `side229 + RR=2 + RT=1 + DQ=1` (3-band) | 11.25 | 13.36 | 14.49 | 16.59 | 2.086 | 172.93 | 18/320 | `bench/runs_round3/leap_bit128_rr2/side229_rr2_rt1_dq1_pf24.log` |
| **`side229 + RR=2 + RT=1(4-band) + DQ=1 + PF24 W2`** | **11.11** | **13.22** | **14.18** | **16.47** | **2.087** | **175.23** | **17/320** | `bench/runs_round3/leap_bit128_rr2/final_protoC_4band.log` |
| **`+ STRATA_H2=1 (主头 + DFlash2 共享平面)`** | **9.97** | **12.73** | **14.19** | **17.37** | **1.264** | **176.98** | **16/320** | `bench/runs_round3/leap_h2/final_protoC_h2_df2.log` |

- 对比 `side69` 基线：协议 C 吞吐 `104.40 → 175.23 tok/s`（**+67.8%**），DFlash2 `3.927 → 2.087 ms/轮`（**-46.9%**）。
- 对比 `side101`（bit 32）：**T1 -4.78 ms (-30.1%)、T2 -6.30 ms (-32.3%)、T3 -7.70 ms (-35.2%)、T4 -13.58 ms (-45.2%)**。
- 稳定性：0 崩溃、0 Watchdog、`err=0x0`、`read-through = 6,134 experts cached`（仅 3 次 band-full）。

---

## 3. 真实贪心 `--spec 4 / 6 / 8` 吞吐验收（`prompt_agent_multi.txt`，320 tokens，无 oracle）

公共参数：`STRATA_SIDE=229 STRATA_RR=2 STRATA_RT=1 STRATA_DQ=1 STRATA_HC_REQ8=1 STRATA_PF=24 STRATA_PF_WAVES=2 STRATA_PF_DF=24`，`--kv int8 --kv-resident 32768 --max-context 262144 --adapt-swaps 0 --draft dflash2 --draft-model F:\本地大模型优化\bench\dflash2-q4_0.pack --draft-tap block-input --draft-fallback none`。

| 配置 | 轮数 | 接受率 | tok/轮 | RT 缓存专家数 | DFlash2 (ms/轮) | **Decode 吞吐** | 日志 |
|---|---:|---:|---:|---:|---:|---:|---|
| `--spec 4` | 124 | 76.4% | 2.59 | 9,609 (15 full) | 2.087 | **156.17 tok/s** | `final_spec4_4band.log` |
| **`--spec 6`** | **104** | **68.0%** | **3.09** | **9,830 (42 full)** | **2.121** | **163.72 tok/s** | `final_spec6_4band.log` |
| **`--spec 6 + STRATA_H2=1 (主头 + DFlash2 共享)`** | **108** | **74.0%** | **2.97** | **10,282 (51 full)** | **1.261** | **174.02 tok/s** | `leap_h2/final_spec6_h2_df2.log` |
| `--spec 8` | 102 | 61.0% | 3.15 | 9,623 (56 full) | 2.100 | **162.10 tok/s** | `final_spec8_4band.log` |

---

## 4. 新增专项验收（`--serve RT=1` / `H2_CHECK` / `STRATA_RG=15`）

1. **`--serve` 单卡 4-Band `STRATA_RT=1`（Commit `1115a6b`）**：
   - 多请求链路（`math1` → 1,454-token `long_agent` 触发 2,958 槽/5.44 GiB 借槽归还 → `lru_code` → `math2`）逐窗 `STRATA_RT_CHECK=1` 审计 **0 BAD / 0 non-finite / 0 ERR**；`long_agent` 达 **163.4 tok/s**、`lru_code` 达 **198.0 tok/s**，首尾数学题完全一致（`**410**`）。
   - `STRATA_DF2_WATCHDOG_INJECT=13` 注入触发 phase 13 回退并在下一请求自动恢复，`WD_MATCH=True`。
2. **`STRATA_H2=1` 精度验收（Commit `4c216a3`）**：
   - `STRATA_H2_CHECK=1` 逐行对照全量 Q8_0 头：381/381 行 **0 picks differ**，最大 logit 偏差 **0.0000**；DFlash2 通过 `h2_alias` 共享 121 MiB 2-bit 平面（仅 +0.5 MiB），单轮草稿耗时 **2.121 → 1.261 ms (-40.5%)**，真实贪心 `--spec 6` 提升至 **174.02 tok/s (+10.30 tok/s / +6.3%)**，协议 C T1 首次跌破 10 ms（**9.97 ms**）。
3. **`STRATA_RG=15` 长上下文 Prefill 验收（Commit `db1541a`）**：
   - `STRATA_RG_CHECK=1`：`attn_qkv` 0.537%、`attn_gate` 0.384%、`hc.0` 1.072%、`inject` 0.021%，0 崩溃/0 NaN；
   - 4,096-token 长上下文 A/B（`p4096_rg0.log` vs `p4096_rg15.log`）：纯 prefill **2,159.8 → 2,554.2 tok/s (+18.3%)**，端到端 prefill **2,065.51 → 2,423.42 tok/s (+17.3%)**，TTFT **2,244.0 → 2,007.6 ms (-236.4 ms)**。

---

## 5. 全栈终验总表（Commit `31a3b96`，`SIDE=229 + RR=2 + RT=1 + DQ=1 + H2=1 + RG=15`）

| 场景 | 模式 / 配置 | 接受率 / tok/轮 | DFlash2 (ms/轮) | **吞吐** | 日志 |
|---|---|---:|---:|---:|---|
| `prompt_long_code.txt` | CLI `--spec 6` (320 tok) | 75.6% / 3.67 | 1.241 | **216.38 tok/s** | `leap_full/spec6_long_code.log` |
| `prompt_chinese.txt` | CLI `--spec 6` (320 tok) | 62.4% / 2.26 | 1.248 | **171.72 tok/s** | `leap_full/spec6_chinese.log` |
| `prompt_agent_multi.txt` | CLI `--spec 8` (320 tok) | 64.6% / 3.17 | 1.261 | **170.03 tok/s** | `leap_full/spec8_agent_multi.log` |
| `prompt_agent_multi.txt` | CLI `--spec 6` (320 tok) | 64.4% / 2.81 | 1.240 | **169.49–174.02 tok/s** | `leap_full/spec6_agent_multi.log` |
| 4,096-token 长上下文 | CLI Prefill (`STRATA_RG=15`) | — | — | **2,554.2 tok/s** (纯) / **2,423.4 tok/s** (端到端) | `leap_rg/p4096_rg15.log` |
| `--serve` 多请求 (`long_agent`, 1,454 tok prompt) | HTTP `/v1/chat/completions` (`STRATA_RT_CHECK=1`) | — | — | **213.4 tok/s** (0 BAD / 0 ERR) | `serve_rt_test/multi/serve.log` |
| `--serve` 多请求 (`lru_code`) | HTTP `/v1/chat/completions` (`STRATA_RT_CHECK=1`) | — | — | **188.2 tok/s** (0 BAD / 0 ERR) | `serve_rt_test/multi/serve.log` |
| `--serve` Watchdog 注入 | `STRATA_DF2_WATCHDOG_INJECT=13` | — | — | phase 13 回退 + 自动恢复，`WD_MATCH=True` | `serve_rt_test/watchdog/serve.log` |
