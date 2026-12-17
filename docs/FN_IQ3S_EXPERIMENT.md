# Qwen3.8-Flash-Next IQ3_S × RDNA2 Leap 实验记录

分支：`exp/fn-iq3s-leap`（基线 `rx6800xt-leap-r3-final` / `3f2929b`）。
目标：先验证最小核心“IQ3_S 专用常驻 MoE / `lp2` + `RR=2` + `RT=1` + MTP”，再按剖析结果追加优化；生产 `E:\Strata-0225`、官方 `0.1.58`、`E:\Strata-data` 保持不写。

> **2026-12-17 关键转向：** 实测发现官方 `0.1.58` 与 `0.1.73` 中已有的通用读穿式准入 `STRATA_ADAPT_FETCH=1`（把 PCIe 缺失专家在取数时直接写入 VRAM 常驻槽，遵循热度/驻留差值的准入阈值）在 IQ3_S 上直接有效，并可用 `--adapt-every 1` 加快自适应 tier 的冷启动收敛。这比新写 `lp2` 内核成本低得多，应优先把它作为“RT 原理的最小可行实现”。自定义 `lp2/RR/RT` 重写暂缓，等待是否继续的决策。

## 0. 2026-12-17 基线构建与冒烟（完成）

- 新构建目录：`build-fn-iq3s/`（与旧 `build-r3` 的 `q4_lite` 产物隔离）；构建脚本 `build_fn_iq3s.cmd`，`-DSTRATA_GEOMETRY=flash_next`、`gfx1030`。
- 产物：`build-fn-iq3s/strata.exe`（engine `0.1.73`，`--geometry` = `flash_next`）。
- Terminal 冒烟：通过官方 Control Python 的 `terminal/strata.py serve` 加载 `sc117_iq3_s`、MTP、`--kv int8`；短请求返回 `OK`，加载日志出现 `large pages (2097152 B)`、目标 112 行 rocBLAS 表、MTP draft loaded、native Q6_K head。
- CLI 冒烟（`prompt_long_code.txt` 75 tokens，贪心，`--max-new 64`）：成功退出 0。正式性能对照要等重复配对与同一环境准备后进行，不把单次短样本差异当结论。
- 公平基线注意：本分支 `0.1.73` 的 Windows HIP 默认会启用 `expert_arena` 的 `pin by need`；同机旧交接已记录其拖累性能，做官方 0.1.58 对照时应显式 `STRATA_PIN_BY_NEED=0`，并确保日志大页生效。日志文件位于被 `.gitignore` 忽略的 `bench-fn/`。

### 0.1 已有 RG 稠密位在 IQ3_S 上的实检（附带发现，非核心目标）

在未改源码的 FN 构建上临时设 `STRATA_RG=1 STRATA_RG_CHECK=1`：

- 日志出现 `strata rg: prompts on the broadcast int8 products (STRATA_RG=1)`；
- `strata rg-check` 恰好输出 **48** 个投影：36 个 `ssm_out.weight` + 12 个 `attn_output.weight`，均为 type 8 Q8_0、`T 75 N 2560`，与静态预测一致；
- 逐投影相对 L2 误差范围约 **1.07%–4.90%**（抽查最后一行 `blk.47.attn_output` 约1.90%），最大单 token 误差约 **12.8%**；高于 Qwen4 文档里 #7519/W8A8 路径的误差范围。该路径会改变数值、远非 bit-exact；在未优化误差/做质量对照前不得作为默认。即使只用于 prefill 也需先过数值门槛。
- 本次是短 prompt 冒烟，不据此评判 RG=1 的速度收益。

## 0.2 几何安全门（已编译验证）

- `rdna_mmvq.cu`：对非 `q4_lite` 几何（FN）禁用仅适用于 40 层/2048/256 experts 的旧 `SIDE & 32`、`SIDE & 128` 常驻程序；`SIDE=229` 在 FN 日志发出 `legacy STRATA_SIDE bits 32/128 are disabled on this geometry` 并走原引擎路径（8-token 冒烟 exit 0）。Qwen4 `q4_lite` 布尔检查为真，原路径不变。
- `rdna_gemm.cu`：非 `q4_lite` 几何仅保留 RG bit 1 稠密 Q8_0 路径，bit 2/4/8 在进入任何未适配的 HC/专家/QSA 内核前被屏蔽；FN 上 `STRATA_RG=15` 日志实际打印 `STRATA_RG=1`，8-token 冒烟 exit 0。
- 两个目标（`build-fn-iq3s` 与旧 `build-r3` q4_lite）均增量重编成功。


## 0.3 关键发现：现成读穿准入 `STRATA_ADAPT_FETCH=1` 直接有效

### 机制

`--expert-cache auto --expert-profile ... --spec 4` 的现有 R4/自适应 tier 机制会把部分路由专家常驻 VRAM；缺失专家当前由 GPU 经 PCIe 直接计算/暂存。`STRATA_ADAPT_FETCH=1` 在 PCIe 取数时把本层路由热度和驻留槽差值达标的缺失专家准入到空闲 VRAM 槽（`ExpertDispatch::fetch_admit`，[generate.cpp](../engine/src/program/generate.cpp) 25064–25087、[expert_source.cpp](../engine/src/core/expert_source.cpp) 5627–5752）。这就是与 Leap `RT` 同原理的读穿缓存，只是复用引擎已有的通用实现，不是新写 GPU 内核。`STRATA_ADAPT_FETCH=2` 会关闭自适应 tier 自己的搬运；最初两测一好一坏，后查坏样本是锁页异常（见 §0.4），有效样本约 59–62，与 `FETCH=1` 接近但没有稳定胜出；优先 `1`。

### 统一测试口径

RX 6800 XT 16 GB / Windows HIP；`prompt_long_code.txt`（75 prompt tokens），`--max-new 256 --greedy`，`--mtp E:\Strata-data\mtp\rt --spec 4 --spec-min-p 0.5 --kv int8 --kv-resident 32768 --max-context 262144 --vram-reserve-mib 1600 --prefill auto:16384`；`STRATA_ROCBLAS_TUNING` 目标表、`HIP_PROMPT_F16=1`、`HC_Q8=1`、`ROUTE_TAIL_SKIP=0`，大页生效。除注明外均为官方 `0.1.58` 二进制。吞吐取日志 `decode` 行。所有日志在忽略目录 `bench-fn/`。

| 二进制 / 配置 | 各次 decode（tok/s） | 中位数 | 说明 |
|---|---|---:|---|
| 官方 0.1.58，默认（`adapt-every 4`），`ADAPT_FETCH=0` | 46.72 / 49.62 / 48.24 | **48.24** | 交替配对控制组；首次冷机另测过 42.69 |
| 官方 0.1.58，默认（`adapt-every 4`），`ADAPT_FETCH=1` | 59.97 / 59.50（另 51.40 那次锁页异常，见 §0.4） | **59.74** | 两次有效样本，中位 **+23.8%**；另一次 58.86（锁页异常仍达此值） |
| 官方 0.1.58，`--adapt-every 1`，`ADAPT_FETCH=0` | 56.36 | — | 单次；只调快自适应间隔已很有价值 |
| 官方 0.1.58，`--adapt-every 1`，`ADAPT_FETCH=1` | 60.59 | — | 单次；较同间隔控制再 +7.5% |
| 自编 FN 0.1.73，`--adapt-every 1`，`ADAPT_FETCH=0` | 54.11 / 50.54 / 56.71 / 56.91 / 56.75 | **56.71** | 五轮（含首轮很短预热状态）；`PIN_BY_NEED=0` |
| 自编 FN 0.1.73，`--adapt-every 1`，`ADAPT_FETCH=1` | 59.86 / 61.34 / 61.48 / 62.69 / 61.90 | **61.48** | 五轮；相对同构建控制中位 **+8.4%** |

结论：不是只有自编版有效——**官方生产二进制 0.1.58 已支持并受益**。默认间隔 4 下有效样本中位从 48.24 到 59.74（+23.8%）；把 `adapt-every` 设 1 后约 56→60。相对默认基线，组合设置约 +23–26%。自编 0.1.73 在同一 `adapt-every 1` 条件下又高约 3–4%，但本轮不把升级引擎作为必要条件。

**512-token 长输出复核（官方 0.1.58，默认 `adapt-every 4`，交替控制组）：** control 53.66 / 54.00（中位 **53.83**），`ADAPT_FETCH=1` 61.88 / 59.53（中位 **60.71，+12.8%**）。输出质量抽查：解码官方 tokenizer 后，首对 control/fetch 两次生成的前 **1,810 个字符完全相同**（都给出线程安全 TTL LRU 缓存的 Python 实现），之后只在 `put()` 的 docstring 出现同义措辞差异；未见乱码、拒答或退化。仍有动态缓存带来的非 bit-exact 差异，不能替代正式质量评测。

**阈值探索性扫描（官方 0.1.58，默认 `adapt-every 4`，`FETCH=1`，每个配置仅一次 256-token）：** 默认 MIN=1.0/MARGIN=0.5 本次 52.45；MIN=0.5/MARGIN=0.25 的 47.29 样本后来查明是锁页异常（无效）；MIN=0.25/MARGIN=0.1 为 59.62；MIN=2.0/MARGIN=0.5 为 60.98；MIN=1.0/MARGIN=0.0 为 59.44。单次方差明显（默认配置其它轮为 59–60，亦出现过 51–52），且准入数/交换量并不单调，**没有足够证据改动默认阈值，继续使用 MIN=1.0/MARGIN=0.5**。

### 正确性 / 稳定性

- 官方 0.1.58 + `FETCH=1` + `--adapt-every 1`，再加 `STRATA_ADAPT_FETCH_VERIFY=1` 与 `STRATA_ADAPT_CHECKRES=1` 的 64-token 审计：`fetch verify` 合计 **4,149 个准入槽读回，0 differ**；`residency check` **22 窗口、0 mismatch / 0 entries**；exit 0。审计读回开销大，14.28 tok/s 不用于性能比较。
- 正常 64/256-token 配对运行无崩溃、无超时；但 `ADAPT_FETCH` 与动态 tier 会改变数值舍入/窗口，**不是 bit-exact**，不同次 greedy token 序列有差异；质量仍需固定问题集复核，视觉版需另测。
- `--serve` 实测：用独立配置 `experiments/fn_iq3s/readthrough.json`（官方 0.1.58 exe + env `STRATA_ADAPT_FETCH=1` + args `--adapt-every 1`）及 `run_readthrough.cmd` 启动成功；一次中文回答 37 prompt→123 generated、返回正常（服务端 `51.7 tok/s`），随后日志 `decode expert cache hit rate: 88.4%`。生产目录/原 profile 未改动。
- 本轮同时做了 `RG=1` 的独立发现（§0.1），与本读穿路径分属 prefill/dense 与专家缓存两件事，暂不混用（RG 阈值误差偏大）。

### 当前建议

1. **优先产品化这条现成路径**：以官方 0.1.58 + `STRATA_ADAPT_FETCH=1` + 新实验 profile 为候选；先用更长对话/多轮/不同模型负载重复和做质量评测，再决定是否写入正式服务配置。
2. **不再优先写 `lp2`/`RR=2`/`RT=1` 专用 GPU 内核**，除非后续证明读穿准入后仍有明显性能缺口，且需要进一步控制 VRAM 专家数/内核调度；本轮已以极小代码成本取得可测收益。
3. 可在读穿路径上继续调 `STRATA_ADAPT_FETCH_{MIN,MARGIN}`、`--adapt-every/--adapt-swaps`，以及检查 `fetch2` 稳定性，但每项需独立审计/质量对照。


## 0.4 第二轮 RT 深挖（2026-12-17 上午）

### 数据质量门禁

连续启动压力下少数运行出现 `expert arena: cudaHostRegister of the whole arena FAILED`，只锁住 15 GiB 切片、其余退回 CPU，decode 异常偏低（例如 47–51）。已定位这是环境/锁页注册异常，不是策略结果：后续矩阵检查该日志，异常样本自动丢弃并在新进程重试。首轮若干离群值（`fetch-sweep-low1` 47.29、`long256-b0-control` 50.54、`long256-b2-fetch2` 47.96、`official-mat5-fetch1` 51.40 等）属于此类，已在正文标出；下方 §0.4 结果全部要求 `cudaHostRegister PORTABLE ok` 且大页生效。

### A. `ADAPT_FETCH` × `adapt-every` 配对矩阵（官方 0.1.58）

`prompt_long_code`，384 token，`--greedy`，MTP spec4，目标 rocBLAS，每格两轮按同一顺序（一轮正序再一轮）；FETCH 只通过环境显式指定：

| 配置（fetch, every） | 两轮 tok/s | 中位 |
|---|---:|---:|
| 0, 4（默认控制） | 50.72 / 50.00 | 50.36 |
| 1, 4 | 60.25 / 60.30 | 60.28 |
| 2, 4 | 59.13 / 61.85 | 60.49 |
| 0, 1 | 56.13 / 55.93 | 56.03 |
| **1, 1** | **60.94 / 63.29** | **62.12** |
| 2, 1 | 61.15 / 60.15 | 60.65 |
| 2, 2 | 60.78 / 59.53 | 60.16 |

结论：当前综合最优是 **`STRATA_ADAPT_FETCH=1` + `--adapt-every 1`**；相对默认控制中位 +23.3%。`FETCH=2` 在有效样本上约 60–61，没有超过 `FETCH=1`，无需改用 `FETCH=2`。

### B. PCIe 份额 `--pcie-frac` 扫描（官方 0.1.58，FETCH=1，adapt-every=1，384 token）

| pcie-frac | 运行 tok/s | 备注 |
|---:|---:|---|
| 0.05 | 53.88 | 准入太少，GPU/CPU 失衡 |
| 0.10 | 55.52 | — |
| 0.15 | 55.23 | — |
| 0.20 | 60.09 | — |
| 0.25 | 61.93 | — |
| 0.30 | 64.23；64.61 / 60.95 / 61.31 | 第二组随机顺序三测中位 61.31，方差较大 |
| 0.35 | 65.18、65.55；后续确认 64.72 / 60.28 / 59.61 | 高值最高但随运行时间回落较大，不够稳 |
| **0.40** | 64.57；65.73 / 63.65 / 63.64 | 全部4次 ≥63.6，中位 **63.65–64.1**，最稳候选 |
| 0.45 | 62.48 | — |
| 0.55（默认） | 63.30 / 63.21；矩阵 60.94 / 63.29 | 汇总约 63.25，较 0.40 低约 0.4–1.4 tok/s（约 1%） |
| 0.75 | 58.68 | — |
| 1.00 | 52.70 | 全部漏专家走 PCIe，反而慢 |

曲线先升后降：份额太小 CPU pool 来不及，太大 PCIe/GPU 取数挤占；在开读穿和 `adapt-every 1` 后最佳区间约 **0.35–0.40**。选更稳的 **0.40** 写入独立实验配置；0.35 峰值略高但末尾回落到59–60，不优先。该 0.40 相比默认额外收益只是约1%，主要收益仍来自 FETCH+快自适应间隔（~+23%）。

### C. 读穿准入租约原型（代码改动）

先检查了“按专家字节加权”：同一层512个专家共享同一量化布局/相同 blob 大小，层内 `usage / layer_bytes` 是常数倍，**在现有层内准入排序里会约掉，不会改变策略**，故没有写一个伪有效改动。真正的新原型是租约：

- 环境开关：`STRATA_ADAPT_FETCH_LEASE=N`（0=原策略、默认关闭；上限255）。
- 实现（3个源文件）：`ExpertDispatch` 增加每专家剩余租期；[expert_source.cpp](../engine/src/core/expert_source.cpp) 的 fetch 准入设置新专家租期并在每个验证窗口按层老化；fetch 替换候选和 [generate.cpp](../engine/src/program/generate.cpp) 的两个自适应 tier 淘汰循环均跳过仍有租约的专家。被替换时租期清零；`N=0` 完全走原逻辑。
- 目的：让刚被读穿送入 VRAM 的专家至少留若干窗口，防止立刻被 tier 或后续读穿替换；不是按字节加权。
- 首轮正序/反序序列（官方配置不可用此开关，故用自编 FN 0.1.73，FETCH=2，adapt-every=1，384 token）：

| lease | tok/s | 中位 |
|---:|---:|---:|
| 0 | 53.84 / 60.83 | 57.34（含一次冷态低值） |
| 1 | 57.71 / 63.35 | 60.53 |
| 2 | 61.40 / 61.87 | 61.64 |
| 4 | 61.57 / 61.38 | 61.48 |
| 8 | 60.92 / 60.59 | 60.76 |

接着对 0/2/4 做随机顺序重复，排除单调预热：lease0 62.15 / 60.89（中位61.52），lease2 62.65 / 61.70（中位62.18），lease4 61.25 / 61.05（另有第三值62.00；中位61.25）。**lease2 相对0仅高约0.66 tok/s（约1%），落在噪声内；lease4 反而不优。** 因此租约原型保留为默认关闭的实验开关，不写进推荐 profile，不宣称有效。

- 审计（最终重编二进制，FETCH=2, lease=2, adapt-every=1, 64 token，`STRATA_ADAPT_FETCH_VERIFY=1` + `STRATA_ADAPT_CHECKRES=1`）：arena 整段锁页成功；`fetch verify` 合计 **4,295 个准入槽读回 0 differ**；residency check **22 窗口 0 mismatch**；exit0。仅证明原型状态一致，性能收益仍按上面否定/噪声结论处理。

### 当前推荐配置（仅独立实验 profile，不写生产）

`experiments/fn_iq3s/readthrough.json` 已更新为官方 0.1.58 + `STRATA_ADAPT_FETCH=1` + `--adapt-every 1` + `--pcie-frac 0.40`。实测 serve 启动命令包含 `--pcie-frac 0.40`，短请求返回 `OK`。基线回退仍是生产原 profile/二进制。

## 1. 下一步

用独立 profile 做更长多轮/质量评测；如继续扩收益，可把 `pcie-frac` 最佳区间纳入目标专属自动策略或尝试“按字节的跨层淘汰/准入”；租约原型默认关闭。
