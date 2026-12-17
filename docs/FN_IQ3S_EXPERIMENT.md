# Qwen3.8-Flash-Next IQ3_S × RDNA2 Leap 实验记录

历史分支：`exp/fn-iq3s-leap`（基线 `rx6800xt-leap-r3-final` / `3f2929b`，Qwen4-Leap 档案）。
当前分支：`exp/fn-iq3s-upstream`（直接锚定官方 tag `v0.2.33` / `4f07a6b`；本轮验证见 §0.6）。
目标：先验证最小核心“IQ3_S 专用常驻 MoE / `lp2` + `RR=2` + `RT=1` + MTP”，再按剖析结果追加优化；生产 `E:\Strata\0225`、官方 `0.1.58`、`E:\Strata-data` 保持不写。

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

## 0.5 官方大版本评估与分支策略（2026-12-17 中午，本节为最新状态）

### 官方来源与隔离评测件

- 上游官方仓库 `https://github.com/Niko1221/Strata`：v0.2.33（tag `v0.2.33` -> `4f07a6b1821ddb9f367ed113d68341d7761b1ceb`，2026-12-16），Release 带 app0.2.33 / Control0.1.83 / engine0.1.83。
- 官方包 `strata-engine-0.1.83-windows-x86_64-hip-rdna2.tar.gz`（185,541,558 B，archs gfx1030/31/32）已下载并解压到隔离目录 `E:\Strata\upstream-probe\artifacts\engine0183\`，**未安装、未替换** `E:\Strata\0225` 的官方 0.1.58。
- 上游只读探针在 `E:\Strata\upstream-probe`（部分克隆，origin/main 已更新到 `4f07a6b`）；`bench-fn\official0183\`、`official0183-perf\`、`rdna2-flags\`、`rdna2-combo\`、`rt-routewin\` 保存本轮原始日志/脚本。

### 本机 IQ3_S 实测（同一强配置：官方 exe、MTP spec4、int8 KV、FETCH=1、adapt-every1、pcie-frac0.40，384 token 贪心）

| 引擎/配置 | decode tok/s | 结论 |
|---|---:|---|
| 旧官方 0.1.58 | 66.53 / 64.58 | 基线，平均≈65.56 |
| 新官方 0.1.83，默认自动 RDNA2 预设 | 48.74 / 45.64 / 47.50 | **回退约28%**；日志 `RDNA2 perf preset ON without STRATA_GR_RDNA` |
| 新官方 0.1.83，`STRATA_RDNA2_PERF=0` | 65.06 / 65.30 | 与新预设关闭基线持平；相对旧版无明确净增益 |

新引擎本身没坏，**自动 RDNA2 九项预设对 IQ3_S 产生负迁移**；若未来用 0.1.83 跑 IQ3_S，profile 必须显式 `STRATA_RDNA2_PERF=0`。

### 新 0.1.83 + `STRATA_RDNA2_PERF=0` 下单开各预设项（单轮筛选，有宿主 CPU 噪声）

| 开关 | tok/s | 判定 |
|---|---:|---|
| 基线（预设关闭） | 65.30 | 对照 |
| `STRATA_HIP_EXP8=1` | 64.27 | 略负/无益 |
| `STRATA_SH_STREAM=1` | 54.98 | **明显负** |
| `STRATA_SIDE_MIXER=2` | 52.47 | **明显负** |
| `STRATA_ROUTE_WIN=1` | 66.03 | 噪声内 |
| `STRATA_B6_MMVQ_ROWS=1` | 67.57 | 单项偏高，组合未稳定复现 |
| `STRATA_Q80_ROWS1=1` | 66.71 | 单项略高，未稳定复现 |
| `STRATA_FUSE_WAIT=1` | 66.37 | 略高/噪声 |
| `STRATA_FUSE_HITS=1` | 65.96 | 约持平 |
| `STRATA_ADAPT_OVERLAP=1` | — | 新版在 Windows AMD 自动禁用并告警，不是有效项 |
| `STRATA_GR_RDNA=1` | — | 改变答案，预设默认不含，不作为默认 |

组合筛选：`good2`(B6+Q80)64.95；`good4`(B6+Q80+FUSE_WAIT+FUSE_HITS)65.6；`good5`(再加 ROUTE_WIN)66.12；各加 `STRATA_HIP_MMVQ_IL=1` 为63.01/65.4。均无令人信服的叠加收益；其中一轮无开关基线因宿主 CPU pool 变慢（pool gate/up31.69ms vs正常23.5ms）只到52.02，属主机噪声，不能当策略差。正向单项若要采用，必须在安静环境做多轮 ABBA 复测。

旧官方 0.1.58 上单独对照 `STRATA_ROUTE_WIN=0/1`（强配置）：62.415 vs 62.485 tok/s，中位基本相等；该开关对 IQ3_S 不是主要杠杆。

### 官方 v0.2.33 的 AMD 改动与本机适用性

- **AMD one engine（主要卖点）**：官方 Qwen4-35B-A3B `.strata` 档位在 RDNA4/RDNA3/3.5/RDNA2（含 gfx1030/31/32）从 `strata-q4-lite` 改跑主 `strata`。官方 RX 6700 XT Compact（gfx1031）数据：4K/16K prompt 441.9/461.8 tok/s（×2.87/×3.13），写入起始/4K后/16K后 32.9/50.6/36.7 tok/s（×1.27/×2.02/×2.29），答案与0.2.32同。**适用于官方 `.strata` 档位，不适用于我们的自定义 q4_lite pack，也不改变已在主引擎的 IQ3_S**；本机 RX6800XT 未直接测官方 Qwen4档位。
- **WMMA prompt tile**：仅 gfx1100–1103/gfx1150–51/gfx1200–01（RDNA3/3.5/4），gfx1030 无 WMMA，RX6000 的 AMD-one 收益不是 WMMA。
- **#9688 RDNA2 九项 decode 预设默认**：官方在 RX6700XT + Qwen4 q4_lite IQ2_S 上测 MTP/plain decode ×1.26–1.29、答案相同；在 IQ3_S+RT 上负迁移（上表），必须按模型/目标验证，不能盲信卡级默认。
- **#9510 wave32 IQ2/IQ3 专家解码内核**：0.1.81/0.1.83 在 gfx1030/31/32 默认；上游 RX6700XT Qwen4 IQ2_S 增量约+1.4%。IQ3_S 虽含 IQ2/IQ3 类型，但端到端新引擎关预设仅约65.2 vs旧~65.6，未测到净增益。
- **DFlash2 全 AMD 菜单**：RX6000 能用但比 MTP 慢1–9%，Auto仍是MTP；不改变 IQ3_S 不用 DFlash2 的结论。官方 RDNA2 主路线 MTP仍 `--spec3`（4只在RDNA3/4）；本机 MTP spec4 是手动实验配置。
- **DFlash2/MTP/AMD-one** 等新功能可能值得用于官方 Qwen4 `.strata`，但与当前 FN IQ3_S 读穿实验分账。

### 分支结论（已决定）

1. **不对现有 `exp/fn-iq3s-leap` 做字面 git rebase 到上游 main。** fork 历史根 `4b33305` 是 isolated copy，不是上游提交；master含17个fork内提交，上游main(v0.2.33) 5708个可达提交且与fork无共同祖先，上游也不存在 `rdna_prog*.cuh`/`rdna_gemm.cu` 等定制文件。直接rebase等于重放整个孤立快照，冲突大且会危及已验证 Qwen4 Leap 路径。
2. **保留当前分支作为 Qwen4-Leap 实验档案/回退。** 最新代码提交 `d9c9dc2`：只含FN安全门、RT租约 opt-in 原型和文档/profile；不删除。
3. **下一步新建 `exp/fn-iq3s-upstream`，基线直接取官方 `v0.2.33` / `4f07a6b`。** 只移植文档、基准脚本、独立 profile 和必要的小改动；目标 profile 明确 `STRATA_RDNA2_PERF=0`，保留 `STRATA_ADAPT_FETCH=1 --adapt-every1 --pcie-frac0.40`。该分支以后 rebase 上游只重放很小增量。该分支已于 2026-12-17 下午创建并验证（§0.6）。
4. 生产 `E:\Strata\0225` 原 profile、官方0.1.58二进制、`E:\Strata-data` 与 Qwen4 q4_lite 继续不动；官方0.1.83只在隔离目录。

## 0.6 上游锚定分支 exp/fn-iq3s-upstream（2026-12-17 下午）

### 分支与移植范围

> 旧 §0.3–0.5 提到的 `experiments/fn_iq3s/readthrough.json` / `run_readthrough.cmd` 是旧分支档案文件名；本分支对应的旧 0.1.58 对照为 `readthrough-0158.json` / `run_readthrough_0158.cmd`，目标为 `upstream0183.json` / `run_upstream0183.cmd`。

- 分支 `exp/fn-iq3s-upstream`，直接锚定官方 tag `v0.2.33` → `4f07a6b1821ddb9f367ed113d68341d7761b1ceb`；独立 worktree `E:\Strata\leap-upstream`。在 fork 仓库中 `git fetch upstream tag v0.2.33` 取得完整上游对象后建分支。旧分支 `exp/fn-iq3s-leap`（`E:\Strata\leap-round3`）原样保留为 Qwen4-Leap 档案。
- 上游树只增加文档/实验资产：本文件、`docs/FN_IQ3S_HANDOFF.md`、`experiments/fn_iq3s/*`，以及 `.gitignore` 的 `/bench-fn/`。**没有移植** fork 的 `rdna_mmvq.cu` / `rdna_gemm.cu` 安全门、RG、`STRATA_ADAPT_FETCH_LEASE` 租约或常驻/内核改动；§0.6 时 engine、terminal 源码与 v0.2.33 相同（§0.7 另加两处小补丁：generate.cpp 自动策略、pinned.cu 分块大页）。
- 独立 profile：`experiments/fn_iq3s/upstream0183.json`（目标，隔离 `E:\Strata\upstream-probe\artifacts\engine0183\strata.exe`）与 `experiments/fn_iq3s/readthrough-0158.json`（旧 0.1.58 对照）。两者沿用 §0.3–0.4 强配置：`STRATA_ADAPT_FETCH=1`、`--adapt-every 1`、`--pcie-frac 0.40`、`STRATA_ROUTE_TAIL_SKIP=0`、`STRATA_ROCBLAS_TUNING=E:\Strata\0225\rocblas-tables-flash`、`STRATA_HIP_PROMPT_F16=1`、`STRATA_HC_Q8=1`、`STRATA_PIN_BY_NEED=0`、MTP spec4、int8 KV、262144 context 等；目标 profile 额外设 `STRATA_RDNA2_PERF=0`。
- 复现脚本：`experiments/fn_iq3s/bench_readthrough.py`（`pair` / `matrix` / `pcie` / `flag`，内置锁页 QC、自动重试、0.1.83 preset 断言）；`experiments/fn_iq3s/smoke_serve.py`（Terminal serve 冒烟）；固定 75-token 的 `prompt_long_code.txt`。启动器 `run_upstream0183.cmd` / `run_readthrough_0158.cmd`。

### Terminal serve 隔离冒烟（通过）

- 启动：官方 Control 0.1.58 Python + 上游 Terminal 0.2.33 `terminal/strata.py serve --profile experiments/fn_iq3s/upstream0183.json --port 8090 --ready-file ...`；`serve --plan` 通过。没有改动 `E:\Strata\0225` 的原 profile/二进制。
- 运行中通过 `psutil.Process.environ()` 读回引擎子进程环境：`STRATA_RDNA2_PERF=0`、`STRATA_ADAPT_FETCH=1`、`STRATA_PIN_BY_NEED=0` 等；`engine started` 行含 `--adapt-every 1 --pcie-frac 0.40`。
- 日志（`bench-fn/serve-upstream0183.log`）：`expert arena: cudaHostRegister PORTABLE ok; large pages (2097152 B)`，`session is up (engine 0.1.83)`；**无** `RDNA2 perf preset ON`，**无** `cudaHostRegister of the whole arena FAILED`。
- 短请求（`请只回复两个字：正常`，`max_tokens 64`）：HTTP 200，返回 `正常`（finish_reason stop，22 generated，58 prompt）；serve 日志 `prompt 58 tokens ... 22 generated in 430 ms (51.1 tok/s)`、`decode expert cache hit rate: 75.9%`。请求后停服，确认无残留 `strata.exe`。证据 JSON：`bench-fn/serve-smoke-0183.json`（忽略目录，未入库）。

### 旧 0.1.58 / 新 0.1.83 持久配置小型配对复核

- `prompt_long_code`，384 token，贪心；两 profile 原样（旧=0.1.58；新=0.1.83 + `STRATA_RDNA2_PERF=0`），`bench_readthrough.py pair`。10 轮全部单次有效（无 invalid_attempts）：每轮 `cudaHostRegister PORTABLE ok`、`large pages (2097152 B)`，无 arena FAILED，新引擎无 preset ON。
- 第 1 组（old,new,new,old,old,new）：old 61.72 / 64.71 / 63.34（中位 63.34）；new 63.55 / 61.28 / 57.49（中位 61.28）。
- 第 2 组（new,old,old,new）：new 63.05 / 58.22；old 63.48 / 64.50。
- 合并 5+5：old 61.72 / 63.34 / 63.48 / 64.50 / 64.71，**中位 63.48**；new 57.49 / 58.22 / 61.28 / 63.05 / 63.55，**中位 61.28**（-3.5%）。本轮小样本未见 0.1.83 净增益，与上一轮“关预设约持平”（0.1.83 65.06/65.30 vs 旧 66.53/64.58）一致。新版 `pool multi gate/up` 计时 24.6–28.7 ms（旧 15.4–18.3 ms；跨版本口径不同，不可直接比），慢轮与宿主噪声同现，不据此下回归结论。
- 原始日志：`bench-fn/upstream0183-pair/`、`bench-fn/upstream0183-pair2/`（未入库）。

**上游分支结论：** 0.1.83 跑 IQ3_S 必须保留 `STRATA_RDNA2_PERF=0`；读穿强配置可原样复用；无证据支持移植旧 fork 的 RG/租约/常驻代码。

## 0.7 后续实验：正向开关 ABBA、8K 多轮质量、自动策略（2026-12-17 下午）

### A. 正向开关正式 ABBA（0.1.83 + `STRATA_RDNA2_PERF=0`）

- 方法：`bench_readthrough.py flag --env KEY=1 --repeats 2 --max-new 384`，顺序 `base,flag,flag,base` ×2（每开关 4 base + 4 flag，384 token 贪心，QC 门禁同 §0.6）。FUSE_HITS 因首轮名义正向，追加 2 块确认（再 8 轮）。

| 开关 | base 中位 | flag 中位 | 均值差 | 两块均值差(%) | 判定 |
|---|---:|---:|---:|---|---|
| `STRATA_B6_MMVQ_ROWS=1` | 58.74 | 59.66 | +0.7% | +1.8 / -0.5 | 块间不一致，不显著 |
| `STRATA_Q80_ROWS1=1` | 59.59 | 58.93 | -2.0% | -0.9 / -3.2 | 负（另有 1 次无效尝试，已重试） |
| `STRATA_FUSE_WAIT=1` | 62.46 | 59.71 | -2.4% | -3.2 / -1.6 | 负 |
| `STRATA_FUSE_HITS=1` | 58.59 | 59.43 | +2.5% | +0.7 / +4.3 | 追加确认 |
| FUSE_HITS 确认（4+4） | 59.27 | 60.40 | +0.4% | -0.9 / +1.6 | 块间不一致 |
| FUSE_HITS 合并（8+8） | 58.76 | 59.46 | +1.4% | +0.7 / +4.3 / -0.9 / +1.6 | 置换 p=0.335，不显著 |

- 40 轮有效（含确认）+ 1 次作废尝试（Q80：`cudaHostRegister PORTABLE ok` 但无 `large pages (2097152 B)`，自动重试成功；全部记录无 arena FAILED，`leftover_strata=0`）。
- 结论：**4 个开关均未达到稳定正向**，不写入 profile；B6/FUSE_HITS 名义略高但块间不一致、不显著。继续默认不启用这 4 个开关。

### B. 8K 长上下文多轮质量评测

- `quality_multiturn.py`：固定 4 轮对话，首轮为 ~8K token 的仓库文档 haystack（在 50% 处埋入暗号 `willow-copper-417`，实际 7344 prompt tokens），随后 T2 复述暗号、T3 数字 +100、T4 写 `f(x=517)` 返回 2x 的 Python 函数；thinking 关闭、temperature 0。规则判分 4 项（检索/记忆/算术/代码可执行），并核对 `f()==1034`。
- 四个配置：新旧 × `STRATA_ADAPT_FETCH` 开/关（关=仅把 env 改 0，其他不变）。**全部 4/4 通过**，四组 4 轮答复逐字相同（同一 sha256）；日志均 `PORTABLE ok`、大页生效、无 preset ON、无 arena FAILED。

| 配置 | FETCH | 通过 | T1 prompt | 4 轮总耗时 |
|---|---:|---:|---:|---:|
| 0.1.83 `upstream0183.json` | 1 | 4/4 | 7344 | 9.20 s |
| 0.1.58 `readthrough-0158.json` | 1 | 4/4 | 7344 | 9.78 s |
| 0.1.83 FETCH=0 对照 | 0 | 4/4 | 7344 | 10.60 s |
| 0.1.58 FETCH=0 对照 | 0 | 4/4 | 7344 | 10.44 s |

- 读穿开/关、旧/新均通过同一固定集；这是小样本固定集（不是完整质量认证）。证据：`bench-fn/quality-multiturn-summary.json`、`quality-multiturn-*.json`。

### C. 目标专属自动 PCIe/preset 策略（opt-in 小补丁）

- 源码：`engine/src/program/generate.cpp` 新增 `fn_iq3s_auto_target()`（+40 行）；`STRATA_FN_IQ3S_AUTO=1`（默认关）。目标签名：`flash_next` 编译几何 + 2560/48/512/10 维度 + native 名含 `qwen3.8-flash-next` 与 `iq3_s`（或 pack 名含 `iq3_s`）+ discrete gfx103x。
- 命中时：`STRATA_RDNA2_PERF` 未设则自动按 0（不启 RDNA2 预设，日志 `strata: FN IQ3_S auto policy: RDNA2 perf preset OFF (STRATA_RDNA2_PERF=0)`）；`--pcie-frac` 未给则默认 0.40（日志 `strata generate: FN IQ3_S auto policy: --pcie-frac 0.40 ...`）。显式 env/flag 仍优先，其他目标与默认未变。
- 用同款 Windows HIP 构建（`experiments/fn_iq3s/build_fn_iq3s_upstream.cmd`，`build-fn-iq3s/strata.exe`，`--geometry`=flash_next）。tag `4f07a6b` 的 engine 目录与官方 0.1.83 源提交 `158d71b` 逐文件相同（该提交是 tag 的祖先）。
- 新 profile `experiments/fn_iq3s/upstream0183-auto.json`：patched exe + `STRATA_FN_IQ3S_AUTO=1`，去掉了显式 `STRATA_RDNA2_PERF` 与 `--pcie-frac 0.40`，其余不变。Terminal serve 冒烟通过（`bench-fn/serve-smoke-auto-0183.json`）：`auto_requested=true`、两条 auto policy 日志命中、无 `RDNA2 perf preset ON`、`cudaHostRegister PORTABLE ok; large pages (2097152 B)`、HTTP 200 返回“正常”。chunk 补丁后重跑仍通过（`bench-fn/serve-smoke-auto-0183-chunk.json`）。
- 显式 vs auto 的 4 轮 ABBA（384 token，官方 0.1.83 explicit 对 patched auto）：explicit 59.85 / 53.18（中位 56.52），auto 51.81 / 56.51（中位 54.16）；两臂日志 `pcie experts ... share 102/256`（=0.40）、`--adapt-every 1`、`fetch admission` 均同。该轮 gate/up 27.4–34.1 ms 噪声大、n=2，不能据此判性能。
- 追加 4 轮（auto,explicit,explicit,auto）时主机大页分配失败：`large pages refused ... VirtualAlloc error 1450`（PORTABLE ok 但无大页）；按 QC 全部作废（4 次尝试均无效），未计入任何中位/结论。
- **解除大页阻塞：** 采用上游 PR #9504（[pinned: commit the large-page arena in pieces](https://github.com/Niko1221/Strata/pull/9504)）的思路，`engine/src/core/pinned.cu` 的 Windows 大页 arena 从单次 50GB `VirtualAlloc(MEM_LARGE_PAGES)` 改为先 `MEM_RESERVE`、对齐 2MB 后按 512 MiB 分块 `MEM_COMMIT|MEM_LARGE_PAGES`；任一块失败即释放全部回退 4KB；另加 aligned→reservation-base 映射让 `release()` 正确 `VirtualFree`。重编后日志 `strata: large-page arena: committed 50295996416 B in 94 x 512 MiB pieces`，仍打印 `large pages (2097152 B)`，大页恢复（`bench-fn/largepage-probe6`）。
- 恢复后用**同一 patched build** 的显式 profile（同 exe，保留 `STRATA_RDNA2_PERF=0` + `--pcie-frac 0.40`）对 auto 做 2×4 轮 ABBA：explicit 61.72 / 61.72 / 61.19 / 62.25（中位 61.72），auto 58.29 / 61.62 / 57.79 / 61.28（中位 59.79）。两个 auto 慢轮 gate/up 28.3–28.6 ms（正常 gate/up 的两轮 61.62 / 61.28；explicit gate/up 25.8–26.4 ms）；两臂 share 均 102/256、无 preset ON。噪声范围内没有 auto 惩罚的证据，也没有独立吞吐增益。
- 结论：自动策略功能等价、保持 **opt-in**；主 `upstream0183.json` 仍用官方 0.1.83 + 显式设置，未把 auto 设为默认。chunk 大页补丁是 Windows 大页碎片兜底（本地小补丁，未上游化）。

## 0.8 早期 Qwen4 台阶（70–80→~104）复盘与 IQ3_S 探索排序（2026-12-17 晚）

前一版优化方向只围绕 Round3 的 `104.40→168.9`，漏掉了 104 之前 Round1/2 与更早调优已带来的 70–80→~104 台阶。补记来源（本机 Qwen4 原记录，不在本仓库）：`F:\本地大模型优化\docs\第一轮移植验收报告.md`、`第二轮实验验收与技术报告.md`、`第三轮优化方案与意见.md`，以及 `E:\Strata\0225\Qwen4-35B-A3B-部署与调优.md`。

### A. 早期台阶的构成（Qwen4，q4_lite；各数字不可相加）

| 机制 | Qwen4 已测 | 对 IQ3_S 的平移 |
|---|---|---|
| `--spec-min-p 0.5` | spec4+0.5 长答 79.7 / 短答 81.9；无 min-p 65.8/64.4（约 -20%） | 已在用 0.5 |
| `--kv k8v4` | 40K 后 decode 54.2→71.7（+32%） | IQ3_S 旧实测持平，不重做 |
| DFlash2 + Q4_0 草稿包 | MTP 68.9→76.7–78.3（+12%）；draft 省 ~1.8 GiB → 槽位 +10–17%，长答 115–157 | 旧 0.1.58 结论已作废（§0.9 于 0.1.83 重测：仍 -8.2%，以新数据为准）；**草稿瘦身→省显存的思路**可类比 `--mtp-q4` |
| `STRATA_DENSE_I8=1` + `DENSE_I8_UPMIX=1` | 40K prefill 1692→1840（+8.7%） | 0.1.83 HIP 没有这个开关（只剩 CUDA `DENSE_I8_TC`），要移植；只影响 prefill |
| 3 个 micro PR（#7796 GDN n=2048 展开 / #7841 αβ tiling / #7834 Q8 HC stage-once） | 两个 decode 窗口 +7–10%（方向一致，作者称非强显著） | 为 q4_lite 2048 形状写的，FN hidden=2560 需重做/复测 |
| `STRATA_HC_REQ8=1` | 第一/二轮所有候选都带；与 `STRATA_HC_Q8=1` 不同 | IQ3_S 从未单测；0.1.83 有通用 HIP 路径（欠量化会把 HC 投影转 int8+fp32/32 标度，腾 VRAM 给专家槽） |
| `STRATA_SIDE` Sideways GEMV（bit1/4 稠密/HC，bit16/64 DFlash2 resident） | 第一轮：短 JSON 86.5→102.7（+18.7%）、工具 91.5→102.7、32K 后 74.9→83.9；第二轮 side85_pf24 短 JSON 104.6、工具 105.2、长码 132.4、32K 后 85.6（side0_q4 对应 89.1/93.6/118.6/71.4） | `SIDE` 位是 q4_lite 专用；IQ3_S 的对应物只测过 RG=1 dense 且误差偏大，不能直接套 |
| `STRATA_PF_DF=24` | DFlash2 草稿 GPU 再 -111µs/轮，<1% | DFlash2 专用，MTP 不适用；CPU 侧同类是默认 2048 的 `STRATA_IQ_PREFETCH` |
| Qwen4 专用 rocBLAS 表 / Knapsack 专家表 | 表 +5.8% 长 prefill（234K）；Knapsack 首问 71.8→82.8（+15.3%）、四题均值 91.9→95.4（+3.8%） | IQ3_S 已用本机 `rocblas-tables-flash`；**目标专属 Knapsack 表还没有** |
| `--mtp-q4 all` | Qwen4 当时用 MTP 测得中性（4,029–4,114 槽、无收益），随后换 DFlash2 才有 +12% | IQ3_S 以 MTP 为最终草稿器，0.1.83 的 `--mtp-q4 all/proj/head` 从未对其 A/B |

**结论：70–80→104 的主要是五类**——省显存换更多专家槽（k8v4、Q4 草稿包）、更快草稿器（DFlash2 resident）、dense/HC 微内核（SIDE/HC_REQ8）、dense prefill int8（DENSE_I8）、专家排序（Knapsack）。它们都不是 Round3 的 lp2/RR/RT 整层常驻大工程。**这些类别里，上一版 IQ3_S 清单漏了 `--mtp-q4`、`STRATA_HC_REQ8=1`、`DENSE_I8`（需移植）和 3 个 micro PR 的 FN 重做；另外 Qwen4 后来把 `--pool-workers` 7/9/11、`--host-core last` 判负，上一版不该把它们列得靠前。**

### B. 当前 IQ3_S 账本（0.1.83 强配置，384-token 的 119 轮）

每轮约 52.3 ms：verify wait for rings 15.0 ms、CPU pool 27.8 ms（其中 gate/up 26.2、down 1.1）、MTP drafting 4.3 ms，其余约 5 ms。CPU pool 是第一大头；任何能直接降 gate/up 的开关排最前；`--mtp-q4` / `HC_REQ8` 走的是 Qwen4 早期同一机制（省显存/减字节→槽位/草稿）。

### C. 修正后的 IQ3_S 探索排序（v2；DFlash2 复测后的 v3 见 §0.9）

**第 0 步（测量纪律）**：先按 Qwen4 的教训固定输出/宽度做判定：`--spec-follow`、`STRATA_SPEC_T_CYCLE`、`STRATA_SPEC_TRACE`（同配置 greedy 会漂移、接受率随之漂移）；继续 ABBA、QC 门禁，并记录 gate/up ms、share、invalid attempts。

| 顺位 | 实验 | 预期/依据 | 成本/风险 |
|---:|---|---|---|
| 1 | `STRATA_IQ3S_MT1=1` | 直接打 CPU gate/up 26 ms；AVX2 单 token 组走多 token 内核（上游注释：单 token 组占 decode CPU 专家多数） | 单 env；改舍入→质量门禁 |
| 2 | `--mtp-q4 all`（再拆 `proj`/`head`） | MTP 占 ~1049 MiB、草稿 4.3 ms/轮；Q4 dense/head 省显存且减字节；同 Qwen4 Q4 草稿包思路 | 单 flag；可能改接受率→质量门禁 |
| 3 | `STRATA_HC_REQ8=1` | HC 投影 int8+scale，省 VRAM 给专家槽、减 HC 读字节；0.1.83 支持但 IQ3_S 没测 | 单 env；改舍入 |
| 4 | `STRATA_IQ_PREFETCH` 扫 1024/4096（默认 2048）、`--pool-tasks`、`--host-core sibling` | CPU pool 大头；预取默认已在用，扫尾项 | 低风险；Qwen4 的 `--pool-workers` 7/9/11、host-core last 已判负，不要重测 |
| 5 | `--spec 6/8`（5 旧测无益）＋`STRATA_SPEC_T_CYCLE` 量每宽度 | 接受率 81%、3.25 tok/轮；窗口成本未知 | 单 flag；改文本/接受率 |
| 6 | Knapsack 目标专属专家表 | Qwen4 首问 +15.3%、均值 +3.8%；IQ3_S 专家大小 7 档更异构 | 需采集路由轨迹+新表；旧表回退 |
| 7 | 槽位/预算：`--vram-reserve-mib`、`--kv-resident`、`--expert-cache`、`--adapt-swaps` | 2857 槽、每轮 162 次 fetch admission；但在 2/3 之后做更有意义 | Qwen4 4,450–4,520 槽后判槽位非瓶颈，不能先验外推 IQ3_S |
| 8 | `STRATA_PCIE_BALANCE=1` 等自适应份额修正；`STRATA_ADAPT_OVERLAP=1` / wait-for-rings 15 ms overlap | 等待环 15 ms；0.1.83 在 Windows AMD 自动禁用 overlap | 后者需查禁用代码，属中期 |
| 9 | Qwen4 三项 micro-PR 给 FN 2560 重做；DENSE_I8 W8A8 dense-prompt 移植；RG=1 dense 的精度修复 | Qwen4 各 +7–10%（decode）/ +8.7%（prefill）；IQ3_S RG=1 误差偏大 | 需重编/精度门禁；DENSE_I8 仅 prefill |
| 10 | FN 整层常驻/持久内核、H2(2560) | 最后的大工程，当前 CPU pool 尚是主瓶颈 | 高成本；先等 1–8 结论 |

**先不做/已否**：IQ3_S 的 k8v4（持平）；DQ（未移植）；DFlash2 已按 §0.9 在 0.1.83 重测（同 build 仍 -8.2%，降级）；`STRATA_SIDE`、`STRATA_PF_DF`（q4_lite/DFlash2 专用）；RG=15；`--pool-workers` 7/9/11、host-core last（Qwen4 判负）；4 个正向开关（§0.7 判不显著）。`STRATA_HC_Q8=1`（已在用）≠ `STRATA_HC_REQ8=1`。

## 0.9 DFlash2 在 0.1.83 上的复测（排序 v3，2026-12-17 夜）

§0.8 把「DFlash2 慢于 MTP」当既成事实不换，依据是 2026-11-08 的旧环境测试，不能直接代表 0.1.83。这里撤回先验，重测并修正排序。

### A. 旧测试与新版的上游参考

- 旧记录（`E:\Strata\0225\交接文档.md` §18.17，2026-11-08，0.1.58 时代）：MTP 49.0/41.3，DFlash2 单独 47.5/38.9，DFlash2+MTP 兜底 45.7/39.8 tok/s；当时用 `--spec 4 --spec-min-p 0.5` 的 IQ3_S profile、没有今天的 DFlash2 推荐 flags。
- 包不是新因素：旧 `qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`（339,694,592 B，SHA 4df2e5ab…c664c）与 0.1.83 `drafting.py` 的 `TUNED_NAME/TUNED_BYTES/TUNED_SHA256` 一致（Strata tuned、Q4_0 selector）。新版变化在引擎与推荐参数。
- 0.1.83 Terminal `drafting.py` 给 DFlash2 的配方：`--draft dflash2 --draft-model <tuned selq4> --draft-fallback none --mtp-draft-vocab <file> --spec 6 --draft-conf <slot 分档>`；`--draft-conf` 档位 `≥12000→0.35, ≥7500→0.5, ≥3000→0.7, else→0.8`（按 drafter 开启后的引擎槽位数）。DFlash2 单独不加载 MTP 层：日志 drafter 626 MiB、selector Q4_0 省约 174 MiB；MTP 日志 1049 MiB。
- 上游对 **Qwen4** 的 gfx103x 仍记 DFlash2 比 MTP 慢（`drafting.py` `QWEN4_HIP_DF2_CLASSES` 注释），但那是 Qwen4 / `QWEN4_SLOWER_ARCHS` 的矩阵，不能套给 Flash-Next IQ3_S。新 Terminal 对 FN + HIP gfx1030 不在 `AUTO_MTP` 例外（只有 hip gfx1201）也不在 `AUTO_MTP_FASTER`（只有 cuda sm86），即 `choice_of` 在 FN Auto 会选 DFlash2；旧 §0.5 的「Auto 仍是 MTP on RX6000」不能再当结论。

### B. 复测设置（隔离）

- 从上游签名 feed 取回 pin：`https://github.com/Niko1221/Strata/releases/download/v0.2.16/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`，下载到 `bench-fn/dflash2/`，大小 339,694,592 B、SHA-256 4df2e5ab…c664c 校验通过。**未改生产。**
- 官方 0.1.83 首轮 64-token 冒烟 40.35 tok/s 但 `large pages refused ... VirtualAlloc error 1450`，按 QC 作废（不计）。后续两臂统一用 patched `build-fn-iq3s/strata.exe`（分块大页 + `STRATA_FN_IQ3S_AUTO=1`；两臂日志均 `large pages (2097152 B)`、`share 102/256`、无 preset ON）。
- DFlash2 臂：在 `upstream0183-auto.json`（同一 patched exe、auto 策略）上，去掉 `--mtp` 与 `--spec-min-p 0.5`，设 `--spec 6`，加 `--draft dflash2 --draft-model <tuned selq4.pack> --draft-fallback none --mtp-draft-vocab E:\Strata-data\mtp\rt\draft_vocab.bin --draft-tap block-input --draft-conf 0.8`（或扫其它 conf）。MTP 臂 = `upstream0183-auto.json`（spec4/min-p0.5）。
- prompt_long_code 75 prompt tokens、384 新 token、greedy、每次新进程；384 token 全部有效（无 invalid retries）。日志 `bench-fn/dflash2-*`；汇总 `bench-fn/dflash2-combined-summary.json`。

### C. 结果

- **单次 conf 扫描（384 token）**：conf 0.8→42.56 tok/s（3025 槽）、0.7→41.59（2919）、0.5→36.25（2730）、0.35→39.31（2876）。自动槽位在 2730–3084 间波动，恰好跨 3000 的 0.7/0.8 分档，所以两者都测；最好只有 42.56。
- **同 build、同时段 ABBA（2 块反向顺序：mtp,dflash2,dflash2,mtp / dflash2,mtp,mtp,dflash2）**：MTP 48.06 / 43.39 / 48.50 / 48.86（**中位 48.28**）；DFlash2 conf0.8 43.88 / 44.75 / 45.79 / 43.70（**中位 44.32**）→ **-8.2%**（均值 47.2 vs 44.53）。
- 该时段 gate/up 噪声：MTP 25.8–33.3 ms（通常 ~26），DFlash2 18.1–20.1 ms；DFlash2 每轮更快（wait≈22.1 ms、pool≈20、draft≈5.0），但 384 token 需要 **161 轮**（接受率 0.79–0.80、2.37–2.39 tok/轮），MTP 只要 **120 轮**（3.17–3.24 tok/轮）。DFlash2 省下的池/draft 时间被多出的 34% 轮次吃掉。槽位 DFlash2 2942–3084 vs MTP 2611–2892。
- **结论**：0.1.83 + tuned selq4 + 推荐 spec6/槽位 conf + block-input 的 DFlash2，在当前 384-token（短 prompt/代码风格输出）同 build ABBA 中**仍比 MTP 慢约 8%，不支持切默认**。它不再是一个「没测过」的假设，也不是因为旧环境就否掉；新数据支持继续用 MTP。若换更长上下文/不同输出长度，结论可能变（本轮只覆盖 384 token）；DFlash2 的 `--draft-vocab en` 等剩余旋钮未测。

### D. 排序 v3（在 §0.8C 基础上，加入 DFlash2 结论）

1. `STRATA_IQ3S_MT1=1`（CPU gate/up 最大头）
2. `--mtp-q4 all`（后拆 proj/head；草稿瘦身）
3. `STRATA_HC_REQ8=1`（int8 HC，省槽位）
4. `STRATA_IQ_PREFETCH` 1024/4096、`--pool-tasks`、`--host-core sibling`；`--draft-vocab en` 同属低风险低预期（也适用于 MTP）
5. `--spec 6/8` 与 `STRATA_SPEC_T_CYCLE` 测量（仅 MTP 主臂）
6. Knapsack 目标专属表
7. 槽位/预算（在 2/3 之后）
8. `STRATA_PCIE_BALANCE=1`；`STRATA_ADAPT_OVERLAP=1` / wait-for-rings 15 ms overlap
9. Qwen4 micro-PR 对 FN 重做；`DENSE_I8` 移植；RG=1 精度修复
10. FN 整层常驻 / H2(2560)

**已重测后不优先**：DFlash2 与它的 `--draft-conf`/`--spec 6`/selq4/draft-tap/fallback-none 组合（本轮 0.1.83 同 build −8.2%）。**仍未测但低成本**：`--mtp-q4`、`HC_REQ8`、`IQ3S_MT1`、`--draft-vocab en`。**已判负/不适用**：k8v4、DQ（未移植）、`STRATA_SIDE`、`STRATA_PF_DF`、RG=15、--pool-workers 7/9/11、host-core last、4 个正向开关。

## 0.10 MTP 权重版本核验（2026-12-17 夜）

- 本地 `E:\Strata-data\mtp\rt`（2026-10-19 生成）：dense.bin 116,099,072 B（SHA c724dc0b…），experts.bin 707,788,800 B（SHA 09398406…），dense.txt 1,880 B，draft_vocab.bin 425,196 B（SHA b1e1d3a7…，与上游 `terminal/data/draft_vocab.bin` 相同=默认 CJK 子集）。
- 本地 `mtp-manifest.json` 的 31 个张量逐一对照上游 v0.2.33 `terminal/tools/mtp_fetch.py` 的 `SHA256`：**31/31 匹配**，pinned revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`。
- 上游 main 仍等于 v0.2.33（4f07a6b），`mtp_fetch.py` 的 `PINNED_REVISION` 没变。HuggingFace Qwen/Qwen3.8-Flash-Next 当前 HEAD 是 `812d96e1…`（lastModified 2026-11-07），比 pinned 的 2026-09-30 新，但对比两 revision 的 144 个文件：**只有 README.md、chat_template.jinja、tokenizer_config.json 变化**；131 个 model shard 的 size/hash 全部相同 → 没有更新的 MTP 或主干权重。
- 转换器：上游 `mtp_rt.py` 与旧安装 diff 仅把 2560/640/512 泛化到 Qwen4 的 2048/512/256 形状（+7/-1 行），对 Flash-Next 输出不变；上游 setup 仍 `mtp_pack.py --experts q2_0` → `mtp_rt.py`。本机 `mtp-q2_0.gguf.report.json` 也记为 q2_0。没有找到 tuned MTP 一类替代权重。
- 结论：**MTP 权重是上游 v0.2.33 的 pinned 最新版**（且与当前 HF 最新 revision 的权重一致）；没有可升级的新 MTP 权重。可调的只是运行时参数：`--mtp-q4 all|proj|head`（未测）、`--mtp-draft-vocab en`（未测）、`--spec`/`--spec-min-p`。

## 0.11 原排序实测（一）：IQ3S_MT1 / --mtp-q4 all / HC_REQ8（2026-12-17 下午晚）

统一条件：`build-fn-iq3s/strata.exe`（分块大页 + `STRATA_FN_IQ3S_AUTO=1`，同一 patched build）、`upstream0183-auto.json` 为 base（auto policy：RDNA2 preset 0、pcie-frac 0.40）、384-token prompt_long_code、greedy、每轮新进程；ABBA 交替。此段时间宿主比早前慢（base 48–50 tok/s，早前 61–62），**只做同时段对比**，并用 gate/up 作为噪声协变量。脚本 `experiments/fn_iq3s/bench_abba.py`；日志 `bench-fn/flag-*`。

### A. `STRATA_IQ3S_MT1=1` — 本机 AMD 是 no-op（不是有效负结果）

- 4 轮 ABBA：base 50.39 / 49.47（中位 49.93），flag 46.93 / 49.14（中位 48.04），表观 −3.8%。
- **结论：无效应**。`native_expert.cpp::native_gu_mt_min` 的 `iq3s_one` 要求 `cpu_avx2_ok() && !cpu_avx512_ok() && iq256_gather_setting() != 0 && cpu_gather_fast()`；`expert_layout.cpp::cpu_gather_fast()` 先检查 CPUID vendor 必须 **GenuineIntel** 且带 AVX-VNNI 等，本机是 AuthenticAMD Ryzen 5 5600X → 直接 false，`STRATA_IQ3S_MT1=1` 改变不了 `mt_min`。上表差异只是噪声，不应记作该开关变慢。
- `STRATA_IQ_MT_MIN=1`（另一个更宽的开关，直接设 mt_min，无 vendor 门）未测；上游记录在 Ryzen 7600 AVX-512 上 −1..−3%，在 AMD AVX-2 上更可能无益，不建议优先。

### B. `--mtp-q4 all` — 初步正向 +1.9%（两块均正）

- 日志确认生效：`strata mtp: --mtp-q4: 10 projections as Q4_0 (37.3 MiB)`；`draft head over 106299 tokens as Q4_0 (146.0 MiB read per step, was 212.9)`。
- 2×4 ABBA（块 1 `base,flag,flag,base` = 49.02 / 49.57 / 47.43 / 46.32；块 2 `flag,base,base,flag` = 48.71 / 48.58 / 47.88 / 50.49）：**base 中位 48.23**，**flag 中位 49.14** → 中位 **+1.9%**、均值 **+2.3%**；两块的均值差 +1.7% / +2.8%（都正）。
- 机制对得上：MTP drafting 中位 **7.64→6.18 ms/轮**；接受率中位 0.793→0.804；tokens/round 3.225→3.16；槽位中位 2887→2889（基本不变）；gate/up 中位 27.04→26.02 ms（宿主噪声）。两块各有 1 次 `cudaHostRegister of the whole arena FAILED`（共 2 次）已作废并在新进程重试成功；最终 8 轮全部 valid、无残留。
- **判定：有希望（~+2%，两块同向，机制清楚），但幅度小且尚未质量门禁/未追加更多轮**；先列“候选待确认”，不改 profile。下一步可再跑一块 + 质量评测，并拆 `--mtp-q4 proj` / `head` 看收益来源。
- **§0.12 后续：重启后正常态复测中位 +0.2%、均值 −1.0%，此正向判定作废；不采用。**

### C. `STRATA_HC_REQ8=1` — 首块 −2.2%，接受率略降

- 日志确认生效：`STRATA_HC_REQ8: hyper-connection projections as int8 + fp32/32 scales, 675 MiB`；原来的 `STRATA_HC_Q8=1: 0.62 GiB ... Q8_0 hyper-connection` 变为 0.00 GiB。槽位 2731/2778 → 2917/2994（约 +180）；gate/up 28.15/26.44 → 25.05/25.86 ms。
- 4 轮 ABBA：base 48.63 / 48.55（中位 48.59），flag 48.04 / 46.97（中位 47.51）→ **−2.2%**；接受率 0.820/0.792→0.787/0.788，tokens/round 3.32/3.24→3.22/3.23；虽槽位变多但接受率略降，净负。
- **判定：首块为负，不优先；** 只有一块（n=2/arm），若后续要翻案先跑 reverse block。**§0.12 重启后 −8.2%，再确认负。**

### D. 下一步

按 §0.9D 的下一项是第 4 项（`STRATA_IQ_PREFETCH` 1024/4096 等，低预期）；同时最值得追加的是 `--mtp-q4 all` 的确认块 + `proj`/`head` 拆分 + 质量门禁（目标已校验草稿，但需实测确认）。

## 0.12 重启后的干净态复测（2026-12-17 15:18–15:35）

- **重启前（14:45–15:10）是降速状态**：同 build/profile，wait-for-rings 14.9→23.3 ms、MTP drafting 4.2→7.6 ms，而 CPU pool/gate-up 没变 → 属 GPU 侧状态（疑似 PCIe/时钟掉频），不是代码/profile 回退。用户重启后恢复。
- 重启后第一次 base（`bench-fn/base-recheck/00-base-auto.log`）：**66.17 tok/s**；wait 15.31 ms、pool 24.08、gate/up 22.59、draft 4.23 ms；slots **3483**（重启后 VRAM 更干净；此前 2857），accept 0.802，118 rounds，3.26 tok/round。配置/二进制未变（`upstream0183-auto.json`、patched build）。
- **`--mtp-q4 all` 2×4 ABBA（重启后）**：base 65.83 / 65.59 + 65.32 / 66.02（**中位 65.71**，均值 65.69）；flag 66.49 / 65.29 + 62.03 / 66.37（**中位 65.83**，均值 65.05）→ 中位 **+0.2%**、均值 **−1.0%**（一块 flag 62.03 的 gate/up=25.24 偏高，属噪声）。日志：draft 4.22–4.27→3.55–3.69 ms、gate/up 23.1–23.2→22.0–22.3（除噪声轮）；但 **tokens/round 3.25–3.27→3.12–3.18**、轮次 118–119→122–124，多出的轮次抵消 draft 收益。**此前 +1.9% 不稳健，作废；不采用。** 8 轮全部有效、无重试。
- **`STRATA_HC_REQ8=1`（重启后一块）**：base 65.65 / 66.00（中位 65.83），flag 61.87 / 59.01（中位 60.44）→ **−8.2%**；base 1 次 arena FAILED 已作废重试成功。日志确认 HC_REQ8；slots 3478→3542，gate/up 23.3→24.1/26.4，wait 15.1→16.9–17.0，pool 24.8→25.6/28.1，接受率 0.801→0.788，tokens/round 3.25–3.28→3.24。**确认负，不采用。**
- `STRATA_IQ3S_MT1=1` 在 AMD 上是 no-op（§0.11 A），重启不改变。
- 结论：健康态基线是 **66.17 tok/s（384-token 单轮）**；不要再拿 49 左右的降速数字做基线。前两个候选在健康态无收益；按 §0.9D，下一项是 `STRATA_IQ_PREFETCH` 等（也可补测 `--draft-vocab en`）。

## 0.13 重启后干净态：`--draft-vocab en` 正向 +3.8%（候选）

- 条件同 §0.12 健康态：patched 0.1.83 build + `upstream0183-auto.json`，在 flag 臂追加 `--mtp-draft-vocab E:/Strata/leap-upstream/terminal/data/draft_vocab_en.bin`（上游自带 en 子集；`--mtp` 仍指 rt）。384-token prompt_long_code。2×4 ABBA：块1 `base,flag,flag,base`、块2 `flag,base,base,flag`。
- **结果**：base 66.49 / 66.84 + 63.34 / 64.29（**中位 65.39**，均值 65.24）；flag 68.96 / 67.81 + 67.60 / 67.94（**中位 67.88**，均值 68.08）→ **中位 +3.8%、均值 +4.3%**；块差 +2.6% / +6.2%。块2 的 base 偏低（gate/up 24.6–24.7、slots 3409/3238，块1 为 23.0–23.2/3477–3478），有宿主噪声，但块1 干净对比仍有 +2.6%。所有 8 轮 valid；首轮 base 1 次 arena FAILED 已作废重试成功。
- **机制对得上**：MTP draft head 从 106,299 tokens / 212.9 MiB → **40,525 tokens / 81.2 MiB**；槽位 3478→3547–3555（约 +75）；MTP drafting 中位 4.21→3.32 ms/轮；接受率 0.801–0.823 vs 0.788–0.815（同档）；tokens/round 3.25–3.31 vs 3.24–3.30（基本同）。
- **判定：有希望（+3.8%，机制清楚），但只能按工作量选择性用**：上游 `DETAILS.md` 明确 en 子集对 CJK “gets almost no drafts”，中文任务会退化；本测是英文/代码 prompt 的收益。未改默认 profile。下一步需对中文 prompt / 8K 多轮质量做门禁，若只在 code/English 工作负载用，需明确切换政策。

## 0.14 第 4 项其余：`STRATA_IQ_PREFETCH=4096` 无益；en vocab 中文 −22.1%

- **`STRATA_IQ_PREFETCH=4096`（重启后健康态，prompt_long_code 384 token）**：ABBA base 66.96 / 67.00（中位 **66.98**）vs flag 66.55 / 66.99（中位 **66.77**）→ **−0.3%（噪声）**。gate/up 23.34/22.96 vs 22.89/22.98 ms、slots 3486/3481 vs 3482/3481。无收益；保持默认 2048。1024 未测。全部 4 轮 valid，无重试。
- **`--draft-vocab en` 在中文 prompt 的回归**（`F:\本地大模型优化\bench\prompt_chinese.txt`，384 token、同健康态 patched auto 基线，ABBA `base,flag,flag,base`）：base 56.56 / 55.56（中位 **56.06**），flag 43.64 / 43.71（中位 **43.68**）→ **−22.1%**。日志：接受率 0.681/0.663 → 0.396/0.405，tokens/round 2.31/2.24 → 1.57，轮次 166/172 → 245/246；draft ms 3.54–3.61→2.51–2.54（省时间），槽位 3485→3550；但中文草稿几乎都拒收，多出的 45% 轮次拖慢。
- **结论**：`--draft-vocab en` 的 +3.8% 只在英文/code prompt 成立，中文 −22.1% 不能接受；**不能作为全局默认**。如要在 code/English 专用 serve 副本中使用，需单独 profile + 明确仅限该工作负载；主 `upstream0183-auto.json` 保持默认 CJK vocab。下一步按 §0.9D：`--pool-tasks 36`、`--host-core sibling`、`--spec 6/8`、Knapsack、槽位预算、overlap 等。

## 0.15 第 4/5 项收尾：`--pool-tasks 36`、`--host-core sibling`、`--spec 6/8` 均不采用

- 条件：§0.12 重启后的 patched `0.1.83` + `upstream0183-auto.json`，`prompt_long_code` 384-token greedy；每臂都过同一套锁页/大页/引擎/预设 QC，`--pool-tasks` 与 `--host-core` 用 4 个 ABBA 块（`base,flag,flag,base` 与反向交替，各 8 个有效样本），`--spec 6/8` 各用 2 个 ABBA 块（各 4 个有效样本；日志里的轮次/接受率/窗口分布完全可复现，效应量也足够大）。本轮宿主在 16:00–16:30 的绝对基线漂到 64–66 tok/s（base 的 wait≈15 ms、draft≈4.2 ms 稳定，变化主要来自 CPU pool/gate-up）；只使用同块配对比较，不把绝对 tok/s 与 §0.12/0.13 的 66–68 直接比。
- **`--pool-tasks 36`：无稳定收益，保持自动 18。** 默认日志是 `CPU pool tasks/phase: 18 (automatic), participating threads: 6`；flag 日志确认 `36 (capped by rows)`。干净样本 `post-reboot-pooltasks36-3..6` + `-6fill`：base 63.37 / 63.81 / 65.45 / 62.50 / 65.45 / 64.99 / 65.96 / 64.92（**中位 64.96**，均值 64.56）；flag 60.76 / 62.36 / 64.07 / 65.05 / 66.43 / 66.09 / 66.31 / 65.79（**中位 65.42**，均值 64.61）→ **中位 +0.72%、均值 +0.08%**；四块差 −3.2% / +0.9% / +1.6% / +0.9%，方向不一致。指标均值 wait 14.99→15.12 ms、pool 25.47→25.43、gate/up 23.96→23.87、rounds 119.25→118.63、tokens/round 3.237→3.251，没有机制收益。1 个 flag 出现 arena FAILED 重试仍失败，按规则作废并用新进程补 1 个有效样本（`-6fill`）；另有一组 `-1/-2` 在测量时并行读了文档导致 base 的 pool 升到 28–33 ms，属于实验条件受扰，已整组作废、不纳入统计。
- **`--host-core sibling`：无可复现收益，保持默认 `first`。** 日志确认 workers 始终是逻辑处理器 2,4,6,8,10，只有 host 从 0（`--host-core first`）移到 1（`--host-core sibling`）。`post-reboot-hostcoresibling-1..4`：base 66.66 / 65.91 / 65.80 / 65.47 / 65.90 / 65.62 / 66.29 / 66.29（**中位 65.91**，均值 65.99）；flag 66.03 / 66.67 / 66.78 / 65.67 / 66.05 / 66.44 / 65.94 / 65.73（**中位 66.04**，均值 66.16）→ **中位 +0.20%、均值 +0.26%**；四块差 +0.1% / +0.9% / +0.7% / −0.7%。前 4 轮曾见 +0.5–0.75%，扩到 8+8 后消失；指标均值 wait 15.056→15.056 ms、pool 24.600→24.590、gate/up 23.098→23.109、draft 4.223→4.240，没有可测的机制变化。1 个 base attempt arena FAILED 已作废重试成功，最终 8+8 有效。
- **`--spec 6`：−1.2%，拒绝。** flag 追加 `--spec 6`；本 build 默认启用 suffix drafter，日志确认实际 verify 窗口从 **6→8 tokens**（`--spec` 4 也会被 suffix 扩到 6），槽位约同（3475→3473）。`post-reboot-spec6-1..2`：base 66.11 / 65.07 / 67.01 / 67.61（**中位 66.56**，均值 66.45）；flag 65.58 / 65.66 / 65.56 / 65.80（**中位 65.62**，均值 65.65）→ **中位 −1.41%、均值 −1.20%**，两块差 +0.05% / −2.42%。机制清楚：rounds 118→93（−21%）、tokens/round 3.28→4.15（+26.5%），但接受率 0.803→0.722、每层 distinct experts 6.20→7.85，wait 14.97→19.79 ms、pool 24.82→30.74、gate/up 23.36→28.85、MTP draft 4.19→6.20 ms；每轮变贵超过轮次减少。全部 4+4 valid，无重试。
- **`--spec 8`：−13.4%，强烈拒绝。** 本 HIP build 的 verify 窗口仍被封在 **8 tokens**（`strata verify: window up to 8 tokens`），但 `--spec 8` 允许 MTP 过度起草：窗口分布 T8 占 46–60 / 84–91 轮，接受率降到 0.61；并非得到更宽验证窗。`post-reboot-spec8-1..2`：base 65.64 / 63.98 / 65.72 / 62.51（**中位 64.81**，均值 64.46）；flag 56.37 / 54.79 / 52.23 / 59.88（**中位 55.58**，均值 55.82）→ **中位 −14.24%、均值 −13.41%**，两块差 −14.2% / −12.6%。机制：rounds 119→87.75、tokens/round 3.243→4.405，但接受率 0.799→0.609、distinct 6.22→9.32、wait 15.07→24.28 ms、pool 25.54→38.87、gate/up 24.01→36.48、MTP draft 4.23→7.95 ms；轮次下降远抵不过每轮膨胀。1 个 flag arena FAILED 已作废重试成功，最终 4+4 valid。
- **结论**：三项均不采用，`upstream0183-auto.json` 不变（auto pool=18、host-core first、spec4）。§0.9D 第 4 项的 prefetch/pool/host-core 与第 5 项的 spec 已收尾；下一优先是第 6 项 Knapsack 目标专属 expert profile，然后槽位/预算、adaptive overlap、micro-PR/DENSE_I8 移植、整层常驻/H2。

## 0.16 全面移植启动：Qwen4 Leap 机制 → FN 专属（2026-12-17 17:00–17:20）

- **分支与参考源**：新建 `exp/fn-iq3s-full`（自 `exp/fn-iq3s-upstream` / `7922d9593` 切出），构建仍用 `build-fn-iq3s`（`flash_next` + `gfx1030`）。源码参考改为 `exp/rdna2-ng-adaptive`（`ecb8ebde2`，只读 worktree `E:\Strata\leap-ng`）：它在 R3 之上含 `36c02ef`（RDNA2 的 `multiProcessorCount` 是 WGP 数，CU 须 `major==10 ? mp*2 : mp`；`h2_scan` 按物理 CU 启动）与 `e5e364c`（`rdna_prog2` 用运行时 `Run::ng` 参数化 40/60/72，RX 6800 XT 自动60；不可硬编码40）。
- **适用性边界（不能照搬）**：日志里的 216 tok/s / DFlash2 / Qwen4 是 40 层、hidden 2048、256 experts top-8、FF512、DFlash2 的 `q4_lite`；本机 FN `flash_next` 是 48 层、hidden 2560、512 experts top-10、FF640、36 GDN + 12 QSA、4×HC，最终草稿器是 MTP（不是 DFlash2）。从 `E:\Strata-data\packs\sc117_iq3_s\native_experts.txt` 核实，逐层混合专家为 gate/up 类型 18(IQ3_XXS)/22(IQ2_S)/21(IQ3_S)/23(IQ4_XS)，down 为 20(IQ4_NL)/42(Q2_0)；当前 Qwen4 专家解码只覆盖 12/13/14/23（与 GDN/RR/RT/DQ/H2/RG 的 2048 常量），所以 R3 的 SIDE 229/RR/RT/DQ/H2/RG15 均不能直接开。
- **先量清现有通用 GPU-PCIe 路径**（v0.2.33，同一 patched build，`prompt_long_code` 384）：base 63.53；`--pcie-frac 1`（auto 模式=2，搬入 staging 再算）CPU experts 0.88 个/层、pool 4.21 ms/轮，但 wait-for-rings **47.93 ms**、decode **51.57 tok/s**。追加 `--pcie-mode direct`（mode=1，GPU 直接读 mapped pinned arena）：pcie experts 9.49 个/层、wait **67.94 ms**、decode **37.50 tok/s**（base 64.05）。**开关不能完成 CPU-free**：通用 `native_expert_grouped` 直读或 staging 都受 PCIe/访存模式拖累；需要 R3 那类按 RDNA2 重写的直读/侧向内核与缓存/整层融合，而不是 `ADAPT_FETCH` 微调。
- **第一块已落地代码（opt-in 基础设施，无性能声明）**：新增 [rdna_side_q8.cuh](../engine/src/kernels/cuda/rdna_side_q8.cuh)，把 Qwen4 的 Sideways Q8_0 思路改成 FN 通用列宽：每 wave 处理 256 列×最多32个 block 的 slab，`S=ceil(n_in/1024)` 支持 n_in=640/2560/6144（不硬编码 2048/40）；lane 持有一个 Q8_0 block 的两个16字节权重与激活寄存器，按 slab 汇总；大矩阵用 R=16、小矩阵 R=4。在 [rdna_mmvq.cu](../engine/src/kernels/cuda/rdna_mmvq.cu) 与 [native_mmvq.cu](../engine/src/kernels/cuda/native_mmvq.cu) 接线 `STRATA_SIDE` bit1（仅 gfx103x，opt-in；启用时禁用 Q8 pair 融合以回落到两次 Sideways）。首次编译因 `ld16` 指针类型失败，改为 `const void*` 后编译通过。
- **首块验证**：64-token 冒烟 base vs `STRATA_SIDE=1` 输出 token 序列**完全相同**（日志 `output : ...` 一致），无 DCC/NaN/崩溃/重试。384-token ABBA：R=4 固定版 base 63.21/63.43（中位63.32） vs flag 60.46/63.16（61.81），−2.4%；自适应 R=16/4 版 base 63.85/63.99（63.92） vs flag 63.67/63.21（63.44），−0.75%；wait-for-rings 15.0→15.1 ms 基本不变。**Sideways Q8 在 FN 上无收益、暂不采用，只是搭好通用内核/接线底座**；工具链/分支与日志可复用。
- **接下来（全面移植主线）**：(1) 在 `exp/fn-iq3s-full` 实现 FN 专属 pinned-RAM 直读的 MoE 专家 phase，覆盖类型 18/22/21/23 与 down 20/42，并用 R3 的寄存器/Sideways 思路而非复用 `native_expert_grouped`直读；(2) 接 R4 verify 的 hit/miss 路径与 LRU 读穿，逐步把 CPU pool 从 decode 移出，保留 MTP（不做直接照搬的 DFlash2 DQ/H2）；(3) 再做整层常驻、phase 间 IC 预取、懒 GDN 提交与预提交；NG 用运行时 CU/CU=2×WGP 自适应，不写死40。

## 0.17 全面移植第二块：FN 六格式多列专家内核（opt-in）；现有 EXPDEC/R2 排除

- **代码**：在 `iq_kernels.cu` 增加 `fn_gu_kernel<GU>` / `fn_down_kernel<D>` / `fn_launch_experts<GU,D>`，沿用 S26 的“权重块 decode 一次、多 entry 复用、激活进 LDS、每 warp 4 行（RPW=4）、每批 GRP_NC=4 entries”结构；使用现有 `Split<TY>` 覆盖 gate/up 的 18/21/22/23 与 down 的 20/42。开关：`STRATA_EXPERT_V2=1` 保持原义（仅21+20的S26）；**`STRATA_EXPERT_V2=2`** 才启用 FN 全六格式扩展（原21/20仍走special S26，其余层走新通用 kernel），并在日志打印 `strata expert: FN V2 multi-column kernels active`。默认不启用。
- **验证**：重编通过。64-token base vs `STRATA_EXPERT_V2=1` 输出 token 序列逐字一致、无重试。384-token 单块 ABBA：base 64.78 / 63.35（中位64.07），flag 62.68 / 62.80（中位62.74）→ **−2.07%**；wait 均值 15.057→15.180 ms，CPU pool 的差异主要是同一窗口路由的 distinct experts/round 波动。4/4 valid、无重试。**不采用为默认**，仅保留作后续 FN 专用常驻/直读内核的代码基础。
- **排除两个现成旁路**（同一 build/profile，384-token，opt-in env）：`STRATA_EXPDEC=1` 中位 base63.19 → flag22.38 tok/s（大幅退化，4/4 valid；不能用于 gfx1030 FN）；`STRATA_EXP_MODE=2`（AMD R2 两行/warp）base62.925 → flag62.765（约−0.25%，持平/噪声；有2次 arena FAILED 重试，最终4/4 valid）。结论：现有通用 grouped/NativeExpert 内核（无论默认/EXPDEC/AMD R2）都无法提供 R3 级 CPU-free 加速，继续在这层微调没有意义。
- **全 GPU 直读复核**：把 FN 六格式多列内核用于 `STRATA_EXPERT_V2=1`（修复前等价于扩展路径）+ `--pcie-frac 1 --pcie-mode direct`，本轮384-token单样本 **38.51 tok/s**（通用直读37.50；base64.05），仍远低于当前 CPU+GPU 平衡的63–65。说明 FN 16GB 下只搬“专家格式”不能替代 R3 的常驻/直读/LRU+整层重叠：讨论中的 `--pcie-frac 1` auto(copy staging) 也只有51.57。
- **`ADAPT_FETCH` 与 direct 的接线限制**：源码 `ExpertDispatch::fetch_can()` 要求 `plan->pcie_mode==2`。因此当前所谓 read-through 准入只在 auto（mode2：GPU copy kernel 先把 host blob 写进 VRAM slot，再计算）成立；mode1 direct 只是 GPU shader 直接读 host 地址，读完不会留卡。另有计时口径：`verify window wait for rings` 与 `pool` 是串行累加（verify.cpp:5982–5983），不是重叠；CPU pool 不能在现有每层 host 往返结构里被隐藏。
- **下一步硬骨头**：把专家执行从“每次 grouped 启动 + CPU pool 承担60% misses”改为 R3 模式：GPU 直接读 pinned host RAM（`RR` 风格）或常驻槽（`RT/LRU`），并把多列寄存器会话扩展到 FN 六种格式；之后才是整层常驻/phase overlap。

## 0.18 全面移植第三块：FN 专属 all-experts pinned-RAM resident plan + 设备侧 RT LRU（opt-in，正确但未胜）

- **代码**（`STRATA_FN_RESIDENT=1`，默认关闭，opt-in）：
  - `engine/src/kernels/cuda/verify_kernels.cu` 新增 `fn_resident_plan_kernel` / `fn_resident_plan`：单 block 256 线程，沿用 `resident_plan` 的 plan 块布局（`counts|start|dst|tok|ptr|ptr2|start2`）。对 FN 的每个 distinct expert：`res_layer[e] >= 0` → VRAM slot 指针；否则 → pinned RAM 的 device alias（`fn_alias_ + l*512 + e`）。别名表在 `generate.cpp` 的 arena 打开后由 `srcp->device_alias(l,e)` 建 24576 项（196 KiB）上传到 device（`fn_resident_set_alias`），任一项为空则模式关闭。
  - **设备侧 RT LRU 读穿**：`fn_stamp_`（24576×u32，最近使用 tick）+ `fn_clock_`。plan kernel 内：group 命中 → `stamp=tick`；miss → 在本层 512 个专家中选 `res>=0 && stamp<tick`（本窗口未路由）的最小 stamp 受害者 → 改 device `d_res` 表（`res[victim]=-1, res[e]=slot`）→ 写 `copy_src/copy_dst` → 复用现有 `fetch_blobs`（16B copy kernel，`dst2=slot`）把整个 blob 拷进该槽 → `ptr[g]=slot`；没有受害者时直接读 RAM alias。全部 512 项扫描在 plan kernel 的 thread 0 串行完成（n ≤ 160，实测每层 ~10 个 miss）。
  - **无 host loop**：`record_window` 的 `fn_ok` 分支——pre() 跳过 `resident_plan` 与 doorbell publish；post() 依次 `fn_resident_plan → fetch_blobs → grouped(parts_out, vram=false)`，后续 combine 仍走原 `native_moe_combine_multi`；`run()` 把 `ar_on()` 分支扩为 `ar_on() || fn_hostless`（不跑逐层 doorbell/CPU pool，PLE flag=1 与 all-resident 路径相同）；`generate.cpp` 在 `STRATA_FN_RESIDENT` 下强制 `STRATA_EXPERT_V2=2`（用 §0.17 的 FN 六格式内核），并把 adaptive tier 关掉（usage 空 → adapt / fetch_admit 都不跑，避免 host_res 与 device `d_res` 冲突）。
  - 汇总行：`fn resident  X hit groups, Y miss groups, Z RT admissions; a hits / b misses / c admitted per layer-window` 与 `fn slots ... 设备表末尾常驻数`；`verify window` 的 wait/pool 在 fn 模式下为 0（host loop 已消失），`CPU experts 0.00`。
- **64-token 对拍**：base vs flag 的 `output :` token 序列逐字相同（315 字符行完全一致），无 NaN、无重试、rc=0；日志含 `strata fn resident: FN all-experts resident plan active`、`FN V2 multi-column kernels active (gu 18/21/22/23, down 20/42)`；flag 的 `verify window ... CPU experts 0.00`、pool/gate-up 0。384-token ABBA 的 `output :` 也逐字相同（1718 字符）。
- **384-token ABBA**（同 build、`upstream0183-auto.json`、4 轮全 valid、无重试、无 arena FAILED）：base 61.18 / 55.30（中位 **58.24**），flag 39.36 / 39.88（中位 **39.62**）→ **−32%**，**不采用为默认**。
  - flag 实账：120 rounds、3.22 tok/round；`fn resident 14.77 hit / 10.56 miss / 10.35 RT admitted per layer-window`（group 命中率 58.3%，与 base dump 的 distinct 命中 58.0% 相当）；`fn slots 2857 / 24576`；`mtp 4.211 ms/round`；decode 9755.6 ms → 81.3 ms/round。
  - **为什么仍慢**：host loop 消失后 GPU 独自承担全部专家。25.3 distinct/layer×48≈1180 个 expert 的 gate/up+down（≈39 ms/round）+ RT 读穿整块拷贝（10.35×48×1.38 MB≈686 MB，按本机实测 28.5 GB/s ≈24 ms/round，与计算串行）+ 固定 18 ms ≈ 81 ms/round。base 的 ~50 ms 来自 CPU pool（27.4 ms）与 GPU（hits+pcie ≈29 ms）**并行**；GPU 的 expert 量化解码成本高于 6 线程 AVX2 CPU pool，全 GPU 抵消失去的并行度。
  - 设备侧 RT LRU 的 group 命中率与现有 adaptive tier（usage decay + fetch admission）几乎相同（58.3% vs 58.0% distinct）→ 缓存策略不是缺口；离线 Belady(3166) 上限 83.3%，而纯 LRU 稳态只有 68.1%（与现状 67.7% 相当），也没有可白拿的命中率。
  - 微基准：pinned host→VRAM 纯拷贝（与 `fetch_blobs` 同 grid 384×256、uint4）实测 **28.5 GB/s** → 现有拷贝路径已在带宽上限；GPU 直接读（`--pcie-frac 1 --pcie-mode direct`，§0.17）与 RT-copy 路径的 384-token 结果一致（38.5 vs 39.4 tok/s）。
- **结论/下一步**：FN resident plan/RT 闭环已落地并可复现（64/384-token 输出一致、0 CPU 专家、设备表实账），但默认关闭。要把它变成正收益，必须降低 GPU expert 算力/字节成本（R3 的 sideways 寄存器/多列复用重写 FN 六格式内核），或让 24 ms 读穿拷贝与 39 ms 计算重叠并把命中率做到 >80%。现有 base 已处在 CPU/GPU 平衡点（pcie-frac 0.40）。
## 0.19 全面移植第四块：FN resident plan 并行 victim 扫描 + hit/miss 计划拆分（plan 12.7→1.1 ms）；两流 overlap 失败

- **先量真账（纠正 §0.18 的归因）**：`STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=4`（64-token，T4 20 窗，`bench-fn/fnres-prof64c.log`）把 `stamp(l,19..24)` 重新布在 fn_ok 分支的 plan / fetch / grouped 上，T4 每窗（GDN+QSA 合计）是 **plan 12.705（10.114+2.591） + fetch_blobs 31.576（24.663+6.913） + grouped 7.434（5.792+1.642）= 51.7 ms**（总 69.92 ms，非专家 18.1 ms）。**§0.18 的“39 ms 计算 + 24 ms 拷贝”不成立**：FN 六格式 V2 内核其实只有 7.4 ms；拷贝 31.6 ms（10.35 miss × 48 × 2.046 MB ≈ 1020 MB / 31.6 ms = 32.3 GB/s，PCIe 4.0 x16 上限）；**真正被忽略的大头是 plan kernel 的 12.7 ms**——单 block 256 线程，thread 0 对每个 miss 串行扫 512 个 expert（每层 ~9 个 miss × 512 次全局读）。
- **代码**（都在 `STRATA_FN_RESIDENT=1` 路径内，默认启用）：
  - `verify_kernels.cu` 的 `fn_resident_plan_kernel`：victim 选择改为 256 线程并行扫描（每个 miss 一次：256 线程各扫 2 个 e2 → warp shuffle + block reduce 求最小 stamp；一次只选一个，改表后 `__syncthreads`，保持 LRU 语义）。
  - 计划块拆成两块：`pl` = 命中组（resident hit groups），新设备缓冲 `fn_plan2_`（`plan_i32_` int32，同布局）= 读穿组（miss groups）。dedupe/前缀和照旧，之后按 class 压缩重写 `start/dst/tok/ptr` 两块。`grouped` lambda 增加 `gdst/gtok` 参数（此前固定用 `p_dst/p_tok`，第一版因此输出退化成重复，修正后 64-token 与 base 逐字一致）。
  - 新事件 `fn_ev_plan_`/`fn_ev_copy_` 与新 `fetch_blobs_g`（显式 grid）：`STRATA_FN_OVERLAP=1` 时 plan → record → `copy_` 流 `fetch_blobs_g` → cs 先算 hit grouped → 等 copy 事件 → 算 miss grouped。`STRATA_FN_OVERLAP` 默认 0（见下），`STRATA_FN_COPY_GRID` 默认 384。
  - 每次 `fn_resident_plan` 签名加 `plan2`；`verify.hpp` 加 `fn_plan2_`、`fn_ev_plan_`、`fn_ev_copy_`（析构释放）。
- **结果**（同 build，T4 profile）：总 **69.92 → 58.87 ms/窗**（window cost 74.44 → 63.23），plan **12.705 → 1.137 ms**（GDN 0.879 + QSA 0.258），fetch+grouped 39.0 → 39.6（噪声内不变）。64-token **39.09 → 46.68 tok/s**。64-token `output :` 与 base 逐字一致；384-token flag 输出 1718 字符，三次 run 完全相同，与 §0.18 的规范 1718 输出一致（base 因 ADAPT_FETCH 非 bit-exact 各次 1704–1718 不等）。
- **384 ABBA**（4 轮全 valid、无重试；`bench-fn/fnres-split-abba1/`、`bench-fn/fnres-split-final/`）：block1 base 62.92 / 59.42（中位 61.17）vs flag 47.34 → **−22.6%**（§0.18 是 −32%）；block2 base 63.03（其 00-base 48.53 为宿主噪声：pool 37.3 vs 正常 26.9，弃）vs flag 47.37 / 46.63（中位 47.0）。合并 flag 中位 47.34 vs 健康 base 62.92 → 仍 **−24.8%**。flag 实账：14.93 hits / 10.40 misses / 10.25 admitted per layer-window（命中 58.9%）。
- **两流 overlap 失败**（`STRATA_FN_OVERLAP=1`，默认关）：T4 总 58.87 → **71.09 ms**（window cost 63.23 → 74.99）；stamp：hit grouped 3.5 → **40.5 ms**（31.058 GDN + 9.480 QSA，被 copy kernel 饿死），waitcopy 6.9，miss grouped 3.5。copy grid 从 384 降到 96/48 结果一样（70.44 / 69.79）。→ 两个流的 copy kernel 与 hit grouped 并发把 hit 计算拖慢 ~9 倍，比串行还慢，不采用（代码保留 opt-in）。要 overlap 只能在**同一个 kernel 内**做（同 grid 的 copy blocks）或整层 work-claiming 常驻程序。
- **模拟**（`bench-fn/sim_route*.py`，`route-base.txt` 的 5712 条 layer-window）：LRU C=61 = 56.4%（实测 58.9%），LFU decay 0.8 = 58.8%，static top-61 = 61.3%，LRU+pin40 = 61.8%，Belady C=61 = **73.2%**（C=100 83.0%）；admission/LRU-2/2Q 无改善。**纯策略换不来 >80%**。
- **下一步**：expert 阶段 = plan 1.1 + copy 31.6 + compute 7.4 = 40.2 ms（T4），base 的 expert 是 29.5 ms（CPU pool 27 ms 与 GPU 重叠）。copy 已在 PCIe 上限，命中率 58.9%。要转正必须：同 kernel 内 copy/compute overlap（省 7.4 ms）或整层常驻程序（非专家 18.1 ms 的 launch 开销），或更大 slot 预算（2917→? 槽）——不是再调 cache 策略。

## 0.20 全面移植第五块：同 kernel 的 work-claiming copy/compute overlap（`STRATA_FN_CLAIM=1`，mix 默认）

- **目标/代码**：§0.19 的 expert 阶段 = plan 1.14 + copy 31.6 + grouped 7.4 ms，两流 overlap 被 copy kernel 饿死；本轮把 hit gate/up 的 `fn_gu_kernel` 与 copy chunk 放进**同一个 grid 的一个 atomic job counter**。
  - `iq_kernels.cu`：`fn_gu_kernel` 的 body 抽成 device `fn_gu_job(g, tile, ...)`（原 kernel 仍 `blockIdx.y=g, blockIdx.x=tile`，缺省路径行为不变）。新 `fn_gu_claim_kernel<GU>`：block 循环里 thread 0 `atomicAdd(claim,1)` → shared `s_job` → `__syncthreads` 后全块读；**`j >= njobs` 就 return（claim 即 end test）**。job 空间 = `ncomp = ntiles * (*n_groups)` 个 hit `(group,row tile)` gate/up tile + `ncopy = ceil(copy_n*copy_per/chunk)` 个 copy chunk（默认 chunk 512 uint4 = 8 KB，`copy_dst[k]?slot:staging` 语义同 `fetch_blobs_kernel`）。
  - **`STRATA_FN_CLAIM_MIX`（默认 1）**：Bresenham 把 compute tile 均布到 copy chunks 之间（`cb=j*ncomp/njobs; ca=(j+1)*ncomp/njobs; ca>cb → compute cb，else copy j-cb`）。`=0` 为顺序 compute-first（先 600 个 gate/up tile 后被 copy 占满）——实测**没有**重叠。
  - `fn_launch_experts_claim<GU,D>`：`cudaMemsetAsync(claim,0,4,s)` → claim GU kernel → `s26_swiglu_q8_1` → hit `fn_down_kernel`。导出 wrapper `fn_expert_grouped_claim`（必须在 iq_kernels.cu 的匿名 namespace **之外**，否则链接不到）；`verify.cpp` 的 fn_ok 分支把它替掉 hit `grouped(...)`，随后照旧 `grouped(p2 …)` miss。新 device counter `fn_claim_`（verify.hpp 成员 + cudaMalloc + 析构 free）。
  - 额外可调 env：`STRATA_FN_CLAIM_CHUNK`（uint4/chunk，默认 512）、`STRATA_FN_CLAIM_GRID`（默认 0 → `ntiles×cap_groups`）。
- **对拍**：64-token `output :` 与 resident 版逐字一致（315 字符）；384-token claim/res 输出均 1718 字符逐字相同；resident 统计也完全相同（85760 hit / 60136 miss / 59180 admitted）。
- **诊断**：顺序 claim（compute-first）T4 **59.19** vs res 58.84 → 无重叠（stamp: waitB 36.58 + copy+combine 3.41 = 39.99，claim kernel ≈ copy+hit-gu 之和）。改 mix 后 T4 **56.20** vs res 58.84，64-token 45.04 vs 43.77 tok/s（stamp：waitB 33.87，miss grouped 3.18）。**注意**：一次 mix 运行遇到 VRAM 漂移（`fn slots 1845` vs 常态 2918，捕获时 free 5653 vs 1479 MiB）→ T4 75.22、tok/s 34.69、hit/miss 12.16/11.96，是槽位变少不是代码；重跑回到 2918 槽后 56.20。
- **扫描（无稳定收益，不改默认）**：chunk 128/256/512/1024/2048 → T4 56.06/56.18/55.79/55.69/56.79（`bench-fn/fnclaim-chunk-sweep/`）；grid 256/512/800/1200/0(=1600) → 56.10/55.70/55.86/56.21/56.22（`fnclaim-grid-sweep/`）；都在 ~±0.5 ms 噪声内。
- **384 三臂 ABBA**（`bench-fn/fnclaim-abba384a/`，order base,res,claim,claim,res,base，6 轮全 valid）：base **61.43 / 62.20（中位 61.82）**；res（`STRATA_FN_RESIDENT=1`）**47.46 / 47.46**；claim（+`STRATA_FN_CLAIM=1`）**49.05 / 49.16（中位 49.11）** → claim 对 res **+3.5%**，对 base **−20.6%**（§0.19 是 −22.6%）。三组 resident 统计一致，输出一致。
- **结论**：`STRATA_FN_CLAIM=1`（在 `STRATA_FN_RESIDENT=1` 下）optim-in；重叠只能盖住一部分 hit gate/up：claim kernel 33.87 vs 纯 copy 31.6 → 约 2.6 ms 收益。尚未转正；下一步依次：slot 预算（2917→~3935，C=61→82 模拟 64.5%，−4.2 ms）、静态热集 pin/LFU（+2–4 点，−1.5–2.5 ms）、miss gate/up 的 per-group copy-ready（再藏 ~3.2 ms）、整层常驻/融合。


## 0.21 后继：slot 预算（reserve 400）对两臂都有效；miss gate/up copy-ready（claim2）无净收益

- **slot 预算（`--vram-reserve-mib`）**：auto 先按 1600 MiB reserve 名义算 3935 槽（write 前），写完槽位后 free 只剩 97 MiB < need 2010 MiB（1600+218 draft+192 late）→ 缩到 2918 槽（C≈61）。用同一 auto profile 仅加 `--vram-reserve-mib N`（64-token profile 单轮，`bench-fn/fnclaim-reserve-sweep/`）：1600→2918 槽 T4 56.25 tok/s 45.44；1200→3107 54.71/46.14；1000→3210 53.99/46.60；800→3312 53.33/47.15；600→3414 52.72/46.79；400→3487 52.38/47.94；300→3541 但 mtp drafting 26 ms/round、ab 2.27（正常 4.1/0.27）→ VRAM 压力，弃。400 仍健康（mtp 4.10、ab 0.27、capture free 528 MiB）。
  - 中途 19:45:42–19:48:50 出现一段 GPU 侧慢态（mtp drafting 26 vs 4.1、ab 2.27），使 `fnclaim-abba384-r400` 的 4 轮中 3 轮作废；同一时段 r1600 64-token 正常，慢态结束后重测正常 → 环境。复核加 QC：mtp drafting > 10 ms 的轮 invalid 重跑。
  - **384 ABBA，reserve 400 同配置两臂**（`bench-fn/fnclaim-abba384-r400b/`）：base 65.10/66.46（中位 **65.78**） vs claim 53.12/53.08（中位 **53.10**）→ **−19.3%**（reserve1600 时 −20.6%）。slot 预算对两臂都大幅有效（base +6.4%、claim +8.1%），相对差距只小幅收窄。C=3487/48≈72.6 时 hit/miss 16.18/9.15（63.9%，与模拟 64.5% 吻合）。
  - 结论：降 reserve 是共享配置收益（base 也吃到），**不写进 canonical upstream0183-auto.json**，只作为可选实验配置记录；名义 3935 槽在写完槽位后的真实 free 下到不了（explicit `--expert-cache 3935` 会只剩 ~97 MiB，未测、风险）。
- **claim2 / per-group copy-ready**（`STRATA_FN_CLAIM_READY=1`，在 CLAIM=1 之上，**默认关**）：same grid 也领 miss gate/up tile。job 顺序按 hit block(ntiles tiles) → miss block(cch copy chunks + ntiles tiles) 交替；miss tile 的 copy index 由 plan 新写的 `miss_copy[i]` 给（-1 无 victim→直接 alias）；plan 同时清零 `copy_done[0..255)`；chunk 完 `__threadfence()`（**每个写入线程**）+ `__syncthreads()` + thread0 `atomicAdd(copy_done[ci],1)`；claim 到 miss tile 后 thread0 等 `copy_done[ci]==cch`（`clock64` deadline 1.5e9 ticks，超时用 `copy_src[ci]` alias 直接读）。hit/miss 用**两套独立 scratch**（新增 `fn_scratch_` = native_expert_scratch_bytes(max_t_*K, n_ff)），各一套 gate/up/h/hq，防 entry 索引相撞。新 `fn_gu_claim2_kernel / fn_launch_experts_claim2 / fn_expert_grouped_claim2`、`fn_miss_copy_ / fn_copy_done_`。
  - 调试（都修了）：初版输出 263/315 错 → 补 threadfence + 把漏传的 gate2/up2 传进 claim2 kernel（之前 miss tile 写进 hit scratch 同一 entry 索引）。修后 64-token 输出 315 逐字一致。
  - **结果无净收益**：64-token claim 49.39 vs ready 49.36 tok/s；同轮 T4 profile claim 54.65 vs ready 54.59 ms；waitB 33.02→35.33（+2.30）、copy+combine 2.48→0.16 —— miss gate/up 的 ~2.3 ms 整体搬进 claim kernel、没被重叠掉。判断：copy 已在 PCIe 带宽上限，再塞 ~600 个 tile（block 时隙 ~40%）会压低 copy 带宽；claim1 的 hit mix（600 tiles）已是这步的收益上限。默认关，代码作为 opt-in 保留。

## 0.22 剩余候选核查 + 「整层常驻/融合之前」计划（2026-12-17 晚，HEAD fa30e9c89）

按 §0.9D 第 6–9 项逐项查了源码/参考树，结论如下（只列还没做的）：

| 项 | 现状（查过的证据） | 未做部分 / 是否值得 |
|---|---|---|
| **Knapsack 目标专属 expert profile** | **未做**。现用 `E:\Strata\0225\data\expert-profile.bin` 是 STRP v1、48×512、24576 ranked 的 FN 形状表（`want=n_ranked=24576`，2026-11-05），但它只是 shipped/频率排名；本分支 `terminal/tools/make_profile.py` 还是 v0.2.33 版（6.7 KB，无 knapsack）。Qwen4 的 `E:\Strata\0225\terminal\tools\make_profile.py` 是 #8213 版（15.2 KB：按 `hits / layer_bytes` 密度排序，`STRATA_PROFILE_KNAPSACK`、`--model`/`--layer-bytes`），`expert_cache.cpp rank_learned_profile(..., layer_bytes)` 也多了 knapsack 分支（`STRATA_PROFILE_KNAPSACK=0` 可关）。路由 trace 用本分支已有的 `--dump-routing FILE`。 | FN 的 per-layer blob_bytes 有 **7 档 1,510,400–2,662,400 B（1.76×，Qwen4 只有 1.25×）**：1510400×5、1715200×3、1868800×1、1971200×15、2176000×14、2329600×9、2662400×1（`native_experts.txt`）。**值得做，最高优先**：移植 knapsack 排序（或先 bench-fn 小脚本），用目标 prompt 的 trace 出新 profile；它同时改 base 与 resident 臂的初始 fill，用同配置 ABBA 比较。 |
| **槽位/预算** | 部分已做（§0.21）：`--vram-reserve-mib` 1600→400 给 2918→3487 槽；reserve400 同配置 384 ABBA base 65.78 / claim 53.10（−19.3%），未写进 canonical profile。当前初始 fill 的**每层槽数 29–78 不均**。 | 未测：`--expert-cache-per-layer`（单 flag，每层自己的槽）**便宜值得试**；`--kv-resident` 32768→20480 只腾约 (32768−20480)×1056 B×12 QSA≈155 MB→约 75 槽，低预期；`--kv k8v4` 旧测持平不重做；`--adapt-swaps` 在 fn resident 路径 adaptive tier 本就关掉（无关）。 |
| **adaptive overlap** | **未做，且不该做**：`adapt_overlap()`（generate.cpp:2603）在 `_WIN32 && STRATA_USE_HIP` 被 `win_hip_risky_decide` 拒绝，除非 `STRATA_WIN_HIP_RISKY=1`（当年 gfx1030 有 GPU fault+display timeout 记录）。更关键：`STRATA_FN_RESIDENT` 的 fn_ok 路径把 adaptive tier 关掉（usage 空、fetch_admit 不跑、无 host loop）→ 它对 resident 臂**不适用**，只可能让 base 臂更快（相对目标更差）。 | 跳过。FN 自己的 overlap 已在 §0.20 做（claim/mix）。 |
| **micro-PR 3 项** | **未做**。Qwen4 的三项（#7796 GDN n=2048 展开 / #7841 αβ tiling / #7834 Q8 HC stage-once）是为 q4_lite 2048 写的；本分支没有对 2560 的对应实现（`q4lite/q4_gdn.cu`、`q4_hc.cu` 是 Qwen4 q4_lite 专用，FN 走 native GDN/HC）。 | 需按上游 diff 把 2048 常量/展开改到 FN 2560；先估上限：T4 账本 GDN 段 qkv gemv 2.59 + z 1.56 + rec 0.60 + out-proj 1.50 + ab 0.27 ≈ 6.5 ms/窗（hc up/down 另 ~2.5 ms）。**有上限但中等成本**：先挑 1 个收益可测的做（先 #7841 αβ tiling / #7796 2560 展开）。 |
| **DENSE_I8 移植** | **未做**。本分支只有 CUDA `dense_i8_tc.cu`；参考 `E:\Strata\leap-ng\engine\src\prefill\dense_i8.cu` 是完整 RDNA2 W8A8 dense prompt GEMM（`STRATA_DENSE_I8=1` + ROT/QV2/UPMIX 等，文件注释说在 Flash-Next dense 形状实测 63–80 TOPS，1.79× tuned FP16 rocBLAS），**只改 prefill**。 | 移植 `prefill/dense_i8.cu` + prefill gemm 接线；不影响 decode tok/s：384-token 测只有 75 prompt token（prefill ≈1.4 s/请求），只有长 prompt 场景才有值 → **低优先**。 |

**整层常驻 / 融合之前的计划（按性价比序）**

1. **Knapsack 目标专属 expert profile（+ static hot pin 变体）**：`--dump-routing` 采 2–3 条目标 prompt（`prompt_long_code` + 一条中文/对话）的路由 trace → 按 FN 的 per-layer blob_bytes 做 hits/MiB 排序（端口 #8213 的 `make_profile.py` knapsack，不改 canonical）→ 64-token 对拍 + T4 + 同配置 384 ABBA。可选叠加 §0.19 模拟的 LRU+pin40（+2–4 点，−1.5–2.5 ms，本分支**还没实现**）：device 表写 per-layer top-K 并让 plan 的 victim 排除 pinned；用 Knapsack 出来的 top 集直接做 pin 更省事。
2. **`--expert-cache-per-layer` 单 flag 试**（可能把 29–78 的层间槽位不均拉平）；和 Knapsack 同槽位预算（reserve 400：3487 槽）比较。
3. **micro-PR 里挑 1 项做 FN 2560 重做**（按 GDN 段 6.5 ms/窗 的上限，先 #7841 αβ tiling / #7796 unroll；#7834 Q8 HC stage-once）；做完仍用 64-token 对拍 + 384 ABBA。
4. **DENSE_I8（RDNA2 prefill）** 只在有长 prompt 目标时做；不影响 decode。
5. **跳过 adaptive overlap**（win_hip 拒绝 + fn 路径不适用，只涨 base）。
6. 以上做完/判负后才是 **FN 整层常驻/持久 kernel、H2(2560) 融合**（非专家 18.1 ms/窗的 launch 开销，是大工程）。

注：静态热集 pin/LFU（§0.19 模拟 LRU+pin40 61.8% vs 58.9%）也在上面第 1 项旁边，仍未实现。

## 0.23 Knapsack 目标专属 expert profile（2026-12-17 晚）

- **做法**：用 `bench-fn/route-base.txt`（prompt_long_code 384-token 的 5712 条 layer-window routing）统计每个 (layer,expert) 的 routed-row 次数 `freq`；用 `E:\Strata-data\packs\sc117_iq3_s\native_experts.txt` 的 per-layer blob_bytes（7 档 1.51–2.66 MB）做 hits/bytes 密度排序，写 STRP 48×512 / 24576 pairs profile：`bench-fn/expert-profile-knapsack.bin`（row-freq 密度）、`expert-profile-knapsack-win.bin`（window-hit 密度）。脚本 `bench-fn/sim_knapsack.py`、`make_knapsack_profile.py`。没有改 `terminal/tools/make_profile.py`（端口 #8213 的 knapsack 仍未做）。
- **离线模拟**（route-base、per-layer LRU 配额）：2906 槽 old 55.39% → knap 55.65%；3487 槽 61.01% → 61.33%（+0.3pp）。配额 old 29–78 → knap 40–96（2906）。
- **64-token smoke**（`STRATA_FN_RESIDENT=1 STRATA_FN_CLAIM=1`）：old 49.51 tok/s（14.49 hit / 8.25 miss）→ knap **51.17**（15.09 / 7.65）→ knapwin 50.06（15.03/7.71）；输出 315 与 old 逐字一致（`bench-fn/fnknap-smoke64/`）。
- **384 ABBA claim 臂（old vs knap，reserve 1600）**：old 50.67/50.75（中位 50.71）→ knap **51.48/51.45（51.465）= +1.49%**，两轮 knap 都高于两轮 old；输出 1718 逐字一致；hit 88702→90707、miss 9.93→9.53(−3.8%)（`bench-fn/fnknap-abba384a/`）。
- **384 ABBA base 臂（无 resident）**：old 63.50/64.28（63.89）→ knap 64.91/65.94（65.425）= **+2.4%**（`bench-fn/fnknap-abba384-base/`）。→ claim/base 从 −20.6% 到 −21.3%：**Knapsack 对两臂都是共享增益，没缩小 resident 相对差距**；只作候选，**未写进 canonical upstream0183-auto.json**。
- **reserve400+knap 复核被环境/auto-shrink 抖动打断**：r400 的 auto shrink 有时落在 **3719–3814 槽（7.11–7.12 GiB，写后 free 300–311 MiB < need 810）** 而不是 3487（6.67 GiB）→ mtp drafting 26 ms（正常 4.1）→ ~39 tok/s，old/knap 两臂都慢（`fnknap-abba384-r400`、`-r400b`、`fnknap-r400-state`）。按 mtp>10ms invalid QC 全部作废；待重启/健康态后再补 r400 old-vs-knap ABBA。**重启前结论以 reserve 1600 的 ABBA 为准。**
- **重启后 r400 ABBA**（`bench-fn/fnknap-abba384-r400d/`）：重启后 r400 的 auto-shrink 落在 **3911–4004 槽**（每次 run 不一样，健康态 mtp 4.14–4.29）。old 55.53/56.25（中位 **55.89**）vs knap 56.22/55.23（中位 **55.72**）→ **无差异（噪声内）**；hit 仍升（67.1%→68.7%）但 tok/s 没体现。→ **r400 下 knap 无收益**；只有 reserve 1600（2918 槽）的干净 ABBA 有 +1.49%。
- **决定**：不把 knapsack profile 写进 canonical `upstream0183-auto.json`（共享增益、相对差距不缩；r400 下无益）。profile 与生成脚本已收进 `experiments/fn_iq3s/expert-profile-knapsack.bin` / `make_knapsack_profile.py`，可用 `--expert-profile <该文件>` 覆盖做 target 专属实验。
- 观察：重启后 auto-shrink 的槽数不稳定（曾见 3487 / 3724 / 3911–4004），同一配置不同 run 的槽数会变，影响 r400 的 ABBA 对比；r1600 的 2918 槽稳定。

## 0.24 重启后补充：r400+knap 无差异；--expert-cache-per-layer 持平

- **重启后健康态**：64-token（r1600 claim）mtp 4.108、T4 58.75、44.73 tok/s。r400 的 auto-shrink 落到 3944 槽/7.53 GiB 且健康（mtp 4.24、52.39 tok/s）——每次 run 的槽数在 3487 / 3724 / 3911–4004 间变。
- **r400 old-vs-knap 384 ABBA**（`bench-fn/fnknap-abba384-r400d/`，首轮 slow-mtp 已作废）：old 55.53/56.25（中位 55.89）vs knap 56.22/55.23（中位 55.72）→ 无差异；hit 67.1%→68.7%，tok/s 没变。r400 下 knap **不采用**（canonical 不变）。
- **`--expert-cache-per-layer`（claim 臂，默认 1600 reserve）**：64-token base 50.61 → perlayer 51.17；hit 15034/7887（65.59%）→ 15114/7807（65.94%）；输出一致。384 ABBA（`bench-fn/fnperlayer-abba384/`）：base 52.36/52.29（**52.325**）vs perlayer 52.43/52.46（**52.445**）→ **+0.23%（噪声内）**，hit 62.73%→62.79%，1718 输出一致。→ **不采用**（离线模拟 +0.58pp 也没换来 tok/s）。这次 auto 槽数 3349/3340 vs 3312/3312，仍不稳。
- 剩余（§0.22 计划）：micro-PR 挑 1 项 FN 2560 重做 → DENSE_I8（长 prefill）→ 整层常驻/融合。

## 0.25 micro-PR 复核：三项对 FN 2560/HIP 不适用；发现 STRATA_TSUM=1 是未测过的 +3.3% 共享提速

- **三个 Qwen4 micro-PR（GitHub API 元数据，均 closed/unmerged）**：
  - #7796 `gdn_ab_body` 补 n==2048 的 8-pass 展开 — 本分支已有 2560 展开与 STRATA_Q4_OPT 的 2048 分支（verify_kernels.cu:138/163）→ 不适用。
  - #7841 `gdn_ab_multi` 8-row token tiling（`gdn_ab_tiled_kernel`，`if tiled && n_tok > kVerifyNarrowT`）— `kVerifyNarrowT=8`、FN 窗口 T=4 → 条件不触发；我们 ab 段只有 0.27 ms/窗，上限 <0.2 ms → 不做。
  - #7834 CUDA SM80 TC 的 `gr_up_q8_tc_kernel` stage-once（`gr_finalize_lo_kernel`）— HIP 的 `#if STRATA_GR_Q8_TC_SM80` 为 0 → 不适用。**但 HIP 自有等价物**：`ts`（`STRATA_TSUM=1`）→ `gr_mid_q8_kernel`（每 token 一次写 `m.a[k].lo/rs`）+ `gr_up_q8_split_kernel`（读 precomputed lo），`STRATA_GR_Q8_UP_COLS` 16/8 都试过。
- **结果**：64-token claim：base 51.13 → TSUM+upcols16 51.96 / upcols8 51.90；**384 ABBA claim 臂**：base 52.28/52.34（52.31）→ TSUM(+upcols16) 54.06/54.00（**54.03**）= **+3.29%**，两次 tsum 输出/统计完全相同的确定性；**base 臂**：65.57/64.11（64.84）→ 67.39/66.79（**67.09**）= **+3.47%**。TSUM-only 384 run 54.07 且输出与 tsum16 相同 → **收益来自 STRATA_TSUM=1 本身**（up_cols 无关，tsum 的 HC q8 down/up 等变体）。
- **输出不是 bit-exact**：64-token 相同；384-token 在 token 117 起分叉（123/384 相同），TSUM 两次彼此相同。质量门禁未跑。
- **T4 profile（64-token）**：总 52.98→51.64 ms（window cost 57.11→55.76）；GDN hc0/hc1 down 0.788/0.764→0.628/0.583、up 0.755/0.749→0.687/0.678、qkv gemv 2.580→2.421、z 1.568→1.434、shared+quant 1.208→1.058、q+q-idx 1.191→1.110 等；ab 不变（0.271→0.269，不走 TSUM）。
- **决定**：`STRATA_TSUM=1` 写进 canonical `experiments/fn_iq3s/upstream0183-auto.json` env（双臂共享 +3.3–3.5%）。

## 0.26 DENSE_I8 移植（opt-in）：prefill 4.1× 但输出全 0——正确性 bug 未解，未启用

- **移植内容**：从 `E:\Strata\leap-ng\engine\src\prefill\dense_i8.cu/.h`（0.1.73/Qwen4 的 RDNA2 W8A8 dense prompt GEMM）原样拷入 `engine/src/prefill/`；CMake HIP 段加源；`gemm.hpp` 加 `void* i8_buf_`、`bool w_scratch_once_`；`gemm.cu` 加 include、析构 free、`f16_inplace` 的 dense_i8 hook（`w_scratch && STRATA_DENSE_I8=1` → `strata_dense_i8_f16o`，含 `STRATA_DENSE_I8_CHECK` 参考）。
- **踩的坑（都修）**：最初用 `W == scratch_` 判定（scratch_ 指针恒定 → 每次 f16_inplace 都触发）→ 移植参考的 `w_scratch_once_`（dequant 进 scratch 后置 true、f16 调用消费；bf16 路径 true）；声明同步。
- **测试**（`F:\本地大模型优化\bench\prompt_agent_multi.txt`，311 prompt tokens，max-new 16，profile 默认 + DENSE_I8=1）：`prefill 311 tokens 2692 ms → 651 ms（4.13×）`，日志 `the dense projections run as W8A8 int8`。**但 `output :` 全 0（16 个 0）**，base 正常 85 字符；不可用。
- **诊断**：`STRATA_DENSE_I8_CHECK` 对比（前 128 行 FP16 参考）：#0 T=311 N=320 K=10240 rel_l2 4.4e-3 正常，之后多数 shape nonfinite（如 N=10240 K=2560、N=6144 K=2560、N=320 K=10240 …）。SKIP_K 实验：skip 10240,320 时前两个（N=10240 K=2560 / N=6144 K=2560）通过（rel 7.8e-3 / 6.9e-3），但 output 仍全 0；只让 K=2560 走 dense 也是全 0；`STRATA_TSUM=0` 无变化。check 的 cublas 参考可能受 HIP `set_stream` 不更新 cublas handle 的竞态影响（分支里 cublasSetStream 只在 init；set_stream 的 #if 排除了 HIP），故 rel 结果只作线索。
- **结论**：代码在，opt-in（默认 0 未写进 upstream0183-auto.json，默认路径行为不变）；**未解决 correctness，不启用**。下一步要查：dense_i8 在 0.2.33 的 f16_inplace 路径下的真实 failure（优先做无 cublas 的纯数值对拍，避免 CHECK 的 stream 竞态干扰），或看 0.1.73→0.2.33 gemm 差异。

## 0.27 DENSE_I8 正确性根因：f16_inplace 漏了 `if (!done)`；修后 4.13× 消失，端到端 prefill 无收益

- **根因（1 行）**：移植 `f16_inplace` 时把参考的 `if (!done) done = try_rocblas_f16o(...)` 写成了 `done = try_rocblas_f16o(...)`。dense_i8 成功（done=true）后，rocBLAS（有解 shape）或末尾的 `cublasGemmEx`（无解 shape）又会拿**已被 dense_i8 原址覆盖成 int8 的 W** 再算一遍，盖掉正确输出 → 多数非有限 → greedy argmax 全是 token 0（`output : 0 0 …`）。**CHECK #0 当时正常**是因为 check_report 先 `hipStreamSynchronize` 并在 rocblas 覆盖前算完；#1 起 X 已 NaN → 全部 nonfinite（之前 “stream 竞态” 的猜测不成立：本路径 init_external 后没有改 stream）。修：恢复 `if (!done)`。
- 同时补上参考里漏移植的 `STRATA_DENSE_I8_F32O=1`（`gemm.cu`：int8 kernel 直接写 FP32 输出，省掉 `widen_rows_f16`；带 DBG_NAN / F16_RANGE / CHECK 参考时禁用；新增 host 侧 `g_f16_range_host` 标志）。
- **修复后验证**（311-token `prompt_agent_multi`，16 new）：`output :` 与 base 逐字一致（`198 332 … 264`，85 字符）；`STRATA_DENSE_I8_CHECK=40` 全有限，rel_l2 3.9e-3～4.2e-2（例 320×10240 4.4e-3、10240×320 3.7e-2、10240×2560 7.9e-3、6144×2560 7.1e-3、2560×6144 4.0e-2）；rc=0、engine 0.1.83、arena/large-page/无 preset 均通过、无残留。
- **“4.13×” 是假象**：错路由（hidden NaN）下 prompt 的 expert 流式数从 13577 崩到 427（resident 2211→53），不是 dense_i8 省的。修后同 prompt prefill：base 2692/2868 ms → d8 2871 ms；`STRATA_PREFILL_TIMING=1` 显示 wait copy 占 72%（13.7k expert 走 PCIe）——dense GEMM 只占小头（T=311 时 4–6%；T=1247 时 47%）。
- **健康态 ABBA（重启后；每轮核对 mtp drafting < 10 ms）**：
  - T=311（prompt_agent_multi，16 new，timing）：base GPU timeline 2845/2718（中位 2781.5） vs d8 2779/2761（2770）→ **−0.4%**（另一对 base 2740 vs d8 2856，无差异）。输出逐字一致。
  - T=1247（4× 重复 prompt，8 new）：base 3993/4024（4008.5） vs d8 4034/4053（4043.5）→ **+0.9% 变慢**。分相位（base→d8）：gdn 231.5→197.5（−34，attn_qkv 10240×2560 + attn_gate 6144×2560）、gdn out proj 49→37（−12，ssm_out 2560×6144），但 qsa proj 95→140（+45；该相位含 attn_k/v 512×2560、attn_q 12288×2560、attn_output 2560×6144）、hc read up 46→71.5（+25.5，N=10240 K=320）、hc read down 49→53（N=320 K=10240）。
  - 打开 `STRATA_DENSE_I8_F32O=1`：gdn 189、gdn out 36、hc up 48–50（省回 ~23），但 qsa proj 139–143 不变 → 仍无净收益（总 4102/4387 vs base 4037/4203，噪声内不赢）。
  - 过滤（F32O + `MIN_N=1024` + `SKIP_K=320`，日志确认 env 生效）：base 3976/3998（3987） vs combo 4005/4017（4011）→ **+0.6%**；gdn 191（−40）仍被 qsa proj 142（+47）抵消。滤掉 N=512 的 k/v 后 qsa proj 的损失仍在，指向 N=12288 的 attn_q 或 attn_output（未再细分）。
  - 作废轮：x4 连跑 4 轮后 GPU 进慢态（mtp drafting 44–48 ms、各 compute 相位 ~8×、wait copy 被掩盖）→ 按 QC 作废；重启后健康（mtp 2.96–4.27 ms）。慢态期间 “d8 9.7s vs base 4.2s” 不可引用。
- **结论**：DENSE_I8 正确性 bug 已修（默认仍关、未写 canonical profile）；**修好后不再有 prefill 收益**，长 prompt T=1247 也略慢。不启用。`STRATA_DENSE_I8_F32O` 保留 opt-in。下一步只剩整层常驻/融合（非专家 18.1 ms/窗的 launch 开销）或换 copy 机制/降低 PCIe 字节（wait copy 占 prefill 47–72%）。

## 0.28 整层常驻/融合前的第一手量：base vs resident 的 T4 相位差 + window graph 节点数

- **目的**：选「最有价值的下一次尝试」；同 build / canonical auto profile / `STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=4` / 64-token，重启后健康态（mtp 4.0–4.2 ms）。
- **T4（n=20）总账**：base **44.39 ms**（window cost 49.52，tok_s 54.51）；resident+claim **51.43 ms**（55.83，47.18）；差 ~7 ms。逐相位差（base→resident，只列 |Δ|>0.02）：`waitB +15.82`（15.63→31.44）、`waitCPU −4.37`（4.37→0）、`hits −3.50`（4.59→1.09）、`waitA −1.62`、`copy+combine +1.55`（0.53→2.08）、`grp −0.87`、`router+plan −0.36`、`router +0.09`、`shared+quant +0.04`、`up +0.02`；两表合计 44.36 vs 51.23。
- **读法**：base 是 CPU/GPU 混合（`verify window ... wait for rings 14.49 pool 26.22 ... CPU experts 6.44 distinct / 6.76 routed per layer`；`pool multi gate/up 24.69 + down 1.04 = 26.20 ms/round`），GPU 还要 `waitCPU`/`waitA`/`grp`；resident 的 `waitB` 31.44 就是 claim kernel（copy 在 PCIe 上限 ~31.6）——`waitB +15.8` 基本都用在 copy 上。**不是某处浪费，而是「GPU 全包」vs「CPU 混合」的结构之差**。非专家相位两臂几乎相同（qkv 2.42 / z 1.44 / out 1.46 / head 1.50 / hc ~2.9 / router 0.7–0.9 …都一致）。
- **window graph 节点数**（`STRATA_VERIFY_NODES=1`，profile 开）：T4 window **2805 nodes**，其中 **1046 是 `gpu_stamp_kernel`**（`STRATA_VERIFY_PROFILE` 自己注入的，为 T4 profile 加的）→ 正常路径约 **1759 nodes**。最大项（除 stamp）：`native_quantize_q8_1` 145、`bf16_f32_mmvf_multi<256>` 122、`native_mmvq_multi*` 96+89+43+42+31、`s26_swiglu_q8_1` 96、`gr_down_q8_fast` 96、`gr_up_q8_fast` 96、`fn_down_kernel` 69、`memset` 48、`fn_resident_plan` 48、`native_swiglu_quantize_q8_1` 48、`sigmoid_scale_rows_vec4` 48、`quantize_q8_1` 48、`combine_k_vec4` 48、`route_multi` 48、`gdn_step_norm_multi` 36、`gdn_conv_l2_multi` 36、`gdn_ab_multi` 36、`norm` 36、`apply` 36 …（1-token window 2767 nodes，几乎同）。
- **结论/下一步**：非专家 16ms 里既有真 float 计算也有 per-node 提交开销（R3 记录：同一 submission 内 kernel 间隔 ~1.4µs；整层常驻程序把 40 层 window 从 1561→12 launches，20.6→15.3 ms）。**唯一还有量级的杠杆是 R3 式整层常驻程序（work-claiming / STRATA_SIDE 32+128 的 FN 版）**：把 1759 个节点/窗压到几十个。按 2–3µs/节点粗估上限 4–6 ms；要转正需同时保住 non-expert 计算不被融合拖慢。
- **已排掉**：①「resident 里把 idles 的 CPU pool 拉回来做一部分 miss」— 用 base 的 CPU 数回算（6.44 experts/layer = 26.2ms；8.34 misses/layer，copy 31.44ms）平衡点 ~per-layer 0.8ms 只到 ~parity，且 base 已是调好的 CPU/GPU 混合，不是本次选择；② 继续调 copy 机制（PCIe 已满 28.5GB/s，claim 仅比纯 copy 多 2.3ms）；③ 继续 cache 策略（Belady 上限已量过）。

## 0.29 第一块融合切片：STRATA_HC_PERSIST（persistent HC read）试测 + 补 Q8 权重支持（不采用）

- **候选**：上游已有 `STRATA_HC_PERSIST=1`（`fused_gr.cu` 的 hcp::persist_kernel，80 个常驻 block、两次 grid barrier，按 Flash-Next 80=2560/32 的形状写好、注释还写着 gfx1030 测过）——文档未测过。它把每层两次 HC read（各 3 个 kernel）变成每次 read 1 个 persistent kernel。
- **先探针（HC_Q8=0，bf16 HC 权重）**：gfx1030 上 init 自检通过（80 blocks on 36 multiprocessors，up to 8 tokens，0 timeouts，max rel 1.9e-7）。T4（VERIFY_PROFILE=1、SPEC_T_CYCLE=4、RESIDENT+CLAIM、64-token）ABBA：off 55.36 / 55.38 ms（tok_s 46.42/46.21） vs persist **53.79 / 53.71**（47.52/47.55）→ **−1.57 ms（+2.6% tok/s）**；HC 读 + router 段 6.85→5.50 ms。
- **但 canonical 是 `STRATA_HC_Q8=1`**（GGUF Q8_0 block_q8_0 的 HC 投影）：`fused_gr_read_persist` 原来一看到 q8_down/q8_up 就 return false。于是补了 **Q8 权重支持**（opt-in 内）：persist_kernel 加 `Q8` 模板参数；down 从 `q8_down` 读 34B block（fp16 d + 32 int8，q8_ld16 拼 uint32 走 dot8q）；up 同理 `q8_up`；inject 行仍 bf16；init 自检加 Q8 变体（host 把随机 bf16 量化成 block_q8_0，逐 T 与默认 Q8 read 比）；T 增大到 6 时 80 blocks 不再全驻留（timeout）→ 记 `q8_max_t=5`（T4/T1 可用）；`DevState.q8_max_t`。
- **Q8 结果（canonical env，ABBA）**：off 51.27/51.30（tok 49.3/48.78） vs persist **52.40/52.31**（48.62/48.72）→ **+1.1 ms 更慢**。输出 token 与 off 逐字一致；Q8 自检 max rel 1.9e-7，T=1..5 通过、T=6 timeout。HC 相位：off 3.74 ms（hc0/hc1 GDN 2.84+QSA 0.90）→ persist 2.52（hc-read0 1.94+0.58，注：相位归属变了，总时长才算数）。
- **结论**：bf16 的 persistent HC read 确实赢 1.57 ms，但 canonical 的 Q8 专用读（3.74 ms）比 bf16 默认（5.87 ms）少 2.1 ms，且 persistent Q8 分支（朴素 block_q8_0 读取、16 lane 跨 4 个 34B block）比专用 `gr_down_q8_fast`/`gr_up_q8_fast` 慢 ~2.7 ms，净 +1.1 ms。**不采用**（默认仍关；代码留 opt-in `STRATA_HC_PERSIST=1` + Q8 支持）。下一步若继续 fusion：persistent Q8 的 block 读取要像专用 fast kernel 那样协作加载/合并（q8_four 式），否则 fuse 赢不过专用读。

## 0.30 共享收益并入 canonical base：`--vram-reserve-mib 400` + Knapsack profile（补 base 臂 ABBA）

- 转向「同时改善 base 的非专家融合」前，先把文档里已确认但没写进 canonical 的共享项落实（canonical = `experiments/fn_iq3s/upstream0183-auto.json`，默认 base 臂）：
  1. **`--vram-reserve-mib 1600 → 400`**（§0.21 已量，当时“不写进 canonical”）。健康态 base 384 ABBA（无 `STRATA_FN_RESIDENT`）：r1600 63.64/64.15（中位 **63.895**） vs r400 66.34/66.48（**66.41**）= **+3.9%**；槽 3356/3343 → 3960/3920；mtp 4.30–4.37 ms。写入 canonical。
  2. **`--expert-profile` → `experiments/fn_iq3s/expert-profile-knapsack.bin`**（§0.23 的共享 knapsack 表；§0.24 的 r400 复测只做了 claim 臂 →「无益」不覆盖 base）。补 **base 臂 r400** 384 ABBA（canonical 其它不变，仅加 `--expert-profile ...knapsack.bin`）：old 66.51/66.39（**66.45**） vs knap **67.80/68.37（68.085）= +2.5%**；槽 4019/4019 → 4107/4054（knap 的初始 fill 排序把槽用得更满，记录）。
- 已在 canonical 的共享项：`STRATA_TSUM=1`（§0.25）、`STRATA_ADAPT_FETCH=1` + `--adapt-every 1`（auto `--pcie-frac 0.40`）、`STRATA_HC_Q8=1`、`STRATA_HIP_PROMPT_F16=1`、`STRATA_ROCBLAS_TUNING`、`STRATA_ROUTE_TAIL_SKIP=0`、`STRATA_PIN_BY_NEED=0`、`STRATA_FN_IQ3S_AUTO=1`。
- 结果：canonical base 现在 **≈68.1 tok/s**（本时段 384-token ABBA）；§0.21/§0.23 的「未写进 canonical」结论以本节为准。
- 接下来：非专家融合（改善 base 的 launch 开销；base 的 T4 window graph = **2094 nodes**，见 §0.28 的 dump）。

## 0.31 base 非专家融合第一轮：未测过的 verify 融合开关筛选；`STRATA_FUSE_CONVAB=1` 采用（+1.5%）

- **背景**：base T4 window graph 2094 nodes（§0.28 dump：quantize 145、wait 144、bf16 mmvf 122、native_mmvq ~300、gr_q8_fast 192、native_gu/down 192、gdn kernels 36×5、…）。先把 verify.cpp 里**从未在 FN 测过**的现成融合开关全部过一遍（比新写 kernel 便宜）。
- **MEGAKERNEL 先查了**：`STRATA_MEGAKERNEL=1` 是已有的 per-layer persistent GDN dense chain（`megakernel_gdn.cu`，q8_1→qkv+z+ab→conv+norm→rec+outnorm+q8→out proj 一个 kernel，HIP）。但 `use_mk` 要求 `wqkv->native_type == wg->native_type == wout->native_type == 8`；实测 FN 是 **14/12/8**（qkv Q6_K、gate Q4_K、out Q8_0）→ use_mk 永远 false（加 debug 确认，节点数 2094 不变）。要用得给 megakernel 补 Q4_K/Q6_K 的 GEMV，先放下。
- **64-token 单轮初筛**（base 61.9）：qfuse 63.16、sidemix(2) 47.19、dfbranch 48.03、qdedup 61.61、lfuse 66.02、headmix 64.48、convab 64.86。→ sidemix/dfbranch 大跌（~−22%，不 ABBA 直接弃）。
- **384 ABBA（同块比较；跨块 base 漂移大，不能合并 base）**：
  - lfuse：base 70.39/70.27 → 68.61/68.59 → **−2.5%，弃**（64 单轮的 +6.7% 是噪声）。
  - qfuse：base 68.02/69.78 → 69.39/68.19 → 持平，不用。
  - headmix：base 69.31/69.43 → 69.59/70.12 → +0.6%，噪声内，不用。
  - **convab**（`STRATA_FUSE_CONVAB=1`，把 GDN 的 conv 与 a/b 投影合一个 launch；上游 gfx1201 是 −0.3%）：块1 base 66.62/67.29 → convab 68.17/68.90；块2 base 69.06/68.82 → convab 69.08/69.72。合并 4+4：base 中位 67.955 → convab **68.99 = +1.5%**，且 4 个 convab 轮全高于 4 个 base 轮（符号检验 p≈1.4%）。**写进 canonical env**（`STRATA_FUSE_CONVAB=1`）。输出 token 一致（64-token 冒烟逐字相同）。
  - qdedup：单轮持平，无 ABBA，不采用。
- 备注：本轮多次出现 `arena FAILED` 轮 → 按 QC 作废并用新进程重试（有效轮都是 `arena ok`）。
- **第二轮开关（64 单轮 base 64.24）**：route_w64 64.56、qabatch64 64.45（持平，未 ABBA）；l2_pf 63.56、fuse_head_gr 63.66（略低）；qsplitfuse 59.84、shstream 53.87（−17%，弃）；shforklate 66.51（+3.5%）→ 384 ABBA 两块：块1 base 68.83/69.39 → 69.73/69.66（+0.85%，但 base1 槽 3896 少），块2 base 69.88/69.34 → 69.0/70.29（0%）。合并 +0.5% 且不一致 → **不采用**。
- 本轮只有 convab 过门（+1.5%，4+4 全正）。下一步可继续筛剩余开关 / 把 convab 思路扩到 QSA，或对 megakernel 补 Q4_K/Q6_K GEMV（工程量大）。

## 0.32 QSA 融合尝试：把 `qsa_decode_attn_batch_gated_q8`（attention+gate+q8）在 gfx1030 放开（opt-in，不采用）

- **候选**：decode QSA 有现成 `can_fuse_gq`：`qsa_decode_attn_batch_gated_q8` 把 attention batch + sigmoid gate + Q8_1 量化融在一个 merge kernel（doc: 0-ULP，省 2 launches & 14MB traffic/layer）。但条件用 `r9700_q4_qsa_fuse_gate()`（gfx1201 才 true）→ gfx1030 永远走分开路径。读代码：其通用 fallback（`launch_chunks_batch` + `attn_merge_v2_gate_q8_r97_kernel<kMergeU, CHUNK>`）无 gfx12 专用指令，gate/quantize 公式与分开的 `native_qsa_gate_apply` / `native_quantize_q8_1` 一致。
- **改动**：`verify.cpp` `can_fuse_gq` 增加 opt-in env `STRATA_QSA_FUSE_GQ=1`（与 `r9700_q4_qsa_fuse_gate()` 并列）。
- **验证**：64-token 输出与 base 逐字一致（有 4 处不同窗口宽度 T1/T4/T2/T3 但 token 序列同）。node dump：T4 window graph **2094 → 2034 nodes**（−60；native_quantize_q8_1 145→133、gate 12 消失等）→ 路径确认生效。
- **384 ABBA 两块**：块1 base 69.13/69.05 → gq 68.96/70.49（+0.9%）；块2 base 70.71/70.64 → gq 69.3/70.55（−1.1%）。合并 4+4 中位 69.885 vs 69.89 → **持平**。→ **不采用**（env 保留 opt-in）。
- 备注：块2 一次 gq 轮 arena FAILED → 作废重试（valid）。
- 结论：QSA 侧的「gate+quantize 融合」本身不产生可观收益（QSA 只有 12 层，单层量级小）；下一步可以把 convab 式融合扩到 QSA 的别的相邻对（如 norm+rope、kv append）或转 megakernel 的 Q4_K/Q6_K GEMV。

## 0.33 megakernel 补 Q4_K/Q6_K（及 Q5_K/IQ4_XS）GEMV：36/36 GDN 层可用了，但 gfx1030 上更慢（−21%，不启用）

- **为什么先补 Q4_K/Q6_K**：§0.31 发现 `use_mk` 要求 qkv/gate/out 全 Q8_0，而 FN 实际（debug 逐层打印）是 **qkv∈{14 Q6_K,13 Q5_K,12 Q4_K,23 IQ4_XS}、z/gate∈{12,14,23,13}、out=8** 的逐层混杂，只有 7/36 GDN 层是 14/12 组合（l=0,5,9,22,30,36,37）。
- **代码**（`megakernel_gdn.cu` / `megakernel.hpp` / `verify.cpp`）：加 Q4KBlock/Q6KBlock/Q5KBlock/IQ4XSBlock + 对应的 dot helper（`mk_q4_q8_dot_impl` / `mk_q5_q8_dot_impl` / `mk_q6_q8_dot_sc` / `mk_iq4_table_lookup`+`mk_iq4nl_values`）和 Traits（load/apply，逐字照抄 native_mmvq.cu 的表达式与顺序，所以结果应 bitwise 同）→ 通用 `gemv_kk_body<F,NCOLS>`（与 gemv_q80_body 同分工：每 warp 一行、g=0..3 子组、stride BPI）；`gemv_type_dispatch` 按 type∈{14,12,13,23} 分派，否则 Q8_0。`MkGdnArgs` 加 `type_qkv/type_z/type_out`；verify.cpp `use_mk` 类型条件放宽到 5 种（out 仍 8）。
- **验证**：64-token 输出与 base **逐字一致**；T4 window graph **2094 → 1842 nodes**，`mk_gdn_kernel` 36 个（之前只 7 个）→ 36/36 GDN 层全走 MK。
- **384 ABBA**：base 70.32/73.37（中位 **71.85**） vs mk **51.75/61.07（56.41）→ −21.5%**（mtp 4.22–4.30 vs 4.44–4.80，同态）。
- **相位 profile（VERIFY_PROFILE=1）**：base GDN dense chain（qkv 2.44+conv .12+ab .27+z 1.43+rec .60+outproj 1.46）=**6.31 ms**；mk 全部记在 `qkv gemv` = **9.81 ms**（+3.5ms，+55%），总 T4 39.22→42.82。→ RDNA3/4 调优的 persistent megakernel 在 gfx1030（RDNA2）上不划算，**不启用**（`STRATA_MEGAKERNEL` 仍 opt-in）。
- 结论：megakernel 的 Q4_K/Q6_K/Q5_K/IQ4_XS GEMV 已实现且正确（这是前置工作），但 megakernel 本身在 RDNA2 上是负的，后续不值得在它上面 tuning。

## 0.34 canonical base 扶正（2026-12-17 晚）

- **old→new 端到端 384 ABBA**：old = 今日 adoption 之前的 canonical（`--vram-reserve-mib 1600`、shipped expert-profile、无 FUSE_CONVAB；两侧都带 STRATA_TSUM=1）；new = 现 `upstream0183-auto.json`（r400 + knapsack profile + FUSE_CONVAB=1 + TSUM）。old 65.16/63.87（中位 **64.515**，槽 3308/3301） → new **70.67/69.17（69.92）**，= **+8.4%**；槽 4033/4032；mtp 4.24–4.34 ms。两次 attempt-1 arena FAILED 已按 QC 作废重试，有效轮正常。
- **质量门禁**（`quality_multiturn.py --profile experiments/fn_iq3s/upstream0183-auto.json`，8K 四轮）：**4/4 passed**（T1/T2 `willow-copper-417`、T3 `517`、T4 `def f(x=517): return x * 2`）；out `bench-fn/quality-multiturn-upstream0183-auto.json`，leftover [].（TSUM 非 bit-exact 的已知事实仍在；本门禁通过。）
- **Terminal serve 冒烟**（`smoke_serve.py --profile .../upstream0183-auto.json` 绝对路径）：全 checks true —— started argv 含 `--vram-reserve-mib 400` + knapsack profile + `--adapt-every 1`、auto pcie-frac 0.40、env_RDNA2_PERF_0/ADAPT_FETCH_1、PORTABLE ok + large pages、无 arena FAILED、engine 0.1.83、HTTP 200、无残留。out `bench-fn/serve-smoke-canonical.json`。
- **扶正**：`experiments/fn_iq3s/upstream0183-auto.json` 作为**推荐/正式 canonical base**（README 标注）。resident / claim / DENSE_I8 / QSA_FUSE_GQ / HC_PERSIST / megakernel 都仍 opt-in，不在 canonical 里。


## 0.35 目录收纳 + IQ3_S 启动项更新（2026-12-18 凌晨）

- **收纳**：E:\ 根下除 `Strata-data` 外全部搬进 **`E:\Strata\`**：`0225`（原 Strata-0225）、`leap-upstream`、`leap-ng`、`leap-round2`、`leap-round3`、`leap-work`、`upstream-probe`。`Strata-data` 原地不动。全量改绝对路径（单反斜杠 / JSON 双反斜杠 / 正斜杠三种写法，跳过 .git；174,312 处、约 15k 文件，含日志与 CMake 产物），并修了 4 个 git worktree 的 gitdir 指针（`leap-upstream`、`leap-ng` 是 `leap-round3` 的 worktree）。删旧 `build-fn-iq3s` 后重配、全量重新构建通过（157 targets）。canonical profile 的 exe/cwd/log/expert-profile/rocblas tuning 已自动指向新路径。path-rewrite commit：leap-upstream `129c5ecb1`（其它 repo 各自提交）。
- **IQ3_S 启动项**：旧的 3 个 bat + 3 个 json 备份到 `E:\Strata\0225\launch-backup-iq3s-0158\`。新的 `run-sc117-iq3s.bat` → `E:\Strata\leap-upstream\experiments\fn_iq3s\upstream0183-auto.json`（0.1.83 canonical，端口 8080）；新的 `run-sc117-iq3s-nothink.bat` → 新建的 `upstream0183-auto-nothink.json`（canonical 的 reasoning_budget_tokens=0 / reasoning_effort=none 变体）。`run-sc117-iq3s-vision.bat` 与 vision json **保留旧 0.1.58**（新 canonical 未验过视觉）。
- **冒烟**：搬家后 canonical 的 smoke_serve 全 checks true（引擎 exe 在 E:\Strata\leap-upstream\build-fn-iq3s\strata.exe，argv 含 r400/knapsack/adapt-every 1）；nothink 变体 smoke_serve ok=true、engine_0183/http_200、无残留。


## 0.36 接入 DSH + 扩大评测集（2026-12-18 凌晨）

- **DSH**：`C:\Users\weile\.dsh\profiles\desktop\cordis.patch.yml`（已备份 `cordis.patch.yml.bak-20261218-iq3s-canonical`）：`strata-local` 的显示名由 "Strata · IQ3_S 旧装" → **"Strata · IQ3_S 0.1.83 canonical"**（注释更新）；**id 不变**（旧会话仍映射），端点仍 `http://127.0.0.1:8080/v1`（新启动项仍 8080），`preset-iq3s` 未改。DSH 需重启后才读新显示名。
- **评测**：`quality_multiturn.py` 扩为 **13 项**：原 4 轮 8K（needle / memory / arithmetic / code）+ 9 个新规则打分题：`en_train_minutes`、`zh_json_city`、`py_is_even`、`needle_4k_early`（4K 上下文、needle 在 10% 位置）、`zh_add_memory`（两轮）、`primes_1_20`、`json_extract_order`、`math_17x23`、`reverse_abcdef`。结果在 `evidence["extra_tasks"]`，并入 `score.checks` / `score.passed`。canonical 实跑：**13/13 passed**（`bench-fn/quality-multiturn-upstream0183-auto.json`）。


## 0.37 IQ3_S 的「思考挡位」到底有没有效（实测）

- **链路**：DSH 的 `strata-local` 有 `reasoningEfforts`（off→none / low→low / medium→medium / high→high）→ OpenAI 请求的 `reasoning_effort` → Terminal serve 的 `effort_kwargs`（`Qwen` 家族默认表：none/off→`enable_thinking:false`；low→low；medium→medium；high→xhigh；xhigh→xhigh）→ 模板 `chat_template.jinja`：`xhigh`/`low` 会往 system 里插一句 reasoning 指令，**`medium` 什么都不加**（模板默认 xhigh），`high` 等同 xhigh。
- **实测**（canonical profile，port 8093，同一个球拍题 temp0）：default reasoning 156 字符/58 tokens；**none(off) → reasoning 0**（只 2 tokens 答 "5"）；low 186/91；medium 235/107；high/xhigh 176/62（两者逐字相同）；prompt tokens 分别 94/54/82/52/94/94 → 档位确实改变 prompt（插了不同指令）。另测 `reasoning_budget_tokens:32` → reasoning 49 tokens 时被强制收尾（"I have thought about this long enough; time…"），说明预算 cap 生效。
- **结论**：档位调节**有效但只是提示词级**：`off/none` 可靠地关掉 thinking；`low`/`high(xhigh)` 只差一句 system 指令；**`medium` 不特殊（反而没有默认的 xhigh 指令）**；档位**不改** thinking 上限——上限固定来自 profile 的 `reasoning_budget_tokens: 2048`（可按请求传 `reasoning_budget_tokens` 硬控）。要真正控思考长度，用 off 或 budget。


## 0.38 思考预算：canonical 2048→4096 + DSH 按档位给预算（2026-12-18）

- **canonical profile**：`upstream0183-auto.json` 的 `reasoning_budget_tokens` 2048 → **4096**（nothink 变体仍是 0）。
- **DSH 侧按档位**（`cordis.patch.yml`，备份 `.bak-20261218-iq3s-canonical`）：provider `self` 加 `thinkingBudgets: {minimal:1024, low:2048, medium:4096, high:8192}`；模型 `strata-local` 加 model-level `compat: {thinkingFormat: openai, supportsReasoningEffort: true, thinkingTokenBudgetField: thinking_budget_tokens}`。pi-ai 只在 compat 里配了 `thinkingTokenBudgetField` 时才会发这个字段，所以同 provider 的 qwen4 模型不受影响。档位效果：off→不发预算+`enable_thinking:false`；low→2048；medium→4096；high→8192（Terminal 读 `thinking_budget_tokens` 别名——server.py 的 thinking_token_budget/thinking_budget/thinking_budget_tokens 三种都收）。**DSH 需重启生效**。
- **实测**（canonical，port 8095）：knight 题（8×8 马）设 4096 后 reasoning 3089 tokens / 总 4077 / 66.7 s，log `thinking budget reached (3072 tokens): wrapping up the thinking`（4096 被答案余量削到 3072，因为这次 max_tokens=4096）；`thinking_budget_tokens: 32` 别名生效 → log `thinking budget reached (32 tokens)`。no leftover。
- 依据：2048 在 knight 题上就会撞顶；现在 low/medium/high 有预算梯度，high 不再名不副实。


## 1. 下一步（下一会话入口见 `docs/FN_IQ3S_HANDOFF.md`）

§0.6–0.19 已完成：…§0.16 全面移植启动，`exp/fn-iq3s-full` 加 FN Q8 Sideways（无收益、opt-in）；§0.17 加 FN 六格式多列专家内核（输出一致、−2.07%，opt-in），并排除 EXPDEC/EXP_MODE=2。下一步优先在 `exp/fn-iq3s-full` 做 **FN 专属 pinned-RAM 直读/RT 常驻专家**，不再在默认 grouped kernel 上微调。
