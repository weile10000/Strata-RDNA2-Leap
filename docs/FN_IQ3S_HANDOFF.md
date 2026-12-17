# FN IQ3_S 下一会话交接（2026-12-17 下午）

## 0. 先读哪些

- 主记录：[FN_IQ3S_EXPERIMENT.md](FN_IQ3S_EXPERIMENT.md)，尤其 **§0.6–0.17（最新：§0.16 全面移植启动、`exp/fn-iq3s-full`、参考 `exp/rdna2-ng-adaptive`；§0.17 FN 六格式多列专家内核 opt-in、EXPDEC/R2 排除与 CPU-free 下一步）**；§0.3–0.5 是旧 fork 的历史实验。
- 当前工作树：`E:\Strata-leap-upstream`，分支 `exp/fn-iq3s-upstream`，直接锚定官方 tag `v0.2.33` / `4f07a6b1821ddb9f367ed113d68341d7761b1ceb`。
- 旧分支档案：`E:\Strata-leap-round3`，`exp/fn-iq3s-leap`（Qwen4-Leap，保留不删；最新 6a7ca76）。
- 原始日志在各工作树的忽略目录 `bench-fn/`（未入库）。早期评估文档：`C:\Users\weile\Documents\deepseek-harness\default-workspace\Strata-RDNA2-Leap_迁移评估_Qwen3.8-Flash-Next-IQ3_S.md`（结论已被 §0.3–0.5 更新）。
- 上游只读探针/隔离件：`E:\Strata-upstream-probe\artifacts\engine0183\strata.exe`（官方 0.1.83，未安装、未替换 0.1.58）。
- MTP 核验（§0.10）：本地 `mtp/rt` 31 张量 31/31 匹配 v0.2.33 `mtp_fetch.py` pinned `de4b8e4…` 的 SHA256；HF 最新 `812d96e1…` 仅改 README/模板/tokenizer_config，权重未变；没有更新 MTP 可换。

## 1. 当前状态（exp/fn-iq3s-upstream）

- 分支从官方 v0.2.33 干净树建立。除文档/实验资产和 `.gitignore` 的 `/bench-fn/` 外，有两处小补丁：`engine/src/program/generate.cpp` opt-in 自动策略（§0.7C，+40 行）和 `engine/src/core/pinned.cu` 分块大页提交（§0.7C，PR #9504 思路，+60/-）；**未移植** fork 的 RG、租约、常驻/内核代码，其余源码与 v0.2.33 一致。
- 目标 profile：`experiments/fn_iq3s/upstream0183.json`（隔离 0.1.83 exe + `STRATA_RDNA2_PERF=0` + `STRATA_ADAPT_FETCH=1` + `--adapt-every 1 --pcie-frac 0.40`；其余强配置沿用旧 readthrough.json：route tail skip 0、rocBLAS tuning、HIP prompt f16、HC_Q8、PIN_BY_NEED=0、MTP spec4、int8 KV、262144 context 等）。旧 0.1.58 对照：`experiments/fn_iq3s/readthrough-0158.json`。
- 复现脚本：`experiments/fn_iq3s/bench_readthrough.py`（pair/matrix/pcie/flag，QC + 重试）；`smoke_serve.py`；`quality_multiturn.py`（8K 四轮质量）；`bench_auto_policy.py`；`build_fn_iq3s_upstream.cmd`；`upstream0183-auto.json`（patched 引擎 auto 策略）；固定 75-token prompt；`run_upstream0183.cmd` / `run_readthrough_0158.cmd`；说明见 `experiments/fn_iq3s/README.md`。
- Terminal serve 冒烟（通过）：上游 Terminal 0.2.33（用 Control 0.1.58 Python）serve 成功；psutil 读回引擎子进程 env 含 `STRATA_RDNA2_PERF=0`；日志有 `cudaHostRegister PORTABLE ok; large pages (2097152 B)`、`session is up (engine 0.1.83)`，无 `RDNA2 perf preset ON`；短请求 HTTP 200 返回“正常”（22 generated / 58 prompt）。无残留 strata.exe。
- 0.1.58 vs 0.1.83 小型配对（384 token，10 轮有效）：old 中位 63.48，new 中位 61.28 tok/s（-3.5%，小样本、有宿主噪声）；与上一轮“关预设约持平”一致，未见净增益。0.1.83 必须 `STRATA_RDNA2_PERF=0`，否则默认自动 RDNA2 预设约 28% 回退（§0.5）。
- 旧 0.1.58 强配置历史结果：FETCH1 + adapt-every 1 + pcie-frac 0.40 约 62–65 tok/s（相对默认 50 左右提升）；非 bit-exact；审计 0 差异。见 §0.3–0.4。
- §0.7 新结果：4 个正向开关 ABBA 均不显著（B6 +0.7% 均值、Q80 -2.0%、FUSE_WAIT -2.4%；FUSE_HITS 合并 8+8 +1.4%，p=0.335），**都不启用**。8K 四轮质量：新旧 × FETCH 开/关 4 配置全 4/4、答复逐字一致。auto 策略：`STRATA_FN_IQ3S_AUTO=1` 时自动关 preset 并默认 pcie-frac 0.40（显式仍优先），Terminal serve 冒烟通过。大页碎片 1450 用 pinned.cu 512MiB 分块提交补丁恢复（94 pieces）；同一 patched build 的 explicit vs auto 2×4 轮 ABBA：explicit 中位 61.72，auto 59.79（2 个 auto 慢轮 gate/up 28.3–28.6；正常 gate/up 两轮 61.62/61.28）→ 噪声范围内无惩罚证据；share 均 102/256。主 profile 仍用官方 0.1.83 + 显式设置，auto 保持 opt-in。
- §0.9 DFlash2 0.1.83 复测：旧 11-08 的「DFlash2 慢于 MTP」是 0.1.58 环境；已下载 tuned selq4 pack（339,694,592 B, SHA 4df2e5ab…）、用 patched build 同 build 对比。conf 扫描 0.8→42.56、0.7→41.59、0.5→36.25、0.35→39.31（slots 2730–3084，cross 3000 档）；同 build 2×4 ABBA：MTP 中位 48.28 vs DFlash2(conf0.8) 44.32（**-8.2%**）。DFlash2 每轮更快（draft 5.0 vs 7.7ms、gate/up 19–20 vs 26–33ms）但 161 轮 vs 120 轮（2.39 vs 3.21 tok/轮）。结论：仍不切默认；DFlash2 相关 flags 已测（spec6/conf/selq4/block-input/fallback-none）。
- §0.12 重启后干净态：健康 base **66.17 tok/s**（wait 15.3、draft 4.23、gate/up 22.6、slots 3483）；14:45–15:10 的 48–50 是 GPU 侧降速（wait→23.3、draft→7.6、CPU pool 不变）。重启后 `--mtp-q4 all` 中位 +0.2%/均值 −1.0%（tokens/round 3.25→3.16）→ 之前 +1.9% 收益作废；`STRATA_HC_REQ8=1` −8.2% 确认负。基线用 66.17，不要用 49。
- §0.13 重启后 `--draft-vocab en`（`--mtp-draft-vocab .../draft_vocab_en.bin`）2×4 ABBA：base 中位 65.39 vs flag 67.88（**+3.8%**，均值 +4.3%）；draft head 106,299/212.9 MiB→40,525/81.2 MiB，槽位 +75，draft 4.21→3.32ms；**仅英文/code**，中文 prompt −22.1%（§0.14），不能全局默认。
- §0.14 `STRATA_IQ_PREFETCH=4096` 中位 66.98→66.77（−0.3%，无益，默认 2048 保持）；en vocab 中文接受率 0.68→0.40、tokens/round 2.3→1.57、tok/s 56.06→43.68（−22.1%）。
- §0.15 第 4/5 项收尾（patched auto，prompt_long_code 384；pool/host-core 各 8+8 样本，spec 各 4+4）：`--pool-tasks 36` 中位 +0.72%/均值 +0.08%、块方向 −3.2%/+0.9%/+1.6%/+0.9%（自动 18 保持）；`--host-core sibling` 中位 +0.20%/均值 +0.26%、四块 +0.1%/+0.9%/+0.7%/−0.7%（默认 first 保持）；`--spec 6` −1.2%（实际窗口 6→8，轮次 −21% 但每轮成本上升）；`--spec 8` −13.4%（verify 仍封顶 8，过度起草致接受率 0.80→0.61、T8 占 46–60/84–91 轮）。三项均不采用，下一项 Knapsack 目标专属 expert profile。
- §0.16 全面移植已启动：新分支 `exp/fn-iq3s-full`（自 7922d9593）；参考源为 `exp/rdna2-ng-adaptive`（`ecb8ebde2`，含 WGP→CU×2、运行时 NG 40/60/72）。**切勿照搬 Qwen4 的 q4_lite 常量**：FN 是 48L/2560 hidden/512 experts top10/FF640，专家类型 gate/up 18/22/21/23、down 20/42，当前源码仅 Qwen4 12/13/14/23。第一块代码：`rdna_side_q8.cuh` + native_mmvq hook（`STRATA_SIDE` bit1，仅 gfx103x，opt-in），支持 FN 640/2560/6144 列，但实测 384-token −0.75%~−2.4%、wait 不变、64-token 输出完全一致，**无收益，不作默认**。诊断：`--pcie-frac1` 51.57 tok/s（wait47.9）、再加 `--pcie-mode direct` 37.5 tok/s（wait67.9），说明通用 GPU-PCIe 路径无法替代 R3 专用内核。下一步做 FN 专属 GPU 直读 MoE（六种格式）、LRU 读穿与整层常驻，MTP 保留。
- §0.17 在 `iq_kernels.cu` 加 `fn_gu_kernel/fn_down_kernel/fn_launch_experts`，用 `Split<TY>` 扩成 FN 六格式多列内核（**`STRATA_EXPERT_V2=2`** opt-in；`=1`保持原21/20 S26；原21/20先走S26，其余39层走新kernel）。64-token 输出逐字一致；384-token ABBA base64.07→flag62.74（−2.07%）、wait15.06→15.18 ms，**不采用**。`STRATA_EXPDEC=1` 退化至22.38 tok/s，`STRATA_EXP_MODE=2` 62.93→62.77（持平），两者排除。全GPU多列直读38.51 tok/s（base64.05；通用direct37.50；pcie1 auto51.57），仍远低于混合平衡63–65。另核实 `fetch_can()` 仅允许 `pcie_mode==2`：ADAPT_FETCH/现有RT-lite只在auto staging→slot模式生效，direct模式读完不留卡；wait-for-rings 与 pool 串行累计。下一步必须做 pinned-RAM 直读/RT 常驻 + 整层重叠（R3 机制），不再在 grouped kernel 上打磨。
- §0.18 **FN all-experts pinned-RAM resident plan + 设备侧 RT LRU 已落地（`STRATA_FN_RESIDENT=1`，opt-in，默认关，未胜）**：`verify_kernels.cu` 新增 `fn_resident_plan_kernel/fn_resident_plan`（plan 块同 `resident_plan`：slot 指针或 pinned-RAM device alias；`fn_stamp_/fn_clock_` 设备侧窗口粒度 LRU：miss 抢本层未路由的最小 stamp 槽 → `fetch_blobs` 拷入 → grouped）；`generate.cpp` 建 24576 项 alias 表（`device_alias(l,e)`）、强制 `STRATA_EXPERT_V2=2`、关 adaptive tier；`verify.cpp` 的 `fn_ok` 分支跳过 host plan/doorbell，`run()` 的 hostless 条件扩为 `ar_on() || fn_hostless`（wait/pool 0，CPU experts 0）。**64-token 与 384-token 输出逐字一致**；384 ABBA base 61.18/55.30（中位 58.24）vs flag 39.36/39.88（中位 39.62）→ **−32%**。实账：14.77 hit / 10.56 miss / 10.35 RT admitted per layer-window（group 命中 58.3% ≈ base distinct 58.0%）、2857/24576 slots、draft 4.21 ms/round、81.3 ms/round。慢因：GPU 独自做 25.3 distinct/layer 的专家计算 ≈39ms + RT 整块拷贝 ≈24ms（pinned 拷贝微基准 28.5 GB/s 已到顶）+ 固定 18ms；base 是 CPU pool 27.4ms 与 GPU ≈29ms 并行。**下一步必须让 GPU expert 成本低于 CPU pool（R3 sideways 多列复用重写 FN 六格式内核）或拷贝/计算重叠 + 命中率 >80%（Belady 上限 83.3%，LRU 稳态 68.1%）**。
- §0.19 **FN resident plan 修复（`STRATA_FN_RESIDENT=1` 内默认）**：`STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=4` 重测纠正 §0.18 归因——T4 每窗 plan **12.7** + fetch 31.6 + grouped **7.4** ms（不是 39 ms 计算）。`fn_resident_plan_kernel` victim 扫描 256 线程并行、计划拆 `pl`(hit)+`fn_plan2_`(miss) 两块，加 `fn_ev_plan_/fn_ev_copy_`、`fetch_blobs_g`；plan **12.7→1.14 ms**，T4 69.92→58.87 ms，64-token 39.09→46.68 tok/s，64-token 输出与 base 逐字一致，384 flag 输出 1718 与 §0.18 规范一致。384 ABBA：base 62.92/59.42 中位 61.17 vs flag 47.34 → **−22.6%**（block2 base 63.03 vs flag 47.37/46.63）；合并仍 −24.8%。两流 overlap（`STRATA_FN_OVERLAP=1`）反而 58.87→71.09 ms（hit grouped 被 copy kernel 拖慢 9×，grid 48/96 同）→ 默认关。模拟：LRU 56.4%、LFU .8 58.8%、static top61 61.3%、LRU+pin40 61.8%、Belady 73.2% → 策略换不来 >80%。下一步：同 kernel 内 copy-block overlap 或整层 work-claiming 常驻程序。

- §0.20 **同 kernel work-claiming copy/compute overlap**（`STRATA_FN_CLAIM=1` 在 `STRATA_FN_RESIDENT=1` 下，mix 默认开）：`fn_gu_kernel` 拆出 device `fn_gu_job`，新 `fn_gu_claim_kernel<GU>` 用 block 内 thread0 `atomicAdd(claim,1)`+shared broadcast 领 job（`j>=njobs` return，claim=end test）：`ncomp=ntiles*(*n_groups)` 个 hit gate/up tile + copy chunks（默认 512 uint4）；`STRATA_FN_CLAIM_MIX` 默认 1 用 Bresenham 把 tile 均布到 chunks 之间（=0 的顺序 compute-first 实测**无**重叠）；`fn_expert_grouped_claim` 导出 wrapper 在 iq_kernels.cu 匿名 namespace 之外，verify.cpp fn_ok 分支替换 hit grouped；新 `fn_claim_` 设备 counter。64-token 输出与 resident 版一致（315），384 输出 1718 一致。T4 58.84→56.20（chunk/grid 扫描在噪声内）。384 三臂 ABBA：base 61.43/62.20（中位 61.82）vs res 47.46/47.46 vs claim 49.05/49.16（中位 49.11）→ 对 res +3.5%、对 base −20.6%。仍未转正；下一步 slot 预算（2917→~3935）、静态热集 pin/LFU、miss gate/up per-group copy-ready。
- §0.21 **slot 预算与 claim2 负结果**：`--vram-reserve-mib` 1600→1200→1000→800→600→400 槽 2918→3107→3210→3312→3414→3487，64-token T4 56.25→54.71→53.99→53.33→52.72→52.38（300 槽 3541 但 mtp drafting 26 → VRAM 压，弃）。reserve400 同配置 384 ABBA：base 65.78 vs claim 53.10 → −19.3%（1600 时 −20.6%）；slot 预算两臂都吃到（base +6.4%）、相对只小收窄，**不写 canonical profile**。期间 19:45–19:48 GPU 慢态（mtp 26）使一轮 ABBA 作废，重做并加 mtp>10ms invalid QC。`STRATA_FN_CLAIM_READY=1` claim2（miss gate/up tile 也进 claim grid，按 hit block → miss block(cch copies + ntiles) 交替，miss tile 等 copy_done[ci]==cch，超时 alias 回退，独立 miss scratch）：修 threadfence + gate2/up2 漏传后 64-token 输出一致，但 **T4 54.59 vs claim 54.65 无净收益**（waitB +2.30、copy+combine −2.32）→ 默认关、opt-in 保留；下一步只剩整层常驻/融合或降 copy 字节。
- §0.11 原排序实测（一）：`STRATA_IQ3S_MT1=1` 在本机 AMD 是 no-op（`cpu_gather_fast` 要求 GenuineIntel）；`--mtp-q4 all` 2×4 ABBA base 中位 48.23 对 flag 49.14（+1.9%，两块同向），draft 7.64→6.18 ms/轮、接受率 0.793→0.804、槽位约同；`STRATA_HC_REQ8=1` 首块 −2.2%（槽位 +180，但接受率略降）。详细 §0.11。

## 2. 不要做 / 约束

- 不改 `E:\Strata-0225`、官方 0.1.58 二进制/profile、`E:\Strata-data`、Qwen4 q4_lite；官方 0.1.83 仅在隔离目录。
- 不默认移植旧 fork 的 RG/租约/常驻代码（未逐项验证）。
- 锁页 QC：有效轮必须有 `cudaHostRegister PORTABLE ok` 与 `large pages (2097152 B)`；出现 `cudaHostRegister of the whole arena FAILED` 的轮次作废，用新进程重试。
- 后台基准结束确认 `Get-Process strata` 无残留；`bench_readthrough.py` 每轮记录 `leftover_strata`。
- 不把 bench-fn 日志提交；它已在 `.gitignore`。

## 3. 下一步

**§0.24 之后**：Knapsack 目标 profile（目标 prompt 的 hits/bytes 密度）在 claim 臂 384 ABBA +1.49%（base 也 +2.4%，相对不缩）、r400 下持平 → 未采用，profile 存 `experiments/fn_iq3s/expert-profile-knapsack.bin`。`--expert-cache-per-layer` +0.23% 持平，不采用。下一步：micro-PR（#7841 αβ tiling/#7796 2560 展开）→ DENSE_I8（长 prefill）→ 整层常驻/融合。


**先读 §0.9（排序 v3）**：Qwen4 的 70–80→~104 台阶来自省显存/草稿瘦身、dense/HC 微内核、dense prefill int8、Knapsack 排序，不只是第三轮 RT；DFlash2 已在 0.1.83 重测（同 build −8.2%），不再优先。按 §0.9D 排序列出：

1. `STRATA_IQ3S_MT1=1` — 本机 AMD no-op（`cpu_gather_fast` 仅 Intel），已排雷；不要重复测。
2. `--mtp-q4 all` — 重启后健康态中位 +0.2%/均值 −1.0%，先前 +1.9% 作废；不采用。
3. `STRATA_HC_REQ8=1` — 健康态 −8.2%，不采用。
4. `STRATA_IQ_PREFETCH=4096` 无益；`--pool-tasks 36`、`--host-core sibling` 无稳定收益（§0.15）；`--draft-vocab en` 只对英文/code +3.8%、中文 −22.1%，仅条件候选，不可全局默认。
5. `--spec 6/8` 均已测负（§0.15）。**下一步：Knapsack 目标专属 expert profile → 槽位/预算 → adaptive overlap → micro-PR / DENSE_I8 移植 → FN 整层常驻 / H2。**
6. §0.16–0.19 已做：FN Q8 sideways（opt-in 无益）、FN 六格式多列内核（opt-in −2%）、FN all-experts pinned-RAM resident plan + 设备侧 RT LRU（`STRATA_FN_RESIDENT=1`，384 ABBA −32%）；**§0.19 修好 plan kernel（12.7→1.14 ms，−22.6% 仍负）、两流 overlap 失败（hit grouped 被 copy kernel 拖慢 9×）**。下一步：同 kernel copy-block overlap 或整层 work-claiming 常驻程序（非专家 18.1 ms 的 launch 开销）或更大 slot 预算；命中率 58.9%，纯策略上限 Belady 73.2%。
7. **§0.22 核查（整层常驻/融合之前）**：仍未做、按性价比：① **Knapsack 目标专属 expert profile**（现 `E:\Strata-0225\data\expert-profile.bin` 只是 48×512 频率排名表；Qwen4 #8213 的 hits/MiB knapsack 在 `E:\Strata-0225\terminal\tools\make_profile.py`，本分支 make_profile.py 没有；FN 层 blob 7 档 1.51–2.66 MB（1.76×）更异构；用 `--dump-routing` trace）② `--expert-cache-per-layer` 单 flag 便宜试 ③ micro-PR 挑 1 项做 FN 2560 重做（GDN 段 ~6.5 ms/窗）④ DENSE_I8（RDNA2 `E:\Strata-leap-ng\engine\src\prefill\dense_i8.cu`）只对长 prefill，低优先 ⑤ **跳过 adaptive overlap**（Windows HIP refuse；fn_ok 路径 adaptive tier 已关，只涨 base）。之后才是整层常驻/融合；静态热集 pin/LFU 仍未实现。


**已重测后不优先**：DFlash2 及其 draft-conf/spec6/selq4/block-input/fallback-none 组合（§0.9，0.1.83 同 build −8.2%）。**不适用 Qwen4 项**：k8v4（IQ3_S 持平）、DQ（未移植）、`STRATA_SIDE`、`STRATA_PF_DF`。auto 策略小样本噪声大、4 个正向开关（B6/Q80/FUSE_WAIT/FUSE_HITS）不启用、扩大质量评测集与安静环境复测仍待做；若继续做上游升级保持 `exp/fn-iq3s-upstream` 小增量。

**大页注意：** 13:32 起出现 `large pages refused ... VirtualAlloc error 1450`；已加 `pinned.cu` 512MiB 分块提交补丁恢复大页（`strata: large-page arena: committed 50295996416 B in 94 x 512 MiB pieces` + `large pages (2097152 B)`）。后续有效轮仍必须检查 `large pages (2097152 B)`；chunk 补丁是本地小补丁，未上游化。
