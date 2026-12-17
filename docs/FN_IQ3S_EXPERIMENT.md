# Qwen3.8-Flash-Next IQ3_S × RDNA2 Leap 实验记录

分支：`exp/fn-iq3s-leap`（基线 `rx6800xt-leap-r3-final` / `3f2929b`）。
目标：先验证最小核心“IQ3_S 专用常驻 MoE / `lp2` + `RR=2` + `RT=1` + MTP”，再按剖析结果追加优化；生产 `E:\Strata-0225`、官方 `0.1.58`、`E:\Strata-data` 保持不写。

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

## 1. 下一步

见 [评估报告]（工作区）与 `docs/RDNA2_LEAP_RX6800XT_REPORT.md`。核心实现围绕 IQ3_S 七种专家组合与 MTP，DFlash2 不前置。
