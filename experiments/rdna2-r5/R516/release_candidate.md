# R5.16 正式候选规范、部署步骤与完整回退方案

2026-12-21。本文件为第五轮 RDNA2 深度优化（`exp/rdna2-r5`）的**正式候选交付规范与回退手册**。截至本提交，**尚未执行正式部署替换**，原正式部署目录、模型数据、`master` 分支及 Windows TDR 设置均保持未动。

## 1. 正式候选来源与校验信息

- **源码基线**：`fc106643c`（已在第四轮 `971d8d0a1` 上集成 `R5.7` 有界会话保护与 `R5.9` Down 代领依赖修复）。
- **统一候选补丁**：[R513/r513.patch](../R513/r513.patch)（可在干净 `fc106643c` 索引上一次性无冲突应用，通过 [verify.py](../verify.py) 39 项补丁校验）。
- **包含的 5 项无诊断改动**：
  1. `R512B/plan.patch`（`rdna_prog2.cuh`）：计划阶段生成确定性 Down 专家顺序，消除 RT 缓存搬运引起的累加顺序变化。
  2. `R512G/token.patch`（`rdna_prog2.cuh`）：Down 内核按各 token 原始路由槽序 0–7 归约，消除窗内跨行顺序耦合。
  3. `R512H/fast_serial.patch`（`rdna_prog2.cuh`）：统一逐 token FP32 GDN 递推、仅重放已接受前缀，并做 RDNA2 零精度损失微架构优化（消除重复 `s[j]*decay` 乘法、LDS 广播改 `readlane` 复播、屏障由 `2T+1` 降至 `T+2`）。
  4. `R512D/local.patch`（`generate.cpp`）：可选 `STRATA_R512D_LOCAL=1`（默认关闭），为温度 0 非 batch DF2 生成请求提供独立 `DraftPolicy`。
  5. `R512C/guard.patch`（`verify.cpp`）：`STRATA_RR=2` 常驻 QSA 页不足 4128 页时明确报错快速失败，避免无 CPU doorbell 停滞。
- **二进制产物核验（本机只读核对）**：
  - 现网正式引擎：大小 `36,308,480` 字节，SHA256 `6f2f33cb211976a8bce1d5b68bf01374e28f9b55b7a1e8fdc14ac1ff210f7a23`
  - 隔离构建候选 `r513.exe`：大小 `36,280,320` 字节，SHA256 `341edaf64275e827b2b59abd4216ebf6c626104449ed6de6b8cc23d4fd6330ad`

## 2. 完整实机证据链汇总

|验证阶段|核心指标与结论|详细报告|
|---|---|---|
|R5.12G-2 全宽度轨迹|T1–T8 全窗口 3,432 对位置、852,234,240 对 FP32 logits 逐位一致（差异 0）|[serial.md](../R512G/serial.md)|
|R5.12H 性能与逐位等价|固定续写 ABCCBA `171.90` vs `175.42 tok/s`（-2.01%，含 +114 RT 搬运）；跨冷启 `auto` 槽（4570 vs 4529）18,624,000 对首步 logits 逐位一致；SHJ 7/7 恢复正确 `8`|[fast_serial.md](../R512H/fast_serial.md)|
|R5.13 保护核验|`--kv-resident 16384` + `STRATA_RR=2` 明确报错安全退出（RC=1），无停滞|[r513.md](../R513/r513.md)|
|R5.14 240 题独立回归|480 条无采集 `auto` 请求、0 截断；抽取正确率 **199/240 (82.92%)** vs 基线 196/240；JSON 40/40、工具调用 20/20、总墙时 95.25s vs 95.76s|[r514.md](../R514/r514.md)|
|R5.15 全栈长稳验收|4 组 256 条请求；3 组 `r513`（4510/4544/4558 槽，含回退模式）61/61 温度 0 请求 0 差异；120K/165K 停放复用正常；热流式 TTFT 86.0–87.9ms；零泄漏/Watchdog/HIP 错误|[r515.md](../R515/r515.md)|

### 已知边界（部署前须知）
- 仅在 RX 6800 XT（`gfx1030`）单卡、Qwen4-35B-A3B UD-Q4_K_M + Q8_0 PLE + DFlash2 Q4_0 + int8 KV 262144/32768 + NG=60 + 1536 MiB 预留 + WDDM Watchdog 环境下完成实机验证，未覆盖多卡分摊或 `--kv-resident < 16512`。
- 固定续写纯解算速度存在约 **-2.0%**（约 +0.35 ms/轮）的确定性代价；端到端 HTTP 墙时与热缓存流式 TTFT 未见退化（R5.14/R5.15 均略优于基线）。
- Windows 下 `STRATA_RR=2` 冷启动偶发 HIP 固定区地址别名冲突（`needs every expert in one pinned arena`），属系统内存布局瞬态，重启服务即可恢复，与本候选无关。

## 3. 推荐配置与可选开关

保持现有正式基础参数不变：
- `--expert-cache auto`、`--kv int8`、`--max-context 262144`、`--kv-resident 32768`、`--vram-reserve-mib 1536`、`--spec 6`、HTTP `--draft-conf 0.35`、`NG=60`、`STRATA_DF2_ALLOW_HIP=1`、`STRATA_RT=1`、`STRATA_RR=2`、保留 WDDM Watchdog。

可选新增环境变量（默认均关闭，可独立开启或关闭）：
- `STRATA_R57_KEEP=2`：开启有界停放会话保护，防止固定前缀占满停放槽。
- `STRATA_R512D_LOCAL=1`：开启温度 0 非 batch DFlash2 请求级独立 `DraftPolicy`。

## 4. 非破坏式灰度部署步骤（需用户明确授权后执行）

1. **只读备份现网文件**：
   - 将当前正式配置文件与正式引擎 EXE 复制为带日期后缀的备份（如 `.bak-20261221`），并核对备份 SHA256 为 `6f2f33cb211976a8bce1d5b68bf01374e28f9b55b7a1e8fdc14ac1ff210f7a23`。
2. **并存灰度切换（推荐，零破坏）**：
   - 将 `r513.exe`（核对 SHA256 `341edaf6...`）复制为独立文件名（如 `strata-r516-rc.exe`），不覆盖原 `strata.exe`。
   - 新建独立 RC 配置文件（基于现网配置仅替换 `exe` 字段并按需添加 `STRATA_R57_KEEP=2`、`STRATA_R512D_LOCAL=1`），使用新配置启动服务。
3. **上线冒烟验收**：
   - 运行本目录 `python -X utf8 smoke_check.py --port <端口> --log <日志路径>`，确认 `/v1/models`、算术、流式 TTFT、工具调用均通过且日志零 `bad` / `watchdog` / `hipError` / `non-finite`。

## 5. 三级快速回退方案

- **一级回退（运行时开关，无需换二进制）**：从配置中移除 `STRATA_R512D_LOCAL` 和/或 `STRATA_R57_KEEP` 并重启服务。已在 R5.15 `3-fb` 实机验证正常。
- **二级回退（配置文件切回原引擎，<10 秒）**：将服务启动配置切回原正式配置文件（指向原 `strata.exe`，SHA256 `6f2f33cb...`）并重启服务；可删除并存的 `strata-r516-rc.exe`。
- **三级回退（源码级纯净重编）**：在仓库检出 `fc106643c`（不含 `r513.patch`）或第四轮基线 `971d8d0a1` 重新编译即可完全回到历史引擎。
