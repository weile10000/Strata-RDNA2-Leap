# 第五轮 RDNA2 研究交接

更新至 2026-12-21，分支 `exp/rdna2-r5`。当前为研究候选，未部署。默认分支 master 仍保留第三轮历史。第四轮参见 [NG 自适应报告](../../docs/RDNA2_NG_ADAPTIVE_REPORT.md)，正式引擎已包含 NG=60，勿重复移植。

## 新会话先读

1. 先核对 `git status -sb` 和 `git log -5 --oneline`。本机新工作树为 `E:\Strata\leap-r5`，远端名 github。历史第四轮工作树 `E:\Strata\leap-ng` 保持在 971d8d0a1。部署在 0225，模型在独立数据目录。新分支没有替换运行文件。
2. 源码仅加入 03354c4f9 的可选会话保护上限及 fc106643c 的 Down 代领依赖检查。未设置 STRATA_R57_KEEP 时保持原保护策略。精确前缀需要客户端显式标记。没有默认打开新的采样、窗口、预算或 GDN 策略。
3. 优先读 [R5.9](R59/R59.md)、[R5.10](R510/R510.md)、[逐项复核](R510/audit.txt) 和 [阶段开关记录](R510/phasecheck.txt)。原始报告中的脚本名、日期和相对路径指本机历史实验目录，部分资料仅保存在本机。R5.8 关于 0/4 的 shared 结论以 R5.9 修正为准。8192 指激活切片，见 R5.10。
4. 最新进展见 [R5.16 正式候选规范与回退手册](R516/release_candidate.md)，验收见 [R5.15 全栈 A/B 与长稳验收](R515/r515.md)、[R5.14 240 题独立质量回归](R514/r514.md)与 [R5.13 综合集成候选](R513/r513.md)。前序见 [R5.12H RDNA2 零精度损失优化与真实 auto 全栈验证](R512H/fast_serial.md)、[R5.12G 逐 token Down](R512G/token.md)、[统一 FP32 递推全轨迹验证](R512G/serial.md)与[无诊断性能与 72 题独立回归](R512G/eval.md)，以及 [R5.12F 同窗重建](R512F/fold.md)、[行内归约交叉实验](R512F/rank.md)、[宽度与双进程质量回归及交接](R512F/width.md)（F-1/F-2 仅供诊断）。更早见 [R5.12E 多层干预](R512E/multi.md)、[auto 会话](R512E/auto.md)与[精度候选及交接](R512E/precision.md)，以及 R5.12D 的[单步数值分解](R512D/shadow.md)、[GPU 干预](R512D/point.md)和[温度 0 请求级策略候选](R512D/local.md)。诊断版不得用于部署。
5. R5.12C 的[固定槽逐位验证](R512C/fixed.md)、[策略与 GDN](R512C/state.md)、[KV 驻留停滞与保护候选](R512C/KV.md)。不要在无保护 RR=2 路径上重跑 16384。
6. 前序见 [R5.12B 计划阶段固定 Down、auto 长前缀和速度复核](R512B/R512B.md)。[R5.12A](R512A/R512A.md) 保留窗口交叉回放依据。R512/order.patch 和 R512B/plan.patch 是互斥候选。
7. 继续前读 [R5.11](R511/R511.md) 及 [R5.12](R512/R512.md)。短读 GDN 候选只保留为补丁，未改变引擎默认行为。

## 证据和边界

| 阶段 | 结果与决策 |
| --- | --- |
| [R5.1](R5.1.md) · [R5.2](R52/R52.md) · [R5.3](R53/R53.md) | 保留 1536 MiB、auto、LRU 和原验证策略。后续[五档预算复测](R57/budget.md)中 512 MiB 的完整 HTTP 耗时只减少约 0.68%。 |
| [R5.4](R54/R54.md) · [R5.5](R55/R55.md) · [R5.6](R56/R56.md) | [精确前缀辅助函数](R54/prefix.py)在受控 60K 换题中约 4.92→0.183 秒。收益依赖命中。保留原 Gate/Up。 |
| [R5.7](R57/R57.md) | [有界保护](R57/bounded.md) KEEP=2 在饱和样本中拒绝 12→0。另见[缓存设计](R57/architecture.md)和[质量回归](R57/quality.md)。 |
| [R5.8](R58/R58.md) | [上游核查](R58/upstream.md)。关闭 GROUP_GATHER 未修复。非思考采样结果混合，思考对照未完成。 |
| [R5.9](R59/R59.md) | 代领普通 Down 时 OPEN 可跳过 GU 等待。增加接手前检查。[诊断](R59/audit.txt)由 584/51200 个提前 wave 变为 0/102400。固定续写均值相近，HTTP 单轮有差异。 |
| [R5.10](R510/R510.md) | 同一 SHJ 样本，短读第二窗 3 个 token 改读 FP32 GDN 基态即可让 5 变成 8。8 的领先仅 0.099588。仅改生成无效。仍有窗口宽度敏感性，不能外推为通用修复。 |

## 离线检查和隔离复现

从本目录运行 `python -X utf8 verify.py`，需要有完整基线历史。它使用临时 Git 索引独立检查 39 个补丁（R511、R512、R512B、R512C、R512D、R512E、R512F、R512G、R512H 和 R513 基于 fc106643c，R512F/width.patch 须先应用 E-3 的三项组合，其余基于第四轮），并比对已集成的两项源文件改动。不要把历史补丁直接叠加到当前分支。R52、R53、R55 为已搁置的实验。

R510 的 A 至 E 各自从 971d8d0a1 配合 R57/R57.patch 构建。每个 full 补丁已包含 R59 修正。以下命令从仓库根目录在独立工作树准备 E 的源码。

~~~powershell
git worktree add --detach ../r510e-lab 971d8d0a1
git -C ../r510e-lab apply "$PWD/experiments/rdna2-r5/R57/R57.patch" "$PWD/experiments/rdna2-r5/R510/r510e-full.patch"
~~~

按第四轮 Windows HIP 工具链单独编译，诊断版只能用于匹配的 Qwen4 模型与硬件。A 对比路径，B 分段与投影，C 读取 FP32 基态，D 仅改变首层投影，E 按阶段切换 GDN。不要将诊断版用于生产。每版独立启动服务。

R510/replay.ps1 是从本机脚本抽取的便携入口。需要 Windows、Python、psutil、已有模型和配套 Terminal。指定环境变量 R5_PROFILE（原始 auto 配置文件）、R5_PYTHON（Terminal Python）、R5_CLI（strata.py）、R5_BUILD（含 r510e.exe 等独立产物与依赖的目录），在无其它游戏或模型进程时执行 `./R510/replay.ps1 e`。启动前核对 GPU、RAM、实参和 Watchdog。脚本会生成本机配置、日志和张量文件，禁止上传。可通过 fixture.py 从 Git 旧版源码重建请求，避免使用已经改过的内核文本。

分析脚本依赖 NumPy 和相应本地数据，部分沿用原实验时间戳。新跑结果需同步调整目录映射。本机原始工作区为 F 盘的“本地大模型优化-GPT”，隔离构建为 F 盘 strata-r5-lp-build。私有配置、请求响应、模型权重、张量、构建产物和历史上游裸库均未收入本分支。继续工作时按阶段提交代码、验证记录与当前边界，推送至专用研究分支。
