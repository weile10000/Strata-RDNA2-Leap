# R5.8 P0 上游核查

只读上游 v0.2.33 和 v0.2.34（CMake 工程版本 0.1.83、0.1.84），在本目录 upstream.git 裸库中固定标签。compare.py 对比已固定的标签和本地 971d8d0a1，diff0 为本地到 84，diff1 为 83 到 84，归一换行。详见 compare.txt，原始讨论见 https://github.com/Niko1221/Strata/issues/9547 。

* 上游两版没有本地 rdna_prog2.cuh。rdna_mmvq.cu、conversation_state.cpp、conversation_cache.hpp 在这两个标签间逐行相同。本地 whole-layer、DFlash2 和 NG=60 路径有定制，不直接覆盖。对比范围为上述模块及 generate.cpp、verify.cpp、prefill.cpp，非完整仓库审计。
* 0.1.84 的 STRATA_REPEATABLE=1 见 engine/include/strata/core/repeatable_mode.hpp、generate.cpp 4044/4222/5532。它默认 --pcie-frac 0（非驻留专家走 CPU），同时给 STRATA_PREFILL_CPU_SHARE、STRATA_SPEC_FIXED、STRATA_ADAPT_OVERLAP 默认值 0/1/0，保留自适应换入。当前本地源码没有解析此开关，generate.cpp 13682 的 RR=2 要求整个专家区锁页并让 GPU 直接处理未命中，不经过 CPU 分流。单拷环境变量不能实现同样语义。切掉整个 resident 路径将引入额外变量，因此未移植。
* verify.cpp 的长位置 QSA 修复限定在 tree_rec_ 的树形验证窗口。此处采集的首步为 T=1 线性路径，不应用该补丁。上游的 Q4S 分组边界解释也不能直接套用本地 native GGUF。当地 prefill.cpp 6432、7075、8865 确实有 STRATA_PREFILL_GROUP_GATHER 开关；7078 还要求 stream_all、native 以及 MMQ 或 i8 条件。运行结果另见 R58.md。
* 结论限于检查过的路径。没有找到已验证适合本地 RDNA2 的直接替换修复。
