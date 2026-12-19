# R5.7A 停放保护与准入

基线 leap-ng 971d8d0a10337d289a6655684ccba2101c069860。正式 Terminal 由 0225 启动，server.py 1571、1615 两条协议路径发送 pin=N。resolve_prefix 重渲染消息或字符截断后的前缀，取与实际输入 ids 的公共部分，图片等不适用。请求省略标记不会遍历清空历史 pin。

generate.cpp 19656 附近按 token、图片等匹配。20055 同一固定点分叉时 pin_sibling 允许留在活跃链上改写尾巴，20424 按目标路径筛 checkpoint。21870 起 pin 至少需要 prompt-cache 3、开启 checkpoint、边界早于末 token。pin_checkpoint 按长度重标当前链，已读过而无对应 checkpoint 时不能凭空还原。root、turn、周期、message、pin 均可能改变读取边界。program/conv_cache.hpp 61 起先处理 tail，再淘汰非 root 非 pin 的 LRU，全部固定时仍有兜底。该规则仅管链内。

core/conversation_cache.hpp 229 整个 SavedConversation 只要一个 pinned checkpoint 就免于普通驱逐和 superseded 清理。take 移出时 held 仍计预算，借用则按 serial guard，20207 若受阻改用 take 再试。借用匹配到固定点另有例外（hpp 426）。put 和 put_exchanged 均可带回标记。clear（如非有限值）、移出后丢弃、链替换、服务退出可以释放。并无按客户遍历撤销所有历史标记的行为。

make_room 先检查 held + 新快照自身，再预判所有不可驱逐条目同时满足槽位和字节限制，然后清理池和备用 KV、逐个淘汰。generate.cpp 14562 的旧文案不区分两者。之后另有物理 RAM gate，按新增需求、系统可用量与默认 2560 MiB 下限再决定，evictable_bytes、oldest_evictable_bytes 与实际 victim 必须一致。Terminal 可动态注入会话字节预算，不能按独立 CLI 的 8192 MiB 上限猜。min-tokens 会过滤小任务，park-gain 和 rewind-keep 可减少重复停放，均无法限制不同长文的固定数。STRATA_CACHE_MESSAGE_BOUNDARY 增加边界，STRATA_PARK_ASYNC 管复制，SEGPOOL 在 Windows 不生效。

实验 STRATA_R57_KEEP=2 只豁免最近入队的两个含 pin 条目以及任何受 guard 的 donor。其他条目仍可正常命中，压力下按旧到新淘汰，保留 pin 元数据。不是强制始终空出两格，也不保证长 Agent 经任意多次插入仍在。0 允许全部普通淘汰，缺省和非法值维持旧保护。按队列顺序而非借用次数，满载排序最坏二次扫描，目标仅 4 槽。既有 RAM gate 和原始警告保留，TRACE=1 另记拒绝类别、guard 是否在场、保护数及 victim。guard 在场不等于唯一原因。

不引入后台遍历或手动释放。共享 KV 仍由原有 layer/segment 持有，快照 API 的 checkpoint 等待、park join、VRAM slot 的 in-flight 所有权及最后持有者等待逻辑不变。原 erase/sink 路径回收，put_exchanged 仍按 can_fit 事务发布。未验证异步强开、SSD 层、并发批处理或多 GPU，不从单客户端结果推导这些场景。

build.cmd 在本目录运行，patch.py 复制原始 generate.cpp，覆盖隔离 include 路径，复用 r52fast.ninja 编译选项。R57.patch 可对 leap-ng 做 git apply --check。初版离线样本 ID 相同触发 superseded，见 build.log。修订后见 build2.log。
