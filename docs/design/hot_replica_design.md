# HotReplica 设计

HotReplica 将动态专家放置与具体的专家计算后端分离：规划器根据逻辑路由计数产生放置配额，MegaMoE 将配额映射为物理执行槽，并负责副本权重、token 通信与梯度归并。这样可以在不改变模型参数归属的前提下利用空闲 rank，并将复制成本纳入完整执行流水。

接入方式、公开实验接口和当前设备支持范围见 [HotReplica](../hot_replica.md)。本文描述方案、正确性合同与实现边界，不将未来后端的设想作为当前已支持能力。

## 设计目标

- 降低最繁忙 EP rank 的计算和接收负载，避免其他 rank 等待热点专家。
- 将权重复制和梯度归回的成本纳入放置决策，自动模式允许选择原属布局。
- 保持每条逻辑路由的专家身份、源 token 及概率语义不变，模型仅在原属 rank 管理参数和优化器状态。
- 通过投影级权重就绪和梯度分块完成通知，将副本新增通信纳入 MegaMoE 流水。

这里的目标是降低端到端时间；当前成本模型是启发式估计，不是全形状、全负载实际性能不退化的数学保证。

## 整体结构

| 层次 | 输入 | 输出与职责 |
| --- | --- | --- |
| 路由统计 | 各 source 的有序 Top-K 路由 | EP 组逻辑计数、接收峰值和拓扑约束。 |
| Host Planner | 逻辑计数、形状、拓扑、成本与容量策略 | 不可变的逻辑配额，或选择原属布局。 |
| 放置物化 | 逻辑配额、实际路由 | 物理槽映射、逐 source 配额、虚拟专家 ID 和通信元数据。 |
| MegaMoE 执行 | 物理路由、原属参数、资源约束 | 绑定工作区及副本资源，生成前反向执行计划、完成 token 回传与梯度归并。 |

规划器不拥有设备 tensor、权重、SHMEM 堆或执行队列。物化结果必须经执行器校验后才能绑定资源；候选布局不是已提交的执行布局。

```mermaid
flowchart TD
    A[EP 逻辑路由统计] --> B[Host Planner]
    B --> C{选择原属布局?}
    C -->|是| H[普通 MegaMoE]
    C -->|否| D[物化并验证物理路由]
    D --> E{资源与协议校验通过?}
    E -->|是| F[绑定副本并执行 MegaMoE]
    E -->|否| G{原属布局满足硬约束?}
    G -->|是| H
    G -->|否| I[报告错误]
    F --> J[结果还原与梯度归并]
    H --> J
```

上图描述候选布局的准入与允许回退的资源/协议拒绝。无效输入、EP 配额不一致或不支持的设备应报错，不属于普通回退路径。

## 放置模型与成本决策

### 逻辑专家与物理执行槽

设 EP 大小为 P，专家总数为 E，每 rank 原属专家数 L=E/P。每个逻辑专家有唯一 owner。guest 槽是在其他 rank 上临时执行某个逻辑专家的物理位置，并不是模型新增专家。

设 C[s,e] 为 source s 发往逻辑专家 e 的路由行数。规划器将其分配给该专家的 owner 槽及允许使用的 guest 槽；对每个 source 和逻辑专家，分配到所有相应物理槽的行数之和必须仍等于 C[s,e]。

`copies_by_rank` 表示副本槽到逻辑专家的映射，`dispatch_counts` 表示各 source 对每个物理槽的行数配额。槽数限制、空槽零行、逻辑专家守恒与全组一致性是硬约束。物化后还须验证逐位置 Top-K 的逻辑身份及物理槽直方图，而不仅是全局计数。

### 成本模型

原属布局的预测成本为比较基线。当前 BF16 内置 planner 将计算、固定启用开销和副本传输成本换算为等效 GEMM 行数。在保持模型数学计算不变的前提下，其候选相对基线的增量评分为：

```text
delta = (candidate_peak_rows - home_peak_rows) * compute_cost
        + setup_cost
        + transfer_cost

transfer_cost = sum(max(owner_price * peak_sent,
                        guest_price * peak_received)
                    for each serial transfer phase)
```

其中 `peak_sent`、`peak_received` 是考虑跨节点倍率后的副本边权峰值，不是原始 token 字节数。训练与普通无梯度执行使用不同传输阶段的价格。成本系数来源于既有 BF16 校准，随形状、核数和引擎换算，不能直接解释为普适硬件带宽或精确执行时延。

自动策略首先判断理想均衡节省的计算是否足以偿付启用开销，再对候选布局评分。它比较原属、单槽和多槽布局，在候选评分没有优于原属布局时保持原属执行。单步实际耗时还会受通信拥塞、kernel 流水、首次分配、Host 规划等影响。

显式 `receive_capacity_percent` 是接收行数硬限制。当原属峰值超过限制时，必须优先寻找可行布局，必要时采用额外的容量修复搜索。此时不能以负净收益作为放弃硬限制的理由。搜索可能报告找不到方案，区别于已证明不存在方案。

### 搜索与物化

内置策略以原属负载峰值和均衡目标为依据，结合均值上限前缀搜索与面向初始超载 owner 的增量水注平衡，比较候选布局的全组峰值和传输开销。自动模式在适用时同时评估单槽与多槽预算。代价相近时再根据物理槽宽度、传输边权及移动数等确定候选。已知跨节点边乘以 `cross_node_cost`。

配额最终依逐 source 规则生成，结合源本地性与固定顺序，不改变逻辑专家身份。执行器验证配置、配额和物化后的路由；全组须就最终布局达成一致。Native Host 实现加速内置搜索，Python 路径保留相应规划语义。具体启用条件和实现入口见文末源码索引。

## MegaMoE 执行适配

### 前向：原属专家与副本专家的通算重叠

副本布局确定后，执行器将原属专家和 guest 槽组织到同一物理执行计划。原属权重可直接使用；副本投影权重按前向消费顺序准备。每个 guest 的 FC1（W13）和 FC2（W2）分别具有权重就绪条件，而不是统一等待整个专家复制完成。

```mermaid
flowchart LR
    D[Token 分发] --> H1[原属 FC1]
    H1 --> HA[原属激活]
    HA --> H2[原属 FC2]
    D --> G1[副本 FC1]
    W1[复制 W13] --> G1
    W1 --> W2[复制 W2]
    G1 --> GA[副本激活]
    GA --> G2[副本 FC2]
    W2 --> G2
    H2 --> C[结果回传]
    G2 --> C
```

图中节点代表依赖关系，而非独立核或必然同时执行的操作；原属与副本数学任务竞争相同 Cube 等资源。设计的价值在于不为所有权重建立全局前置屏障，让原属计算与副本权重传输、token 分发交错推进，并在相应投影就绪时安排副本任务。Push/Pull 只改变 token 分发方向，不改变上述权重及参数归属合同。

### 反向：投影准备与梯度归并

反向按照 W2、W13 的消费顺序准备权重，必要时复用已经确认的驻留或快照状态。激活梯度按原路由回传；权重梯度在各物理槽基于本槽实际 token 完成归约后返回 owner。

训练态使用分投影权重就绪和融合 dW band 回传。所谓 band 是权重梯度输出矩阵的一段；每段发布前，其元素的本地 token 归约必须完整，不是将 token 维 split-K 后直接发送未完成的梯度。

owner 在所有对应 partial 就绪后按固定顺序以 FP32 归并，再转换为原属参数梯度 dtype。完成写回后发送 ACK，保证 guest 的 partial 存储不会在远端消费完成之前被复用。

`partial_weight_grad_dtype` 决定拆分专家的本地 GMM 写出精度，不由副本槽数自动切换。BF16 partial 节省存储，FP32 partial 保留归并前的中间精度。不同 token 分片的浮点加法顺序可能不同，不保证与无副本路径逐位一致。普通无梯度执行允许使用 staged 权重预取；已接入 checkpoint 的首次无梯度前向按训练协议处理。

## 资源与生命周期

资源准入在执行提交之前完成，并独立检查接收行数、物理堆字节预算及所选梯度协议。原属与副本路径共享物理 workspace；副本权重及 partial dW 使用独立的受管缓冲区。兼容串行层可以复用同一 bank，也可由执行资源组选择独占 bank。

若副本布局无法满足资源/协议要求，只有原属布局同时满足行数和资源约束时才允许回退。执行计划缓存不等于权重内容缓存；训练参数更新、重算或另一个层执行后，必须根据当前绑定和完成状态决定是否需要重新准备权重。

执行租约需要保证本地 stream 顺序及远端通信完成。跨 stream 复用要等待相应完成事件；跨调用的 ready/ACK 代际不能被本次任务依赖计数的重置破坏。SHMEM 堆重建需要重绑有序的对称分配及同步状态。相关通用生命周期见 [MegaMoE 设计](mega_moe_design.md#状态与资源生命周期)。

### 激活重算与布局一致性

每次 checkpoint 调用持有独立重放记录，保存原始布局、有序路由身份及计数信息。重算验证参数逻辑版本、路由输入及 EP 全组一致性。非重入 backward 使用原前向的 plan 和绑定，必须确认原始布局；重入模式允许在合法输入的布局未命中时重新规划。

布局重放、权重复用、激活复用是三个不同层次：命中布局并不自动证明权重或激活有效。权重及激活复用须满足各自的版本、输入、执行模式和预算校验。当前跳过重算的激活复用仅在支持的概率前乘等条件下启用。

## 诊断与验证

内部 `PlacementResources.statistics` 用于区分规划候选与实际执行。下表不是新增稳定公共查询接口。

| 字段 | 含义 |
| --- | --- |
| `invocations` | 进入该放置资源选择流程的次数。 |
| `placement_candidates` | 已物化且进入绑定检查的候选次数，并非搜索枚举过的所有候选。 |
| `heap_rejections` | 副本 bank 申请因堆容量被拒绝的次数。 |
| `protocol_rejections` | 训练候选无法使用所需融合梯度协议而被拒绝的次数。 |
| `placements` | 实际提交的活跃副本前向次数。 |
| `*_bindings` | 按实际执行模式统计的活跃副本前向提交次数。 |
| `route_replays`, `route_replay_misses` | 布局重放命中和未命中的内部计数。 |
| `skipped_recomputes` | 命中激活复用且跳过重算前向的次数。 |

候选、拒绝和提交的计数不可混用，也不能将 `placements` 当成设备已完成的次数。Profiler 中关注各投影权重等待、梯度归并及 ACK；普通路径与活跃副本 Tensor Dump 的差异见 [分布式采集](../diagnostics.md#分布式采集)。

验证包括逐 source 守恒、全组配置一致、槽数和硬容量边界、空输入、Push/Pull、EIO/EOI、梯度精度、重入及非重入重算、串行资源共享及跨 stream 等。性能验证必须包含 planner 选择原属布局的开销，以及活跃副本的完整前反向，并区分稳态和首次扩容。

## 后端实现说明（维护者）

当前交付为 A3 BF16 MTE Push/Pull，不包含 A5、MXFP8、UDMA 或 FX 副本执行。通用规划接口不等于其他后端已具备副本执行能力。

具体实现中的 bank 使用 BF16 专家权重记录作为容量单位。令 L 为每 rank 原属专家数，当前 BF16 partial 协议分配 2L 记录；FP32 partial 协议使用 3L 记录量级，为更高精度的 partial 保留空间，必要时额外补齐对齐。两种协议的物理 guest 上限仍均为 L，不是 2L 或 3L 个副本。具体 stride、地址、对齐及同步槽由后端确定，不构成用户配置合同。

副本 Pull 由执行 rank 按实际有效行数切分每个 peer 和专家的 GET。空分片也发布本地完成事件。
在当前 A3 实现中，连续 token 分片达到 4 MiB 时，MTE GET 使用 32 KiB 的传输分块。
训练融合路径使用与构建制品配套的 dW band 就绪适配。相关上游版本见 [依赖锁](../../hyper_multicore/_build/dependencies.lock.json)。

### 源码索引

| 职责 | 当前入口 |
| --- | --- |
| 实验接口 | [experimental](../../hyper_multicore/experimental/__init__.py) |
| Planner 输入、配额接口 | [planner/api.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/api.py) |
| 内置策略 | [planner/hot_replica.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py)、[planner/receive.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/receive.py) |
| 物化与校验 | [placement.py](../../hyper_multicore/modules/mega_moe/hot_replica/placement.py) |
| 资源准入及统计 | [bf16/resources.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/resources.py) |
| 投影就绪及梯度回传 | [bf16/pipeline.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py)、[replica_gradient_bands.h](../../hyper_multicore/ops/common/mega_moe/replica_gradient_bands.h) |
| 重算记录 | [checkpoint.py](../../hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py) |
