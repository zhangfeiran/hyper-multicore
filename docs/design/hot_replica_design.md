# HotReplica 设计

HotReplica 根据逻辑路由计数在 Host 或设备上规划执行配额。MegaMoE 将其物化为物理执行槽，并把副本权重搬运、token 通信与梯度归并纳入同一执行流水。公开接口与支持范围见 [HotReplica](../hot_replica.md)。

## 设计目标与整体结构

核心目标：降低最繁忙 EP rank 的计算与接收负载；将复制与梯度归回开销纳入成本决策（自动模式允许保持原属）；保持逻辑专家、源 token、概率及参数归属语义不变；以投影级就绪和分块 dW 通知实现通算重叠。当前成本模型为启发式估计，不作全形状不退化的数学保证。

| 层次 | 输入 | 输出与职责 |
| --- | --- | --- |
| 路由统计 | 各 source 有序 Top-K 路由 | EP 组逻辑计数、接收峰值与拓扑约束。 |
| Host Planner | 逻辑计数、形状、拓扑、成本与容量策略 | 不可变逻辑配额或保持原属（不持有设备资源）。 |
| 设备规划器 | 设备端逻辑计数、借入槽预算、可达性与接收百分比 | 选择 K64 切点和副本边，生成物理计数与映射。 |
| 放置物化 | 逻辑配额、实际路由 | 物理槽映射、逐 source 配额、虚拟专家 ID 与通信元数据。 |
| MegaMoE 执行 | 物理路由、原属参数、资源约束 | 准入校验、绑定 workspace 与副本 bank、完成前反向与梯度归并。 |

```mermaid
flowchart TD
    A[EP 逻辑路由统计] -->|精确路由| B[Host Planner]
    A -->|MXFP8 有界路由| K[设备规划与物理计数校验]
    K -->|通过| F
    K -->|失败| I
    B --> C{选择原属布局?}
    C -->|是| H[普通 MegaMoE]
    C -->|否| D[物化并验证物理路由]
    D --> E{资源与协议校验通过?}
    E -->|是| F[绑定副本并执行 MegaMoE]
    E -->|否| G{布局可选且原属布局满足硬约束?}
    G -->|是| H
    G -->|否| I[报告错误]
    F --> J[结果还原与梯度归并]
    H --> J
```

Host 规划的可选布局在副本缓冲或 workspace 分配超出堆预算，或训练所选 partial dW 缺少融合回传协议时，可以回到原属布局。
回退后重新验证并准备原属 workspace。强制布局遇到上述失败时直接报错。无效输入、EP 配额不一致或不支持的设备也直接报错。

## MXFP8 设备规划

A3 BF16 有界 Push 与 MXFP8 复用下述 K64 规划和容量修复。源端按逻辑专家排列一次，
收发偏移将原属前缀和借出区间定位到相同的源序。MXFP8 的载荷量化和 UDMA 前缀布局由其执行器单独启用。

有界模式复用内置规划器的配置和 EP 一致性检查。设备根据已收集的全组计数执行规划，不调用 Host 的
`plan()`。常规规划允许同一原属卡借出多个专家，每张接收卡最多借入一个。支持整段 Dispatch 的
UDMA FIFO 路径采用按来源交换和分段接收，其他布局采用连续 K64 切分。常规规划使用最后一个借入槽。
如果无法满足实际平均行数对应的本轮目标，设备在同一次调用中改用多个槽及多接收方。两者共享固定宽度的
执行图与对称缓冲区。未启用的槽不传权重或梯度，仍占预留空间。

令 H 为每卡原属专家数，S 为每卡借入槽数，ρ 为百分比除以 100，a = Sρ。自动选槽要求
`a > S+1` 且 `4Ha ≥ (H+S+1)²`。给定槽数时反推满足两式的最小整数百分比。设 C 为本轮
允许接收的行数，D = floor(C/(S+1))。多槽修复也无法满足本轮目标时，可将 C 提高到 `ceil(64(S+1)a/(a−S−1))`，
但始终受源 token 上界推得的预留硬限约束。若分母非正，沿用本轮目标。

在所有卡两两可达、满足以上两式且 `D−63 ≥ C/a` 时，可以构造满足容量的落位。
令 x 为某卡原属行数除以 C。冷卡至少能接收 S−ax 个大小不超过 D 的片段。
超限卡从最大专家迁出后缀，保留 64 行对齐前缀。若最大专家超过 D，每次至少移走 D−63 行，
直到达标或所有专家都不超过 D。后者按从大到小迁出整专家，至多需要 `ceil(H(1−1/x))` 个，
由 `ax + H/x ≥ H+S+1` 可知超限卡总需求不超过 ax−S。全组平均 x 不超过 1/ρ，故可用槽足够。
这是充分条件，受限拓扑或不满足条件的显式配置仍按可达边尝试，无法落位时在传输前报错。

修复按来源 rank 顺序切分逻辑行，同一专家发给同一接收卡的相邻片段合并。每个槽独立授权、通知权重就绪并确认
FP32 梯度读取完成。多槽时同一原属卡按接收卡和槽号顺序归并，避免并发写入同一梯度或复用同一 QP。
物化后再核对逐源行数守恒、映射区间与各目标的接收量，整个决策无需把路由计数读回 Host。

## A3 BF16 设备执行

设备从借入表和本卡累计行数生成当前调用的边表。梯度归并需要按逻辑专家分组时，组内保持 peer、slot
顺序。FP32 partial 直接按 peer、slot 排序。每条记录标明该专家的最后一个 partial，空原属专家按紧凑索引
清零 FP32 累加区。规划器保证借入和借出角色互斥，原属卡的累加区因此可以复用借入梯度区。

借入卡先对使用中的物理槽发出许可。原属卡将当前两组投影的条带写入对应映射地址，完成后再发布就绪标志。
重建对称堆时清除旧映射和序号。反向从该次前向的设备边表和当前地址构造两组梯度描述符，沿用原有分带归并和
ACK。空表的图宽和有边调用相同，无须先将边数读回 Host。重算重新走设备路由，不使用 Host 规划的缓存和投票。

## A3 BF16 放置模型与成本决策

- **逻辑与物理映射**：设 EP=P、总专家 E、每 rank 原属 L=E/P。每个逻辑专家有唯一 owner；guest 槽仅为临时物理执行位。对每个 source 与逻辑专家，分配到 owner 及 guest 槽的行数之和须等于 `C[s, e]`。槽上限、空槽零行、逐位置逻辑身份守恒与全组一致均为硬约束。
- **成本模型**：内置 BF16 planner 将计算（训练按 18·H·I、前向按 6·H·I 换算）、固定启用开销与副本传输换算为等效 GEMM 行数：

```text
delta = (candidate_peak_rows - home_peak_rows) * compute_cost + setup_cost + transfer_cost
transfer_cost = sum(max(owner_price * peak_sent, guest_price * peak_received) for each phase)
```

其中 `peak_sent`/`peak_received` 为乘以跨节点倍率后的副本边权峰值，系数来自既定 BF16 校准。自动策略先判断理想均衡能否偿付启用开销，再比较原属、单槽与多槽候选；显式 `receive_capacity_percent` 超限时优先满足硬上限，必要时触发容量修复搜索。

- **搜索与物化**：内置策略依据原属峰值与拓扑边权构造离散水填目标及均值/硬上限候选，执行前缀搜索比较全组峰值与传输开销，代价相近时依次比较物理槽宽度、边权、移动数与峰值。配额依源本地性与固定顺序逐 source 生成；Native Host（C++）与 Python 保持一致规划语义。

## A3 BF16 执行适配

- **前向通算重叠**：原属与 guest 槽进入同一物理计划，原属权重立即可用，guest 的 W13 / W2 按消费顺序分别做投影级权重就绪等待，避免全局前置屏障。Push/Pull 仅改变分发方向，不改变权重与归属合同。

```mermaid
flowchart LR
    D[Token 分发] --> H1[原属 FC1] --> HA[原属激活] --> H2[原属 FC2] --> C[结果回传]
    D --> G1[副本 FC1] --> GA[副本激活] --> G2[副本 FC2] --> C
    W1[复制 W13] --> G1
    W1 --> W2[复制 W2] --> G2
```

- **反向投影与梯度归并**：反向按 W2、W13 顺序准备权重（可复用已确认驻留或快照）。各物理槽对本槽 token 完成完整归约后按 band（输出矩阵分段，非未归约 split-K）写出 BF16 或 FP32 partial；owner 待所有 partial 就绪后以 FP32 固定顺序归并并写回参数梯度，再发 ACK 释放 guest 存储。训练态（含 checkpoint 首次无梯度前向）要求融合 dW band 协议，普通无梯度可执行 staged 预取。
- **A3 compact 反向调度**：Cube 按完整投影阶段执行。为 owner 预留梯度归并核后，按剩余 Vector 工作核数和每核可扫描深度检查队列覆盖范围。若无法覆盖全部任务，Vector 工作队列先排派发任务，避免对端等待的派发被依赖同一投影的激活或回传任务挡住。能覆盖时保留交错顺序。

## A3 BF16 资源、重算与诊断

- **资源与生命周期**：提交前独立校验接收行数、物理堆预算与梯度协议；原属与副本共享 workspace，副本 bank 支持 shared/dedicated；执行租约维护 stream 顺序、代际计数与 SHMEM 堆重建重绑（通用机制见 [MegaMoE 设计](mega_moe_design.md#状态与资源生命周期)）。
- **激活重算**：每次 checkpoint 持有独立记录，校验参数逻辑版本、有序路由与 EP 一致性；非重入须确认原布局，重入未命中可重规划。布局重放、权重复用与激活复用分层校验。
- **诊断统计（`PlacementResources.statistics`，内部维护用）**：`invocations`（进入选择）、`placement_candidates`（进入绑定校验）、`heap_rejections` / `protocol_rejections`（堆/协议拒绝）、`placements` / `*_bindings`（实际提交前向及按模式计数）、`route_replays` / `route_replay_misses`、`skipped_recomputes`。Profiler 关注权重等待、梯度归并及 ACK；Dump 差异见 [分布式采集](../diagnostics.md#分布式采集)。

## 后端实现说明与源码索引

A3 BF16 MTE Push/Pull 的 bank 以 BF16 专家记录为容量单位。BF16 partial 分配约 `2L`，FP32 partial 分配约 `3L`，两种协议的 guest 上限均为 `L`。副本 Pull 按有效行数切分 GET。A5 MXFP8 Push 在设备上选择 K64 区间，按投影预取权重，FP32 梯度回传使用独立的 UDMA helper 队列。 [依赖锁](../../hyper_multicore/_build/dependencies.lock.json)

| 职责 | 当前入口 |
| --- | --- |
| 实验接口 / Planner 合同 | [experimental](../../hyper_multicore/experimental/__init__.py)、[planner/api.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/api.py) |
| 内置策略与 Native 搜索 | [planner/hot_replica.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py)、[planner/receive.py](../../hyper_multicore/modules/mega_moe/hot_replica/planner/receive.py) |
| 物化校验与资源准入 | [placement.py](../../hyper_multicore/modules/mega_moe/hot_replica/placement.py)、[bf16/resources.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/resources.py) |
| 投影就绪与梯度回传 | [bf16/pipeline.py](../../hyper_multicore/modules/mega_moe/hot_replica/bf16/pipeline.py)、[replica_gradient_bands.h](../../hyper_multicore/ops/common/mega_moe/replica_gradient_bands.h) |
| 重算记录 | [checkpoint.py](../../hyper_multicore/modules/mega_moe/hot_replica/checkpoint.py) |
