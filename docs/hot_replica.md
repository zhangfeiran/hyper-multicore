# HotReplica

HotReplica（热点专家副本）是一种运行时专家放置机制。它根据本次 MoE 路由产生的负载，在具有空余计算资源的 EP rank 上临时复制热点专家的权重，将该专家的部分 token 行交给副本计算，从而降低最繁忙 rank 的执行时间。

它不改变模型的逻辑专家、Top-K 路由语义或参数归属。专家参数、优化器状态和模型 checkpoint 仍由原属 rank 的模型管理，副本只用于本次执行。训练时，副本产生的权重梯度归回原属专家。

算法及执行协议见 [HotReplica 设计](design/hot_replica_design.md)。MegaMoE 的基本接口见 [MegaMoE](mega_moe.md)。

## 快速开始

在已有的多 rank BF16 MegaMoE 模型中，通过实验性调优配置启用 HotReplica。下例仅展示已有 `MegaMoeExperts` 的构造方式，假定 EP 组及模型参数已按 MegaMoE 的要求初始化。

```python
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

experts = MegaMoeExperts(
    hidden_size=512,
    intermediate_size=128,
    num_experts=4,
    top_k=2,
    ep_group=ep_group,
    tuning_options=MegaMoeTuningOptions(
        dispatch_mode="push",
        expert_placement=HotReplicaPlanner(),
    ),
)
```

调用 `forward` 时继续传入原属专家权重，不需要在模型侧创建副本参数。将 `dispatch_mode` 设为 `"pull"` 可以选择 Pull 分发，放置策略的含义不变。省略 `expert_placement` 则始终使用原属专家路由。

默认自动模式按成本模型决定是否启用副本；启用 planner 不代表每次调用都会使用副本。

## 支持范围

| 特性 | A2 | A3 | A5 |
| --- | --- | --- | --- |
| BF16 HotReplica · Push / MTE | 不支持 | 支持 | 不支持 |
| BF16 HotReplica · Pull / MTE | 不支持 | 支持，需支持实际行数 GET 的制品 | 不支持 |
| EIO / EOI 权重布局 | — | 支持 | — |
| BF16 / FP32 partial dW | — | 支持，需对应融合协议 | — |
| MXFP8 HotReplica | 不支持 | 不支持 | 不支持 |
| UDMA HotReplica | 不支持 | 不支持 | 不支持 |
| `forward_fx` | 不支持 | 不支持 | 不支持 |

表中仅描述 HotReplica，不代表普通 MegaMoE 的支持范围。EP 组必须显式提供且至少包含两个 rank，各 rank 对应层使用一致的有效配置。设备、形状、调度策略及构建制品还须满足执行器校验；例如活跃训练副本不允许使用只有 staged 权重预取、没有所选精度融合梯度回传的路径。设备校验使用芯片标识 `ascend910_93`。

## 接口说明

`HotReplicaPlanner`、`BasePlanner`、`PlacementRequest`、`ExpertPlacement` 以及 `MegaMoeTuningOptions` 从 `hyper_multicore.experimental` 导入；这些接口为实验接口，后续版本可能调整。

### HotReplicaPlanner

```python
HotReplicaPlanner(
    *,
    replica_slots_per_rank=None,
    receive_capacity_percent="auto",
    cross_node_cost=None,
)
```

| 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `replica_slots_per_rank` | `None` | 每个 rank 最多可接纳的副本专家槽数。默认等于该 rank 的原属专家数 L；显式值为 1 至 L 的整数。它是槽数上限，不是每次实际使用的副本数量。 |
| `receive_capacity_percent` | `"auto"` | 自动比较原属布局和副本布局的估计成本；`None` 等同 `"auto"`。传入不小于 100 的整数时，将其作为本次每 rank 接收 token 行数相对 EP 平均值的硬上限，向上取整。 |
| `cross_node_cost` | `None` | 跨节点副本传输的相对成本倍率，`None` 等同 1.0。显式值须为有限正数；例如 2.0 会提高已知跨节点边的估计成本，不是带宽限制。 |

若本次全组实际路由行数为 T、EP 大小为 P，显式百分比 p 对应的接收行数硬上限为 `ceil(T * p / (100 * P))`。Top-K 展开后的各条路由分别计数，不是原始 token 数。该硬上限与 SHMEM 字节上限是两种不同约束。

例如：

```python
planner = HotReplicaPlanner(
    replica_slots_per_rank=2,
    receive_capacity_percent=125,
    cross_node_cost=2.0,
)
```

当 EP=4、总路由行数为 8000 时，125 对应每 rank 最多 2500 行。若原属布局超过此上限，执行器必须找到并执行满足限制的布局；找不到可执行布局时会报错。不要把显式百分比当作纯性能建议：满足容量上限可能需要接受预测性能收益不为正的副本方案。

### 与 MegaMoE 配置的关系

| 配置 | 含义 |
| --- | --- |
| `MegaMoeTuningOptions.expert_placement` | `None`（默认）关闭专家放置，或传入 `HotReplicaPlanner` / 自定义 `BasePlanner`。 |
| `MegaMoeTuningOptions.replica_bank` | `"shared"`（默认）串行借用兼容的副本缓冲区；`"dedicated"` 为执行资源组使用独占缓冲区，须同时设置 planner。 |
| `MegaMoeTuningOptions.dispatch_mode` | `"push"` 或 `"pull"`，分别由源端写入或目标端读取分发数据；结果合并均使用 PUT。 |
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | `None` / `"native"` 使用 BF16 partial；`"float32"` 使用 FP32 partial。具体配置适用于所有被拆分专家，不因放置变化而自动切换。 |

普通 MegaMoE 的其他数值和调度选项仍按 [MegaMoE 接口](mega_moe.md#接口说明) 使用。融合副本 step 使用逐专家数学任务，不使用同阶段专家批处理，以保留各专家和各投影的独立就绪依赖。

### 自定义放置策略

继承 `BasePlanner` 并实现 `plan(request)`。具有决策参数的策略还应覆写 `configuration_key()`，返回用于 EP 组配置一致性检查的稳定字符串，不包含 rank 局部或可变执行状态。所有 EP rank 对同一次请求应返回相同的逻辑配额，或全部返回 `None` 以沿用原属布局。

`PlacementRequest` 为只读 Host 数据，不包含设备权重或待复制 token 张量。

| 字段 | 说明 |
| --- | --- |
| `counts_by_source` | P 行、E 列的整数矩阵；第 s 行、第 e 列为 source s 路由到全局逻辑专家 e 的行数。 |
| `maximum_received` | 原属布局下各 rank 的最大接收行数。 |
| `total_rows` | 本次全组实际路由行数。 |
| `rank` | 当前 rank 在有序 EP 组内的索引。 |
| `hidden_size`, `intermediate_size`, `cube_cores` | 专家计算形状与可用 Cube 核数量，用于成本估计。 |
| `training`, `checkpointing` | 是否需要训练执行协议，以及是否处于已接入的 checkpoint 上下文；checkpoint 首次无梯度前向也按训练合同处理。 |
| `ordinary_receive_capacity` | 已提交的普通 Push workspace 接收行数；未提交或非 Push 路径为 `None`。不是自动规划必须服从的硬上限。 |
| `apply_probs_before_fc2` | 路由概率是否在 FC2 前应用。 |
| `rank_nodes` | EP rank 对应的节点标签；空 tuple 表示未提供拓扑。 |
| `dispatch_mode`, `transport_engine` | 本次执行的分发方式和通信引擎。 |

返回的 `ExpertPlacement` 只描述逻辑配额：

| 字段 | 说明 |
| --- | --- |
| `copies_by_rank` | P 行、G 列的副本槽映射。值为全局逻辑专家 ID；`-1` 表示空槽。每行宽度 G 一致。 |
| `dispatch_counts` | P 行，每行长度为 `P * (L + G)`。每行对应一个 source，按目的 rank 排列各 rank 的 L 个原属槽和 G 个副本槽的接收配额。空槽配额须为零。 |

假设 EP=2，E=4，每 rank 有两个原属专家，两个 source 分别将 6 行发给专家 0、1 行发给专家 2。可以在 rank 1 放置专家 0 的副本，将接收负载由 12:2 调整为 7:7：

```python
from hyper_multicore.experimental import ExpertPlacement

placement = ExpertPlacement(
    copies_by_rank=((-1,), (0,)),
    dispatch_counts=(
        (3, 0, 0, 1, 0, 3),
        (4, 0, 0, 1, 0, 2),
    ),
)
```

这是说明字段语义的示例，不是内置 planner 必然选择的结果。执行器负责验证逐 source 逻辑专家行数守恒、物理槽映射以及 EP 全组一致性，并生成实际 token 到物理专家槽的映射。自定义 planner 不分配权重或 workspace，也不负责设备通信。

## 训练与资源管理

### 梯度精度与参数归属

副本产生的梯度归回原属 rank。拆分后的每个执行位置先完成本地 token 归约，再按配置写出 BF16 或 FP32 partial，由原属 rank 以 FP32 按固定顺序归并，最终转换为参数梯度 dtype。两种 partial 配置均可在满足资源和协议约束时支持每 rank 最多 L 个副本。

FP32 partial 可避免归并前的 BF16 舍入，但会增加副本梯度缓冲区开销。不同 token 分片、不同 partial 精度与普通路径不承诺逐位一致。模型无需为副本创建优化器参数或保存额外权重 checkpoint。

### 内存与回退

普通路径与副本路径共用物理 workspace。兼容的串行层在首次 forward 前按 [MegaMoE 资源共享与关闭](mega_moe.md#资源共享与关闭) 的方式共享执行资源；副本缓冲区的 shared / dedicated 策略另由 `replica_bank` 控制。

`HYPER_MULTICORE_SHMEM_HEAP_SIZE` 是每 rank 的物理 SHMEM 堆字节预算，不是接收行数百分比。若候选副本布局超过预算，而原属布局满足接收硬上限及资源约束，则回退原属路径；否则报告错误。不通过设备能力或输入校验的调用不属于一般成本回退。

### 激活重算

HotReplica 需要重算阶段与原始前向协调专家布局。训练框架应使用当前实现提供的 checkpoint 适配（尚未在 `hyper_multicore.experimental` 公开导出）：

```python
from torch.utils.checkpoint import checkpoint
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import (
    ReplayCheckpoint,
    wrap_checkpoint,
)

# 非重入模式：每次 checkpoint 调用新建记录。
replay = ReplayCheckpoint(parameter_version)
output = checkpoint(block, x, use_reentrant=False, context_fn=replay.contexts)

# 重入模式：每次 checkpoint 调用新建 wrapper。
output = checkpoint(wrap_checkpoint(block, parameter_version), x, use_reentrant=True)
```

其中 `block`、`x` 和 `parameter_version` 由训练框架提供。`parameter_version` 是无参回调，返回模型原属参数的逻辑版本；相同版本应表示原属参数没有更新，不能简单用 FSDP 临时 materialize 的物理地址代替。原前向和重算应保持有序 Top-K IDs、执行流和诊断模式一致，并同时省略 `tokens_per_expert` 或传入相同计数。

非重入重算无法在 EP 全组确认原始布局时会报错；重入重算在合法输入的布局未命中时可重新规划。只有满足额外的权重、输入、概率位置及激活预算等条件时，才能复用相应快照或跳过重算，不能将布局复用等同于省去整个重算。

## 诊断与性能验证

- 原属路径（包括 planner 选择原属布局）可按普通 MegaMoE 采集 Profiler 和 Tensor Dump。
- 活跃副本支持 Profiler；当前不支持其前向 Tensor Dump，已成功提交前向的活跃副本 backward-only dump 会跳过采集并记录日志。
- 性能测试应在代表性的 token 负载下预热，对比未配置 planner、planner 选择原属布局、活跃副本三类路径，计入 Host 规划、权重搬运、梯度回传及完整前反向耗时。自动模式按估计成本选择，不保证每个形状和负载上的实际耗时均不增加。

采集入口见 [Profiler](diagnostics.md#采集任务时间线) 和 [Tensor Dump](diagnostics.md#采集张量快照)。
内部规划及执行统计的定义见 [HotReplica 设计](design/hot_replica_design.md#诊断与验证)。

## 旧接口迁移

旧独立 Native EP `HotReplica`、`plan_native()`、`source_token_bound`、顶层 `MegaMoePlacementOptions` 及 `MegaMoeExperts(expert_placement=...)` 已退役。改用 `MegaMoeTuningOptions(expert_placement=...)`；自定义策略使用新的 Host 配额合同。原属参数、优化器状态及模型 checkpoint 仍由模型持有。
