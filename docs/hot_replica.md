# HotReplica

HotReplica（热点专家副本）根据本次 MoE 路由负载，在空闲 EP rank 上临时复制热点专家权重并分担其 token 计算，从而降低最繁忙 rank 的执行耗时。它不改变逻辑专家、Top-K 语义或参数归属：专家参数、优化器状态与 checkpoint 仍归原属 rank，训练梯度归回原属专家。算法及执行协议见 [HotReplica 设计](design/hot_replica_design.md)，基础接口见 [MegaMoE](mega_moe.md)。

## 快速开始

在多 rank BF16 MegaMoE 中通过实验性调优配置启用（下例假设 EP 组及模型参数已初始化）：

```python
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

experts = MegaMoeExperts(
    hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, ep_group=ep_group,
    tuning_options=MegaMoeTuningOptions(dispatch_mode="push", expert_placement=HotReplicaPlanner()),
)
```

`forward` 仍传入原属权重。配置 `expert_placement` 后，省略 `dispatch_mode` 时默认使用 Push，
也可显式选择 `"pull"`。省略 `expert_placement` 时使用原属路由。自动模式根据成本模型决定每次调用是否启用副本。

## 支持范围

| 特性 | Atlas A2系列产品 | Atlas A3系列产品 | Ascend 950PR&950DT系列产品 |
| --- | --- | --- | --- |
| BF16 Push | — | MTE | UDMA 或 MTE，副本核内传输要求双向 MTE |
| BF16 Pull | — | MTE，需支持实际行数 GET 的制品 | UDMA 融合，MTE 支持 staged 无梯度前向 |
| BF16 EIO / EOI 权重布局 | — | EIO / EOI | EIO / EOI，融合执行还受布局与形状约束 |
| BF16 训练 partial dW | — | BF16 或 FP32，需对应融合协议 | FP32，归并后转换为参数梯度 dtype |
| MXFP8 | — | — | EIO Push，32 Cube，内置 Planner |

要求显式 EP 组（至少 2 rank）、各 rank 有效配置一致，以及芯片对应的融合梯度回传制品。A5 BF16 为 `ascend950`，执行器按当前 SHMEM heap 核验 owner 与 guest 之间的双向 MTE 可达性。A3 BF16 为 `ascend910_93`。活跃副本使用普通 `forward` 入口。

A5 MXFP8 使用 `MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")`，FP32 原属参数、TN 累加和公开 dW 使用 FP32。运行时设置 `HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`、`HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte_udma`。全组将 `HYPER_MULTICORE_SHMEM_UDMA_QP_NUM` 设为 5、8、16 或 32，QP0 用于 token，QP1 到 QP4 用于副本。内部切点按 64 行对齐。重算拉取当前列轴权重，反向使用当前行轴权重。

在 Ascend 950 的 `mte_udma` 模式下，如果已核实每个层 0 网络实例内的所有对端均有 Mesh 直连，
可在启动前为所有 rank 设置 `HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE=mesh`。
它作用于整个 SHMEM 运行时的全部 UDMA QP，跨层 0 实例通信仍由 SDK 选择 CLOS。
同域内缺少直连时该配置会使初始化失败。拓扑未知时保留默认值 `auto`。
切回默认策略时，取消该环境变量并在所有 rank 启动新进程。

使用 Host 规划的 A5 MXFP8 路径在首次实际选出副本时，于权重预取流建立 EP 组内全部 peer 的双向 HCCL 通道。相同通信组和设备上的各层复用已建立的通道，首个活跃调用承担预热成本。使用有界设备规划时，权重在设备上预取。启用方式见 [Ascend950 MXFP8 分段传输示例](mega_moe.md#ascend950-mxfp8-分段传输示例)。

## 接口说明

`HotReplicaPlanner`、`BasePlanner`、`PlacementRequest`、`ExpertPlacement` 及 `MegaMoeTuningOptions` 均从 `hyper_multicore.experimental` 导入（实验接口）。

### HotReplicaPlanner

`HotReplicaPlanner(*, replica_slots_per_rank=None, receive_capacity_percent="auto", cross_node_cost=None)`

| 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `replica_slots_per_rank` | `None` | 每 rank 副本槽上限；Host 规划默认等于每 rank 原属专家数 L，显式值须为 1..L 整数（上限而非每次实际副本数）。 |
| `receive_capacity_percent` | `"auto"` | `"auto"` / `None` 在 Host 上按成本自动决策，`>= 100` 整数作为每 rank 接收行数的硬上限 `ceil(T * p / (100 * P))`（按 Top-K 展开总行数 T 计，与 SHMEM 字节上限不同）。 |
| `cross_node_cost` | `None` | 跨节点副本传输相对成本倍率（`None` 等同 1.0，须为有限正数，非带宽限制）。 |

默认 `route_mode="exact"` 使用 Host 规划。Ascend 950 MXFP8 Push 还可通过
`route_mode="bounded_device"` 启用设备规划，使用内置 `HotReplicaPlanner` 和 FP32 权重梯度。
设备规划有以下约束。

- 建议只写 `HotReplicaPlanner(receive_capacity_percent=200)`。设备模式至少提供百分比或槽数之一。`cross_node_cost` 仅接受默认值或 1.0。
- 百分比 `p` 为不小于 100 的整数。省略槽数时，从 1 到 L 取首个满足[容量条件](design/hot_replica_design.md#mxfp8-设备规划)的槽数，找不到时按 L 个槽尝试规划。每卡 6 个原属专家时，267%、200%、150%、125% 分别预留 1、2、3、5 个槽。
- 只提供 `replica_slots_per_rank` 时，百分比为 `"auto"` 或 `None`，执行器反推满足条件的整数百分比。每卡 6 个原属专家时，1、2 个槽分别对应 267%、169%。同时显式设置两项时，保留指定的两项预算。过紧组合可能无解。
- 每卡源 token 上界 `B = device_route_token_bound` 必填。接收硬限为 `ceil(B × top_k × p / 100)`，不使用对齐填充。常规规划目标为 `ceil(T × p / (100 × P))`，T 是本轮全组展开后的行数，P 是 EP 大小。
- 极小输入可能无法在本轮目标内完成 K64 切分。常规规划和多槽修复均未能满足本轮目标时，设备可在预留硬限内将本轮目标提高到 K64 修复所需行数。例如每卡 6 个原属专家且只设置 200% 时，该值为 768 行。拓扑受限、预留不足或过紧配置仍可能触发设备错误。不会丢弃 token、跨步扩容或转为 Host 规划。

Host 规划保持原语义。显式百分比约束本轮实际平均行数。原属峰值超限时，必须找到并执行满足限制的布局，即使净收益非正，找不到则报错。

A5 BF16 UDMA Push 在双机各 8 rank、32 Cube、H5120/I1792 和 `HYPER_MULTICORE_SHMEM_UDMA_QP_NUM=8` 的默认 Auto 配置下，前向通过原属准入后按整份专家权重复制计价。计价与重算阶段共用已有的权重端点和每边成本，接收硬限由原有策略处理。

### 与 MegaMoE 配置的关系

| 配置 | 含义 |
| --- | --- |
| `MegaMoeTuningOptions.expert_placement` | `None`（默认）关闭，或传入 `HotReplicaPlanner` / 自定义 `BasePlanner`。 |
| `MegaMoeTuningOptions.replica_bank` | `"shared"`（默认）串行借用兼容副本缓冲区；`"dedicated"` 独占缓冲区（须同时设置 planner）。 |
| `MegaMoeTuningOptions.dispatch_mode` | `"push"` 源端写入或 `"pull"` 目标端读取；结果合并均使用 PUT。 |
| `MegaMoeNumericsOptions.partial_weight_grad_dtype` | A3 的 `None` / `"native"` 使用 BF16 partial，`"float32"` 使用 FP32 partial。A5 活跃训练副本使用 FP32 partial。 |

其他数值与调度选项见 [MegaMoE 接口](mega_moe.md#接口说明)。融合副本步使用逐专家任务，不使用同阶段专家批处理以保留独立投影就绪依赖。

### 自定义放置策略

继承 `BasePlanner` 实现 `plan(request)`，带参策略须覆写 `configuration_key()` 返回 EP 组一致的稳定字符串（不含 rank 局部或可变状态）。所有 rank 对同次请求须返回相同 `ExpertPlacement` 或同返 `None`。

- `PlacementRequest`（只读 Host 数据）：`counts_by_source`（P×E 逻辑计数）、`maximum_received`、`total_rows`、`rank`、`hidden_size`、`intermediate_size`、`cube_cores`、`training`、`checkpointing`（checkpoint 首次无梯度前向按训练合同处理）、`ordinary_receive_capacity`（已提交普通 Push workspace 行数或 `None`，非硬上限）、`apply_probs_before_fc2`、`rank_nodes`（空 tuple 表示未提供拓扑）、`dispatch_mode`、`transport_engine`。
- `ExpertPlacement`：`copies_by_rank`（P×G 副本槽到全局逻辑专家 ID，`-1` 为空槽，宽度一致）与 `dispatch_counts`（P×`P*(L+G)` 逐 source 配额，空槽须为 0）。例（EP=2, E=4, rank 1 放专家 0 副本将 12:2 调为 7:7）：

```python
ExpertPlacement(copies_by_rank=((-1,), (0,)), dispatch_counts=((3, 0, 0, 1, 0, 3), (4, 0, 0, 1, 0, 2)))
```

执行器校验逐 source 守恒、槽映射与 EP 全组一致性，并完成 token 映射；自定义 planner 不分配设备资源或执行通信。

## 训练与资源管理

- **梯度精度与参数归属**：各物理槽完成本地 token 归约后写出 BF16 或 FP32 partial，由原属 rank 以 FP32 固定顺序归并并转回参数梯度 dtype；两种配置物理 guest 上限均为 L。FP32 partial 避免归并前 BF16 舍入但增加缓冲区开销；不同分片/精度不承诺与普通路径逐位一致。
- **内存与回退**：普通与副本路径共用物理 workspace，兼容串行层可[共享执行资源](mega_moe.md#资源共享与关闭)。
  `replica_bank` 控制副本缓冲区策略。可选副本布局超出 `HYPER_MULTICORE_SHMEM_HEAP_SIZE`，或缺少本次训练所需的融合梯度回传协议时，
  可回退到原属布局。原属布局仍须满足堆预算和接收硬约束。强制布局失败、设备或输入校验失败会报错。
- **激活重算**：重算需与原前向协调布局（当前内部适配，尚未在 `experimental` 导出）：

```python
from torch.utils.checkpoint import checkpoint
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint, wrap_checkpoint

replay = ReplayCheckpoint(parameter_version)  # 非重入：每次调用新建
output = checkpoint(block, x, use_reentrant=False, context_fn=replay.contexts)
output = checkpoint(wrap_checkpoint(block, parameter_version), x, use_reentrant=True)  # 重入
```

`parameter_version` 返回原属参数逻辑版本（相同版本表示参数未更新，不可简单用 FSDP 临时地址代替）。原前向与重算须保持有序 Top-K IDs、执行流、诊断模式及 `tokens_per_expert` 传参方式一致。非重入重算无法在 EP 组确认原布局时报错；重入模式未命中时可重新规划。权重/激活复用需满足各自版本与预算条件。

A5 MXFP8 的前乘 Push 在前向和重算使用同一落位规则时，重入式 `wrap_checkpoint` 可在全组显式设置 `HYPER_MULTICORE_A5_MX_CHECKPOINT_OUTPUT`。只在同一参数代际、相同输入及路由、同一执行流且全组投票一致时移交首次快照。下表列出三种一次性移交方式。各模式还保留用于校验的输入和原输出。

| 设置 | 随快照保留 | 首次重算命中后仍需的专家工作 |
| --- | --- | --- |
| `up_once` | 第一投影 Up | 分发输入、量化 X、执行 SwiGLU 并量化激活 |
| `input_once` | Up、X 的列数据及尺度、接收的 FP32 概率 | 用保存的概率执行原 SwiGLU 和激活量化任务 |
| `state_once` | Up、X 和激活的列数据及尺度、前乘前激活 | 在设备完成原调用的握手，直接复用结果 |

后两种模式的首次前向发送 BF16 输入。预留的行上限与普通重算相同。某一 rank 否决时全组执行完整重算，后续再次进入也执行完整重算。切换到不保存快照的方式时，全组在新的调用前取消该环境变量。

## 诊断、验证与旧接口迁移

- 原属路径按普通 MegaMoE 采集 [Profiler](diagnostics.md#采集任务时间线) 与 [Tensor Dump](diagnostics.md#采集张量快照)；活跃副本支持 Profiler、暂不支持前向 Tensor Dump（已提交前向的 backward-only dump 会跳过并记录日志）。内部统计见 [HotReplica 设计](design/hot_replica_design.md#资源重算与诊断)。
- 性能验证应在代表性负载预热后对比无 planner、planner 选原属、活跃副本三路径的完整前反向与 Host 规划开销。
- 旧独立 Native EP `HotReplica`、`plan_native()`、`source_token_bound`、顶层 `MegaMoePlacementOptions` 及 `MegaMoeExperts(expert_placement=...)` 已退役，统一改用 `MegaMoeTuningOptions(expert_placement=...)`。
