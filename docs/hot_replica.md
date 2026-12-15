# HotReplica

HotReplica 让负载较轻的 EP rank 临时借入专家，分担热点专家的计算。路由仍使用原始 Top-K、概率和逻辑专家编号。
参数、优化器状态和 checkpoint 属于原始 rank，借入方的权重梯度在反向归并到原属参数。

## 快速开始

下例假定已初始化 16 个 rank 的 EP 组，每卡 8 个原属专家，每次输入最多 4096 个 token。
同一个设置可以用于下表中的三种组合。切换到 MXFP8 时还须传入[量化后的权重](mega_moe.md#mxfp8-权重约定)。

```python
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

experts = MegaMoeExperts(
    hidden_size=3584, intermediate_size=1792, num_experts=128, top_k=8,
    precision="bf16", ep_group=ep_group,
    numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32"),
    tuning_options=MegaMoeTuningOptions(
        device_route_token_bound=4096,
        expert_placement=HotReplicaPlanner(receive_capacity_percent=200),
    ),
)
```

调用 `experts(x, ids, probs, expert_weights=(w1, w2))` 时只提供本卡原属权重。
省略整个 `tuning_options` 即使用普通精确路由。只比较放置策略时，可在普通路径上显式指定
`MegaMoeTuningOptions(dispatch_mode="push")`，保持 Dispatch 方向相同。

## 支持范围

| 产品系列与计算精度 | 权重布局 | 副本通信与 partial dW |
| --- | --- | --- |
| Atlas A3系列产品 BF16 | EIO 或 EOI | MTE，原生 BF16 或 FP32 partial |
| Ascend 950PR&950DT系列产品 BF16 | EIO 或 EOI | 副本使用 MTE，token 可使用 UDMA，FP32 partial |
| Ascend 950PR&950DT系列产品 MXFP8 | EIO | 支持 UDMA 的 32 Cube 设备，显式选择 FP32 partial |

所有成员须使用兼容的原生制品和一致的有效配置。HotReplica 需要显式 EP 组、至少两个 rank 和 Push。
BF16 要求全组可直接访问对称堆，每卡最多 64 个原属专家，投影面积 H × I 为 16 的倍数，投影偏移适配 INT32。
Ascend 950PR&950DT系列产品的 BF16 HotReplica 在省略 partial 精度时使用 FP32，拒绝显式的 `"native"`。
需要公开 FP32 权重梯度时，在该系列产品上同时提供两组 FP32 原属参数并选用 FP32 partial。
计算使用 BF16 权重。叶子参数为 BF16 时，最终梯度仍按叶子类型返回。

MXFP8 使用 FP32 原属参数、FP32 TN 和 FP32 权重梯度。设置
`HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`、`HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte_udma`。
全组将 `HYPER_MULTICORE_SHMEM_UDMA_QP_NUM` 设为 5、8、16 或 32。
QP0 用于 token，QP1 到 QP4 用于副本。至少 8 个 QP 时 token 还可以使用 QP5。
其他约束见 [MXFP8 分段传输示例](mega_moe.md#ascend950-mxfp8-分段传输示例)。

在 Ascend 950 的 `mte_udma` 模式下，如果已核实每个层 0 网络实例内的所有对端均有 Mesh 直连，
可在启动前为所有 rank 设置 `HYPER_MULTICORE_SHMEM_UDMA_LOCAL_ROUTE=mesh`。
它作用于整个 SHMEM 运行时的全部 UDMA QP，跨层 0 实例通信仍由 SDK 选择 CLOS。
同域内缺少直连时该配置会使初始化失败。拓扑未知时保留默认值 `auto`。
切回默认策略时，取消该环境变量并在所有 rank 启动新进程。

## 接口说明

`MegaMoeTuningOptions` 中的 `expert_placement` 选择路由方式。启用时传入 `HotReplicaPlanner`，
同时设置正整数 `device_route_token_bound` 作为每个源 rank 的本地 token 上界。
不同 rank 的实际输入可以不同，也可以为空。每次调用都会在设备上重新规划，允许本轮没有借入。

### HotReplicaPlanner

| 配置 | 容量含义 |
| --- | --- |
| 仅给 `receive_capacity_percent=p` | p 为至少 100 的整数。自动选择满足充分条件的最少槽数，找不到时使用原属专家数作为槽数 |
| 仅给 `replica_slots_per_rank=s` | s 为 1 到本卡原属专家数之间的整数。百分比取 `"auto"` 或 `None`，按槽数推导 |
| 同时给两个整数 | 固定两个值。过紧的容量可能使路由无解 |

至少要给出一个整数预算。令 P 为 EP 组大小、T 为全组实际 token 总数、K 为 Top-K、B 为源 token 上界。
每卡目标为 `ceil(T × K × p / (100 × P))` 行，预留硬上限为 `ceil(B × K × p / 100)` 行。
示例中自动选择 2 个槽，预留 65536 行。若各卡平均输入 2048 个 token，当次目标为 32768 行。
行数按 Top-K 展开计算，容量不包括对齐填充。小输入在 K64 切分下无法满足目标时，规划器可以在硬上限内放宽目标。
具体条件见[设备规划](design/hot_replica_design.md#设备规划)。

源输入越界、容量无法修复或所需拓扑不可达时，调用会失败。设备检查可能异步报错并使进程无法继续训练。
执行器不会截断 token、扩大硬上限或转入 Host 规划。调整预算前先确认全组最大输入和可用显存。

## 训练与资源管理

各 rank 必须按相同次序参加前反向及重算。每次反向使用对应前向保存的设备落位和权重，
支持非重入 checkpoint。框架负责让重算看到相同的输入和参数版本。
归并顺序可能改变浮点舍入，验证时应同时检查输出、输入梯度、路由概率梯度和两组权重梯度。
默认按兼容配置共享对称缓冲区。选择 `replica_bank="dedicated"` 可分配独立缓冲区。
待反向结束后，全组按一致顺序调用 `close()`。

## 旧接口迁移

取消 `route_mode`。普通模式移除源上界和放置配置，按真实路由回读计数并自适应分配。
启用 HotReplica 的旧代码应改为上面的显式预算配置，移除 Pull、自定义 Host 规划器、跨节点成本系数和 Host 重放包装。
不再接受空参数的 `HotReplicaPlanner()`。权重装载、优化器和检查点仍只管理原属参数。
