# Ascend C 对称 GEMM 与 Muon 融合 Newton–Schulz

HyperMulticore 的对称 GEMM 用于计算 `X @ X.mT` 和对称矩阵的平方 `A @ A`。
Muon 的 Ascend C 后端在每轮 Newton–Schulz 迭代中复用这套实现，并将两次对称乘、
多项式求值和矩阵更新放在一次内核提交里。

从包顶层调用前向函数。每个系数三元组对应一轮，默认保留输入原值。

```python
from hyper_multicore import newton_schulz

update = newton_schulz(x, coefficients=((3.4445, -4.7750, 2.0315),) * 5, epsilon=1e-10)
```

融合路径使用匹配的 HyperMulticore native adapter。其他浮点矩阵或批量矩阵走 Torch 迭代。
调用方可以对独占的临时输入启用 `reuse_input=True`。在 Ascend A3 上处理连续的 BF16
`[4, 2816, 4096]` 或 `[8, 2816, 4096]` 输入且迭代次数为奇数时，返回值复用输入存储。
目的端写回可通过 `apply_muon_update_(..., allow_strided_update=True)` 直接读取 A3 上按专家分段、
段内连续且对齐的 BF16 更新。对应路径使用支持这类布局的 native adapter。

## 只计算下三角分块

![同样的 6×6 输出网格，标准 GEMM 计算 36 个块，对称 GEMM 计算 21 个块，其余 15 个用转置回填。](images/triangle-computation.svg)

图中的橙框标出一对对称块。Cube 计算下三角块 `(4, 1)`，转置后写入上三角块 `(1, 4)`。
独立对称 GEMM 的 Cube 大块最大为 256×256。对角块完整计算，块内每个元素保留各自的 GEMM 舍入结果。

每边有 `T` 个块时，Cube 需要计算的块数从 `T²` 降到 `T(T + 1)/2`。图中少算了 15 个块。
对于由等大块组成的大矩阵，节省的 Cube 算术量接近一半。实际耗时还取决于结果写回、
镜像转置和边缘填充。

每个 Cube 核按固定步长遍历任务编号，在设备侧解出批次、行和列，省去准备和传输任务表的开销。
独立算子启动的 Cube 核数取批内三角任务总数与可用核数的较小值。[任务索引](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/schedule.h) · [分块规划](../../hyper_multicore/ops/hyper_symmetric_matmul/op_host/plan.cpp)

## 950 用 Fixpipe 双写，省去镜像回读

![A2/A3 写回下三角后由 Vector 回读转置。A5 从同一个累加器直接写出一对对称块。](images/mirror-writeback.svg)

- **A2（910B）和 A3（910_93xx）**。Cube 将下三角块写入全局内存（GM）。
  两个 Vector 核交替分工，每个核一次处理 64 行。它们将写好的 FP16 或 BF16 数据读入
  统一缓冲区（UB），按 64×64 小块转置后写入上三角。[Vector 镜像实现](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/mirror.h)
- **A5（950PR/950DT）**。Matmul 写回回调从同一个 L0C 累加器通过 Fixpipe 分别按行和按列写出，
  两次写回使用相同的 FP16 或 BF16 转换。这样省去一次 GM 回读和 Vector 转置，
  独立对称 GEMM 只启动 Cube 核。[Fixpipe 回调](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/product.h) · [内核入口](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/fused.cpp)

## 让 Cube 计算与 Vector 后处理重叠

![上方串行处理三个分块，下方在 Vector 处理上一块时由 Cube 计算下一块。](images/cube-vector-pipeline.svg)

Cube 写完第 0 块并发出就绪信号后，Vector 可以处理第 0 块，Cube 同时计算第 1 块。
内核交替使用两个同步槽。重用某个槽之前，Cube 等待两个 Vector 核都确认消费完毕，
因此 Vector 较慢时 Cube 会在槽重用处等待。A2/A3 的镜像转置和 Muon 的融合后处理
都使用这套握手。[分块同步](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/schedule.h)

## 融合一轮 Muon 迭代

一轮迭代先对归一化后的 `X` 求 Gram 矩阵 `A = X @ X.mT`，再计算
`S = A @ A` 和多项式 `B = b * A + c * S`，最后由 `Y = B @ X` 得到
更新结果 `X_next = a * X + Y`。其中 `A` 和 `S` 都通过对称 GEMM 计算。

### 一次内核提交内的 Cube／Vector 并行

![三阶段双泳道示意图。平方阶段重叠计算下一块 S 和生成上一块 B，更新阶段重叠计算下一块 Y 和给上一块加 aX。虚线标出两道阶段屏障。](images/muon-fused-pipeline.svg)

- **平方与多项式阶段**。Cube 写完 `S₀` 后，Vector 读取对应的 `A₀` 和 `S₀`，
  将 `B₀` 写回原来的 `S₀` 位置。Cube 可以同时计算下一块 `S₁`。
  A2/A3 由 Vector 将 `B` 的下三角块镜像到上三角。在 950 上，Fixpipe 已将 `S` 的一对对称块写好，
  两个 Vector 核各处理其中一块。
- **矩阵更新阶段**。Cube 写完 `Y₀` 后，Vector 就可以加上同一区域的 `aX` 并原位写回，
  Cube 可以同时计算 `Y₁`。这一步使用矩形更新的任务数确定启动核数，上限为可用 Cube 核数，
  宽矩阵的更新因此可以用上更多核。[启动规划](../../hyper_multicore/ops/hyper_symmetric_matmul/op_host/plan.cpp)
- **阶段之间同步**。平方阶段等待完整的 `A`，矩阵更新阶段等待完整的 `B`。
  Cube 完成自己的计算，并等该阶段涉及的 Vector 写回结束后，再进入跨 Cube 核的阶段屏障。
  950 为两个 Vector 核分别使用独立的一组同步标志，并以批量调度启动参与屏障的计算块。[融合内核](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/fused_ns.cpp)

### 省去两个缩放结果的全局内存往返

![平方结果 A² 仍由 Cube 写回 GM。独立操作需要分别写入和回读两个缩放结果，融合后它们留在 UB。](images/polynomial-epilogue.svg)

Cube 将平方结果 `S` 写回 GM，Vector 将 `S` 和 `A` 的当前块读入 UB。
分开执行时，缩放结果 `b * A` 和 `c * S` 各需一次 GM 写入和回读。
融合后，两个缩放结果都留在 UB，Vector 按 Torch 分开执行时的方式先将每项舍入到 BF16，
相加后将 `B` 写回原来的 `S` 缓冲区。[Vector 后处理](../../hyper_multicore/ops/hyper_symmetric_matmul/op_kernel/fused_ns.cpp)

Muon 在第一轮前做一次归一化，使用 `X` 较短的一边作为方阵边长。两块方阵缓冲区跨轮复用，
归一化后的输入与更新输出缓冲区在相邻轮次交换角色。[前向函数](../../hyper_multicore/modules/newton_schulz/function.py)

前向函数在当前 NPU stream 分配并使用这四个缓冲区。使用 TorchNpu 原生缓存分配器时，主机队列保存设备地址和
tiling 参数，分配器可以按该 stream 的访问顺序复用缓冲区。通用单轮 `out` 接口和其他分配器继续由提交任务
持有张量引用。[Torch 提交实现](../../hyper_multicore/torch/csrc/symmetric_matmul.cpp)

## 适用条件

独立对称 GEMM 支持 FP16 和 BF16 的二维矩阵或三维批量矩阵，仅用于前向。
形状满足对齐要求时，32 字节对齐的连续张量或其末两维转置视图可直接传给内核。
必要时，调度器将方阵边长填充到 64 的倍数、归约维填充到 16 的倍数，并按需要打包输入或拷回输出。
两个算子都按 Host 线程缓存分块参数，并在当前 NPU 流上提交。[Torch 调度](../../hyper_multicore/torch/csrc/symmetric_matmul.cpp)

该函数在 Ascend A2、A3 和 A5 上处理满足设备
索引与步幅限制的非空 BF16 矩阵或批量矩阵，矩阵的两个维度都须为 64 的倍数。
其余输入走原生 Muon 迭代。[构建和安装](../build.md)

## Ascend910_9382 上的 Muon 更新

在连续 BF16 输入上，`newton_schulz` 将形状 `(8, 2816, 4096)` 按 4 个矩阵分组，将
`(8, 4096, 1408)`、`(16, 4096, 1408)` 和 `(24, 4096, 1408)` 按 8 个矩阵分组。每个矩阵单独归一化。
各组复用方阵和矩形临时缓冲，并根据迭代次数的奇偶性直接写入结果视图。

每组 8 个 W2 矩阵的矩形乘法用 128×1024 分块。对短边 4096、长边 12288 或 10944 的单矩阵，
矩形乘法按列遍历 384×512 分块。Vector 在完整列块内每次连续搬运 256 个 BF16 元素，
按既有顺序舍入缩放与加法。连续的高矩阵直接将归一化结果写入短边在前的连续缓冲。

`hyper_multicore.experimental.muon_nesterov_step(grad, state, first, second)` 读取独立存储的
FP32 梯度和动量，原位保存 `second * state + grad`，返回
`BF16(first * (grad + first * old_state) + grad)`。可通过 `out` 传入同形状、同设备且独立存储的连续 BF16 张量。
传入有限的 `grad_scale` 时，两条公式中的梯度均使用乘过该系数的 FP32 值。原梯度保持不变。
随后可调用
`hyper_multicore.experimental.apply_muon_update_(param, update, scale, decay, alpha)`。
该函数将乘过 `scale` 的更新舍入 BF16，再用 `alpha` 加到乘过 `decay` 的 FP32 参数上。
两个接口在该芯片上对齐的普通连续存储使用 Vector 内核，其他支持的输入使用 Torch 运算。
仅当 `update` 是由当前 NPU 流分配、且全部访问都在该流提交的临时张量时，可传入
`update_on_current_stream=True`。使用原生缓存分配器时，这允许后续 NS 复用已经排队写回的结果缓冲。

## 混合形状与多轮调度

单设备优化器可以将一组二维矩阵交给实验接口，返回值顺序与输入一致。系数和 epsilon 由调用者指定。

```python
from hyper_multicore.experimental import mega_muon_ns

updates = mega_muon_ns([q_weight_grad, mlp_weight_grad],
                       coefficients=((3.4445, -4.7750, 2.0315),) * 5,
                       epsilon=1e-10)
```

满足上述融合条件的相邻矩阵可共享一次多轮内核提交。每个矩阵沿短边计算 Gram，矩阵间通过独立事件计数推进，输出恢复原方向。A3 在每个 Cube 平均最多 8 个矩形更新宏块且窗口总数最多 160 个时按单宏块分配任务，较大窗口每个任务最多包含 4 个宏块。输入归一化和事件缓冲区清零在当前流上单独执行。其余浮点矩阵逐个调用 `newton_schulz`。

对于 BF16 的 `m × n` 矩阵（`m ≤ n`），四个矩阵缓冲区共占 `4m(m+n)` 字节。默认按 256 MiB 分窗口，单个更大的矩阵独占一个窗口。显式传入正整数 `max_matrix_buffer_bytes` 时，超过预算的单个矩阵会在执行前报错。窗口预算仅覆盖四个矩阵缓冲区。输入、先前窗口仍被引用的结果、运行计划、事件计数和分配器缓存都可能增加整卡峰值。

## 分布式 MegaMuon

同一分片组按一致顺序提交批次。每个张量指定完整形状、切分维度和组内计算 owner，单轴可为行、列或高维矩阵批次中的一维，要求各 rank 的分片等大且非空。不同张量可以分给不同 owner，某些 rank 可以没有计算任务。

```python
from functools import partial
from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan, mega_muon_ns

pipeline = DistributedMegaMuon(shard_group)
compute = partial(mega_muon_ns, coefficients=ns_coefficients, epsilon=ns_epsilon)
try:
    for shapes, owners, shard_dims, bf16_shards, apply in batches:
        plan = MuonShardPlan(shard_group, shapes, owners, shard_dims)
        pipeline.submit(plan, bf16_shards, compute=compute, apply=apply)
    pipeline.finish()
except Exception:
    pipeline.abort()
    raise
```

这里的 `compute` 示例用于二维矩阵，调用方也可提供含逻辑矩阵变换、原有 NS 选型及缩放的函数。它按 `plan.owned` 的参数顺序接收完整张量。每组两次异步 all-to-all，先将 BF16 动量更新分片送往 owner，再将 owner 的结果按原切分维度发回。计算流在相邻批次间交叠下一次 dispatch、当前计算与上一次回传，尾批以 `finish()` 收敛。同一条流上消费 `apply` 收到的临时视图，若要保留则自行复制。

HyperParallel 可直接配置 `Muon(compute_backend="distributed_mega_muon")`。HP 持有参数、FP32 动量、owner 选择和写回规则；HMC 持有上述流水与缓冲。packed Swap 可跨动量分区续接同一条流水。收发使用传入的 ProcessGroup，可同时服务同一训练中的不同分片组。

对于行或列分片的专家矩阵，所有 rank 可在创建 `MuonShardPlan` 时传入 `contiguous_shards=True`。本地 BF16 分片以逻辑顺序发送，owner 按切分维拼出完整矩阵，再把更新按目的 rank 直接写入归还缓冲。`apply` 收到连续的本地分片视图，其有效期仍到下一次缓冲复用。

可以用 `submit_prepacked(plan, device, prepare=..., compute=..., apply=...)` 生成连续分片。`prepare` 按参数原顺序接收视图，在流水的计算流上填充，返回后由流水接管。合并收发时，对端分片直接写入本次交换的发送缓冲，本地分片供 owner 重组完整矩阵。

如果下一批输入还在预取，可以在同一条计算流调用 `precompute_ready()`，先计算已收齐分片的 paired owner 批。返回值表示是否推进了一批，回传和写回仍由后续 `submit` 或 `finish` 按原顺序完成。

连续分片的两 rank HCCL 组可以在构造流水时传入 `paired_exchange=True`。每个 rank 直接使用自己的输入与更新分片。一次 all-to-all 同时承载下一批输入和前一批已算出的更新。流水内部保留待返回结果，切换布局或调用 `finish()` 时按原批次顺序清空。所有 rank 使用同一配置。其他布局继续走通用流水。

### 在一个分片组上使用 SHMEM Put

独立调用方可以让输入和更新都经 SHMEM 单边写入。所有组员以相同顺序进入和退出上下文，并传入覆盖实际批次的计划。上下文退出时提交尾批、收敛传输并释放对称缓冲。吞吐测试可在上下文内分轮调用 `finish()`，复用同一次分配。

```python
with DistributedMegaMuon.one_sided(plans, data_engine="sdma") as pipeline:
    for plan, shards, apply in zip(plans, local_batches, apply_callbacks):
        pipeline.submit(plan, shards, compute=compute, apply=apply)
```

默认 `data_engine="mte"` 使用 SHMEM Put，显式选择 `"sdma"` 时，组内需要用到的对端地址必须已映射。该组的成员和顺序须与进程中已激活的 SHMEM root 兼容。每个 rank 在对称堆中分配两个 BF16 接收槽，每个槽的元素数等于所有计划中最大的 `plan.size * max(plan.widths)`。可用 `heap_size_bytes` 指定包含这两个槽和其他活跃分配的堆大小。

单边路径在独立 NPU 流写入接收槽，每次 dispatch 或回传后用一个 HCCL 标量 all-reduce 确认各发送方完成，再拷出接收结果。相邻传输交替使用两个槽。HyperParallel 训练入口默认用 HCCL 收发，可直接组合多个分片组。
