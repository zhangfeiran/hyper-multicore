# Qwen3.5-35B-A3B 单机 MegaMoE 与 Native 性能报告（A3 EP16）

对比三套训练栈，每套均运行 Native、MegaMoE B0（关副本）和 MegaMoE HotReplica（开副本）。Torch FSDP2＋AdamW 采用 2026-12-01 与 Hyper FSDP＋AdamW 同节点、同日的复跑数据。Hyper FSDP＋Hyper Muon std 使用 2026-11-25 的 EP16 实测。

## 1. 整步性能与显存

同日 AdamW 对照中，Hyper FSDP 的 Native 平均步时比 Torch FSDP2 长 **0.79%**，B0 和 HotReplica 分别缩短 **1.74%** 和 **1.21%**。三套训练栈开启副本后的吞吐均比同栈 B0 提高约 **20%–22%**。Hyper FSDP＋Hyper Muon std 的 HotReplica 用时 **4.559 秒/步**，对应本报告最低的 HotReplica 步时。

| 专家后端 | Torch FSDP2＋AdamW | Hyper FSDP＋AdamW | Hyper FSDP＋Hyper Muon std |
| --- | ---: | ---: | ---: |
| Native | 6.440 / 6.518 | 6.491 / 6.554 | 6.471 / 6.537 |
| MegaMoE B0 | 5.612 / 5.675 | 5.515 / 5.551 | 5.575 / 5.638 |
| MegaMoE HotReplica | 4.653 / 4.724 | 4.596 / 4.658 | 4.559 / 4.620 |

上表为平均步时 / P95，单位均为秒。Native 的同日步时差为 51.2 ms。正式窗口内四个连续 7 步区间的 Hyper 相对 Torch 平均步时差分别为 +28.0、+43.1、+46.2 和 +87.3 ms。

![各训练栈内 Native、MegaMoE 和 MegaMoE HotReplica 的第 23–50 步耗时](assets/qwen35-a3-ep16/three-stacks-step-time.png)

| 专家后端 | Torch FSDP2＋AdamW | Hyper FSDP＋AdamW | Hyper FSDP＋Hyper Muon std |
| --- | ---: | ---: | ---: |
| Native | 20,354 / 7.91% | 20,193 / 7.84% | 20,255 / 7.87% |
| MegaMoE B0 | 23,355 / 9.07% | 23,768 / 9.23% | 23,510 / 9.13% |
| MegaMoE HotReplica | 28,172 / 10.94% | 28,518 / 11.08% | 28,753 / 11.17% |

上表为输入 tokens/s 和估算 MFU。MFU 按 VeOmni 的 Qwen3.5 文本与视觉 FLOPs 公式，每逻辑 NPU 以 354 TFLOPS 为分母，对正式窗口逐步估算后取均值。

| 专家后端 | Torch FSDP2＋AdamW | Hyper FSDP＋AdamW | Hyper FSDP＋Hyper Muon std |
| --- | ---: | ---: | ---: |
| Native | 42.92 / 47.63 / 53.25 | 42.61 / 43.59 / 49.21 | 33.24 / 34.30 / 39.92 |
| MegaMoE B0 | 40.63 / 44.27 / 52.15 | 40.15 / 41.97 / 49.83 | 31.53 / 34.21 / 41.71 |
| MegaMoE HotReplica | 38.45 / 44.27 / 50.66 | 37.50 / 42.11 / 48.40 | 29.82 / 34.42 / 40.61 |

显存依次为跨 rank 的 PyTorch allocated 峰值、reserved 峰值和整卡 HBM 采样峰值，单位均为 GiB。HBM 取训练进程存续期间的 `npu-smi` 采样最大值，每轮查询后等待 2 秒。

## 2. 专家副本与路由负载

| 训练栈 | B0 相对 Native 吞吐提升 | HotReplica 相对 Native 吞吐提升 | HotReplica 相对 B0 吞吐提升 | B0 / HotReplica 接收容量（行） | B0 / HotReplica SHMEM heap 峰值（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torch FSDP2＋AdamW | +14.75% | +38.41% | +20.62% | 516,864 / 81,920 | 2.223 / 0.752 |
| Hyper FSDP＋AdamW | +17.70% | +41.22% | +19.98% | 516,864 / 81,920 | 2.223 / 0.752 |
| Hyper FSDP＋Hyper Muon std | +16.07% | +41.95% | +22.30% | 415,104 / 81,920 | 1.834 / 0.752 |

三套训练栈的 HotReplica 在正式窗口均实际采用副本 2,240/2,240 次。每个 MoE 层的前向与重算分别计一次。两套 AdamW 的 B0 最后一次扩容发生在第 7 步，Hyper Muon std 的 B0 最后一次扩容在第 2 步。所有 B0 和 HotReplica 的正式窗口扩容次数均为 0。

### MegaMoE B0 路由不均衡度

按 PanGu 报告的原属 rank 峰均比，每次前向或重算先汇总每个 rank 上 16 个原属专家的接收行数，再用最忙 rank 的行数除以 EP16 均值。本实验每 rank 输入 8,192 个 token，TopK 为 8，平均接收 65,536 行。[PanGu 峰均比口径](pangu_a5_ep16_bf16_real_megamoe_vs_native.md#路由负载随训练变化)

| 训练栈 | 第 1 步峰均比上界 | 50 步最大峰均比约束范围 | 第 23–50 步峰均比上界 |
| --- | ---: | ---: | ---: |
| Torch FSDP2＋AdamW | 约 5.05× | 约 6.31–7.89× | 约 7.89× |
| Hyper FSDP＋AdamW | 约 5.05× | 约 6.31–7.89× | 约 7.89× |
| Hyper FSDP＋Hyper Muon std | 约 5.07× | 约 5.07–6.33× | 约 6.33× |

峰均比上界来自已提交接收容量，范围下界来自触发最后一次扩容时超过的旧容量。两套 AdamW 的 B0 都从 413,440 行增至 516,864 行，Hyper Muon std 的 B0 从 332,032 行增至 415,104 行。逐层峰均比的 P50、P95 需要逐专家接收计数。[Torch 容量记录](assets/qwen35-a3-ep16/torch-fsdp2-adamw-rerun/steps.csv) · [Hyper＋AdamW 容量记录](assets/qwen35-a3-ep16/hyper-fsdp-adamw/audit-summary.json) · [Hyper＋Muon 容量记录](assets/qwen35-a3-ep16/b0-route-skew.json)

## 3. 训练数值与 Loss 曲线

同日两套 AdamW 中，同一专家后端的 800 份逐 rank 输入指纹和逐步学习率一致。首步专家权重采样与首层 Top-K 在 16 个 rank 上匹配。后续路由由各组训练的模型生成。50 步中，Native、B0、HotReplica 在两套 AdamW 之间的最大 rank 0 loss 绝对差分别为 0.00142、0.00724 和 0.03805，出现在第 23、14 和 15 步。[同日训练审计](assets/qwen35-a3-ep16/torch-fsdp2-adamw-rerun/audit-summary.json)

下图按训练栈分列，同一栈内按训练步配对。横轴是该步的 Native rank 0 loss，纵轴是 MegaMoE 或 MegaMoE HotReplica 相对 Native 的 loss 偏差（%），按 `100 × (方案 loss − Native loss) / Native loss` 计算。每个点对应一步，0% 表示两者相等。上排展示全部 50 步，下排放大第 23–50 步。横纵轴均采用线性刻度，各面板的范围随数据调整。

![各训练栈中 MegaMoE 与 MegaMoE HotReplica 相对 Native 的逐步 loss 偏差](assets/qwen35-a3-ep16/three-stacks-loss.png)

| 专家后端 | Torch FSDP2＋AdamW | Hyper FSDP＋AdamW | Hyper FSDP＋Hyper Muon std |
| --- | ---: | ---: | ---: |
| Native | 1.35e-5–1.60e-3 / 1.35e-5 | 5.88e-4–1.96e-3 / 5.88e-4 | 8.60e-4–1.72e-3 / 1.01e-3 |
| MegaMoE B0 | 7.19e-7–7.16e-4 / 9.49e-7 | 2.86e-7–9.48e-4 / 2.86e-7 | 9.54e-4–1.86e-3 / 9.71e-4 |
| MegaMoE HotReplica | 8.12e-5–7.09e-4 / 8.12e-5 | 2.33e-6–7.03e-4 / 4.63e-6 | 9.56e-4–1.85e-3 / 9.61e-4 |

上表为第 23–50 步的 loss 范围 / 第 50 步 loss。

## 4. 实验配置与计时口径

完整 Qwen3.5-35B-A3B 视觉语言网络包含 40 个语言 MoE 层，30 层 Gated DeltaNet、10 层全注意力，E256、TopK8、H2048/I512。三套训练栈使用同组 16 个 `ascend910_93` 逻辑 NPU，EP16、专家 FSDP1、外层 FSDP shard16、SP1、GBS16、MBS1、GA1、8K、BF16 和 FP32 FSDP 梯度归约。VeOmni 固定在 `c8bed6880b0eba04218de23a57f6794ef94969b2`。运行环境为 CANN 9.2.0、PyTorch 2.12.0+cpu、torch-npu 2.12.0.post3。

| 训练栈 | 运行编号 | HyperParallel | MegaMoE 制品 | Gated DeltaNet / 重算 |
| --- | --- | --- | --- | --- |
| Torch FSDP2＋AdamW | `20261201-154027-1b936d` | — | `hot-replica-a3@41ca7519` | Triton / 完整非重入，early stop 关闭 |
| Hyper FSDP＋AdamW | `20261201-151046-e31a05` | `master@0e8c1229` | `hot-replica-a3@41ca7519` | Triton / 完整非重入，early stop 关闭 |
| Hyper FSDP＋Hyper Muon std | `20261125-110012-0f7ce4` | `master@11483b9f` | `hot-replica-a3-perf@b0d5c325` | FLA-NPU / 非重入，early stop 开启 |

同日对照先运行 Hyper、再运行 Torch，两套 AdamW 使用同一份 fused AdamW 配置、权重缓存和 MegaMoE wheel，且均关闭 profiler。Hyper Muon std 的结果是包含优化器、Gated DeltaNet、重算设置和 MegaMoE 制品差异的训练栈对照。Native 使用 VeOmni NPU All-to-All、置换和 GroupedMatmul。两个 MegaMoE 后端使用常规 BF16 MTE Push，HotReplica 使用默认 auto 规划，每 rank 最多 16 个 guest 槽。

每个组合运行 50 步。步时从训练步前 NPU 同步完成计到步后同步完成，包含取数、前向、反向和优化器更新。每步取 16 rank 的最大值，正式窗口为第 23–50 步。吞吐按每步 16 × 8,192 个模型输入 token 折算。每套训练栈汇总 2,400 条 rank-step、48 份 rank 终态，节点退出码均为 0，结束后设备释放。

| 训练栈 | VeOmni 配置 | 逐步数据 | 审计 |
| --- | --- | --- | --- |
| Torch FSDP2＋AdamW | [YAML](assets/qwen35-a3-ep16/torch-fsdp2-adamw/veomni-ep16-8k.yaml) | [CSV](assets/qwen35-a3-ep16/torch-fsdp2-adamw-rerun/steps.csv) | [审计汇总](assets/qwen35-a3-ep16/torch-fsdp2-adamw-rerun/audit-summary.json) |
| Hyper FSDP＋AdamW | [YAML](assets/qwen35-a3-ep16/hyper-fsdp-adamw/veomni-ep16-8k.yaml) | [CSV](assets/qwen35-a3-ep16/hyper-fsdp-adamw/steps.csv) | [审计汇总](assets/qwen35-a3-ep16/hyper-fsdp-adamw/audit-summary.json) |
| Hyper FSDP＋Hyper Muon std | [YAML](assets/qwen35-a3-ep16/veomni-ep16-8k.yaml) | [CSV](assets/qwen35-a3-ep16/steps.csv) | [审计汇总](assets/qwen35-a3-ep16/audit-summary.json) |

数据为 32 个 Parquet 文件中的 4,096 条样本。每条包含两张图像与 20 帧视频，处理后为每 rank 8,192 个 token。YAML 中的路径已替换成占位路径，Torch FSDP2 复跑使用同一份训练配置。[数据 SHA256](assets/qwen35-a3-ep16/dataset.sha256) · [预训练配置与权重索引 SHA256](assets/qwen35-a3-ep16/model-config.sha256)

### 4.1 Hyper FSDP＋Hyper Muon std 的 Level0 Profiling

Hyper Muon std 实验在第 17–19 步预热 profiler。下表取第 20、21 步 rank 0 的 CANN 时间分解均值，原始 CSV 使用从 0 开始的步号 19、20。计算、未重叠通信与空闲对应 CANN 的 Computing、Communication(Not Overlapped) 和 Free。MegaMoE 的 SHMEM 通信在融合 kernel 内执行，这段时间计入 Computing。

| 方案 | 计算（s） | 未重叠通信（s） | 空闲（s） | 逐步分析 CSV |
| --- | ---: | ---: | ---: | --- |
| Native EP16 | 2.942 | 2.898 | 0.597 | [step_trace_time](assets/qwen35-a3-ep16/native-step-trace.csv) |
| MegaMoE B0 | 4.521 | 0.653 | 0.455 | [step_trace_time](assets/qwen35-a3-ep16/mega-b0-step-trace.csv) |
| MegaMoE HotReplica | 3.418 | 0.795 | 0.418 | [step_trace_time](assets/qwen35-a3-ep16/mega-hot-step-trace.csv) |

## 5. MoE 层路由专家加速比

用 Hyper FSDP＋Hyper Muon std 的第 20、21 步 rank 0 Level0 时间线，按层号对齐 40 个语言 MoE 层。每个方案的前向、重算和反向各有 80 个样本。每个阶段按 `mlp.experts` 首尾关联的 NPU 事件间隔计时，包含期间的通信和等待。完整 MoE 层还包含 Router、共享专家和外层 FSDP 的开销。[逐层 profiler CSV](assets/qwen35-a3-ep16/moe-routed-expert-spans-rank0.csv)

| 方案 | 前向（ms/层） | 重算（ms/层） | 反向（ms/层） | 合计（ms/层） | 相对 Native 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native EP16 | 25.06 | 25.54 | 31.25 | 81.85 | 1.00× |
| MegaMoE B0 | 18.97 | 18.20 | 22.48 | 59.65 | 1.37× |
| MegaMoE HotReplica | 12.80 | 13.40 | 9.35 | 35.55 | 2.30× |

开启副本后，相对 B0 的路由专家合计加速为 **1.68×**。收益最大的是反向，从 22.48 ms/层降到 9.35 ms/层，加速 **2.41×**。
