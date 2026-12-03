# HY106 Mega-Muon 实测记录

2026-12-03 在 Ascend910_9382 上的实测摘录。分析表、原始设备事件和分批布局都在这个目录。普通 Python 3 即可读取。训练配置为两机 32 卡、12K 序列、GBS 32、EP16/EDP2、稠密 FSDP32、24 层学生和 17 层冻结教师，使用真实初始权重、两份固定捕获输入、CANN 9.1 和 torch_npu 2.7.1.post8。

## 整步 3% 的预算

当前最直接的基准是固定部分 Swap 策略的 32 卡同进程对照。两臂每 rank 每方向搬运 7.906 GiB，常驻 FP32 动量 4.686 GiB，实际有数据的 Swap 分区为 4 个。全作业物理显存峰值为 57.96 GiB。两臂按完整训练步切换，取每步最慢 rank 耗时，12 对正式样本按输入和顺序配对。 [对照原始统计](measurements.json)

| 指标 | HMC 本地融合 NS + HP master 重叠 | Distributed Mega-Muon | 降幅 | 配对分块 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 整步 | 10,990.96 ms | 10,838.82 ms | 152.14 ms，1.38% | 127.6 至 175.3 ms |
| 完整 Muon | 1,494.70 ms | 1,324.08 ms | 170.62 ms，11.42% | 163.5 至 177.6 ms |

整网目标按耗时下降 $1 - T_{\mathrm{candidate}} / T_{\mathrm{master}}$ 定义。以上述 master 为分母，3% 对应 **10,661.23 ms/步**，比当前 owner 路径还需省 **177.59 ms/步**。若其余阶段耗时持平，且 Muon 缩短全部暴露到整步，完整 Muon 需降至 **1,146.49 ms**，较当前再省 **13.41%**。 [预算与配对区组](measurements.json)

实际 master 臂使用从 HP `bdf5047f02ec` 原样载入的 `_MuonCrossPartitionPipeline` 和 `compute_backend="hyper_multicore"`。owner 臂用 `distributed_mega_muon`、`balanced`，合并交换关闭。共用的运行树为 HMC `b386942e82be`、HP `45c7d466430d`，两树分支均为 `perf/muon-edp2-critical-path`。EDP2 的 master 路径实跑 35 次 all-gather 和 69 次 broadcast，owner 路径实跑 62 次 all-to-all。FSDP32 侧分别为 18 次 all-gather 加 333 次 broadcast、36 次 all-to-all。 [源码指纹与运行口径](measurements.json)

## 关键路径的直接证据

`size` 和 `balanced` 的全量 Swap 对照沿用 HMC `e138c13ae0b0`、HP `5474140eb5fb`。每步在 12 个分区各完成一次 H2D 和 D2H，每 rank 每方向 12.593 GiB。以下两组分别用相同的回放输入对照。专家计算耗时按每个 EDP2 组逐批取最慢 owner、累加后再对 16 组取平均。首个 FSDP32 等待结束的时刻和完整 Muon 耗时取 32 rank 的最大值。 [分组统计](measurements.json)

| `size` 到 `balanced` | 输入阶段 0 | 输入阶段 1 |
| --- | ---: | ---: |
| 专家计算缩短 | 76.6 ms | 75.6 ms |
| 首个 FSDP32 收发等待结束 | 提前 1.6 ms | 推迟 37.1 ms |
| 完整 Muon | 缩短 21.3 ms | 增加 5.4 ms |

在 `balanced` 的两个采样步，rank 6 和 rank 15 分别暴露了 660.1 ms 和 771.8 ms 的预取等待，其中 176.3 ms 和 242.6 ms 分别与同 arena 前一分区的 D2H 重叠，其余几乎都与本分区 H2D 重合。两个 EDP2 对端 rank 22 和 rank 31 分别暴露了 581.5 ms 和 602.8 ms 的 dispatch 加 return 等待。提前到达 FSDP32 的 rank 首次交换最多等待 480.5 ms 和 573.6 ms。时间沿各 rank 自己的 Muon 起点归零，HCCL 区间来自计算流上的 `Work.wait()`，相关 rank 的等待存在重叠。 [双 rank 时间线](wait-timeline.png) · [192 份 rank-step 设备事件](wait-trace.json.gz)

返回打包的跨 rank 中位数约从 11.9 ms 增至 28 ms，参数写回则从约 75 ms 降至约 71 ms。后续 18 步关闭逐批插桩，`balanced` 平均增加 8.2 ms 完整 Muon 耗时，配对 95% 区间为 −8.7 至 +25.1 ms。更长的 136 步全量 Swap 作业按统一慢步口径保留 52 对，约省 6.2 ms，节省区间为 1.2 至 11.0 ms。两个正式窗口共同限定了收益量级。 [短样本与长样本](measurements.json)

## 已测候选与适用范围

| 候选 | 实测结果 | 可用于判断 |
| --- | --- | --- |
| EDP2 合并 dispatch 与 return，跨两机各一张卡 | 对端 BF16 字节相同，HCCL 62 次降至 33 次。完整专家 Muon 821.56 降到 791.93 ms，24 对全赢。两 rank 的 92 参数连续三步数值逐位对齐 | 合并交换在双卡完整专家回放中成立 |
| 同一合并交换，32 卡全量 Swap | 一次四方案作业中 Muon 从 2,077.83 增到 2,091.37 ms。另一作业中同方向变化为 2,272.13 增到 2,282.48 ms | 大量 Swap 时以实际可见等待判断流水节省 |
| 同一合并交换，32 卡部分 Swap | 同一作业内完整 Muon 省 16.14 ms，分块区间 9.58 至 24.67 ms。整步省 49.44 ms，分块区间 −17.34 至 165.68 ms | 量级来自单独的 owner/paired 作业。与 master 的总收益需用同一对照测量 |
| W13 `(8,2816,4096)`，A3 单卡 | 专用 B4 融合 NS 19.16 ms，测得最快的通用多轮任务图 24.60 ms，输出逐位对齐 | B4 是当前大形状的计算对照 |
| 只把 W13 B4 改为 B1，32 卡全量 Swap | 诊断步专家计算增加 53.8 至 55.1 ms，正式窗口完整 Muon 平均增加 15.5 ms，95% 区间 −2.9 至 33.9 ms | 计算耗时变化有一部分被等待和重叠吸收 |
| 部分动量常驻，32 卡 | 通用 owner 路径整步 11.76 降到 10.98 s，每方向 12.593 降到 7.906 GiB，物理 HBM 峰值 52.64 升到 56.92 GiB | 买到的是 Swap Muon 的搬运收益，3% 对照的两臂共用同一驻留策略 |

双卡回放、单卡形状、全量 Swap 和部分 Swap 的各次作业及实际计数均在 [测量数据](measurements.json) 中。

## 供后续分析的问题

1. **部分 Swap 下的关键路径。** 先从相同驻留策略的 master 和当前 owner 对照补齐逐批事件。需要跟踪 EDP2 最后一次返回与权重写回、随后的首次 FSDP32 等待和稠密尾部。用同一 rank 的完成时间和同一回放步的 rank-max 估算可收回时间。现有逐批设备事件来自全量 Swap，部分 Swap 保留了正式对照和实际搬运计数。
2. **owner 回包与执行顺序。** 以 `pack_updates` / `_pack_return` 为入口，评估按 peer 直接生成返回分片能省去的读取、布局转换和写入，再看独立 W13 四专家 wave 能否更早回传。用逐批 ready、send 及 apply 时刻检查是否提前 EDP2 收尾。比较新增 HBM、BF16 舍入、FP32 权重与动量、跨批 buffer 复用和空 owner 的处理。简化回包的收益以实际暴露时间为预算。全量 Swap 观测到的 28 ms 回包中位耗时给出了候选的量级，距约 178 ms 的差额还需找更大的暴露项。 [常规回包实现](../../../hyper_multicore/modules/mega_muon/distributed.py#L104) · [合并交换实现](../../../hyper_multicore/modules/mega_muon/paired.py#L32)
3. **继续找足量增益。** 用部分 Swap 时间线判断 FSDP32 是否还有独立的稠密收发和写回尾部，或 W13 专用 B4 是否在慢 rank 持续暴露。依据已见等待决定考察稠密返回布局、专家流水提前回包或专用 NS 的下一项。候选通过双卡真实形状和数值筛选后，用 32 卡同进程、同一 Swap 驻留和 HBM 预算复测 master、现有 owner、候选三组。目标看整步降幅和配对区间，另记完整 Muon、最慢 rank、峰值 HBM 和 allocator 重试。

## 文件和字段

[measurements.json](measurements.json) 的 `provenance` 记录每组作业 ID、结果指纹、可用的运行版本、调度和终态，`captures` 保留归档统计数字。`full_swap_balanced_plan_step6` 含 16 个 EDP2 组的形状、owner、wire 长度和 packed 分区，参数用 optimizer group 内索引标识。文件还含 rank 0 的 FSDP32 分批样本。

| 数据键 | 作业 | 用途 |
| --- | --- | --- |
| `partial_master_32` | `20261203-202812-e8d3bd` | 固定部分 Swap 的 3% 分母及实际配对结果 |
| `full_master_32` | `20261203-193024-cc58fb` | 固定全量 Swap 的 master 对照与慢步敏感性 |
| `full_swap_owner_32` | `20261203-180953-f82b45` | `size` / `balanced` 长样本与原始 75.6 ms 对比 |
| `full_swap_wait_32` | `20261203-211506-b7f278` | 6 个有插桩诊断步、18 个正式步与 32 rank 等待分解 |
| `return_staging_32` | `20261203-194627-948ed5` | 合并收发和三 staging 四组对照 |
| `paired_exchange_2` | `20261203-195102-e783ba` | 跨两机双卡的实际流量、计时和数值 |
| `ns_shapes_1` | `20261203-200144-22cb34` | 单卡逐形状融合 NS 和任务图采样 |
| `ns_tiling_2` | `20261203-193212-e3cc8c` | 双卡 W13 tiling、owner 和尾部调度筛选 |
| `swap_residency_32` | `20261203-200502-685898` | 两份独立常驻配置以及各自 owner/paired 配对结果 |

[wait-trace.json.gz](wait-trace.json.gz) 提供 Chrome Trace Events 格式，`pid = 100 * step + rank`，`ts` 和 `dur` 单位为微秒。事件参数包括分片组、批次和 Swap 分区。可在本地解压后用 Perfetto 查看，或用 Python 标准库读取。

```sh
sha256sum -c SHA256SUMS
python3 - <<'PY'
import gzip
import json
from pathlib import Path

record = json.loads(Path("measurements.json").read_text())
print(record["target_budget"])
sample = record["captures"]["full_swap_wait_32"]["traces"]["6"]
for rank in (6, 22):
    stats = sample["ranks"][rank]
    print(rank, stats["expert"], stats["waits"])
with gzip.open("wait-trace.json.gz", "rt") as stream:
    events = json.load(stream)["traceEvents"]
copy_events = [e for e in events if e.get("pid") == 606 and e["name"] in ("H2D", "D2H")]
print([(e["name"], e["args"]["partition"], round(e["dur"] / 1000, 2)) for e in copy_events])
PY
```
