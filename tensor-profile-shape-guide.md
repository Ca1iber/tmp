# Tensor Bench 多 Shape Profiling 选择指南

当前 `flash-attention-minimal/tensor_bench.py` 一次运行会依次 benchmark 4 组参数：

| shape id | batch_size | n_head | seq_len | head_embd |
|---:|---:|---:|---:|---:|
| 0 | 16 | 12 | 64 | 64 |
| 1 | 512 | 12 | 64 | 64 |
| 2 | 16 | 12 | 512 | 64 |
| 3 | 512 | 12 | 512 | 64 |

每一组参数都会运行：

```text
5 次 warmup
75 次 timed run
```

因此每组会触发 80 次 `forward_kernel_tc` launch。

## 1. 当前脚本下的 launch-skip 规则

Nsight Compute 的 `--launch-skip` 是按匹配到的 kernel launch 数量跳过。

当前只 profile `forward_kernel_tc` 时，四组 shape 的 launch 范围如下：

| shape id | 参数 | launch 范围 | profile 第 1 次 timed launch 的 `--launch-skip` |
|---:|---|---:|---:|
| 0 | B=16, N=64 | 0 - 79 | 5 |
| 1 | B=512, N=64 | 80 - 159 | 85 |
| 2 | B=16, N=512 | 160 - 239 | 165 |
| 3 | B=512, N=512 | 240 - 319 | 245 |

解释：

```text
shape 0: 跳过 5 次 warmup，所以 skip = 5
shape 1: 先跳过 shape 0 的 80 次，再跳过 shape 1 的 5 次 warmup，所以 skip = 80 + 5 = 85
shape 2: skip = 80 * 2 + 5 = 165
shape 3: skip = 80 * 3 + 5 = 245
```

## 2. Profile 某一组 shape 的命令

### 2.1 Profile shape 0: B=16, N=64

```bash
cd flash-attention-minimal

ncu \
  --target-processes all \
  --kernel-name regex:forward_kernel_tc \
  --launch-skip 5 \
  --launch-count 1 \
  --section SourceCounters \
  --section SchedulerStats \
  --section LaunchStats \
  --force-overwrite \
  -o tensor-ncu-rep-file/v4.6_t_b16_n64_source_stall \
  python tensor_bench.py
```

### 2.2 Profile shape 1: B=512, N=64

```bash
cd flash-attention-minimal

ncu \
  --target-processes all \
  --kernel-name regex:forward_kernel_tc \
  --launch-skip 85 \
  --launch-count 1 \
  --section SourceCounters \
  --section SchedulerStats \
  --section LaunchStats \
  --force-overwrite \
  -o tensor-ncu-rep-file/v4.6_t_b512_n64_source_stall \
  python tensor_bench.py
```

### 2.3 Profile shape 2: B=16, N=512

```bash
cd flash-attention-minimal

ncu \
  --target-processes all \
  --kernel-name regex:forward_kernel_tc \
  --launch-skip 165 \
  --launch-count 1 \
  --section SourceCounters \
  --section SchedulerStats \
  --section LaunchStats \
  --force-overwrite \
  -o tensor-ncu-rep-file/v4.6_t_b16_n512_source_stall \
  python tensor_bench.py
```

### 2.4 Profile shape 3: B=512, N=512

```bash
cd flash-attention-minimal

ncu \
  --target-processes all \
  --kernel-name regex:forward_kernel_tc \
  --launch-skip 245 \
  --launch-count 1 \
  --section SourceCounters \
  --section SchedulerStats \
  --section LaunchStats \
  --force-overwrite \
  -o tensor-ncu-rep-file/v4.6_t_b512_n512_source_stall \
  python tensor_bench.py
```

## 3. 为什么不建议一个 ncu-rep profile 四组 shape

一个 `.ncu-rep` 理论上可以包含多次 kernel launch，甚至可以包含四组参数的全部 launch。

但不建议这么做：

- `tensor_bench.py` 四组一共会触发 320 次 `forward_kernel_tc` launch。
- `SourceCounters` 需要 replay，多 profile 几个 launch 就会明显变慢。
- 一个 report 里混入多个 shape 后，很难快速判断每个 kernel instance 对应哪组参数。
- 后续对比 v4.4/v4.6 时，单 shape 单 report 更清晰。

推荐做法：

```text
一个 shape 对应一个 ncu-rep。
每个 ncu-rep 只 profile 该 shape 的一个代表 launch。
```

## 4. 推荐的后续改进

后续可以给 `tensor_bench.py` 增加一个环境变量，例如：

```bash
TENSOR_BENCH_SHAPE=0 python tensor_bench.py
TENSOR_BENCH_SHAPE=1 python tensor_bench.py
TENSOR_BENCH_SHAPE=2 python tensor_bench.py
TENSOR_BENCH_SHAPE=3 python tensor_bench.py
```

这样 profiling 时就不需要使用 `85/165/245` 这种跨 shape 的 skip 值。

如果实现了这个环境变量，profile 任意 shape 都可以统一写成：

```bash
TENSOR_BENCH_SHAPE=2 ncu \
  --target-processes all \
  --kernel-name regex:forward_kernel_tc \
  --launch-skip 5 \
  --launch-count 1 \
  --section SourceCounters \
  --section SchedulerStats \
  --section LaunchStats \
  --force-overwrite \
  -o tensor-ncu-rep-file/v4.6_t_b16_n512_source_stall \
  python tensor_bench.py
```

此时：

```text
--launch-skip 5
```

永远表示跳过当前 shape 的 5 次 warmup，profile 第 1 次 timed launch。

## 5. 对比时优先看的 shape

建议 profiling 顺序：

| 优先级 | shape | 目的 |
|---:|---|---|
| 1 | B=16, N=64 | 与旧版默认 benchmark 和历史 NCU 报告对齐 |
| 2 | B=16, N=512 | 观察长序列下 `Tc` 增大后的内层 KV loop 瓶颈 |
| 3 | B=512, N=64 | 观察 batch/head plane 数量增大后的并行度收益 |
| 4 | B=512, N=512 | 观察并行度充足时长序列瓶颈是否仍然存在 |

重点指标：

```text
gpu__time_duration.sum
launch__grid_size
launch__waves_per_multiprocessor
launch__registers_per_thread
smsp__pcsamp_warps_issue_stalled_barrier
smsp__pcsamp_warps_issue_stalled_wait
smsp__pcsamp_warps_issue_stalled_long_scoreboard
smsp__issue_active.avg.pct_of_peak_sustained_active
smsp__warps_eligible.avg.per_cycle_active
memory_l1_wavefronts_shared
memory_l2_theoretical_sectors_global
```
