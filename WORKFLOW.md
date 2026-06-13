# AI Workflow Guide

## 1. Repository Structure

This repository contains two parallel FlashAttention development workflows.

### 1.1 Standard Workflow

The standard workflow does not use Tensor Core as the main compute path.

Core file:

- `flash-attention-minimal/flash.cu`

This is the primary kernel implementation file for the standard path.

The original main development line continues to be the standard workflow. Standard versions keep using the `vXX` format. Since the latest standard report version is `v15`, the next standard version must be `v16`.

### 1.2 Tensor Core Workflow

The Tensor Core workflow is separated by the `tensor_` prefix.

Core file:

- `flash-attention-minimal/tensor_flash.cu`

Tensor Core related scripts and report files follow the same workflow rules as the standard path. When a `tensor_` counterpart exists, use the Tensor Core counterpart for Tensor Core work.

Tensor Core development must happen on a separate Git branch created from the latest commit at the time this workflow split is introduced. The original main line remains the standard workflow line, while the Tensor Core branch is used only for Tensor Core optimization.

Tensor Core versions use the independent `vYY_t` format, where `YY` starts from `1`. Tensor Core version numbers are independent of standard `vXX` version numbers. For example, the first Tensor Core optimization version is `v1_t`, not `v16_t`.

### 1.3 Shared Workflow Convention

Both workflows follow the same development sequence:

1. Modify the kernel.
2. Verify numerical correctness.
3. Benchmark performance.
4. Collect Nsight Compute reports.
5. Commit only after the user confirms the benchmark data and NCU metrics.

Unless otherwise stated, this document explains the process using the standard workflow. The Tensor Core workflow follows the same rules with `tensor_` prefixed files where applicable.

The two workflows share the same process but not the same version sequence:

- Standard workflow: `vXX`, continuing from `v15` to `v16`, `v17`, and so on.
- Tensor Core workflow: `vYY_t`, starting from `v1_t`, then `v2_t`, `v3_t`, and so on.

## 2. File Responsibilities

### 2.1 `flash-attention-minimal/flash.cu`

Core kernel file for the standard workflow.

All standard-path performance optimization should be implemented here. Changes to tiling strategy, shared memory layout, vectorized loads/stores, register blocking, online softmax logic, warp-level reductions, and memory coalescing behavior belong in this file unless the user explicitly requests otherwise.

### 2.2 `flash-attention-minimal/tensor_flash.cu`

Core kernel file for the Tensor Core workflow.

Tensor Core specific optimization should be implemented here. This includes WMMA usage, Tensor Core tile mapping, fragment loading/storing, Tensor Core accumulation strategy, and Tensor Core specific shared-memory layout changes.

### 2.3 `flash-attention-minimal/bench.py`

Performance benchmark script for the standard workflow.

This script is used to measure kernel execution time and compare the current implementation against the relevant baseline or reference backend. After every numerically correct kernel change, run this script and record the timing data and comparison percentages.

### 2.4 `flash-attention-minimal/verify_fa2.py`

Numerical verification script for the standard workflow.

This script checks whether the custom kernel output stays within the tolerated error range compared with the reference implementation. It must be run after every kernel modification and before any benchmark or profiling step.

### 2.5 `flash-attention-minimal/ncu-rep-file/`

Nsight Compute report directory for the standard workflow.

This directory stores `.ncu-rep` files for different optimization versions. Before generating a new report, the AI must read the existing filenames in this directory and follow the established naming format. Do not invent a report naming format without checking the existing files first.

Current examples include names such as:

- `baseline_fa2.ncu-rep`
- `v11_shared_segment_padding.ncu-rep`
- `v12_rotated_shared_store_full.ncu-rep`
- `v15_scalarized_oreg_d64_full.ncu-rep`

For Tensor Core work, apply the same rule to the Tensor Core report directory when present, such as `flash-attention-minimal/tensor-ncu-rep-file/`.

For every report directory, the first `.ncu-rep` file must be the baseline report. Name it with the `baseline` prefix before adding versioned reports.

Tensor Core reports must use the independent Tensor Core version format:

- Standard report example: `v16_some_standard_change.ncu-rep`
- Tensor Core report example: `v1_t_initial_wmma_qk.ncu-rep`

Do not derive Tensor Core report versions from the standard `vXX` sequence.

For Tensor Core work, `tensor_bench.py` benchmarks multiple shapes in one run. A Tensor Core `.ncu-rep` file therefore represents one version under one specific shape, not the whole version across all benchmark shapes. Tensor Core NCU report filenames must include the profiled shape immediately after the version:

```text
vYY_t_b{B}_n{N}_{suffix}.ncu-rep
```

Examples:

- `v4.6_t_b16_n64_source_stall.ncu-rep`
- `v4.6_t_b512_n64_source_stall.ncu-rep`
- `v4.6_t_b16_n512_source_stall.ncu-rep`
- `v4.6_t_b512_n512_source_stall.ncu-rep`

The shape tag uses:

- `b{B}` for `batch_size`.
- `n{N}` for `seq_len`.

Do not omit the shape tag for Tensor Core reports generated from `tensor_bench.py`.

The final suffix must describe the purpose of the profiling run:

- For a macro profile used to locate the main optimization direction, use the optimization method or version theme, such as `grid_tr`, `shared_padding`, or `splitq_2wg`.
- For a targeted investigation of a specific small area, use the concrete investigation scope, such as `source_stall`, `bank_conflict`, `occupancy`, `liverange`, or `global_load`.

Do not use one Tensor Core NCU report as the representative profile for an entire version unless it is explicitly documented which shape it represents.

### 2.6 `flash-attention-minimal/tensor_bench.py`

Performance benchmark script for the Tensor Core workflow.

This script prints runtime for the Tensor Core kernel and PyTorch comparison backends across the configured benchmark shapes. The current Tensor Core benchmark shape set is:

| B | nh | N | d |
|---:|---:|---:|---:|
| 16 | 12 | 64 | 64 |
| 512 | 12 | 64 | 64 |
| 16 | 12 | 512 | 64 |
| 512 | 12 | 512 | 64 |

When collecting Tensor Core NCU reports from this script, treat each shape as an independent profiling target and save one report per shape.

### 2.7 `flash-attention-minimal/tensor-md-report/`

Markdown report directory for Tensor Core version summaries.

After benchmarking and profiling a Tensor Core version, create one version-level markdown report named with the version:

```text
flash-attention-minimal/tensor-md-report/vYY_t.md
```

Example:

```text
flash-attention-minimal/tensor-md-report/v4.6_t.md
```

This report must summarize all benchmark shapes for that version, including runtime, speedup, related optimization problems, resolved issues, remaining bottlenecks, and the NCU report filenames used for each shape.

## 3. Standard Development Flow

After every kernel modification, the AI must execute the following steps in order.

### 3.1 Modify `flash-attention-minimal/flash.cu`

Before editing, state exactly which file and which code region will be modified, then wait for user confirmation.

Only make scoped changes related to the current optimization target. Do not perform unrelated refactors.

### 3.2 Run Numerical Verification

Compile and run:

```bash
python verify_fa2.py
```

Run this from the appropriate project directory, normally `flash-attention-minimal/`.

The AI must confirm that numerical verification passes before continuing. If verification fails, stop and debug the correctness issue. Do not run benchmarks or profiling while correctness is broken.

### 3.3 Run Benchmark

After numerical verification passes, run:

```bash
python bench.py
```

Record the execution time, baseline comparison, and any relevant shape-specific results printed by the script.

For Tensor Core work, run the Tensor Core benchmark:

```bash
python tensor_bench.py
```

Record all printed shapes separately. Do not collapse the four Tensor Core benchmark shapes into one version-level number.

### 3.4 Collect Nsight Compute Report

Use `ncu` to collect a report for the modified kernel.

Before generating the report:

1. Read existing filenames in `flash-attention-minimal/ncu-rep-file/`.
2. If the report directory has no baseline report yet, generate the first report with the `baseline` prefix.
3. If a baseline report already exists, confirm the next version number and naming pattern.
4. Save the new `.ncu-rep` file using the established format.

The AI must not guess the report filename format.

For Tensor Core work using `tensor_bench.py`, collect separate NCU reports for the four benchmark shapes. Each report filename must include the Tensor Core version, shape tag, and profiling suffix:

```text
tensor-ncu-rep-file/vYY_t_b16_n64_{suffix}.ncu-rep
tensor-ncu-rep-file/vYY_t_b512_n64_{suffix}.ncu-rep
tensor-ncu-rep-file/vYY_t_b16_n512_{suffix}.ncu-rep
tensor-ncu-rep-file/vYY_t_b512_n512_{suffix}.ncu-rep
```

The suffix selection follows the rule in section 2.5: use the optimization method for macro profiling, and use the concrete investigation scope for targeted profiling.

### 3.5 Git Commit

Commit only after:

1. `verify_fa2.py` passes.
2. `bench.py` results have been shown to the user.
3. Relevant NCU metrics have been shown to the user.
4. The user confirms that the benchmark data and NCU metrics are acceptable.

Standard commits stay on the standard main line. Tensor Core commits must be made on the Tensor Core branch created from the workflow split point.

## 4. Git Commit Format

Each commit must contain a title line and a detailed body.

### 4.1 Description

The title line must be written in Chinese. It must be one sentence summarizing the core change and must end with the version number in `(vXX)` format.

Example:

```text
增加 shared memory padding 以消除 store 侧 bank conflict (v11)
```

For Tensor Core commits, use the independent `(vYY_t)` format.

Example:

```text
为 Tensor Core 路径增加 WMMA QK tile 计算 (v1_t)
```

### 4.2 Comments

The commit body must be written in Chinese and must include the following five sections.

#### 1. 上一版本未解决的问题

说明上一版本还存在什么性能或正确性问题。问题描述必须具体，不能只写“性能较差”或“需要优化”。

#### 2. 问题产生的原因

说明问题产生的直接原因，包括：

- 问题出现在什么代码位置，必须尽量写明文件、函数和关键代码行。
- 是什么访存模式、计算方式、同步方式、资源使用方式或数据布局导致了该问题。
- 哪些 benchmark 或 Nsight Compute 指标证明了这个判断。

#### 3. 本次采用的解决方法

说明本次改动采用了什么方法，包括：

- 修改了哪一段代码。
- 改成了什么实现方式。
- 该方法针对的是上一节定位出的哪个具体问题。

#### 4. 方法为什么可以解决问题

解释该方法能够解决问题的原理，包括：

- 该方法如何改变访存、计算、同步、资源使用或数据布局。
- 为什么这种改变能够降低上一版本暴露出的瓶颈。
- 如涉及 GPU 硬件行为，需说明相关硬件机制，例如 coalescing、bank conflict、warp 调度、Tensor Core tile 映射、寄存器压力或 occupancy trade-off。

#### 5. 数据验证

用数据验证本次改动是否解决了问题。必须包含：

- 当前版本 benchmark 数据。
- 与上一个版本 benchmark 数据的对比。
- 与定位问题密切相关的关键 Nsight Compute 指标对比。
- 若性能没有改善或出现回退，必须解释原因，并说明是否保留该改动。

只包含与本次优化密切相关的数据和指标。

For Tensor Core commits, the `数据验证` section must briefly record all four Tensor Core benchmark shapes separately according to the same requirements above. Each shape entry must include:

- Shape: `B`, `nh`, `N`, `d`.
- Tensor wall time.
- Kernel average time when available.
- PyTorch FLASH time.
- `vs FLASH`.
- PyTorch MATH time or `OOM`/`skipped` when unavailable.
- The corresponding `.ncu-rep` filename when NCU profiling was collected for that shape.

Keep the commit body concise, but do not use only one shape as evidence for the whole Tensor Core version.

### 4.3 Tensor Core Version Markdown Report

For every Tensor Core version that benchmarks multiple shapes, create a detailed markdown report in `flash-attention-minimal/tensor-md-report/`:

```text
flash-attention-minimal/tensor-md-report/vYY_t.md
```

The report must include:

1. Version and optimization summary.
2. The specific problem this version targets.
3. Runtime and speedup for each benchmark shape.
4. Shape-specific NCU findings and report filenames.
5. Which issues were improved or solved by the version.
6. Which bottlenecks remain and what the next investigation should target.
7. A final summary table with the following columns:

```text
B | nh | N | d | Tensor wall | kernel avg | FLASH | vs FLASH | MATH
```

Use this table style:

| B | nh | N | d | Tensor wall | kernel avg | FLASH | vs FLASH | MATH |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 12 | 64 | 64 | 136.35 us | 65.660 us | 46.67 us | 0.34x | 363.35 us |
| 512 | 12 | 64 | 64 | 2.336 ms | 2.058 ms | 1.255 ms | 0.54x | 10.878 ms |
| 16 | 12 | 512 | 64 | 3.134 ms | 2.973 ms | 0.604 ms | 0.19x | 8.986 ms |
| 512 | 12 | 512 | 64 | 97.975 ms | 96.287 ms | 19.587 ms | 0.20x | OOM |

## 5. AI Behavior Constraints

The AI must follow these constraints for this repository.

### 5.1 Edit Confirmation

Before every code change, the AI must tell the user:

- Which file will be modified.
- Which code region or function will be modified.
- What the intended change is.

The AI must wait for user confirmation before executing the edit.

### 5.2 Verification Comes Before Benchmarking

The AI must not skip `verify_fa2.py`.

The AI must not run `bench.py` before numerical verification passes.

### 5.3 Stop on Verification Failure

If numerical verification fails, the AI must stop the benchmark/profiling flow and debug correctness first.

No benchmark result should be treated as meaningful while correctness is broken.

### 5.4 NCU Report Naming

Before generating any `.ncu-rep` file, the AI must read the existing filenames in the relevant report directory.

For the standard workflow, check:

```text
flash-attention-minimal/ncu-rep-file/
```

For the Tensor Core workflow, check the Tensor Core report directory when used:

```text
flash-attention-minimal/tensor-ncu-rep-file/
```

The AI must not guess or invent the naming format.

### 5.5 Git Commit Requires User Confirmation

The AI must not commit immediately after generating benchmark or NCU data.

Before committing, the AI must show the user:

- Verification result.
- Benchmark data.
- Key NCU metrics.
- Proposed commit title and body.

The AI may commit only after the user confirms these details.
