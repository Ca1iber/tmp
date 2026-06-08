# A Better FlashAttention Minimal

This repository is an optimized fork of
[tspeterkim/flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal).
The goal is still educational: keep the code small enough to read, while pushing
the minimal FlashAttention forward kernel closer to a practical CUDA
implementation.

Compared with the upstream version, this repo focuses on an FP16 forward path,
cooperative row-level threading, packed global memory transport, shared-memory
layout tuning, and Nsight Compute driven optimization.

## Project Layout

The main project lives in `flash-attention-minimal/`.

| Path | Purpose |
| --- | --- |
| `flash-attention-minimal/flash.cu` | Core CUDA implementation. It contains the generic FP16 forward kernel and the V15 `d=64` specialized kernel with scalarized output accumulators. |
| `flash-attention-minimal/bench.py` | Benchmark script comparing this kernel with PyTorch `torch.nn.functional.scaled_dot_product_attention` backends. |
| `flash-attention-minimal/verify_fa2.py` | Correctness checker against a plain FP32 attention reference and PyTorch SDPA backends. |
| `flash-attention-minimal/ncu-rep-file/` | Nsight Compute `.ncu-rep` reports collected during the optimization process, including the V15 report. |

Tensor Core experiments are present in separate `tensor_*` files, but they are
not the focus of the current FP16 transport path.

## Requirements

- Linux with an NVIDIA GPU
- CUDA toolkit
- PyTorch with CUDA support
- Ninja, required by `torch.utils.cpp_extension.load`
- Nsight Compute, optional but recommended for reading the `.ncu-rep` files

The current local development target is RTX 3060 / `sm_86`.

## Usage

```bash
cd flash-attention-minimal
python verify_fa2.py
python bench.py
```

`bench.py` JIT-compiles `main.cpp` and `flash.cu` into a PyTorch extension, then
benchmarks the custom kernel against available PyTorch SDPA backends.

## Benchmark

### Upstream Baseline

The original upstream benchmark reports:

| Implementation | Runtime |
| --- | ---: |
| Upstream minimal attention, Self CPU time total | 11.452 ms |
| Upstream minimal attention, Self CUDA time total | 3.908 ms |

### Current V15 Runtime

Command:

```bash
python bench.py
```

Shape used by the benchmark:

| Parameter | Value |
| --- | ---: |
| Batch size | 16 |
| Heads | 12 |
| Sequence length | 64 |
| Head dimension | 64 |
| dtype | FP16 |

Measured runtime:

| Implementation | Runtime | Relative to V15 |
| --- | ---: | ---: |
| This repo V15 minimal attention | 247.40 us / 0.247 ms | 1.00x |
| PyTorch SDPA default | 46.78 us / 0.047 ms | 0.19x |
| PyTorch SDPA FLASH_ATTENTION | 46.66 us / 0.047 ms | 0.19x |
| PyTorch SDPA EFFICIENT_ATTENTION | 26.07 us / 0.026 ms | 0.11x |
| PyTorch SDPA MATH | 349.26 us / 0.349 ms | 1.41x |

The "Relative to V15" column is computed as `PyTorch runtime / V15 runtime`.
Values below `1.0x` mean the PyTorch backend is faster than this minimal kernel;
values above `1.0x` mean this minimal kernel is faster.

Using the upstream CUDA total as a rough reference, V15 improves from
`3.908 ms` to `0.247 ms`, about `15.8x` faster than the original minimal CUDA
baseline.

## Optimization Notes

The V15 kernel keeps the minimal implementation style but applies several
low-level CUDA optimizations:

- FP16 global-memory transport with FP32 accumulation.
- Four threads cooperate on one attention row.
- Q/K/V shared-memory layout is split by sub-lane and padded to reduce bank
  conflicts.
- Packed half4 loads and stores reduce global memory instruction count.
- The `d=64` path scalarizes the per-thread output accumulators as `o0..o15` to
  avoid local-memory spills from dynamic indexing.
- The output writeback path uses a 4x4 shuffle transpose so stores fill 32B
  sectors more efficiently.

Nsight Compute reports for intermediate versions are stored in
`flash-attention-minimal/ncu-rep-file/`.

## Limitations

- Forward pass only; no backward kernel is implemented.
- The current kernel assumes `N % 32 == 0`.
- The current FP16 path supports `d` in `{16, 32, 48, 64}`.
- V15 is optimized for the `d=64` path.
- This repository is educational and intentionally much smaller than production
  FlashAttention implementations.

## Upstream Credit

This project is based on
[tspeterkim/flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal),
which provides a compact and readable CUDA/PyTorch implementation of
FlashAttention.
