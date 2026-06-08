import os

# This benchmark targets the author's current RTX 3060 / sm_86 environment.
# Setting TORCH_CUDA_ARCH_LIST avoids the cpp_extension warning about implicit
# architecture selection and asks nvcc to emit only the cubin we need here.
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'  # suppress warning, target RTX 3060 (sm_86)

import warnings

# PyTorch changed the sdpa_kernel API across versions, and some versions emit a
# FutureWarning. The benchmark output is easier to read without those warnings.
warnings.filterwarnings('ignore', category=FutureWarning)

from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

# JIT-compile and load the C++/CUDA extension.
# main.cpp owns the pybind11 binding, while flash.cu implements
# minimal_attn.forward(q, k, v).
# -O2: keeps compile time reasonable while enabling normal optimization.
# -lineinfo: preserves source line mapping for Nsight Compute / Nsight Systems.
# -lnvToolsExt: links NVTX because flash.cu marks the forward range.
minimal_attn = load(
    name='minimal_attn',
    sources=['main.cpp', 'flash.cu'],
    extra_cuda_cflags=['-O2', '-lineinfo'],
    extra_ldflags=['-lnvToolsExt'],
)

# Benchmark shape.
# The current kernel fixes Br=Bc=32 and requires N to be divisible by 32; with
# seq_len=64, the inner loop scans two K/V tiles.
# head_embd=64 triggers the most optimized forward_kernel_d64 path.
# batch_size*n_head = 16*12 creates enough independent blocks so this is not
# dominated by an extremely small single-attention launch.
batch_size = 16
n_head = 12
seq_len = 64
head_embd = 64

q = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
k = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
v = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
print(f"dtype: {q.dtype}")

# Warmup absorbs one-time costs such as CUDA context initialization, first
# extension call overhead, and GPU clock ramp-up. Only NUM_RUNS timed iterations
# contribute to the reported average.
NUM_WARMUP = 5
NUM_RUNS = 75

# flash.cu can also time the kernel launch internally with CUDA events.
# When MEASURE_KERNEL_TIME=1, synchronize the Python warmup/run counts with the
# C++ side so the two timing views are easy to compare:
#   Python event time: extension call + kernel launch + kernel execution
#   C++ event time: closer to the kernel runtime itself
if os.environ.get('MEASURE_KERNEL_TIME') == '1':
    os.environ.setdefault('MEASURE_KERNEL_SKIP', str(NUM_WARMUP))
    os.environ.setdefault('MEASURE_KERNEL_ITERS', str(NUM_RUNS))

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)


def benchmark(label, fn):
    """Measure the average GPU elapsed time of fn with CUDA events, in us."""
    print(f"Warming up {label} ({NUM_WARMUP} runs)...")
    for _ in range(NUM_WARMUP):
        fn()
    torch.cuda.synchronize()

    print(f"Running {label} ({NUM_RUNS} iterations)...")
    total_time_us = 0.0
    for _ in range(NUM_RUNS):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        total_time_us += start.elapsed_time(end) * 1000  # ms -> us

    avg_time_us = total_time_us / NUM_RUNS
    print(f"{label}: {avg_time_us:.2f} us ({avg_time_us / 1000:.3f} ms)")
    return avg_time_us


def sdpa_backend_context(backend):
    """
    Compatibility wrapper for SDPA backend selection across PyTorch versions.

    Newer versions accept sdpa_kernel(backends=[...]); older versions accept a
    single backend argument. backend=None uses PyTorch's default dispatch policy.
    """
    if backend is None:
        return nullcontext()
    try:
        return sdpa_kernel(backends=[backend])
    except TypeError:
        return sdpa_kernel(backend)


def benchmark_sdpa(label, backend=None):
    """Benchmark PyTorch scaled_dot_product_attention with one backend."""
    def run_sdpa():
        with sdpa_backend_context(backend):
            return F.scaled_dot_product_attention(q, k, v)

    try:
        avg_us = benchmark(label, run_sdpa)
    except Exception as exc:
        print(f"{label}: unavailable ({exc})")
        return None
    torch.cuda.synchronize()
    return avg_us


# Measure this repo's kernel first, then compare PyTorch SDPA backends against it.
# For avg_us / minimal_avg:
#   > 1 means the current kernel is faster than that PyTorch backend.
#   < 1 means the current kernel is slower than that PyTorch backend.
minimal_avg = benchmark("Minimal attention", lambda: minimal_attn.forward(q, k, v))

sdpa_default = benchmark_sdpa("PyTorch SDPA default")
sdpa_results = [("default", sdpa_default)]

# Force each PyTorch SDPA backend when available. Backend availability depends on
# the PyTorch/CUDA/cuDNN versions, GPU architecture, and input shape.
for backend_name in [
    "FLASH_ATTENTION",
    "EFFICIENT_ATTENTION",
    "CUDNN_ATTENTION",
    "MATH",
]:
    backend = getattr(SDPBackend, backend_name, None)
    if backend is None:
        continue
    avg_us = benchmark_sdpa(f"PyTorch SDPA {backend_name}", backend)
    sdpa_results.append((backend_name, avg_us))

for label, avg_us in sdpa_results:
    if avg_us is not None:
        print(f"Speedup vs PyTorch SDPA {label}: {avg_us / minimal_avg:.2f}x")
