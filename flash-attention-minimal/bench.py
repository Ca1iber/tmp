import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'  # suppress warning, target RTX 3060 (sm_86)

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

# Load the CUDA kernel as a python module
minimal_attn = load(
    name='minimal_attn',
    sources=['main.cpp', 'flash.cu'],
    extra_cuda_cflags=['-O2', '-lineinfo'],
    extra_ldflags=['-lnvToolsExt'],
)

# Use small model params, otherwise slower than manual attention. See caveats in README.
batch_size = 16
n_head = 12
seq_len = 64
head_embd = 64

q = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
k = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
v = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
print(f"dtype: {q.dtype}")

NUM_WARMUP = 5
NUM_RUNS = 75

if os.environ.get('MEASURE_KERNEL_TIME') == '1':
    os.environ.setdefault('MEASURE_KERNEL_SKIP', str(NUM_WARMUP))
    os.environ.setdefault('MEASURE_KERNEL_ITERS', str(NUM_RUNS))

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)


def benchmark(label, fn):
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
    if backend is None:
        return nullcontext()
    try:
        return sdpa_kernel(backends=[backend])
    except TypeError:
        return sdpa_kernel(backend)


def benchmark_sdpa(label, backend=None):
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


minimal_avg = benchmark("Minimal attention", lambda: minimal_attn.forward(q, k, v))

sdpa_default = benchmark_sdpa("PyTorch SDPA default")
sdpa_results = [("default", sdpa_default)]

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
