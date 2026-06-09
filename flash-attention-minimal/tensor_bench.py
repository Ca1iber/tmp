import os

os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

import shutil
import subprocess
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load


warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent

NUM_WARMUP = 5
NUM_RUNS = 75

os.environ.setdefault("MEASURE_KERNEL_TIME", "1")
os.environ.setdefault("MEASURE_KERNEL_SKIP", str(NUM_WARMUP))
os.environ.setdefault("MEASURE_KERNEL_ITERS", str(NUM_RUNS))

tensor_attn = load(
    name="minimal_attn_tensor_bench",
    sources=[str(ROOT / "main.cpp"), str(ROOT / "tensor_flash.cu")],
    extra_cuda_cflags=["-O2", "-lineinfo"],
    extra_ldflags=["-lnvToolsExt"],
)


def print_tensor_core_usage(module):
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        print("Tensor Core SASS check: unavailable (cuobjdump not found)")
        return

    so_path = Path(module.__file__).resolve()
    result = subprocess.run(
        [cuobjdump, "--dump-sass", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    hmma_lines = [line.strip() for line in result.stdout.splitlines() if "HMMA" in line]
    print(f"Tensor Core SASS check: {'PASS' if hmma_lines else 'FAIL'}")
    print(f"  extension: {so_path}")
    print(f"  HMMA instruction count: {len(hmma_lines)}")
    if hmma_lines:
        print(f"  sample: {hmma_lines[0]}")


print_tensor_core_usage(tensor_attn)

batch_size = 16
n_head = 12
seq_len = 64
head_embd = 64

q = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
k = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
v = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
print(f"dtype: {q.dtype}")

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
        total_time_us += start.elapsed_time(end) * 1000.0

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


tensor_avg = benchmark("Tensor attention wall time", lambda: tensor_attn.forward(q, k, v))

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
        print(f"Speedup vs PyTorch SDPA {label}: {avg_us / tensor_avg:.2f}x")
