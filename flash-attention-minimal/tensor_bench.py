import os

os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load


warnings.filterwarnings("ignore", category=FutureWarning)
sys.stdout.reconfigure(line_buffering=True)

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

SHAPES = [
    (16, 12, 64, 64),
    (512, 12, 64, 64),
    (16, 12, 512, 64),
    (512, 12, 512, 64),
]

SEPARATOR = "*" * 73
MATH_MAX_ATTENTION_ELEMENTS = 1_000_000_000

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
    try:
        return sdpa_kernel(backends=[backend])
    except TypeError:
        return sdpa_kernel(backend)


def benchmark_sdpa(backend_name, q, k, v):
    backend = getattr(SDPBackend, backend_name, None)
    label = f"PyTorch SDPA {backend_name}"
    if backend is None:
        print(f"{label}: unavailable")
        return backend_name, None
    if backend_name == "MATH":
        attention_elements = q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2]
        if attention_elements > MATH_MAX_ATTENTION_ELEMENTS:
            print(
                f"{label}: skipped "
                f"(attention matrix has {attention_elements:,} elements)"
            )
            return backend_name, None

    def run_sdpa():
        with sdpa_backend_context(backend):
            return F.scaled_dot_product_attention(q, k, v)

    try:
        avg_us = benchmark(label, run_sdpa)
    except Exception as exc:
        message = str(exc).splitlines()[0]
        if len(message) > 160:
            message = message[:160] + "..."
        print(f"{label}: unavailable ({message})")
        return backend_name, None
    torch.cuda.synchronize()
    return backend_name, avg_us


def run_shape(batch_size, n_head, seq_len, head_embd):
    print(
        "shape: "
        f"batch_size={batch_size}, n_head={n_head}, "
        f"seq_len={seq_len}, head_embd={head_embd}"
    )

    q = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
    k = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
    v = torch.randn(batch_size, n_head, seq_len, head_embd, device="cuda", dtype=torch.float16)
    print(f"dtype: {q.dtype}")

    tensor_avg = benchmark("Tensor attention wall time", lambda: tensor_attn.forward(q, k, v))

    sdpa_results = [
        benchmark_sdpa("FLASH_ATTENTION", q, k, v),
        benchmark_sdpa("MATH", q, k, v),
    ]

    for label, avg_us in sdpa_results:
        if avg_us is not None:
            print(f"Speedup vs PyTorch SDPA {label}: {avg_us / tensor_avg:.2f}x")

    del q, k, v
    torch.cuda.synchronize()


for shape_idx, shape in enumerate(SHAPES):
    if shape_idx > 0:
        print(f"\n{SEPARATOR}\n")
    run_shape(*shape)
