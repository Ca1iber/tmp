import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'  # suppress warning, target RTX 3060 (sm_86)

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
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

q = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()
k = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()
v = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()

NUM_WARMUP = 5
NUM_RUNS = 75

# Warmup
print(f"Warming up ({NUM_WARMUP} runs)...")
for _ in range(NUM_WARMUP):
    minimal_attn.forward(q, k, v)
torch.cuda.synchronize()

# Benchmark (no profiler)
print(f"Running {NUM_RUNS} iterations...")
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
total_time_us = 0.0

for _ in range(NUM_RUNS):
    start.record()
    minimal_attn.forward(q, k, v)
    end.record()
    torch.cuda.synchronize()
    total_time_us += start.elapsed_time(end) * 1000  # ms -> us

avg_time_us = total_time_us / NUM_RUNS
print(f"Average time: {avg_time_us:.2f} us ({avg_time_us / 1000:.3f} ms)")

# Profile the last run
print(f"\n=== profiling minimal flash attention (last run) ===")
if os.environ.get('SKIP_TORCH_PROFILER') == '1':
    print("Skipping torch profiler (SKIP_TORCH_PROFILER=1).")
else:
    with torch.autograd.profiler.profile(use_cuda=True) as prof:
        minimal_result = minimal_attn.forward(q, k, v)
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))
