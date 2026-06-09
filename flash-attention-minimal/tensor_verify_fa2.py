import os
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load


os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

ROOT = Path(__file__).resolve().parent
MAX_ABS_TOL = 5e-2
MEAN_ABS_TOL = 5e-3


scalar_attn = load(
    name="minimal_attn_scalar_ref",
    sources=[str(ROOT / "main.cpp"), str(ROOT / "flash.cu")],
    extra_cuda_cflags=["-O2", "-lineinfo"],
    extra_ldflags=["-lnvToolsExt"],
)

tensor_attn = load(
    name="minimal_attn_tensor_tc",
    sources=[str(ROOT / "main.cpp"), str(ROOT / "tensor_flash.cu")],
    extra_cuda_cflags=["-O2", "-lineinfo"],
    extra_ldflags=["-lnvToolsExt"],
)


def verify_tensor_core_usage(module):
    cuobjdump = shutil.which("cuobjdump")
    assert cuobjdump is not None, "cuobjdump is required to verify Tensor Core SASS instructions"

    so_path = Path(module.__file__).resolve()
    result = subprocess.run(
        [cuobjdump, "--dump-sass", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    hmma_lines = [line.strip() for line in result.stdout.splitlines() if "HMMA" in line]
    print(f"\nTensor Core SASS check: {'PASS' if hmma_lines else 'FAIL'}")
    print(f"  extension: {so_path}")
    print(f"  HMMA instruction count: {len(hmma_lines)}")
    if hmma_lines:
        print(f"  sample: {hmma_lines[0]}")
    assert hmma_lines, "Tensor Core verification failed: no HMMA instructions found in SASS"


def sdpa_backend_context(backend):
    if backend is None:
        return nullcontext()
    try:
        return sdpa_kernel(backends=[backend])
    except TypeError:
        return sdpa_kernel(backend)


def reference_attention(q, k, v):
    scale = q.shape[-1] ** -0.5
    scores = q.float() @ k.float().transpose(-2, -1)
    probs = torch.softmax(scores * scale, dim=-1)
    return probs @ v.float()


def describe_topk(name, err, q, k):
    flat = err.flatten()
    count = min(5, flat.numel())
    values, indices = torch.topk(flat, count)
    scores = q.float() @ k.float().transpose(-2, -1)
    row_max = scores.max(dim=-1).values
    row_lse = torch.logsumexp(scores * (q.shape[-1] ** -0.5), dim=-1)
    print(f"{name} top-{count} error positions:")
    for value, flat_idx in zip(values.tolist(), indices.tolist()):
        b, h, n, d_col = torch.unravel_index(torch.tensor(flat_idx, device=err.device), err.shape)
        b_i = int(b.item())
        h_i = int(h.item())
        n_i = int(n.item())
        d_i = int(d_col.item())
        print(
            f"  idx=({b_i}, {h_i}, {n_i}, {d_i}) "
            f"abs_err={value:.6f} row_score_max={row_max[b_i, h_i, n_i].item():.6f} "
            f"row_logsumexp={row_lse[b_i, h_i, n_i].item():.6f}"
        )


def assert_error(name, got, ref, q, k):
    err = (got.float() - ref.float()).abs()
    max_err = err.max().item()
    mean_err = err.mean().item()
    print(f"{name}: max_err={max_err:.6f}, mean_err={mean_err:.6f}")
    if max_err > MAX_ABS_TOL or mean_err > MEAN_ABS_TOL:
        describe_topk(name, err, q, k)
    assert max_err <= MAX_ABS_TOL, f"{name} failed: max_err {max_err:.6f} > {MAX_ABS_TOL}"
    assert mean_err <= MEAN_ABS_TOL, f"{name} failed: mean_err {mean_err:.6f} > {MEAN_ABS_TOL}"


def check_sdpa_smoke(name, q, k, v, ref):
    with sdpa_backend_context(SDPBackend.MATH):
        math_out = F.scaled_dot_product_attention(q, k, v)
    math_err = (math_out.float() - ref).abs()
    print(
        f"{name} PyTorch MATH: max_err={math_err.max().item():.6f}, "
        f"mean_err={math_err.mean().item():.6f}"
    )

    flash_backend = getattr(SDPBackend, "FLASH_ATTENTION", None)
    if flash_backend is None:
        print(f"{name} PyTorch FLASH_ATTENTION: backend enum unavailable")
        return
    try:
        with sdpa_backend_context(flash_backend):
            flash_out = F.scaled_dot_product_attention(q, k, v)
        flash_err = (flash_out.float() - ref).abs()
        print(
            f"{name} PyTorch FLASH_ATTENTION: max_err={flash_err.max().item():.6f}, "
            f"mean_err={flash_err.mean().item():.6f}"
        )
    except Exception as exc:
        print(f"{name} PyTorch FLASH_ATTENTION: unavailable ({exc})")


def check_case(name, shape):
    torch.manual_seed(0)
    q = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()
    k = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()
    v = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()

    print(f"\n{name}: shape={shape}, dtype={q.dtype}")
    ref = reference_attention(q, k, v)
    tensor_out = tensor_attn.forward(q, k, v)
    scalar_out = scalar_attn.forward(q, k, v)

    assert_error(f"{name} tensor vs PyTorch reference", tensor_out, ref, q, k)
    assert_error(f"{name} tensor vs flash.cu scalar", tensor_out, scalar_out, q, k)
    check_sdpa_smoke(name, q, k, v, ref)


def main():
    assert torch.cuda.is_available(), "CUDA is required"
    verify_tensor_core_usage(tensor_attn)
    check_case("d64 single", (1, 1, 64, 64))
    check_case("d64 multi", (2, 3, 64, 64))
    check_case("d32", (2, 3, 64, 32))
    check_case("d16 smoke", (1, 1, 64, 16))
    check_case("d48 smoke", (1, 1, 64, 48))
    print("\nAll Tensor Core FA2 checks passed.")


if __name__ == "__main__":
    main()
