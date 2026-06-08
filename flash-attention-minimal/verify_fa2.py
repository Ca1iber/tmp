import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load


# Fix the JIT target architecture. This project is currently developed and
# profiled mainly on RTX 3060 / sm_86.
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

# Use the script directory as the extension source root, so this script can be
# launched either from the repo root or from flash-attention-minimal/.
ROOT = Path(__file__).resolve().parent

# Compile and load the minimal attention extension.
# verify_fa2.py and bench.py use the same main.cpp + flash.cu pair, so
# correctness checks and benchmarks exercise the same implementation.
minimal_attn = load(
    name="minimal_attn",
    sources=[str(ROOT / "main.cpp"), str(ROOT / "flash.cu")],
    extra_cuda_cflags=["-O2", "-lineinfo"],
    extra_ldflags=["-lnvToolsExt"],
)


def sdpa_backend_context(backend):
    """
    Compatibility wrapper for the sdpa_kernel API across PyTorch versions.

    backend=None uses PyTorch's default SDPA dispatch policy. Passing
    SDPBackend.MATH or SDPBackend.FLASH_ATTENTION forces that backend when the
    runtime supports it. The try/except handles both old and new API signatures.
    """
    if backend is None:
        return nullcontext()
    try:
        return sdpa_kernel(backends=[backend])
    except TypeError:
        return sdpa_kernel(backend)


def reference_attention(q, k, v):
    """
    Plain attention reference implementation.

    Inputs are FP16, but scores, softmax, and PV are computed in FP32:
      scores = Q_fp32 @ K_fp32^T
      probs  = softmax(scores / sqrt(d))
      out    = probs @ V_fp32

    This keeps the reference close to the mathematical definition instead of
    treating one fused PyTorch kernel as the only source of truth. The custom
    kernel writes FP16 output, so the final comparison uses a relaxed absolute
    error threshold.
    """
    scale = q.shape[-1] ** -0.5
    scores = q.float() @ k.float().transpose(-2, -1)
    probs = torch.softmax(scores * scale, dim=-1)
    return probs @ v.float()


def check_case(name, shape, tol=5e-2):
    """
    Build one test shape and check minimal_attn.forward against the reference.

    shape follows [B, nh, N, d] and must satisfy the current flash.cu limits:
      N % 32 == 0
      d in {16, 32, 48, 64}

    tol is a max-absolute-error threshold. The kernel accumulates in FP32 but
    stores FP16 output, and its softmax/PV operation order differs from the
    reference, so this should not be set to a strict FP32-level tolerance.
    """
    torch.manual_seed(0)
    q = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()
    k = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()
    v = torch.randn(*shape, device="cuda", dtype=torch.float16).contiguous()

    out = minimal_attn.forward(q, k, v)
    ref = reference_attention(q, k, v)
    err = (out.float() - ref).abs()
    max_err = err.max().item()
    mean_err = err.mean().item()
    print(
        f"{name}: shape={shape}, dtype={q.dtype}, "
        f"max_err={max_err:.6f}, mean_err={mean_err:.6f}"
    )
    assert max_err < tol, f"{name} failed: max_err {max_err:.6f} >= {tol}"

    # Also print PyTorch's MATH backend error against the same FP32 reference.
    # This is a scale reference for readers, not a pass/fail condition.
    with sdpa_backend_context(SDPBackend.MATH):
        math_out = F.scaled_dot_product_attention(q, k, v)
    math_err = (math_out.float() - ref).abs()
    print(
        f"{name} PyTorch MATH: max_err={math_err.max().item():.6f}, "
        f"mean_err={math_err.mean().item():.6f}"
    )

    # If the current PyTorch/GPU setup supports the official FLASH_ATTENTION
    # backend, print its error against the same reference as well. Availability
    # depends on the local PyTorch/CUDA stack and the input shape.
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
        raise RuntimeError(f"{name} PyTorch FLASH_ATTENTION unavailable: {exc}") from exc


def main():
    assert torch.cuda.is_available(), "CUDA is required"
    # d64 single: minimal batch/head coverage for the specialized d64 kernel.
    check_case("d64 single", (1, 1, 64, 64))
    # d64 multi: covers grid.x=batch and grid.y=head offset computation.
    check_case("d64 multi", (2, 3, 64, 64))
    # d32: covers the generic forward_kernel_v2 path and non-d64 store fallback.
    check_case("d32", (2, 3, 64, 32))
    print("All FP16 transport checks passed.")


if __name__ == "__main__":
    main()
