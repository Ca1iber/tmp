import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load


os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

ROOT = Path(__file__).resolve().parent

minimal_attn = load(
    name="minimal_attn",
    sources=[str(ROOT / "main.cpp"), str(ROOT / "flash.cu")],
    extra_cuda_cflags=["-O2", "-lineinfo"],
    extra_ldflags=["-lnvToolsExt"],
)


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


def check_case(name, shape, tol=5e-2):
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
        raise RuntimeError(f"{name} PyTorch FLASH_ATTENTION unavailable: {exc}") from exc


def main():
    assert torch.cuda.is_available(), "CUDA is required"
    check_case("d64 single", (1, 1, 64, 64))
    check_case("d64 multi", (2, 3, 64, 64))
    check_case("d32", (2, 3, 64, 32))
    print("All FP16 transport checks passed.")


if __name__ == "__main__":
    main()
