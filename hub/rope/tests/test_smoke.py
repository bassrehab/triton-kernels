"""Smoke test for the universal rope kernel.

Rotates a small batch and appends it to a KV cache, then checks properties that hold for
any correct rotation. Triton JIT-compiles at runtime, so this needs a CUDA/ROCm GPU; it is
skipped automatically on CPU-only hosts and is meant to run on the build/benchmark box.
"""
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels require a GPU"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_kernel():
    """Load the way a user would, falling back to the torch-ext source tree.

    Once build/torch-universal exists, get_local_kernel exercises the packaged
    layout; before that we import straight from torch-ext so the test is useful
    during development.
    """
    try:
        from kernels import get_local_kernel

        return get_local_kernel(PROJECT_ROOT, "rope")
    except Exception:
        import sys

        sys.path.insert(0, str(PROJECT_ROOT / "torch-ext"))
        import rope

        return rope


def test_rope_kv_append_smoke():
    torch.manual_seed(0)
    rope = _load_kernel()

    T, HQ, HK, D = 16, 32, 8, 128
    q = torch.randn(T, HQ, D, dtype=torch.float16, device="cuda")
    k = torch.randn(T, HK, D, dtype=torch.float16, device="cuda")
    v = torch.randn_like(k)
    k_cache = torch.zeros(64, HK, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    positions = torch.arange(T, device="cuda")
    slots = positions + 8

    cos, sin = rope.rope_cos_sin(positions, D)
    q_rot = rope.rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots)

    assert q_rot.shape == q.shape
    assert torch.isfinite(q_rot).all()
    # Position 0 is the identity rotation, and a rotation never changes a vector's length.
    close = dict(rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q_rot[0], q[0], **close)
    torch.testing.assert_close(q_rot.float().norm(dim=-1), q.float().norm(dim=-1), **close)
    torch.testing.assert_close(k_cache[slots].float().norm(dim=-1), k.float().norm(dim=-1), **close)
    # V is copied, and slots that were not named stay untouched.
    assert torch.equal(v_cache[slots], v)
    assert not k_cache[:8].any() and not k_cache[8 + T:].any()

    # V as 8-bit codes in blocks of 16, in the usual layout and tokens last: the same bytes.
    k_paged = torch.zeros(4, 16, HK, D, dtype=torch.float16, device="cuda")
    usual = torch.zeros(4, 16, HK, D, dtype=torch.int8, device="cuda")
    last = torch.zeros(4, HK, D, 16, dtype=torch.int8, device="cuda")
    qparams = torch.zeros(4, 16, HK, 2, dtype=torch.float16, device="cuda")
    qparams_last = torch.zeros_like(qparams)
    rope.rope_kv_append(q, k, v, cos, sin, k_paged, usual, slots, v_qparams=qparams)
    rope.rope_kv_append(q, k, v, cos, sin, k_paged, last, slots, v_qparams=qparams_last, v_tokens_last=True)
    assert usual.any() and torch.equal(last.permute(0, 3, 1, 2), usual) and torch.equal(qparams, qparams_last)
