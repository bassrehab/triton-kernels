"""Smoke test for the universal decode-attention kernel.

Attends over a small paged cache in FP16 and as 4-bit codes, and checks the result against
plain PyTorch. Triton JIT-compiles at runtime, so this needs a CUDA/ROCm GPU; it is skipped
automatically on CPU-only hosts and is meant to run on the build/benchmark box.
"""
from pathlib import Path

import pytest
import torch

triton = pytest.importorskip("triton")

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

        return get_local_kernel(PROJECT_ROOT, "decode_attention")
    except Exception:
        import sys

        sys.path.insert(0, str(PROJECT_ROOT / "torch-ext"))
        import decode_attention

        return decode_attention


def _torch_attention(q, k_cache, v_cache, block_table, seq_lens):
    """One softmax over the whole context, with KV heads repeated for their query heads."""
    B, HQ, D = q.shape
    block_size, HK = k_cache.shape[1], k_cache.shape[2]
    out = torch.zeros(B, HQ, D, device=q.device)
    for b in range(B):
        t = torch.arange(int(seq_lens[b]), device=q.device)
        slots = block_table[b, t // block_size] * block_size + t % block_size
        k = k_cache.reshape(-1, HK, D)[slots].float().repeat_interleave(HQ // HK, dim=1)
        v = v_cache.reshape(-1, HK, D)[slots].float().repeat_interleave(HQ // HK, dim=1)
        p = (torch.einsum("hd,lhd->hl", q[b].float(), k) * D ** -0.5).softmax(dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", p, v)
    return out


def test_decode_attention_smoke():
    torch.manual_seed(0)
    attn = _load_kernel()

    B, HQ, HK, D, block_size, blocks = 2, 32, 8, 128, 16, 8
    q = torch.randn(B, HQ, D, dtype=torch.float16, device="cuda")
    k_cache = torch.randn(B * blocks + 3, block_size, HK, D, dtype=torch.float16, device="cuda")
    v_cache = torch.randn_like(k_cache)
    # Pages scattered across the cache, and two sequences of different lengths.
    block_table = torch.randperm(B * blocks + 3, device="cuda")[: B * blocks].view(B, blocks)
    seq_lens = torch.tensor([100, 37], device="cuda")

    out = attn.decode_attention(q, k_cache, v_cache, block_table, seq_lens)
    assert out.shape == q.shape and out.dtype == q.dtype
    ref = _torch_attention(q, k_cache, v_cache, block_table, seq_lens)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)

    # The same cache as 4-bit codes: close to the FP16 answer, and a quarter of the bytes.
    k_codes, k_qparams = attn.quantize_kv(k_cache, bits=4)
    v_codes, v_qparams = attn.quantize_kv(v_cache, bits=4)
    assert k_codes.dtype == torch.uint8 and k_codes.shape[-1] == D // 2
    coded = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens,
                                  k_qparams=k_qparams, v_qparams=v_qparams)
    assert torch.isfinite(coded).all()
    assert (coded.float() - ref).abs().max() < 0.3

    # The same codes with V stored tokens last: the same answer, up to the 15-bit rounding.
    if tuple(int(x) for x in triton.__version__.split(".")[:2]) < (3, 3):
        return                                                            # the layout needs Triton 3.3
    last = attn.decode_attention(q, k_codes, v_codes.permute(0, 2, 3, 1).contiguous(), block_table, seq_lens,
                                 k_qparams=k_qparams, v_qparams=v_qparams, v_tokens_last=True)
    torch.testing.assert_close(last, coded, rtol=1e-2, atol=1e-2)
