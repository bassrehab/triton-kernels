"""Correctness tests for decode attention over a paged KV cache.

Two layers:
  - `TestDecodeAttentionReference`: properties of the PyTorch reference. CPU only.
  - `TestDecodeAttentionKernel`: the Triton kernel vs the reference. Needs a GPU, or
    Triton's CPU interpreter:

        TRITON_INTERPRET=1 pytest tests/test_decode_attention.py -v
"""
import os

import pytest
import torch

from reference.decode_attention_reference import decode_attention_reference

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"

requires_gpu = pytest.mark.skipif(DEVICE != "cuda", reason="needs a real GPU")
requires_triton = pytest.mark.skipif(
    DEVICE == "cpu" and not INTERPRET,
    reason="Triton kernels require a GPU (or TRITON_INTERPRET=1)",
)


@pytest.fixture(autouse=True)
def _pin_config_in_interpreter(monkeypatch):
    # The CPU interpreter cannot time several autotune configs; on a GPU this does nothing.
    if INTERPRET:
        from triton_kernels.decode_attention import _decode_reduce_kernel, _decode_split_kernel

        for kernel in (_decode_split_kernel, _decode_reduce_kernel):
            monkeypatch.setattr(kernel, "configs", kernel.configs[:1])


def _case(B, HQ, HK, D, seq_lens, block_size=4, dtype=torch.float16, device=None):
    """Random queries and a paged cache whose blocks are scattered across the cache."""
    device = DEVICE if device is None else device
    torch.manual_seed(0)
    max_blocks = max(-(-max(seq_lens) // block_size), 1)
    num_blocks = B * max_blocks + 3
    # subhadipmitra@, 2026-12-30: every slot holds random data, including the ones no
    # sequence owns, and the block table is a random permutation. A kernel that reads the
    # wrong slot, or one token too many, then gets a wrong answer and not a lucky zero.
    block_table = torch.randperm(num_blocks)[: B * max_blocks].view(B, max_blocks).to(device)
    q = torch.randn(B, HQ, D, device=device, dtype=dtype)
    k_cache = torch.randn(num_blocks, block_size, HK, D, device=device, dtype=dtype)
    v_cache = torch.randn(num_blocks, block_size, HK, D, device=device, dtype=dtype)
    return q, k_cache, v_cache, block_table, torch.tensor(seq_lens, device=device)


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


class TestDecodeAttentionReference:
    """Properties that define attention, checked on the reference itself (CPU)."""

    def test_zero_query_averages_the_values(self):
        q, k, v, table, lens = _case(1, 4, 2, 32, [10], dtype=torch.float32, device="cpu")
        out = decode_attention_reference(torch.zeros_like(q), k, v, table, lens)
        t = torch.arange(10)
        slots = table[0, t // 4] * 4 + t % 4
        mean_v = v.reshape(-1, 2, 32)[slots].mean(dim=0)                 # (kv_heads, D)
        torch.testing.assert_close(out[0], mean_v.repeat_interleave(2, dim=0), rtol=1e-4, atol=1e-4)

    def test_a_dominant_key_selects_its_value(self):
        q, k, v, table, lens = _case(1, 2, 2, 32, [9], dtype=torch.float32, device="cpu")
        slot = table[0, 1] * 4 + 2                                        # token 6
        k.reshape(-1, 2, 32)[slot] = 100.0 * q[0]
        out = decode_attention_reference(q, k, v, table, lens, scale=1.0)
        torch.testing.assert_close(out[0], v.reshape(-1, 2, 32)[slot], rtol=1e-3, atol=1e-3)

    def test_moving_blocks_changes_nothing(self):
        q, k, v, table, lens = _case(2, 4, 2, 32, [11, 6], dtype=torch.float32, device="cpu")
        perm = torch.randperm(k.shape[0])
        inverse = torch.argsort(perm)
        moved = decode_attention_reference(q, k[perm], v[perm], inverse[table], lens)
        torch.testing.assert_close(moved, decode_attention_reference(q, k, v, table, lens))

    def test_gqa_equals_repeated_kv_heads(self):
        q, k, v, table, lens = _case(1, 8, 2, 32, [13], dtype=torch.float32, device="cpu")
        full = decode_attention_reference(
            q, k.repeat_interleave(4, dim=2), v.repeat_interleave(4, dim=2), table, lens)
        torch.testing.assert_close(decode_attention_reference(q, k, v, table, lens), full)


@requires_triton
class TestDecodeAttentionKernel:
    """Triton `decode_attention` vs the PyTorch reference."""

    @pytest.mark.parametrize("B,HQ,HK,D,seq_lens,block_size,num_splits", [
        (1, 4, 4, 64, [1], 4, None),            # a single cached token
        (2, 8, 2, 64, [37, 5], 4, 3),           # GQA 4:1; the short sequence leaves splits empty
        (3, 8, 8, 64, [50, 17, 33], 16, 4),     # no GQA, vLLM's block size
        (2, 32, 1, 64, [40, 9], 8, 2),          # MQA: 32 query heads need two query tiles
        (2, 12, 4, 80, [29, 64], 4, 5),         # head dim and group size not powers of two
        (1, 8, 2, 128, [300], 16, 8),           # several tiles per split
        (2, 8, 2, 64, [70, 70], 5, 1),          # no splitting; block size not a power of two
    ])
    def test_matches_reference(self, B, HQ, HK, D, seq_lens, block_size, num_splits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(B, HQ, HK, D, seq_lens, block_size)
        out = decode_attention(q, k, v, table, lens, num_splits=num_splits)
        _assert_close(out, decode_attention_reference(q, k, v, table, lens))

    def test_split_count_does_not_change_the_answer(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 64, [90, 41])
        ref = decode_attention_reference(q, k, v, table, lens)
        for num_splits in (1, 2, 7, 90):
            _assert_close(decode_attention(q, k, v, table, lens, num_splits=num_splits), ref)

    def test_empty_sequence_gives_zeros(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 64, [0, 21])
        out = decode_attention(q, k, v, table, lens, num_splits=3)
        assert not out[0].any()
        _assert_close(out, decode_attention_reference(q, k, v, table, lens))

    def test_length_beyond_the_block_table_is_clamped(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 8, 2, 64, [24])                   # table covers 24 tokens
        # No max_seq_len here: passing it would size the splits to 24 tokens and hide the clamp.
        out = decode_attention(q, k, v, table, torch.tensor([1000], device=DEVICE))
        _assert_close(out, decode_attention_reference(q, k, v, table, lens))

    def test_block_ids_outside_the_cache_are_skipped(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 8, 2, 64, [24])
        bad = table.clone()
        bad[0, -1] = -1                                                   # last 4 tokens unreadable
        bad[0, -2] = k.shape[0] + 5                                       # and the 4 before them
        out = decode_attention(q, k, v, bad, lens)
        _assert_close(out, decode_attention_reference(q, k, v, table, torch.tensor([16], device=DEVICE)))

    # subhadipmitra@, 2026-12-30: GPU only. Triton's CPU interpreter keeps BF16 as raw
    # 16-bit integers and its tl.dot multiplies those integers, so it cannot check a
    # BF16 matrix product. FP16 goes through the same code path and does run there.
    @requires_gpu
    def test_bf16(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 64, [30, 12], dtype=torch.bfloat16)
        out = decode_attention(q, k, v, table, lens)
        assert out.dtype == torch.bfloat16
        _assert_close(out, decode_attention_reference(q, k, v, table, lens))

    def test_every_autotune_config(self, monkeypatch):
        """Autotune only returns the fastest config, so a broken slower one would hide."""
        from triton_kernels.decode_attention import _decode_split_kernel, decode_attention

        q, k, v, table, lens = _case(2, 12, 4, 64, [45, 150], 8)
        ref = decode_attention_reference(q, k, v, table, lens)
        for cfg in _ALL_SPLIT_CONFIGS:
            monkeypatch.setattr(_decode_split_kernel, "configs", [cfg])
            monkeypatch.setattr(_decode_split_kernel, "cache", {})
            _assert_close(decode_attention(q, k, v, table, lens, num_splits=3), ref)

    def test_rejects_bad_inputs(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 8, 2, 64, [8])
        with pytest.raises(ValueError, match="multiple of kv_heads"):
            decode_attention(q[:, :7], k, v, table, lens)
        with pytest.raises(ValueError, match="contiguous"):
            decode_attention(q, k.transpose(0, 1), v.transpose(0, 1), table, lens)
        with pytest.raises(ValueError, match="integer tensor"):
            decode_attention(q, k, v, table.float(), lens)

    @requires_gpu
    def test_long_context(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 32, 8, 128, [100_000], 16)
        _assert_close(decode_attention(q, k, v, table, lens),
                      decode_attention_reference(q, k, v, table, lens))

    @requires_gpu
    def test_cache_offsets_past_2_31_elements(self):
        """slot * stride no longer fits in 32 bits once a cache holds 2^31 elements."""
        from triton_kernels.decode_attention import decode_attention

        if torch.cuda.mem_get_info()[0] < 24 * 2**30:
            pytest.skip("needs 24 GB of free GPU memory")
        torch.manual_seed(0)
        num_blocks, block_size, HK, D = 150_000, 16, 8, 128               # 2.46e9 elements per cache
        k = torch.randn(num_blocks, block_size, HK, D, device="cuda", dtype=torch.float16)
        v = torch.randn(num_blocks, block_size, HK, D, device="cuda", dtype=torch.float16)
        q = torch.randn(1, 32, D, device="cuda", dtype=torch.float16)
        # Element 2^31 is in block 131072; these blocks are all past it.
        table = torch.arange(140_000, 140_064, device="cuda").view(1, 64)
        lens = torch.tensor([1000], device="cuda")
        _assert_close(decode_attention(q, k, v, table, lens),
                      decode_attention_reference(q, k, v, table, lens))


# The interpreter fixture trims the kernel's config list, so keep the full list here.
if INTERPRET or DEVICE == "cuda":
    from triton_kernels.decode_attention import _decode_split_kernel as _k

    _ALL_SPLIT_CONFIGS = list(_k.configs)
else:
    _ALL_SPLIT_CONFIGS = []
