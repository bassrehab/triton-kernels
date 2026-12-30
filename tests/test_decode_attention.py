"""Correctness tests for decode attention over a paged KV cache.

Two layers:
  - `TestDecodeAttentionReference`: properties of the PyTorch reference. CPU only.
  - `TestDecodeAttentionKernel`: the Triton kernel vs the reference. Needs a GPU, or
    Triton's CPU interpreter:

        TRITON_INTERPRET=1 pytest tests/test_decode_attention.py -v
"""
import os
from pathlib import Path

import pytest
import torch

from reference.decode_attention_reference import (
    band_elements,
    decode_attention_reference,
    dequantize_kv_reference,
    quantize_kv_reference,
)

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


def _coded(cache, bits):
    """A cache in one of the kernel's formats, and the FP32 values that format stands for.

    bits = 0 leaves the cache in floating point. The kernel is checked against attention
    over the dequantized values, so these tests measure the kernel and not the quantizer.
    """
    if bits == 0:
        return cache, None, cache
    codes, qparams = quantize_kv_reference(cache, bits)
    return codes, qparams, dequantize_kv_reference(codes, qparams, bits)


def _banded(k, interleaved, band=32):
    """A banded K cache, and the FP32 values it stands for."""
    codes, qparams = quantize_kv_reference(k, 4, band=band, interleaved=interleaved)
    return codes, qparams, dequantize_kv_reference(codes, qparams, 4, band=band, interleaved=interleaved)


def _keys_with_a_fixed_part(k, interleaved, band=32):
    """Keys shaped like a model's: a large part, the same for every token, in the slow elements."""
    # subhadipmitra@, 2026-12-30: this is what makes plain 4-bit keys fail on a model, and
    # it also makes the test sharp. Each band element gets a different large offset, so a
    # kernel that pairs a query element with the wrong key element is far off.
    D = k.shape[-1]
    fixed = torch.zeros(D, device=k.device)
    fixed[band_elements(D, band, interleaved)] = torch.linspace(-30, 30, band, device=k.device)
    return (k.float() + fixed).to(k.dtype)


def test_hub_copy_matches_source():
    """hub/decode-attention ships a copy of the kernel; a fix made in one place must reach the other."""
    root = Path(__file__).resolve().parent.parent
    hub_copy = root / "hub" / "decode-attention" / "torch-ext" / "decode_attention" / "kernel.py"
    assert hub_copy.read_text() == (root / "triton_kernels" / "decode_attention.py").read_text()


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

    @pytest.mark.parametrize("bits", [8, 4])
    def test_quantized_values_are_within_half_a_step(self, bits):
        torch.manual_seed(0)
        x = torch.randn(5, 3, 2, 32, dtype=torch.float16) * 3
        codes, qparams = quantize_kv_reference(x, bits)
        assert codes.dtype == (torch.int8 if bits == 8 else torch.uint8)
        assert codes.shape == (5, 3, 2, 32 if bits == 8 else 16)
        assert qparams.shape == (5, 3, 2, 2) and qparams.dtype == torch.float16
        err = (dequantize_kv_reference(codes, qparams, bits) - x.float()).abs()
        # Half a step, plus the rounding of the step and offset themselves to FP16.
        assert (err <= 0.51 * qparams[..., :1].float() + 1e-2).all()

    def test_4_bit_packing_puts_even_elements_in_the_low_nibble(self):
        x = torch.tensor([[0.0, 15.0, 3.0, 9.0]])                         # step 1, zero 0
        codes, qparams = quantize_kv_reference(x, 4)
        assert codes.tolist() == [[0xF0, 0x93]]
        assert qparams.tolist() == [[1.0, 0.0]]
        torch.testing.assert_close(dequantize_kv_reference(codes, qparams, 4), x)

    @pytest.mark.parametrize("width", [32, 64])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_band_is_the_last_rotary_pairs(self, width, interleaved):
        D = 128
        band = band_elements(D, width, interleaved)
        pairs = {(e // 2 if interleaved else e % (D // 2)) for e in band}
        assert len(band) == width and band == sorted(band)
        assert pairs == set(range(D // 2 - width // 2, D // 2))

    @pytest.mark.parametrize("width", [32, 64])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_band_keeps_the_other_elements_fine(self, width, interleaved):
        """A large value in the band must not coarsen the 4-bit elements, which is the point of it."""
        torch.manual_seed(0)
        # FP32, so the stored step and zero are exact and the half-step bound is too.
        x = torch.randn(6, 128, dtype=torch.float32)
        band = band_elements(128, width, interleaved)
        rest = sorted(set(range(128)) - set(band))
        x[:, band] += 500.0
        codes, qparams = quantize_kv_reference(x, 4, band=width, interleaved=interleaved)
        assert codes.shape[-1] == width + (128 - width) // 2
        values = dequantize_kv_reference(codes, qparams, 4, band=width, interleaved=interleaved)
        err = (values - x.float()).abs()
        assert (err[:, rest] <= 0.5 * qparams[:, :1].float() + 1e-3).all()
        assert (err[:, band] <= 0.5 * qparams[:, 2:3].float() + 1e-3).all()
        # Without the band the step is set by the large elements and the others are lost.
        plain = dequantize_kv_reference(*quantize_kv_reference(x, 4), 4)
        assert (plain - x.float()).abs()[:, rest].max() > 10 * err[:, rest].max()
        # Layout: the band's 8-bit codes first, in ascending element order.
        wide_codes, _ = quantize_kv_reference(x[:, band], 8)
        assert torch.equal(codes[:, :width], wide_codes)

    def test_a_constant_row_survives_quantization(self):
        x = torch.full((2, 8), -2.5)
        codes, qparams = quantize_kv_reference(x, 4)
        assert not codes.any()
        torch.testing.assert_close(dequantize_kv_reference(codes, qparams, 4), x)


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

    @pytest.mark.parametrize("k_bits,v_bits", [(8, 8), (4, 4), (4, 8), (8, 4), (4, 0), (0, 4)])
    @pytest.mark.parametrize("B,HQ,HK,D,seq_lens,block_size,num_splits", [
        (2, 8, 2, 64, [37, 5], 4, 3),           # GQA 4:1, an empty split
        (2, 12, 4, 80, [29, 64], 4, 5),         # head dim not a power of two, nor a multiple of 32
        (1, 8, 2, 128, [300], 16, 8),           # several tiles per split
        (2, 32, 1, 64, [40, 9], 8, 2),          # MQA: two query tiles
        (2, 4, 2, 32, [33, 20], 16, 2),         # a head dim narrower than one 4-bit tensor-core tile
        (1, 4, 4, 16, [40], 8, 2),              # and narrower than an 8-bit one
    ])
    def test_coded_cache_matches_reference(self, k_bits, v_bits, B, HQ, HK, D, seq_lens, block_size, num_splits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(B, HQ, HK, D, seq_lens, block_size)
        k_codes, k_qp, k_values = _coded(k, k_bits)
        v_codes, v_qp, v_values = _coded(v, v_bits)
        out = decode_attention(q, k_codes, v_codes, table, lens, num_splits=num_splits,
                               k_qparams=k_qp, v_qparams=v_qp)
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

    @pytest.mark.parametrize("interleaved", [False, True])
    @pytest.mark.parametrize("v_bits", [0, 4, 8])
    @pytest.mark.parametrize("B,HQ,HK,D,band,seq_lens,block_size,num_splits", [
        (2, 8, 2, 64, 32, [37, 5], 4, 3),       # the band is half of the row
        (2, 12, 4, 80, 32, [29, 64], 4, 5),     # 24 bytes of 4-bit codes, padded to a 32-wide tile
        (1, 8, 2, 128, 32, [300], 16, 8),       # the common shape: 32 + 48 bytes
        (1, 8, 2, 128, 64, [300], 16, 8),       # a wide band: 64 + 32 bytes
        (2, 32, 1, 96, 32, [40, 9], 8, 2),      # MQA: two query tiles
        (2, 8, 4, 160, 64, [21, 50], 4, 2),     # a wide band in a head dim that is not a power of two
    ])
    def test_banded_k_matches_reference(self, interleaved, v_bits, B, HQ, HK, D, band, seq_lens, block_size,
                                        num_splits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(B, HQ, HK, D, seq_lens, block_size)
        k = _keys_with_a_fixed_part(k, interleaved, band)
        k_codes, k_qp, k_values = _banded(k, interleaved, band)
        v_codes, v_qp, v_values = _coded(v, v_bits)
        out = decode_attention(q, k_codes, v_codes, table, lens, num_splits=num_splits,
                               k_qparams=k_qp, v_qparams=v_qp, interleaved=interleaved)
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

    def test_banded_k_needs_the_right_pairing(self):
        """The pairing flag decides which query elements meet the band; the wrong one must not pass."""
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 8, 2, 128, [60], 16)
        k = _keys_with_a_fixed_part(k, False)
        k_codes, k_qp, k_values = _banded(k, False)
        ref = decode_attention_reference(q, k_values, v, table, lens)
        _assert_close(decode_attention(q, k_codes, v, table, lens, k_qparams=k_qp), ref)
        wrong = decode_attention(q, k_codes, v, table, lens, k_qparams=k_qp, interleaved=True)
        assert (wrong.float() - ref.float()).abs().max() > 0.1

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_banded_k_rounding_error_is_small(self, interleaved):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 128, [200, 77], 16)
        k_codes, k_qp, k_values = _banded(k, interleaved)
        v_codes, v_qp, v_values = _coded(v, 4)
        out = decode_attention(q.float(), k_codes, v_codes, table, lens, num_splits=3,
                               k_qparams=k_qp, v_qparams=v_qp, interleaved=interleaved)
        torch.testing.assert_close(out, decode_attention_reference(q.float(), k_values, v_values, table, lens),
                                   rtol=0, atol=1e-3)

    def test_banded_k_with_bad_blocks_and_empty_sequences(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(3, 8, 2, 64, [24, 0, 12])
        k_codes, k_qp, k_values = _banded(_keys_with_a_fixed_part(k, False), False)
        v_codes, v_qp, v_values = _coded(v, 4)
        bad = table.clone()
        bad[0, -1] = -1
        bad[0, 0] = k.shape[0] + 5
        bad[2] = -1
        keep = table.clone()
        keep[0, :4] = table[0, 1:5]
        out = decode_attention(q, k_codes, v_codes, bad, lens, k_qparams=k_qp, v_qparams=v_qp)
        assert not out[1].any() and not out[2].any()
        _assert_close(out, decode_attention_reference(q, k_values, v_values, keep,
                                                      torch.tensor([16, 0, 0], device=DEVICE)))

    @pytest.mark.parametrize("bits", [8, 4])
    def test_coded_cache_with_offsets_and_small_steps(self, bits):
        """Rows far from zero, and rows with a tiny range, where the scale and offset terms dominate."""
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 64, [50, 23], 4)
        # subhadipmitra@, 2026-12-30: random data centred on zero would pass with the offset
        # term dropped or the steps mixed up between tokens. Give every token its own offset
        # and its own range, from 1e-3 to 3.
        spread = torch.logspace(-3, 0.5, k.shape[0] * k.shape[1], device=k.device).view(k.shape[0], k.shape[1], 1, 1)
        shift = torch.linspace(-4, 4, k.shape[2] * k.shape[0], device=k.device).view(k.shape[0], 1, k.shape[2], 1)
        k = (k.float() * spread.flip(0) + shift).to(k.dtype)
        v = (v.float() * spread + shift.flip(0)).to(v.dtype)
        k_codes, k_qp, k_values = _coded(k, bits)
        v_codes, v_qp, v_values = _coded(v, bits)
        out = decode_attention(q, k_codes, v_codes, table, lens, num_splits=3, k_qparams=k_qp, v_qparams=v_qp)
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

    @pytest.mark.parametrize("k_bits,v_bits", [(8, 8), (4, 4)])
    def test_coded_cache_rounding_error_is_small(self, k_bits, v_bits):
        """The kernel rounds the query and the weights to 15 bits; that must stay far below 1e-2."""
        from triton_kernels.decode_attention import decode_attention

        # subhadipmitra@, 2026-12-30: an FP32 query gives an FP32 output, so the FP16
        # rounding of the output (about 1e-3 here) does not hide the kernel's own error.
        q, k, v, table, lens = _case(2, 8, 2, 128, [200, 77], 16)
        k_codes, k_qp, k_values = _coded(k, k_bits)
        v_codes, v_qp, v_values = _coded(v, v_bits)
        out = decode_attention(q.float(), k_codes, v_codes, table, lens, num_splits=3,
                               k_qparams=k_qp, v_qparams=v_qp)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, decode_attention_reference(q.float(), k_values, v_values, table, lens),
                                   rtol=0, atol=1e-3)

    @pytest.mark.parametrize("bits", [0, 8, 4])
    def test_bad_blocks_and_empty_sequences_in_every_format(self, bits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(3, 8, 2, 64, [24, 0, 12])
        k_codes, k_qp, k_values = _coded(k, bits)
        v_codes, v_qp, v_values = _coded(v, bits)
        bad = table.clone()
        bad[0, -1] = -1
        bad[0, 0] = k.shape[0] + 5                                        # the first tile starts masked
        # subhadipmitra@, 2026-12-30: a sequence with tokens but no readable block. Its
        # masked tokens must contribute nothing, including through the V offsets.
        bad[2] = -1
        keep = table.clone()
        keep[0, :4] = table[0, 1:5]                                       # sequence 0 keeps tokens 4..19
        out = decode_attention(q, k_codes, v_codes, bad, lens, k_qparams=k_qp, v_qparams=v_qp)
        assert not out[1].any() and not out[2].any()
        _assert_close(out, decode_attention_reference(q, k_values, v_values, keep,
                                                      torch.tensor([16, 0, 0], device=DEVICE)))

    def test_quantize_kv_matches_the_reference_quantizer(self):
        from triton_kernels.decode_attention import quantize_kv

        _, k, _, _, _ = _case(2, 8, 2, 64, [20, 9])
        for bits in (8, 4):
            codes, qparams = quantize_kv(k, bits)
            ref_codes, ref_qparams = quantize_kv_reference(k, bits)
            assert torch.equal(codes, ref_codes) and torch.equal(qparams, ref_qparams)
        wide = torch.cat([k, k.flip(-1)], dim=-1)                         # head dim 128, for a band of 64
        for cache, band, interleaved in ((k, 32, False), (k, 32, True), (wide, 64, False), (wide, 64, True)):
            codes, qparams = quantize_kv(cache, 4, band=band, interleaved=interleaved)
            ref_codes, ref_qparams = quantize_kv_reference(cache, 4, band=band, interleaved=interleaved)
            assert codes.dtype == torch.int8 and qparams.shape[-1] == 4
            assert codes.shape[-1] == band + (cache.shape[-1] - band) // 2
            assert torch.equal(codes, ref_codes) and torch.equal(qparams, ref_qparams)

    def test_quantized_attention_is_close_to_fp16(self):
        """Loose end-to-end check that the codes mean what the cache held."""
        from triton_kernels.decode_attention import decode_attention, quantize_kv

        q, k, v, table, lens = _case(2, 8, 2, 64, [60, 31])
        fp16 = decode_attention_reference(q, k, v, table, lens).float()
        for bits, tol in ((8, 0.02), (4, 0.3)):
            k_codes, k_qp = quantize_kv(k, bits)
            v_codes, v_qp = quantize_kv(v, bits)
            out = decode_attention(q, k_codes, v_codes, table, lens, k_qparams=k_qp, v_qparams=v_qp).float()
            assert (out - fp16).abs().max() < tol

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

    @requires_gpu
    @pytest.mark.parametrize("bits", [8, 4])
    def test_bf16_query_over_coded_cache(self, bits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 64, [30, 12], dtype=torch.bfloat16)
        k_codes, k_qp, k_values = _coded(k, bits)
        v_codes, v_qp, v_values = _coded(v, bits)
        out = decode_attention(q, k_codes, v_codes, table, lens, k_qparams=k_qp, v_qparams=v_qp)
        assert out.dtype == torch.bfloat16
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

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
        from triton_kernels.decode_attention import decode_attention, quantize_kv

        q, k, v, table, lens = _case(1, 8, 2, 64, [8])
        with pytest.raises(ValueError, match="multiple of kv_heads"):
            decode_attention(q[:, :7], k, v, table, lens)
        with pytest.raises(ValueError, match="contiguous"):
            decode_attention(q, k.transpose(0, 1), v.transpose(0, 1), table, lens)
        with pytest.raises(ValueError, match="integer tensor"):
            decode_attention(q, k, v, table.float(), lens)
        codes, qparams = quantize_kv_reference(k, 4)
        with pytest.raises(ValueError, match="k_qparams must be"):
            decode_attention(q, codes, v, table, lens)                    # codes without a scale
        with pytest.raises(ValueError, match="k_qparams must be"):
            decode_attention(q, codes, v, table, lens, k_qparams=qparams[:-1])
        with pytest.raises(ValueError, match="k_cache is floating point"):
            decode_attention(q, k, v, table, lens, k_qparams=qparams)
        with pytest.raises(ValueError, match="4-bit codes of 32 bytes"):
            decode_attention(q, codes[..., :-1], v, table, lens, k_qparams=qparams)
        with pytest.raises(ValueError, match="4-bit codes of 32 bytes"):
            decode_attention(q, codes.int(), v, table, lens, k_qparams=qparams)
        banded, banded_qp = quantize_kv_reference(k, 4, band=32)
        with pytest.raises(ValueError, match="k_qparams must be"):
            decode_attention(q, banded, v, table, lens, k_qparams=qparams)          # 2 values per token, needs 4
        with pytest.raises(ValueError, match="v_cache must be"):
            decode_attention(q, k, banded, table, lens, v_qparams=banded_qp)        # the band is a K format
        with pytest.raises(ValueError, match="part of a 4-bit format"):
            quantize_kv(k, 8, band=32)
        with pytest.raises(ValueError, match="at least twice as wide"):
            quantize_kv(k, 4, band=64)                                              # head dim 64
        with pytest.raises(ValueError, match="band must be 32 or 64"):
            quantize_kv(k, 4, band=16)

    @requires_gpu
    @pytest.mark.parametrize("bits", [0, 8, 4])
    def test_long_context(self, bits):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 32, 8, 128, [100_000], 16)
        k_codes, k_qp, k_values = _coded(k, bits)
        v_codes, v_qp, v_values = _coded(v, bits)
        _assert_close(decode_attention(q, k_codes, v_codes, table, lens, k_qparams=k_qp, v_qparams=v_qp),
                      decode_attention_reference(q, k_values, v_values, table, lens))

    @requires_gpu
    @pytest.mark.parametrize("band", [32, 64])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_long_context_banded_k(self, band, interleaved):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(1, 32, 8, 128, [100_000], 16)
        k_codes, k_qp, k_values = _banded(_keys_with_a_fixed_part(k, interleaved, band), interleaved, band)
        v_codes, v_qp, v_values = _coded(v, 4)
        out = decode_attention(q, k_codes, v_codes, table, lens, k_qparams=k_qp, v_qparams=v_qp,
                               interleaved=interleaved)
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

    @requires_gpu
    def test_bf16_query_over_banded_k(self):
        from triton_kernels.decode_attention import decode_attention

        q, k, v, table, lens = _case(2, 8, 2, 128, [30, 12], dtype=torch.bfloat16)
        k_codes, k_qp, k_values = _banded(_keys_with_a_fixed_part(k, False), False)
        v_codes, v_qp, v_values = _coded(v, 4)
        out = decode_attention(q, k_codes, v_codes, table, lens, k_qparams=k_qp, v_qparams=v_qp)
        assert out.dtype == torch.bfloat16
        _assert_close(out, decode_attention_reference(q, k_values, v_values, table, lens))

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
