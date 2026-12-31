"""Correctness tests for the RoPE and RoPE + KV-append kernels.

Two layers:
  - `TestRopeReference`: mathematical properties of the PyTorch reference. CPU only, no
    Triton needed.
  - `TestRopeKernel` / `TestRopeKVAppend` / `TestRopeKVAppendCoded`: Triton kernels vs the
    reference. These need a GPU, or Triton's CPU interpreter:

        TRITON_INTERPRET=1 pytest tests/test_rope.py -v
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
from reference.rope_reference import (
    rope_kv_append_coded_reference,
    rope_kv_append_reference,
    rope_reference,
)

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"

requires_gpu = pytest.mark.skipif(DEVICE != "cuda", reason="needs a real GPU")

requires_triton = pytest.mark.skipif(
    DEVICE == "cpu" and not INTERPRET,
    reason="Triton RoPE kernels require a GPU (or TRITON_INTERPRET=1)",
)


def _triton_version():
    try:
        import triton
    except ImportError:
        return (0, 0)
    return tuple(int(x) for x in triton.__version__.split(".")[:2])


# `rope_kv_append` writes the tokens-last layout on any Triton; reading it back needs 3.3.
requires_tokens_last = pytest.mark.skipif(_triton_version() < (3, 3), reason="v_tokens_last needs Triton 3.3")


@pytest.fixture(autouse=True)
def _pin_config_in_interpreter(monkeypatch):
    # subhadipmitra@, 2026-12-30: autotune times configs through the GPU driver, which the
    # CPU interpreter does not have. A single config skips the timing step. On a GPU this
    # fixture does nothing, so the real autotune path is still exercised there.
    if INTERPRET:
        from triton_kernels.rope import _ROPE_CONFIGS, _rope_kernel, _rope_kv_append_kernel

        for kernel in (_rope_kernel, _rope_kv_append_kernel):
            monkeypatch.setattr(kernel, "configs", [_ROPE_CONFIGS[2]])
        # One test reads back what it appended, through the decode attention kernels.
        from triton_kernels.decode_attention import _decode_reduce_kernel, _decode_split_kernel

        for kernel in (_decode_split_kernel, _decode_reduce_kernel):
            monkeypatch.setattr(kernel, "configs", kernel.configs[:1])


def _tables(positions: torch.Tensor, R: int, base: float = 10000.0):
    """cos / sin tables, independent of triton_kernels so CPU tests need no Triton."""
    inv_freq = base ** (-torch.arange(0, R, 2, dtype=torch.float64) / R)
    angles = positions.double()[:, None] * inv_freq[None, :]
    return angles.cos().float(), angles.sin().float()


def _inputs(T, HQ, HK, D, R, dtype=torch.float16):
    torch.manual_seed(0)
    q = torch.randn(T, HQ, D, device=DEVICE, dtype=dtype)
    k = torch.randn(T, HK, D, device=DEVICE, dtype=dtype)
    v = torch.randn(T, HK, D, device=DEVICE, dtype=dtype)
    # subhadipmitra@, 2026-12-30: start at a non-zero position. Position 0 is the identity
    # rotation, so a kernel that never rotates would pass a T=1 test there.
    cos, sin = _tables(torch.arange(T) + 17, R)
    return q, k, v, cos.to(DEVICE), sin.to(DEVICE)


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_hub_copy_matches_source():
    """hub/rope ships a copy of the kernel; a fix made in one place must reach the other."""
    root = Path(__file__).resolve().parent.parent
    hub_copy = root / "hub" / "rope" / "torch-ext" / "rope" / "kernel.py"
    assert hub_copy.read_text() == (root / "triton_kernels" / "rope.py").read_text()


class TestRopeReference:
    """Properties that define RoPE, checked on the reference itself (CPU)."""

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_position_zero_is_identity(self, interleaved):
        x = torch.randn(1, 4, 64)
        cos, sin = _tables(torch.zeros(1), 64)
        torch.testing.assert_close(rope_reference(x, cos, sin, interleaved), x)

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_dot_product_depends_on_relative_position(self, interleaved):
        torch.manual_seed(0)
        q, k = torch.randn(1, 1, 64), torch.randn(1, 1, 64)

        def score(pq, pk):
            rq = rope_reference(q, *_tables(torch.tensor([pq]), 64), interleaved)
            rk = rope_reference(k, *_tables(torch.tensor([pk]), 64), interleaved)
            return (rq * rk).sum()

        torch.testing.assert_close(score(5, 2), score(105, 102), rtol=1e-4, atol=1e-4)
        assert (score(5, 2) - score(5, 4)).abs() > 1e-2

    def test_layouts_differ_only_by_permutation(self):
        torch.manual_seed(0)
        x = torch.randn(3, 2, 64)
        cos, sin = _tables(torch.arange(3) + 1, 64)
        perm = torch.arange(64).reshape(2, 32).T.reshape(-1)  # half-split -> interleaved
        half = rope_reference(x, cos, sin, interleaved=False)
        inter = rope_reference(x[..., perm], cos, sin, interleaved=True)
        torch.testing.assert_close(inter, half[..., perm])


@requires_triton
class TestRopeKernel:
    """Triton `rope` vs the PyTorch reference."""

    @pytest.mark.parametrize("T,HQ,HK,D,R", [
        (1, 32, 8, 128, 128),    # decode, Llama-3-8B GQA
        (7, 32, 32, 128, 128),   # K heads == Q heads
        (16, 12, 1, 64, 64),     # MQA, head count not a power of two
        (5, 6, 5, 64, 64),       # K ends in the middle of a head tile
        (4, 32, 8, 64, 16),      # partial rotary, power-of-two tail width
        (4, 8, 8, 80, 20),       # partial rotary, no dim is a power of two
        (3, 8, 2, 96, 96),       # head dim not a power of two
    ])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_matches_reference(self, T, HQ, HK, D, R, interleaved):
        from triton_kernels.rope import rope

        q, k, _, cos, sin = _inputs(T, HQ, HK, D, R)
        q_out, k_out = rope(q, k, cos, sin, interleaved)
        _assert_close(q_out, rope_reference(q, cos, sin, interleaved))
        _assert_close(k_out, rope_reference(k, cos, sin, interleaved))
        # Dims past R must be bit-exact copies, not merely close.
        assert torch.equal(q_out[..., R:], q[..., R:])
        assert torch.equal(k_out[..., R:], k[..., R:])

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_transposed_view(self, interleaved):
        """(H, T, D) storage viewed as (T, H, D): non-default token and head strides."""
        from triton_kernels.rope import rope

        q, k, _, cos, sin = _inputs(6, 8, 4, 64, 64)
        q_view = q.transpose(0, 1).contiguous().transpose(0, 1)
        k_view = k.transpose(0, 1).contiguous().transpose(0, 1)
        q_out, k_out = rope(q_view, k_view, cos, sin, interleaved)
        _assert_close(q_out, rope_reference(q, cos, sin, interleaved))
        _assert_close(k_out, rope_reference(k, cos, sin, interleaved))

    def test_bf16(self):
        from triton_kernels.rope import rope

        q, k, _, cos, sin = _inputs(4, 8, 4, 64, 64, dtype=torch.bfloat16)
        q_out, k_out = rope(q, k, cos, sin)
        assert q_out.dtype == k_out.dtype == torch.bfloat16
        _assert_close(q_out, rope_reference(q, cos, sin))
        _assert_close(k_out, rope_reference(k, cos, sin))

    def test_every_autotune_config(self, monkeypatch):
        """Autotune only returns the fastest config, so a broken slower one would hide."""
        from triton_kernels.rope import _ROPE_CONFIGS, _rope_kernel, rope

        q, k, _, cos, sin = _inputs(5, 12, 5, 64, 32)
        q_ref, k_ref = rope_reference(q, cos, sin), rope_reference(k, cos, sin)
        for cfg in _ROPE_CONFIGS:
            monkeypatch.setattr(_rope_kernel, "configs", [cfg])
            monkeypatch.setattr(_rope_kernel, "cache", {})
            q_out, k_out = rope(q, k, cos, sin)
            _assert_close(q_out, q_ref)
            _assert_close(k_out, k_ref)

    @requires_gpu
    def test_more_than_65535_tokens(self):
        """CUDA caps grid dims 1 and 2 at 65535 programs; a prefill batch can exceed that."""
        from triton_kernels.rope import rope

        q, k, _, cos, sin = _inputs(70_000, 2, 1, 64, 64)
        q_out, k_out = rope(q, k, cos, sin)
        _assert_close(q_out, rope_reference(q, cos, sin))
        _assert_close(k_out, rope_reference(k, cos, sin))

    @requires_gpu
    def test_offsets_past_2_31_elements(self):
        """token * stride no longer fits in 32 bits once a tensor holds 2^31 elements."""
        from triton_kernels.rope import rope

        if torch.cuda.mem_get_info()[0] < 16 * 2**30:
            pytest.skip("needs 16 GB of free GPU memory")
        T, HQ, D = 300_000, 64, 128      # 2.46e9 elements; element 2^31 is in token 262144
        q, k, _, cos, sin = _inputs(T, HQ, 1, D, D)
        q_out, k_out = rope(q, k, cos, sin)
        # subhadipmitra@, 2026-12-30: check slices, not the whole tensor. The reference
        # works in FP32 and complex, which would need tens of GB at this size.
        for sl in (slice(0, 8), slice(262_140, 262_152), slice(T - 8, T)):
            _assert_close(q_out[sl], rope_reference(q[sl], cos[sl], sin[sl]))
            _assert_close(k_out[sl], rope_reference(k[sl], cos[sl], sin[sl]))

    @requires_gpu
    def test_rejects_mixed_devices(self):
        from triton_kernels.rope import rope

        q, k, _, cos, sin = _inputs(2, 4, 4, 64, 64)
        with pytest.raises(ValueError, match="same device"):
            rope(q, k, cos.cpu(), sin)

    def test_cos_sin_tables(self):
        from triton_kernels.rope import rope_cos_sin

        positions = torch.tensor([0, 1, 131071])
        cos, sin = rope_cos_sin(positions, 128, base=500000.0)
        ref_cos, ref_sin = _tables(positions, 128, base=500000.0)
        torch.testing.assert_close(cos, ref_cos)
        torch.testing.assert_close(sin, ref_sin)


@requires_triton
class TestRopeKVAppend:
    """Triton `rope_kv_append` vs the PyTorch reference."""

    SENTINEL = 7.0  # cache fill value, to detect writes to slots that were not asked for

    def _run(self, k_cache, v_cache, slots, T, HQ, HK, D, R, interleaved=False):
        from triton_kernels.rope import rope_kv_append

        q, k, v, cos, sin = _inputs(T, HQ, HK, D, R)
        q_ref, k_ref, v_ref = rope_kv_append_reference(
            q, k, v, cos, sin, k_cache, v_cache, slots, interleaved)
        q_out = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, interleaved)
        _assert_close(q_out, q_ref)
        _assert_close(k_cache, k_ref)
        # V is only copied, and untouched slots keep the sentinel: both must be exact.
        assert torch.equal(v_cache, v_ref)
        return q, k, v, cos, sin

    def _cache(self, *shape):
        return torch.full(shape, self.SENTINEL, device=DEVICE, dtype=torch.float16)

    @pytest.mark.parametrize("T,HQ,HK,D,R", [
        (1, 32, 8, 128, 128),
        (9, 12, 5, 64, 64),
        (4, 8, 8, 80, 20),
    ])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_contiguous_cache(self, T, HQ, HK, D, R, interleaved):
        k_cache, v_cache = self._cache(32, HK, D), self._cache(32, HK, D)
        slots = torch.arange(T, device=DEVICE) + 11
        self._run(k_cache, v_cache, slots, T, HQ, HK, D, R, interleaved)
        assert (k_cache[:11] == self.SENTINEL).all() and (k_cache[11 + T:] == self.SENTINEL).all()

    def test_paged_cache(self):
        T, HQ, HK, D, block_size = 10, 8, 4, 64, 4
        k_cache, v_cache = self._cache(6, block_size, HK, D), self._cache(6, block_size, HK, D)
        # Logical blocks 0, 1, 2 live in physical blocks 4, 0, 3.
        block_table = torch.tensor([4, 0, 3], device=DEVICE)
        pos = torch.arange(T, device=DEVICE)
        slots = block_table[pos // block_size] * block_size + pos % block_size
        _, _, v, _, _ = self._run(k_cache, v_cache, slots, T, HQ, HK, D, D)
        assert torch.equal(v_cache[4, 1], v[1])   # token 1 -> logical block 0, offset 1
        assert torch.equal(v_cache[3, 1], v[9])   # token 9 -> logical block 2, offset 1

    def test_out_of_range_slots_are_skipped(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 4, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        # subhadipmitra@, 2026-12-30: give the kernel a window into a larger buffer, so an
        # out-of-bounds write lands in memory we can inspect instead of failing silently.
        k_buf, v_buf = self._cache(24, H, D), self._cache(24, H, D)
        slots = torch.tensor([-1, 2, 8, 0], device=DEVICE)
        rope_kv_append(q, k, v, cos, sin, k_buf[8:16], v_buf[8:16], slots)
        written = [8 + 2, 8 + 0]
        others = [i for i in range(24) if i not in written]
        assert (k_buf[others] == self.SENTINEL).all() and (v_buf[others] == self.SENTINEL).all()
        assert torch.equal(v_buf[written], v[[1, 3]])

    def test_cached_k_equals_unfused_rope(self):
        """Fusion changes where K is stored, not its value."""
        from triton_kernels.rope import rope, rope_kv_append

        T, HQ, HK, D = 6, 8, 4, 64
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        q_rot, k_rot = rope(q, k, cos, sin)
        k_cache, v_cache = self._cache(T, HK, D), self._cache(T, HK, D)
        q_fused = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache,
                                 torch.arange(T, device=DEVICE))
        _assert_close(q_fused, q_rot)                                     # not exact: see the banded test
        assert torch.equal(k_cache, k_rot)

    def test_every_autotune_config(self, monkeypatch):
        from triton_kernels.rope import _ROPE_CONFIGS, _rope_kv_append_kernel

        T, HQ, HK, D = 5, 12, 5, 64
        slots = torch.tensor([3, 0, -1, 7, 1], device=DEVICE)
        for cfg in _ROPE_CONFIGS:
            monkeypatch.setattr(_rope_kv_append_kernel, "configs", [cfg])
            monkeypatch.setattr(_rope_kv_append_kernel, "cache", {})
            self._run(self._cache(8, HK, D), self._cache(8, HK, D), slots, T, HQ, HK, D, 32)

    @requires_gpu
    def test_more_than_65535_tokens(self):
        T, HQ, HK, D = 70_000, 2, 1, 64
        slots = torch.randperm(T, device=DEVICE)
        self._run(self._cache(T, HK, D), self._cache(T, HK, D), slots, T, HQ, HK, D, D)

    def test_rejects_inputs_that_share_memory_with_the_cache(self):
        """Rotating K in place inside the cache would rotate it once per autotune run."""
        from triton_kernels.rope import rope_kv_append

        T, H, D = 4, 4, 64
        q, _, v, cos, sin = _inputs(T, H, H, D, D)
        k_cache, v_cache = self._cache(8, H, D), self._cache(8, H, D)
        with pytest.raises(ValueError, match="share memory"):
            rope_kv_append(q, k_cache[:T], v, cos, sin, k_cache, v_cache,
                           torch.arange(T, device=DEVICE))

    def test_rejects_non_contiguous_cache(self):
        from triton_kernels.rope import rope_kv_append

        q, k, v, cos, sin = _inputs(2, 4, 4, 64, 64)
        bad = self._cache(8, 4, 128)[..., ::2]
        with pytest.raises(ValueError, match="contiguous"):
            rope_kv_append(q, k, v, cos, sin, bad, bad, torch.arange(2, device=DEVICE))


@requires_triton
class TestRopeKVAppendCoded:
    """`rope_kv_append` writing the cache as 8-bit or 4-bit codes."""

    FILL = {torch.float16: 7.0, torch.int8: 77, torch.uint8: 0x5A}

    def _cache(self, bits, slots, HK, D):
        """An empty cache of the given format and its qparams (None for FP16), both sentinel-filled."""
        dtype, width = {0: (torch.float16, D), 8: (torch.int8, D), 4: (torch.uint8, D // 2)}[bits]
        cache = torch.full((*slots, HK, width), self.FILL[dtype], device=DEVICE, dtype=dtype)
        qparams = None if bits == 0 else torch.full((*slots, HK, 2), 7.0, device=DEVICE, dtype=torch.float16)
        return cache, qparams

    @staticmethod
    def _values(cache, qparams, bits):
        return cache.float() if bits == 0 else dequantize_kv_reference(cache, qparams, bits)

    @pytest.mark.parametrize("k_bits,v_bits", [(8, 8), (4, 4), (4, 0), (0, 8), (8, 4)])
    @pytest.mark.parametrize("interleaved", [False, True])
    @pytest.mark.parametrize("T,HQ,HK,D,R", [
        (1, 32, 8, 128, 128),
        (9, 12, 5, 64, 64),
        (4, 8, 8, 80, 20),              # partial rotary, head dim not a power of two
    ])
    def test_matches_reference(self, k_bits, v_bits, interleaved, T, HQ, HK, D, R):
        from triton_kernels.rope import rope_kv_append

        q, k, v, cos, sin = _inputs(T, HQ, HK, D, R)
        k_cache, k_qp = self._cache(k_bits, (32,), HK, D)
        v_cache, v_qp = self._cache(v_bits, (32,), HK, D)
        slots = torch.arange(T, device=DEVICE) + 11
        q_ref, k_ref, v_ref, kq_ref, vq_ref = rope_kv_append_coded_reference(
            q, k, v, cos, sin, k_cache, v_cache, k_qp, v_qp, slots, interleaved)
        q_out = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, interleaved,
                               k_qparams=k_qp, v_qparams=v_qp)
        _assert_close(q_out, q_ref)

        # subhadipmitra@, 2026-12-30: compare what the codes stand for, not the codes. A
        # GPU may fuse the rotation's multiply-add where the reference does not, and a
        # last-bit change in a rotated value can move a code by one. V is not rotated, so
        # its codes and qparams must be exact.
        for cache, qp, ref, qp_ref, bits in ((k_cache, k_qp, k_ref, kq_ref, k_bits),
                                             (v_cache, v_qp, v_ref, vq_ref, v_bits)):
            written = slice(11, 11 + T)
            if bits:
                step = qp_ref[written, :, :1].float()
                err = (self._values(cache, qp, bits) - self._values(ref, qp_ref, bits))[written].abs()
                assert (err <= 1.01 * step + 1e-3).all()
                torch.testing.assert_close(qp[written], qp_ref[written], rtol=1e-2, atol=1e-3)
            else:
                _assert_close(cache[written], ref[written])
            # Slots that were not asked for keep their sentinel, in the codes and the qparams.
            for t, r in ((cache, ref), (qp, qp_ref)):
                if t is not None:
                    assert torch.equal(t[:11], r[:11]) and torch.equal(t[11 + T:], r[11 + T:])
        if v_bits:
            assert torch.equal(v_cache, v_ref) and torch.equal(v_qp, vq_ref)

    @pytest.mark.parametrize("bits", [8, 4])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_same_bytes_as_fp16_append_then_quantize(self, bits, interleaved):
        """Never storing FP16 must not change what ends up in the cache."""
        from triton_kernels.decode_attention import quantize_kv
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D, R = 12, 8, 4, 80, 40
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, R)
        slots = torch.randperm(T, device=DEVICE)
        k_fp, _ = self._cache(0, (T,), HK, D)
        v_fp, _ = self._cache(0, (T,), HK, D)
        rope_kv_append(q, k, v, cos, sin, k_fp, v_fp, slots, interleaved)
        k_cache, k_qp = self._cache(bits, (T,), HK, D)
        v_cache, v_qp = self._cache(bits, (T,), HK, D)
        rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, interleaved, k_qparams=k_qp, v_qparams=v_qp)
        for fp, cache, qp in ((k_fp, k_cache, k_qp), (v_fp, v_cache, v_qp)):
            codes, qparams = quantize_kv(fp, bits)
            assert torch.equal(cache, codes) and torch.equal(qp, qparams)

    @staticmethod
    def _model_like_keys(k, band, interleaved):
        """Keys with a fixed part in every element, and a much larger one in the band."""
        # subhadipmitra@, 2026-12-30: a different offset per element, so a row written with
        # the wrong element in the band differs in almost every byte. The band's offsets
        # are ten times larger than the rest, as in a model: a 4-bit range that wrongly
        # takes in a band element then gets a different step. Rotation keeps each pair's
        # magnitude, so the band stays large after it.
        D = k.shape[-1]
        fixed = torch.linspace(-20, 20, D, device=k.device)
        fixed[band_elements(D, band, interleaved)] += torch.linspace(150, 250, band, device=k.device)
        return (k.float() + fixed).to(k.dtype)

    def _banded_cache(self, slots, HK, D, band=32):
        """An empty banded K cache and its qparams, both sentinel-filled."""
        cache = torch.full((*slots, HK, band + (D - band) // 2), 77, device=DEVICE, dtype=torch.int8)
        return cache, torch.full((*slots, HK, 4), 7.0, device=DEVICE, dtype=torch.float16)

    @pytest.mark.parametrize("interleaved", [False, True])
    @pytest.mark.parametrize("v_bits", [0, 4])
    @pytest.mark.parametrize("T,HQ,HK,D,band", [
        (12, 8, 4, 128, 32),            # the common shape: 32 band bytes + 48 bytes of 4-bit codes
        (12, 8, 4, 128, 64),            # a wide band: 64 + 32 bytes
        (5, 12, 5, 64, 32),             # the band is half of the row; heads do not fill a tile
        (7, 8, 4, 80, 32),              # head dim not a power of two
        (3, 32, 8, 96, 32),
        (4, 8, 3, 160, 64),
    ])
    def test_banded_k_same_bytes_as_fp16_append_then_quantize(self, interleaved, v_bits, T, HQ, HK, D, band):
        from triton_kernels.decode_attention import quantize_kv
        from triton_kernels.rope import rope_kv_append

        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        k = self._model_like_keys(k, band, interleaved)
        slots = torch.randperm(T, device=DEVICE) + 2
        k_fp, _ = self._cache(0, (T + 4,), HK, D)
        v_fp, _ = self._cache(0, (T + 4,), HK, D)
        q_fp = rope_kv_append(q, k, v, cos, sin, k_fp, v_fp, slots, interleaved)
        k_cache, k_qp = self._banded_cache((T + 4,), HK, D, band)
        v_cache, v_qp = self._cache(v_bits, (T + 4,), HK, D)
        q_out = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, interleaved,
                               k_qparams=k_qp, v_qparams=v_qp)
        # subhadipmitra@, 2027-01-02: the two calls may be tuned to different configs, and the
        # compiler may fuse either product of y2 = x2 * cos + x1 * sin. On A100 that moves about
        # 1 rotated Q value in 15,000 by the last bit or two, so Q is compared with a tolerance.
        # What reaches the cache was the same bytes under every config, and stays exact below.
        _assert_close(q_out, q_fp)
        written = slice(2, 2 + T)
        codes, qparams = quantize_kv(k_fp[written], 4, band=band, interleaved=interleaved)
        assert torch.equal(k_cache[written], codes) and torch.equal(k_qp[written], qparams)
        # Slots that were not asked for keep their sentinel, in the codes and the qparams.
        for t in (k_cache, k_qp):
            assert (t[:2] == t[0, 0, 0]).all() and (t[2 + T:] == t[0, 0, 0]).all()
        if v_bits:
            v_codes, v_qparams = quantize_kv(v_fp[written], v_bits)
            assert torch.equal(v_cache[written], v_codes) and torch.equal(v_qp[written], v_qparams)

    @pytest.mark.parametrize("band", [32, 64])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_banded_k_is_read_back_by_decode_attention(self, interleaved, band):
        """Append banded K and 4-bit V, then attend over them: the two kernels must agree on the layout."""
        from reference.decode_attention_reference import decode_attention_reference
        from triton_kernels.decode_attention import decode_attention
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D, block = 24, 8, 2, 128, 8
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        k = self._model_like_keys(k, band, interleaved)
        k_cache, k_qp = self._banded_cache((4, block), HK, D, band)
        v_cache, v_qp = self._cache(4, (4, block), HK, D)
        table = torch.tensor([[2, 0, 3]], device=DEVICE)
        slots = table[0, torch.arange(T, device=DEVICE) // block] * block + torch.arange(T, device=DEVICE) % block
        q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, interleaved,
                               k_qparams=k_qp, v_qparams=v_qp)
        lens = torch.tensor([T], device=DEVICE)
        out = decode_attention(q_rot[-1:], k_cache, v_cache, table, lens, k_qparams=k_qp, v_qparams=v_qp,
                               interleaved=interleaved)
        k_values = dequantize_kv_reference(k_cache, k_qp, 4, band=band, interleaved=interleaved)
        v_values = dequantize_kv_reference(v_cache, v_qp, 4)
        _assert_close(out, decode_attention_reference(q_rot[-1:], k_values, v_values, table, lens))
        # The stored keys are the rotated ones, to 4-bit accuracy.
        k_rot = rope_reference(k, cos, sin, interleaved).float()
        stored = k_values.view(-1, HK, D)[slots]
        assert (stored - k_rot).norm() / k_rot.norm() < 0.1

    def _tokens_last_cache(self, bits, blocks, block, HK, D):
        dtype, width = {8: (torch.int8, D), 4: (torch.uint8, D // 2)}[bits]
        return torch.full((blocks, HK, width, block), self.FILL[dtype], device=DEVICE, dtype=dtype)

    @pytest.mark.parametrize("v_bits", [8, 4])
    @pytest.mark.parametrize("T,HQ,HK,D,blocks,block", [
        (20, 8, 4, 128, 3, 16),         # the common shape
        (9, 12, 5, 80, 4, 8),           # head dim not a power of two; heads do not fill a tile
        (11, 32, 8, 64, 5, 5),          # a block size that is not a power of two can still be written
    ])
    def test_tokens_last_v_holds_the_same_bytes(self, v_bits, T, HQ, HK, D, blocks, block):
        from triton_kernels.rope import rope_kv_append

        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        slots = torch.randperm(blocks * block, device=DEVICE)[:T]
        slots[2], slots[4] = -1, blocks * block + 3                       # neither may be written
        caches = []
        for tokens_last in (False, True):
            k_cache, k_qp = self._cache(8, (blocks, block), HK, D)
            v_cache, v_qp = self._cache(v_bits, (blocks, block), HK, D)
            if tokens_last:
                v_cache = self._tokens_last_cache(v_bits, blocks, block, HK, D)
            q_out = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp,
                                   v_tokens_last=tokens_last)
            caches.append((q_out, k_cache, k_qp, v_qp, v_cache.permute(0, 3, 1, 2) if tokens_last else v_cache))
        usual, last = caches
        _assert_close(last[0], usual[0])                                  # not exact: see the banded test
        for a, b in zip(usual[1:], last[1:]):
            assert torch.equal(a, b)                                      # untouched slots included

    @requires_tokens_last
    @pytest.mark.parametrize("v_bits", [8, 4])
    def test_tokens_last_v_is_read_back_by_decode_attention(self, v_bits):
        from reference.decode_attention_reference import decode_attention_reference
        from triton_kernels.decode_attention import decode_attention
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D, block = 24, 8, 2, 128, 8
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        k_cache, k_qp = self._cache(8, (4, block), HK, D)
        v_cache, v_qp = self._tokens_last_cache(v_bits, 4, block, HK, D), self._cache(v_bits, (4, block), HK, D)[1]
        table = torch.tensor([[2, 0, 3]], device=DEVICE)
        slots = table[0, torch.arange(T, device=DEVICE) // block] * block + torch.arange(T, device=DEVICE) % block
        q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp,
                               v_tokens_last=True)
        lens = torch.tensor([T], device=DEVICE)
        out = decode_attention(q_rot[-1:], k_cache, v_cache, table, lens, k_qparams=k_qp, v_qparams=v_qp,
                               v_tokens_last=True)
        k_values = dequantize_kv_reference(k_cache, k_qp, 8)
        v_values = dequantize_kv_reference(v_cache.permute(0, 3, 1, 2), v_qp, v_bits)
        _assert_close(out, decode_attention_reference(q_rot[-1:], k_values, v_values, table, lens))
        # And what was stored is V, to the accuracy of the format.
        stored = v_values.reshape(-1, HK, D)[slots]
        assert (stored - v.float()).norm() / v.float().norm() < (0.01 if v_bits == 8 else 0.15)

    def test_tokens_last_v_rejects_what_it_cannot_store(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 3, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        slots = torch.arange(T, device=DEVICE)
        k_cache, _ = self._cache(0, (2, 8), H, D)
        v_cache, v_qp = self._cache(8, (2, 8), H, D)
        last = self._tokens_last_cache(8, 2, 8, H, D)

        def append(kc, vc, qp):
            rope_kv_append(q, k, v, cos, sin, kc, vc, slots, v_qparams=qp, v_tokens_last=True)

        with pytest.raises(ValueError, match="v_tokens_last needs"):
            append(k_cache, torch.zeros_like(k_cache), None)              # FP16
        with pytest.raises(ValueError, match="v_tokens_last needs"):
            append(k_cache, v_cache.permute(0, 2, 3, 1), v_qp)            # not contiguous
        with pytest.raises(ValueError, match="v_cache must be"):
            append(k_cache, v_cache, v_qp)                                # the usual layout
        with pytest.raises(ValueError, match="same slots and heads"):
            append(k_cache.view(-1, H, D), last, v_qp)                    # K is not paged

    def test_banded_k_rejects_what_it_cannot_store(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 3, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, 32)                       # rotary dim is half the head
        k_cache, k_qp = self._banded_cache((T,), H, D)
        v_cache, _ = self._cache(0, (T,), H, D)
        slots = torch.arange(T, device=DEVICE)
        with pytest.raises(ValueError, match="whole head dim"):
            rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp)
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        with pytest.raises(ValueError, match="k_qparams must be"):
            rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp[..., :2].contiguous())
        with pytest.raises(ValueError, match="v_cache must be"):
            rope_kv_append(q, k, v, cos, sin, v_cache, k_cache, slots, v_qparams=k_qp)

    @pytest.mark.parametrize("bits", [8, 4])
    def test_rows_that_stress_the_range_and_the_clamp(self, bits):
        from triton_kernels.decode_attention import quantize_kv
        from triton_kernels.rope import rope_kv_append

        # subhadipmitra@, 2026-12-30: three kinds of row that random data never produces.
        # All-positive rows with a padded tile (D = 80, R = 20): the padding loads as 0 and
        # must stay out of the row's minimum. Rows spanning a few FP16 subnormals: the step
        # rounds down by more than half a code, so the top code needs its clamp. Rows whose
        # step rounds to zero. Position 0 is the identity rotation, which lets K be set too.
        T, H, D, R = 6, 4, 80, 20
        q, k, v, _, _ = _inputs(T, H, H, D, R)
        cos, sin = (t.to(DEVICE) for t in _tables(torch.zeros(T), R))
        tiny = 2.0 ** -24                                                 # smallest FP16 subnormal
        k = k.abs() + 1
        v = v.abs() + 1
        v[2] = torch.arange(D, device=DEVICE).remainder(2).to(v.dtype) * (17 * tiny)
        v[3] = torch.arange(D, device=DEVICE).remainder(2).to(v.dtype) * tiny
        k[4] = v[2]
        k_fp, _ = self._cache(0, (T,), H, D)
        v_fp, _ = self._cache(0, (T,), H, D)
        slots = torch.arange(T, device=DEVICE)
        rope_kv_append(q, k, v, cos, sin, k_fp, v_fp, slots)
        assert torch.equal(k_fp, k)
        k_cache, k_qp = self._cache(bits, (T,), H, D)
        v_cache, v_qp = self._cache(bits, (T,), H, D)
        rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp)
        for fp, cache, qp in ((k_fp, k_cache, k_qp), (v_fp, v_cache, v_qp)):
            codes, qparams = quantize_kv(fp, bits)
            assert torch.equal(cache, codes) and torch.equal(qp, qparams)
        assert (k_qp[:4, :, 1] >= 1).all() and (v_qp[:2, :, 1].float() + (128 if bits == 8 else 0) * v_qp[:2, :, 0].float() >= 0.99).all()

    def test_values_are_within_half_a_step_of_the_rotated_keys(self):
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D = 6, 8, 4, 64
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        for bits in (8, 4):
            k_cache, k_qp = self._cache(bits, (T,), HK, D)
            v_cache, v_qp = self._cache(bits, (T,), HK, D)
            rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, torch.arange(T, device=DEVICE),
                           k_qparams=k_qp, v_qparams=v_qp)
            k_rot = rope_reference(k, cos, sin).float()
            for values, target, qp in ((self._values(k_cache, k_qp, bits), k_rot, k_qp),
                                       (self._values(v_cache, v_qp, bits), v.float(), v_qp)):
                # Half a step, plus the FP16 rounding of the step and zero themselves.
                assert ((values - target).abs() <= 0.51 * qp[..., :1].float() + 1e-2).all()

    def test_a_constant_row_is_stored_exactly(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 3, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        v = torch.full_like(v, -2.5)
        k_cache, _ = self._cache(0, (T,), H, D)
        v_cache, v_qp = self._cache(4, (T,), H, D)
        rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, torch.arange(T, device=DEVICE), v_qparams=v_qp)
        assert torch.equal(self._values(v_cache, v_qp, 4), v.float())

    @pytest.mark.parametrize("bits", [8, 4])
    def test_paged_cache_feeds_decode_attention(self, bits):
        """Append in codes, then attend over the same cache: the write and read formats agree."""
        from triton_kernels.decode_attention import decode_attention
        from triton_kernels.rope import rope_kv_append

        L, HQ, HK, D, block_size = 37, 8, 2, 64, 4
        q, k, v, cos, sin = _inputs(L, HQ, HK, D, D)
        k_cache, k_qp = self._cache(bits, (12, block_size), HK, D)
        v_cache, v_qp = self._cache(bits, (12, block_size), HK, D)
        block_table = torch.randperm(12, device=DEVICE)[:10].view(1, 10)
        pos = torch.arange(L, device=DEVICE)
        slots = block_table[0, pos // block_size] * block_size + pos % block_size
        q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp)

        lens = torch.tensor([L], device=DEVICE)
        out = decode_attention(q_rot[-1:], k_cache, v_cache, block_table, lens, k_qparams=k_qp, v_qparams=v_qp)
        ref = decode_attention_reference(q_rot[-1:], self._values(k_cache, k_qp, bits),
                                         self._values(v_cache, v_qp, bits), block_table, lens)
        _assert_close(out, ref)
        # And it is close to attention over the unquantized keys and values.
        k_fp = torch.zeros(12, block_size, HK, D, device=DEVICE, dtype=torch.float16)
        v_fp = torch.zeros_like(k_fp)
        k_fp.view(-1, HK, D)[slots] = rope_reference(k, cos, sin)
        v_fp.view(-1, HK, D)[slots] = v
        exact = decode_attention_reference(q_rot[-1:], k_fp, v_fp, block_table, lens)
        assert (out.float() - exact.float()).abs().max() < (0.03 if bits == 8 else 0.4)

    def test_out_of_range_slots_are_skipped(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 4, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        k_buf, kq_buf = self._cache(4, (24,), H, D)
        v_buf, vq_buf = self._cache(8, (24,), H, D)
        slots = torch.tensor([-1, 2, 8, 0], device=DEVICE)
        rope_kv_append(q, k, v, cos, sin, k_buf[8:16], v_buf[8:16], slots,
                       k_qparams=kq_buf[8:16], v_qparams=vq_buf[8:16])
        others = [i for i in range(24) if i not in (8 + 2, 8 + 0)]
        assert (k_buf[others] == 0x5A).all() and (v_buf[others] == 77).all()
        assert (kq_buf[others] == 7.0).all() and (vq_buf[others] == 7.0).all()
        codes, qparams = quantize_kv_reference(v[[1, 3]], 8)
        assert torch.equal(v_buf[[10, 8]], codes) and torch.equal(vq_buf[[10, 8]], qparams)

    def test_every_autotune_config(self, monkeypatch):
        from triton_kernels.rope import _ROPE_CONFIGS, _rope_kv_append_kernel, rope_kv_append

        T, HQ, HK, D, R = 5, 12, 5, 64, 32
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, R)
        slots = torch.tensor([3, 0, -1, 7, 1], device=DEVICE)
        expected = None
        for cfg in _ROPE_CONFIGS:
            monkeypatch.setattr(_rope_kv_append_kernel, "configs", [cfg])
            monkeypatch.setattr(_rope_kv_append_kernel, "cache", {})
            k_cache, k_qp = self._cache(4, (8,), HK, D)
            v_cache, v_qp = self._cache(8, (8,), HK, D)
            rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp)
            got = (k_cache, k_qp, v_cache, v_qp)
            expected = got if expected is None else expected
            assert all(torch.equal(a, b) for a, b in zip(got, expected))
        ref = rope_kv_append_coded_reference(q, k, v, cos, sin, *self._cache(4, (8,), HK, D)[:1],
                                             *self._cache(8, (8,), HK, D)[:1],
                                             self._cache(4, (8,), HK, D)[1], self._cache(8, (8,), HK, D)[1], slots)
        assert torch.equal(expected[2], ref[2]) and torch.equal(expected[3], ref[4])

    def test_rejects_bad_inputs(self):
        from triton_kernels.rope import rope_kv_append

        T, H, D = 2, 4, 64
        q, k, v, cos, sin = _inputs(T, H, H, D, D)
        slots = torch.arange(T, device=DEVICE)
        k4, k4_qp = self._cache(4, (8,), H, D)
        v8, v8_qp = self._cache(8, (8,), H, D)
        fp, _ = self._cache(0, (8,), H, D)
        with pytest.raises(ValueError, match="k_qparams must be"):
            rope_kv_append(q, k, v, cos, sin, k4, fp, slots)                          # codes with nowhere for the scale
        with pytest.raises(ValueError, match="v_qparams must be"):
            rope_kv_append(q, k, v, cos, sin, fp, v8, slots, v_qparams=v8_qp[:4])
        with pytest.raises(ValueError, match="k_cache is floating point"):
            rope_kv_append(q, k, v, cos, sin, fp, fp.clone(), slots, k_qparams=k4_qp)
        with pytest.raises(ValueError, match="4-bit codes of 32 bytes"):
            rope_kv_append(q, k, v, cos, sin, k4[..., :-1], fp, slots, k_qparams=k4_qp)
        with pytest.raises(ValueError, match="same slots and heads"):
            rope_kv_append(q, k, v, cos, sin, k4, v8[:4], slots, k_qparams=k4_qp, v_qparams=v8_qp[:4])
        # The qparams are written in place too, so they may not live in an input's memory.
        inside_k = k.view(-1)[: 8 * H * 2].view(8, H, 2)
        with pytest.raises(ValueError, match="share memory"):
            rope_kv_append(q, k, v, cos, sin, k4, v8, slots, k_qparams=k4_qp, v_qparams=inside_k)
        # Half-split pairs dim i with i + R / 2; an odd half cannot be packed two to a byte.
        cos6, sin6 = _tables(torch.arange(T) + 3, 6)
        with pytest.raises(ValueError, match="multiple of 4"):
            rope_kv_append(q, k, v, cos6.to(DEVICE), sin6.to(DEVICE), k4, fp, slots, k_qparams=k4_qp)
        # Interleaved pairs dim 2i with 2i + 1, one byte each, so the same tables are fine there.
        rope_kv_append(q, k, v, cos6.to(DEVICE), sin6.to(DEVICE), k4, fp, slots, interleaved=True, k_qparams=k4_qp)

    @requires_gpu
    @pytest.mark.parametrize("bits", [8, 4])
    def test_bf16(self, bits):
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D = 6, 8, 4, 64
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D, dtype=torch.bfloat16)
        k_cache, k_qp = self._cache(bits, (T,), HK, D)
        v_cache, v_qp = self._cache(bits, (T,), HK, D)
        k_qp, v_qp = k_qp.to(torch.bfloat16), v_qp.to(torch.bfloat16)
        q_out = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, torch.arange(T, device=DEVICE),
                               k_qparams=k_qp, v_qparams=v_qp)
        _assert_close(q_out, rope_reference(q, cos, sin))
        k_rot = rope_reference(k, cos, sin).float()
        for values, target, qp in ((self._values(k_cache, k_qp, bits), k_rot, k_qp),
                                   (self._values(v_cache, v_qp, bits), v.float(), v_qp)):
            assert ((values - target).abs() <= 0.52 * qp[..., :1].float() + 3e-2).all()

    # subhadipmitra@, 2026-12-30: 4.5 million codes per cache, compared bit for bit. This is
    # also the test that catches inexact arithmetic on a GPU, which the CPU interpreter
    # cannot show: with Triton's default division about 1 code in 20,000 was one off, and
    # with a step computed by division 1 row in 200 had a different 8-bit zero.
    @requires_gpu
    @pytest.mark.parametrize("bits", [8, 4])
    def test_more_than_65535_tokens(self, bits):
        from triton_kernels.decode_attention import quantize_kv
        from triton_kernels.rope import rope_kv_append

        T, HQ, HK, D = 70_000, 2, 1, 64
        q, k, v, cos, sin = _inputs(T, HQ, HK, D, D)
        slots = torch.randperm(T, device=DEVICE)
        k_fp, _ = self._cache(0, (T,), HK, D)
        v_fp, _ = self._cache(0, (T,), HK, D)
        rope_kv_append(q, k, v, cos, sin, k_fp, v_fp, slots)
        k_cache, k_qp = self._cache(bits, (T,), HK, D)
        v_cache, v_qp = self._cache(bits, (T,), HK, D)
        rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots, k_qparams=k_qp, v_qparams=v_qp)
        for fp, cache, qp in ((k_fp, k_cache, k_qp), (v_fp, v_cache, v_qp)):
            codes, qparams = quantize_kv(fp, bits)
            assert torch.equal(cache, codes) and torch.equal(qp, qparams)
