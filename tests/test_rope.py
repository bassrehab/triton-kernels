"""Correctness tests for the RoPE and RoPE + KV-append kernels.

Two layers:
  - `TestRopeReference`: mathematical properties of the PyTorch reference. CPU only, no
    Triton needed.
  - `TestRopeKernel` / `TestRopeKVAppend`: Triton kernels vs the reference. These need a
    GPU, or Triton's CPU interpreter:

        TRITON_INTERPRET=1 pytest tests/test_rope.py -v
"""
import os
from pathlib import Path

import pytest
import torch

from reference.rope_reference import rope_kv_append_reference, rope_reference

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"

requires_gpu = pytest.mark.skipif(DEVICE != "cuda", reason="needs a real GPU")

requires_triton = pytest.mark.skipif(
    DEVICE == "cpu" and not INTERPRET,
    reason="Triton RoPE kernels require a GPU (or TRITON_INTERPRET=1)",
)


@pytest.fixture(autouse=True)
def _pin_config_in_interpreter(monkeypatch):
    # subhadipmitra@, 2026-12-30: autotune times configs through the GPU driver, which the
    # CPU interpreter does not have. A single config skips the timing step. On a GPU this
    # fixture does nothing, so the real autotune path is still exercised there.
    if INTERPRET:
        from triton_kernels.rope import _ROPE_CONFIGS, _rope_kernel, _rope_kv_append_kernel

        for kernel in (_rope_kernel, _rope_kv_append_kernel):
            monkeypatch.setattr(kernel, "configs", [_ROPE_CONFIGS[2]])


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
        assert torch.equal(q_fused, q_rot) and torch.equal(k_cache, k_rot)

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
