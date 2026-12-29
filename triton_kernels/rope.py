"""
Fused RoPE (rotary position embedding) and RoPE + KV-cache append, in Triton.

Every attention layer rotates Q and K by position and then, when decoding, writes K and V
into the KV cache. Done as separate ops, K is written once as a temporary, read back, and
written again into the cache. `rope_kv_append` does all of it in one launch, so rotated K
goes straight from registers to its cache slot.

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

Two conventions decide which dims form a pair (x1, x2). Mixing them up gives a model that
runs but produces garbage, so it is an explicit flag:
  - half-split (default): dim i pairs with i + R // 2. GPT-NeoX, Llama in HF format.
  - interleaved: dim 2i pairs with 2i + 1. GPT-J, original RoFormer, Llama in Meta format.

Tensors use the packed-token layout (T, H, D): T tokens, H heads, D head dim. Only the
first R dims are rotated (R = 2 * cos.shape[-1]); dims [R, D) are copied unchanged, which
covers partial-rotary models.

Performance characteristics:
- 3 FLOPs per rotated element against 4 bytes moved (FP16 read + write), so arithmetic
  intensity is ~0.75 FLOPs/byte. Memory-bound at every shape.
- Fusing the cache append removes the temporary K write and read. See docs/rope.md.

Reference: https://arxiv.org/abs/2104.09864
"""
from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_heads(
    Src, src_stride_h,
    Dst, dst_stride_h,
    offs_h, NUM_HEADS,
    cos, sin,                     # FP32 [HALF], already loaded by the caller
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF: tl.constexpr,           # next_power_of_2(R // 2)
    TAIL: tl.constexpr,           # next_power_of_2(D - R), or 0 for full rotary
    INTERLEAVED: tl.constexpr,
):
    """Rotate one tile of heads for a single token and store it.

    Src and Dst already point at the token (or cache slot), so the same code serves
    Q -> output, K -> output and K -> cache.
    """
    src_h = Src + offs_h[:, None] * src_stride_h
    dst_h = Dst + offs_h[:, None] * dst_stride_h
    h_mask = offs_h[:, None] < NUM_HEADS

    if INTERLEAVED:
        # subhadipmitra@, 2026-12-30: load the pairs as one contiguous tile and
        # de-interleave in registers. Loading even and odd dims through two stride-2
        # pointers is simpler, but neither access is contiguous, so Triton falls back to
        # scalar loads and a bandwidth-bound kernel loses its bandwidth.
        offs_r = tl.arange(0, 2 * HALF)
        mask = h_mask & (offs_r[None, :] < R)
        x = tl.load(src_h + offs_r[None, :], mask=mask, other=0.0).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x, (BLOCK_H, HALF, 2)))
        y1 = x1 * cos[None, :] - x2 * sin[None, :]
        y2 = x2 * cos[None, :] + x1 * sin[None, :]
        y = tl.reshape(tl.join(y1, y2), (BLOCK_H, 2 * HALF))
        tl.store(dst_h + offs_r[None, :], y.to(Dst.dtype.element_ty), mask=mask)
    else:
        offs_p = tl.arange(0, HALF)
        mask = h_mask & (offs_p[None, :] < R // 2)
        x1 = tl.load(src_h + offs_p[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(src_h + R // 2 + offs_p[None, :], mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos[None, :] - x2 * sin[None, :]
        y2 = x2 * cos[None, :] + x1 * sin[None, :]
        tl.store(dst_h + offs_p[None, :], y1.to(Dst.dtype.element_ty), mask=mask)
        tl.store(dst_h + R // 2 + offs_p[None, :], y2.to(Dst.dtype.element_ty), mask=mask)

    # subhadipmitra@, 2026-12-30: TAIL is a constexpr so full-rotary models (the common
    # case) compile this branch away instead of paying for an empty masked copy.
    if TAIL > 0:
        offs_t = tl.arange(0, TAIL)
        t_mask = h_mask & (offs_t[None, :] < D - R)
        t = tl.load(src_h + R + offs_t[None, :], mask=t_mask, other=0.0)
        tl.store(dst_h + R + offs_t[None, :], t.to(Dst.dtype.element_ty), mask=t_mask)


# subhadipmitra@, 2026-12-30: BLOCK_H is the main knob. Larger tiles reuse one cos/sin
# load across more heads; smaller tiles launch more programs, which helps at small T.
# Head dims are small (64-128), so a whole head always fits in a tile and D is not tiled.
_ROPE_CONFIGS = [
    triton.Config({'BLOCK_H': 4}, num_warps=1),
    triton.Config({'BLOCK_H': 4}, num_warps=2),
    triton.Config({'BLOCK_H': 8}, num_warps=2),
    triton.Config({'BLOCK_H': 8}, num_warps=4),
    triton.Config({'BLOCK_H': 16}, num_warps=4),
    triton.Config({'BLOCK_H': 32}, num_warps=8),
]

# subhadipmitra@, 2026-12-30: tune per power-of-two bucket of T, not per exact T. Under
# continuous batching T changes on almost every step, and keying on it directly would
# re-run the whole config sweep each time a new token count shows up.
_ROPE_KEY = ['T_BUCKET', 'NUM_HQ', 'NUM_HK', 'D', 'R', 'INTERLEAVED']


@triton.autotune(configs=_ROPE_CONFIGS, key=_ROPE_KEY)
@triton.jit
def _rope_kernel(
    Q, K,                         # Inputs: [T, NUM_HQ, D], [T, NUM_HK, D]
    QOut, KOut,                   # Outputs, same shapes
    Cos, Sin,                     # Rotation tables: [T, R // 2]
    NUM_HQ, NUM_HK,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_qot, stride_qoh,
    stride_kot, stride_koh,
    stride_ct, stride_st,
    T_BUCKET,                     # autotune key only, unused in the body
    D: tl.constexpr,
    R: tl.constexpr,
    HALF: tl.constexpr,
    TAIL: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Rotate Q and K in one launch. Each program handles one token and BLOCK_H heads."""
    # subhadipmitra@, 2026-12-30: 64-bit offsets throughout. token * stride passes 2^31
    # once a tensor holds 2^31 elements (4 GB in FP16); a 32-bit product would wrap to a
    # negative offset and write outside the output.
    pid = tl.program_id(0).to(tl.int64)
    tiles = (NUM_HQ + BLOCK_H - 1) // BLOCK_H
    pid_t = pid // tiles
    h0 = (pid % tiles) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)

    # subhadipmitra@, 2026-12-30: cos/sin depend on position, not on the head, so load
    # them once per program and reuse them for every Q and K head in the tile.
    offs_p = tl.arange(0, HALF)
    p_mask = offs_p < R // 2
    cos = tl.load(Cos + pid_t * stride_ct + offs_p, mask=p_mask, other=0.0).to(tl.float32)
    sin = tl.load(Sin + pid_t * stride_st + offs_p, mask=p_mask, other=0.0).to(tl.float32)

    _rotate_heads(Q + pid_t * stride_qt, stride_qh, QOut + pid_t * stride_qot, stride_qoh,
                  offs_h, NUM_HQ, cos, sin, D, R, BLOCK_H, HALF, TAIL, INTERLEAVED)

    # subhadipmitra@, 2026-12-30: with GQA, K has fewer heads than Q (e.g. 8 vs 32). The
    # grid is sized for Q, so programs past the last K head skip K entirely.
    if h0 < NUM_HK:
        _rotate_heads(K + pid_t * stride_kt, stride_kh, KOut + pid_t * stride_kot, stride_koh,
                      offs_h, NUM_HK, cos, sin, D, R, BLOCK_H, HALF, TAIL, INTERLEAVED)


# subhadipmitra@, 2026-12-30: autotune runs this kernel many times against the caller's
# live cache. That is safe because every run stores the same values in the same slots,
# as long as the inputs do not share memory with the caches (rope_kv_append rejects that).
# Anything that accumulates (atomic_add) would need reset_to_zero here, and that would
# wipe the cache.
@triton.autotune(configs=_ROPE_CONFIGS, key=_ROPE_KEY)
@triton.jit
def _rope_kv_append_kernel(
    Q, K, V,                      # Inputs: [T, NUM_HQ, D], [T, NUM_HK, D] x 2
    QOut,                         # Rotated Q: [T, NUM_HQ, D]
    KCache, VCache,               # Caches, written in place: [NUM_SLOTS, NUM_HK, D]
    Slots,                        # Destination slot per token (int64): [T]
    Cos, Sin,                     # Rotation tables: [T, R // 2]
    NUM_HQ, NUM_HK, NUM_SLOTS,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_qot, stride_qoh,
    stride_kcs, stride_kch,
    stride_vcs, stride_vch,
    stride_ct, stride_st,
    T_BUCKET,                     # autotune key only, unused in the body
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,        # next_power_of_2(D), for the V copy
    HALF: tl.constexpr,
    TAIL: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Rotate Q, and write rotated K plus V straight into their cache slots."""
    pid = tl.program_id(0).to(tl.int64)       # flat grid and 64-bit offsets, as in _rope_kernel
    tiles = (NUM_HQ + BLOCK_H - 1) // BLOCK_H
    pid_t = pid // tiles
    h0 = (pid % tiles) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)

    offs_p = tl.arange(0, HALF)
    p_mask = offs_p < R // 2
    cos = tl.load(Cos + pid_t * stride_ct + offs_p, mask=p_mask, other=0.0).to(tl.float32)
    sin = tl.load(Sin + pid_t * stride_st + offs_p, mask=p_mask, other=0.0).to(tl.float32)

    _rotate_heads(Q + pid_t * stride_qt, stride_qh, QOut + pid_t * stride_qot, stride_qoh,
                  offs_h, NUM_HQ, cos, sin, D, R, BLOCK_H, HALF, TAIL, INTERLEAVED)

    if h0 < NUM_HK:
        # subhadipmitra@, 2026-12-30: keep the slot in int64. A production cache can pass
        # 2^31 elements (1M slots x 8 heads x 128 dims = 2^30 already), and a 32-bit
        # slot * stride would wrap and write to the wrong place without any error.
        slot = tl.load(Slots + pid_t).to(tl.int64)
        # subhadipmitra@, 2026-12-30: slot -1 means "do not cache" (padding, or a prefix
        # cache hit), matching vLLM. The upper bound stops a bad slot from corrupting
        # other GPU memory; checking it on the host would force a device sync per layer.
        if slot >= 0:
            if slot < NUM_SLOTS:
                _rotate_heads(K + pid_t * stride_kt, stride_kh,
                              KCache + slot * stride_kcs, stride_kch,
                              offs_h, NUM_HK, cos, sin, D, R, BLOCK_H, HALF, TAIL, INTERLEAVED)

                # V carries no position information in RoPE, so it is a plain copy.
                offs_d = tl.arange(0, BLOCK_D)
                v_mask = (offs_h[:, None] < NUM_HK) & (offs_d[None, :] < D)
                v = tl.load(V + pid_t * stride_vt + offs_h[:, None] * stride_vh + offs_d[None, :],
                            mask=v_mask, other=0.0)
                tl.store(VCache + slot * stride_vcs + offs_h[:, None] * stride_vch + offs_d[None, :],
                         v.to(VCache.dtype.element_ty), mask=v_mask)


def _check_inputs(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[int, int, int, int, int]:
    """Validate shapes and return (T, NUM_HQ, NUM_HK, D, R)."""
    if q.dim() != 3 or k.dim() != 3:
        raise ValueError(f"q and k must be (T, H, D), got {tuple(q.shape)} and {tuple(k.shape)}")
    T, num_hq, D = q.shape
    num_hk = k.shape[1]
    if k.shape[0] != T or k.shape[2] != D:
        raise ValueError(f"q {tuple(q.shape)} and k {tuple(k.shape)} must share T and D")
    if num_hk > num_hq:
        raise ValueError(f"k has more heads ({num_hk}) than q ({num_hq})")
    if cos.dim() != 2 or cos.shape != sin.shape or cos.shape[0] != T:
        raise ValueError(f"cos and sin must both be (T, R // 2) with T={T}, "
                         f"got {tuple(cos.shape)} and {tuple(sin.shape)}")
    R = 2 * cos.shape[1]
    if not 0 < R <= D:
        raise ValueError(f"rotary dim ({R}) must be in (0, D={D}]")
    if not (q.device == k.device == cos.device == sin.device):
        raise ValueError("q, k, cos and sin must be on the same device")
    return T, num_hq, num_hk, D, R


def _unit_stride(x: torch.Tensor) -> torch.Tensor:
    """Return `x`, copied only if its last dim is not contiguous in memory."""
    # subhadipmitra@, 2026-12-30: the kernels assume stride 1 on the last dim instead of
    # taking it as an argument. With a runtime stride the compiler cannot prove accesses
    # are contiguous and emits scalar loads. Token and head strides stay free, so
    # transposed views such as (H, T, D) -> (T, H, D) still work without a copy.
    return x if x.stride(-1) == 1 else x.contiguous()


def _block_sizes(D: int, R: int) -> Tuple[int, int]:
    """Return (HALF, TAIL) tile widths: powers of two covering R // 2 and D - R."""
    return triton.next_power_of_2(R // 2), triton.next_power_of_2(D - R) if R < D else 0


def rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embedding to Q and K in a single kernel launch.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape (T, num_q_heads, D).
    k : torch.Tensor
        Keys of shape (T, num_k_heads, D), with num_k_heads <= num_q_heads (GQA / MQA).
    cos, sin : torch.Tensor
        Rotation tables of shape (T, R // 2), one row per token. See `rope_cos_sin`.
        R < D rotates only the first R dims.
    interleaved : bool
        Pairing convention. False for half-split (GPT-NeoX, HF Llama), True for
        interleaved (GPT-J, Meta Llama).

    Returns
    -------
    q_rot, k_rot : torch.Tensor
        Rotated tensors, same shapes and dtypes as the inputs.
    """
    T, num_hq, num_hk, D, R = _check_inputs(q, k, cos, sin)
    q_out, k_out = q.new_empty(q.shape), k.new_empty(k.shape)
    if T == 0:
        return q_out, k_out
    q, k, cos, sin = (_unit_stride(t) for t in (q, k, cos, sin))
    HALF, TAIL = _block_sizes(D, R)

    # subhadipmitra@, 2026-12-30: one flat, token-major grid dim. CUDA caps grid dims 1
    # and 2 at 65535 programs, fewer than a large prefill batch has tokens. A 2-D
    # (token, head tile) grid also avoids the cap, but measured 3-8% slower with 64 heads
    # on A100: consecutive programs then no longer touch neighbouring memory.
    def grid(meta):
        return (T * triton.cdiv(num_hq, meta['BLOCK_H']),)

    _rope_kernel[grid](
        q, k, q_out, k_out, cos, sin,
        num_hq, num_hk,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        q_out.stride(0), q_out.stride(1),
        k_out.stride(0), k_out.stride(1),
        cos.stride(0), sin.stride(0),
        triton.next_power_of_2(T),
        D=D, R=R, HALF=HALF, TAIL=TAIL, INTERLEAVED=interleaved,
    )
    return q_out, k_out


def rope_kv_append(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    interleaved: bool = False,
) -> torch.Tensor:
    """
    Rotate Q and K, and write rotated K and V into the KV cache, in one launch.

    `k_cache` and `v_cache` are modified in place.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape (T, num_q_heads, D).
    k, v : torch.Tensor
        Keys and values of shape (T, num_k_heads, D), num_k_heads <= num_q_heads.
    cos, sin : torch.Tensor
        Rotation tables of shape (T, R // 2), one row per token.
    k_cache, v_cache : torch.Tensor
        Contiguous (num_slots, num_k_heads, D) or paged
        (num_blocks, block_size, num_k_heads, D) caches.
    slot_mapping : torch.Tensor
        Integer tensor of shape (T,) with each token's destination slot. For a paged
        cache, slot = block_id * block_size + offset. Slots outside [0, num_slots) are
        skipped; use -1 for tokens that should not be cached. Slots must be unique:
        if two tokens share one, the slot can end up with a mix of both tokens' K and V.
    interleaved : bool
        Pairing convention, as in `rope`.

    Returns
    -------
    q_rot : torch.Tensor
        Rotated queries, same shape and dtype as `q`.
    """
    T, num_hq, num_hk, D, R = _check_inputs(q, k, cos, sin)
    if v.shape != k.shape:
        raise ValueError(f"v {tuple(v.shape)} must match k {tuple(k.shape)}")
    if slot_mapping.shape != (T,) or slot_mapping.is_floating_point():
        raise ValueError(f"slot_mapping must be an integer tensor of shape ({T},)")
    if k_cache.shape != v_cache.shape or k_cache.dim() not in (3, 4) \
            or k_cache.shape[-2:] != (num_hk, D):
        raise ValueError(f"caches must be (..., {num_hk}, {D}) with 3 or 4 dims, "
                         f"got {tuple(k_cache.shape)} and {tuple(v_cache.shape)}")
    # subhadipmitra@, 2026-12-30: caches are written in place, so a non-contiguous cache
    # has to be an error. Quietly calling .contiguous(), as we do for inputs, would write
    # into a temporary copy and lose the update. Same reason for .view over .reshape.
    if k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("k_cache and v_cache must be contiguous in the last dim")
    k_flat, v_flat = k_cache.view(-1, num_hk, D), v_cache.view(-1, num_hk, D)

    if any(t.device != q.device for t in (v, k_cache, v_cache, slot_mapping)):
        raise ValueError("all tensors must be on the same device")

    q_out = q.new_empty(q.shape)
    if T == 0:
        return q_out
    # subhadipmitra@, 2026-12-30: compare whole allocations, not exact ranges. It is cheap,
    # and an input living in the same allocation as a cache is almost always the in-place
    # case this is meant to catch.
    cache_memory = {k_cache.untyped_storage().data_ptr(), v_cache.untyped_storage().data_ptr()}
    if any(t.untyped_storage().data_ptr() in cache_memory for t in (q, k, v)):
        raise ValueError("q, k and v must not share memory with k_cache or v_cache")
    q, k, v, cos, sin = (_unit_stride(t) for t in (q, k, v, cos, sin))
    slots = slot_mapping.to(torch.int64).contiguous()
    HALF, TAIL = _block_sizes(D, R)

    def grid(meta):
        return (T * triton.cdiv(num_hq, meta['BLOCK_H']),)

    _rope_kv_append_kernel[grid](
        q, k, v, q_out, k_flat, v_flat, slots, cos, sin,
        num_hq, num_hk, k_flat.shape[0],
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        q_out.stride(0), q_out.stride(1),
        k_flat.stride(0), k_flat.stride(1),
        v_flat.stride(0), v_flat.stride(1),
        cos.stride(0), sin.stride(0),
        triton.next_power_of_2(T),
        D=D, R=R, BLOCK_D=triton.next_power_of_2(D),
        HALF=HALF, TAIL=TAIL, INTERLEAVED=interleaved,
    )
    return q_out


def rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build the (T, rotary_dim // 2) cos / sin tables for standard RoPE.

    Parameters
    ----------
    positions : torch.Tensor
        Token positions of shape (T,).
    rotary_dim : int
        Number of rotated dims R. Must be even.
    base : float
        Frequency base (10000 for the original RoPE, 500000 for Llama 3).
    dtype : torch.dtype
        Output dtype.

    Returns
    -------
    cos, sin : torch.Tensor
        Tables of shape (T, rotary_dim // 2).
    """
    # subhadipmitra@, 2026-12-30: tables are an input to the kernels, not computed inside
    # them. All layers share the same tables, so one computation serves the whole forward
    # pass, and scaled variants (YaRN, Llama 3 long-context) need no kernel change: the
    # caller just passes different tables.
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim ({rotary_dim}) must be positive and even")
    # subhadipmitra@, 2026-12-30: angles in FP64. At positions around 100k, FP32 rounding
    # of position * frequency already reaches ~7e-3 rad.
    exponent = torch.arange(0, rotary_dim, 2, device=positions.device, dtype=torch.float64)
    inv_freq = base ** (-exponent / rotary_dim)
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    return angles.cos().to(dtype), angles.sin().to(dtype)
