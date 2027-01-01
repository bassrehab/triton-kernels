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

`rope_kv_append` can also write the cache as 8-bit or 4-bit codes with a step and an offset
per cached token, the format `decode_attention` reads. K and V then never exist in the
cache at full precision.

Performance characteristics:
- 3 FLOPs per rotated element against 4 bytes moved (FP16 read + write), so arithmetic
  intensity is ~0.75 FLOPs/byte. Memory-bound at every shape.
- Fusing the cache append removes the temporary K write and read. See docs/rope.md.

Reference: https://arxiv.org/abs/2104.09864
"""
from typing import Optional, Tuple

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


@triton.jit
def _row_range(x, mask):
    """Smallest and largest unmasked value of each row of a tile."""
    return tl.min(tl.where(mask, x, 3.0e38), axis=1), tl.max(tl.where(mask, x, -3.0e38), axis=1)


@triton.jit
def _store_qparams(QDst, lo, hi, row_mask, BITS: tl.constexpr):
    """Store the step and zero of each row, and return them as the kernel will read them back."""
    # subhadipmitra@, 2026-12-30: value = step * code + zero. 8-bit codes run from -128 to
    # 127, so their zero sits 128 steps above the row minimum; 4-bit codes run from 0 to 15.
    # This is the arithmetic of `quantize_kv` in decode_attention.py, operation for
    # operation, so that appending in codes gives the same bytes as appending in FP16 and
    # quantizing the cache afterwards.
    # Rows past the last head hold the sentinels of _row_range; keep them finite.
    lo = tl.where(row_mask, lo, 0.0)
    hi = tl.where(row_mask, hi, 0.0)
    # subhadipmitra@, 2026-12-30: the step is the range times a constant, not the range
    # divided by 255 or 15. A division by a constant is not computed the same way
    # everywhere (PyTorch and an exactly rounded division disagree in the last bit), and
    # that bit, times 128, is enough to change a stored zero. A multiplication is exact.
    if BITS == 8:
        step = (hi - lo) * (1.0 / 255.0)
        zero = lo + 128.0 * step
    else:
        step = (hi - lo) * (1.0 / 15.0)
        zero = lo
    # Round both to their stored dtype before choosing codes: the codes should be the best
    # ones for the numbers a reader will see.
    step = step.to(QDst.dtype.element_ty)
    zero = zero.to(QDst.dtype.element_ty)
    tl.store(QDst, step, mask=row_mask)
    tl.store(QDst + 1, zero, mask=row_mask)
    return step.to(tl.float32), zero.to(tl.float32)


@triton.jit
def _codes(x, step, zero, BITS: tl.constexpr):
    """Nearest code of each element, as int32."""
    # A constant row has step 0; its codes are then 0 and its value is the zero.
    # subhadipmitra@, 2026-12-30: div_rn, not "/". On NVIDIA, Triton compiles "/" to a fast
    # division that can be off in the last bit, which moves a code by one when the quotient
    # is next to a half: on A100 about 1 code in 20,000 differed from PyTorch's.
    c = tl.floor(tl.math.div_rn(x - zero[:, None], tl.broadcast_to(tl.maximum(step, 1e-30)[:, None], x.shape)) + 0.5)
    if BITS == 8:
        c = tl.minimum(tl.maximum(c, -128.0), 127.0)
    else:
        c = tl.minimum(tl.maximum(c, 0.0), 15.0)
    return c.to(tl.int32)


@triton.jit
def _codes_banded(x, step, zero, step_w, zero_w, wide):
    """Nearest code of each element of a banded row: 8-bit where `wide`, 4-bit elsewhere."""
    s = tl.broadcast_to(tl.where(wide, step_w[:, None], step[:, None]), x.shape)
    z = tl.broadcast_to(tl.where(wide, zero_w[:, None], zero[:, None]), x.shape)
    c = tl.floor(tl.math.div_rn(x - z, tl.maximum(s, 1e-30)) + 0.5)       # div_rn: see _codes
    c = tl.where(wide, tl.minimum(tl.maximum(c, -128.0), 127.0), tl.minimum(tl.maximum(c, 0.0), 15.0))
    return c.to(tl.int32)


@triton.jit
def _store_codes(Dst, codes, row_mask, count, BLOCK_H: tl.constexpr, WIDTH: tl.constexpr, BITS: tl.constexpr,
                 STEP: tl.constexpr):
    """Store `count` codes per row at Dst, one or (at 4 bits) two per byte, with the bytes STEP apart."""
    if BITS == 8:
        offs = tl.arange(0, WIDTH)
        tl.store(Dst + offs[None, :] * STEP, codes.to(Dst.dtype.element_ty), mask=row_mask & (offs[None, :] < count))
    else:
        # Element 2i goes in the low nibble of byte i and element 2i + 1 in the high nibble.
        even, odd = tl.split(tl.reshape(codes, (BLOCK_H, WIDTH // 2, 2)))
        offs = tl.arange(0, WIDTH // 2)
        tl.store(Dst + offs[None, :] * STEP, (even | (odd << 4)).to(Dst.dtype.element_ty),
                 mask=row_mask & (offs[None, :] < count // 2))


@triton.jit
def _rotate_quantize_heads(
    Src, src_stride_h,
    Dst, dst_stride_h,            # Codes: one byte per element, or per two elements at 4 bits
    QDst, qdst_stride_h,          # Step and zero per head: [.., NUM_HEADS, 2]
    offs_h, NUM_HEADS,
    cos, sin,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF: tl.constexpr,
    TAIL: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BITS: tl.constexpr,
    BAND: tl.constexpr,           # 0, or the number of elements a banded row keeps at 8 bits
):
    """Rotate one tile of heads for a single token and store it as codes."""
    src_h = Src + offs_h[:, None] * src_stride_h
    dst_h = Dst + offs_h[:, None] * dst_stride_h
    h_mask = offs_h[:, None] < NUM_HEADS
    offs_p = tl.arange(0, HALF)
    p_mask = h_mask & (offs_p[None, :] < R // 2)

    # subhadipmitra@, 2026-12-30: the rotation is written out again here and not shared
    # with _rotate_heads. That one stores each half as soon as it is rotated; this one has
    # to hold the whole row in registers, because the codes depend on the row's range.
    if INTERLEAVED:
        offs_r = tl.arange(0, 2 * HALF)
        x = tl.load(src_h + offs_r[None, :], mask=h_mask & (offs_r[None, :] < R), other=0.0).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x, (BLOCK_H, HALF, 2)))
    else:
        x1 = tl.load(src_h + offs_p[None, :], mask=p_mask, other=0.0).to(tl.float32)
        x2 = tl.load(src_h + R // 2 + offs_p[None, :], mask=p_mask, other=0.0).to(tl.float32)
    # subhadipmitra@, 2026-12-30: round the rotated values to the input dtype before
    # quantizing them. Those are the values an FP16 cache would have held, which keeps this
    # path bit-identical to "append in FP16, then quantize the cache".
    y1 = (x1 * cos[None, :] - x2 * sin[None, :]).to(Src.dtype.element_ty).to(tl.float32)
    y2 = (x2 * cos[None, :] + x1 * sin[None, :]).to(Src.dtype.element_ty).to(tl.float32)

    if BAND > 0:
        # subhadipmitra@, 2026-12-30: a banded row. The last BAND / 2 rotary pairs turn the
        # slowest, and that is where a model keeps the largest part of a key that is the same
        # for every token. Under one range per row, that part sets the step and the 4-bit
        # codes of every other element carry almost nothing. So those pairs get 8 bits and
        # a range of their own, and the other elements a 4-bit range that no longer sees
        # them. The layout is the one `quantize_kv(..., band=True)` writes: the band's
        # codes in ascending element order, then the 4-bit elements in ascending order.
        first = R // 2 - BAND // 2
        wide = offs_p[None, :] >= first
        w_mask = p_mask & wide
        f_mask = p_mask & (offs_p[None, :] < first)
        lo1, hi1 = _row_range(y1, f_mask)
        lo2, hi2 = _row_range(y2, f_mask)
        lw1, hw1 = _row_range(y1, w_mask)
        lw2, hw2 = _row_range(y2, w_mask)
        q_dst = QDst + offs_h * qdst_stride_h
        step, zero = _store_qparams(q_dst, tl.minimum(lo1, lo2), tl.maximum(hi1, hi2), offs_h < NUM_HEADS, 4)
        step_w, zero_w = _store_qparams(q_dst + 2, tl.minimum(lw1, lw2), tl.maximum(hw1, hw2),
                                        offs_h < NUM_HEADS, 8)
        c1 = _codes_banded(y1, step, zero, step_w, zero_w, wide)
        c2 = _codes_banded(y2, step, zero, step_w, zero_w, wide)
        if INTERLEAVED:
            # Pair p is elements 2p and 2p + 1: two band bytes, or one 4-bit byte.
            tl.store(dst_h + 2 * (offs_p[None, :] - first), c1.to(Dst.dtype.element_ty), mask=w_mask)
            tl.store(dst_h + 2 * (offs_p[None, :] - first) + 1, c2.to(Dst.dtype.element_ty), mask=w_mask)
            tl.store(dst_h + BAND + offs_p[None, :], (c1 | (c2 << 4)).to(Dst.dtype.element_ty), mask=f_mask)
        else:
            # Pair p is elements p and p + R / 2: the band is the end of each half.
            tl.store(dst_h + offs_p[None, :] - first, c1.to(Dst.dtype.element_ty), mask=w_mask)
            tl.store(dst_h + BAND // 2 + offs_p[None, :] - first, c2.to(Dst.dtype.element_ty), mask=w_mask)
            _store_codes(dst_h + BAND, c1, h_mask, first, BLOCK_H, HALF, 4, 1)
            _store_codes(dst_h + BAND + first // 2, c2, h_mask, first, BLOCK_H, HALF, 4, 1)
        return

    lo1, hi1 = _row_range(y1, p_mask)
    lo2, hi2 = _row_range(y2, p_mask)
    lo = tl.minimum(lo1, lo2)
    hi = tl.maximum(hi1, hi2)
    if TAIL > 0:
        offs_t = tl.arange(0, TAIL)
        t_mask = h_mask & (offs_t[None, :] < D - R)
        tail = tl.load(src_h + R + offs_t[None, :], mask=t_mask, other=0.0).to(tl.float32)
        lo_t, hi_t = _row_range(tail, t_mask)
        lo = tl.minimum(lo, lo_t)
        hi = tl.maximum(hi, hi_t)

    step, zero = _store_qparams(QDst + offs_h * qdst_stride_h, lo, hi, offs_h < NUM_HEADS, BITS)
    c1 = _codes(y1, step, zero, BITS)
    c2 = _codes(y2, step, zero, BITS)
    if INTERLEAVED:
        if BITS == 8:
            _store_codes(dst_h, tl.reshape(tl.join(c1, c2), (BLOCK_H, 2 * HALF)), h_mask, R, BLOCK_H, 2 * HALF, BITS, 1)
        else:
            # A rotation pair is elements 2i and 2i + 1, which is exactly one byte.
            tl.store(dst_h + offs_p[None, :], (c1 | (c2 << 4)).to(Dst.dtype.element_ty), mask=p_mask)
    else:
        _store_codes(dst_h, c1, h_mask, R // 2, BLOCK_H, HALF, BITS, 1)
        _store_codes(dst_h + (R // 2) * BITS // 8, c2, h_mask, R // 2, BLOCK_H, HALF, BITS, 1)
    if TAIL > 0:
        _store_codes(dst_h + R * BITS // 8, _codes(tail, step, zero, BITS), h_mask, D - R, BLOCK_H, TAIL, BITS, 1)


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
@triton.autotune(configs=_ROPE_CONFIGS, key=_ROPE_KEY + ['K_BITS', 'V_BITS', 'K_BAND', 'V_BLOCK'])
@triton.jit
def _rope_kv_append_kernel(
    Q, K, V,                      # Inputs: [T, NUM_HQ, D], [T, NUM_HK, D] x 2
    QOut,                         # Rotated Q: [T, NUM_HQ, D]
    KCache, VCache,               # Caches, written in place: [NUM_SLOTS, NUM_HK, D], or codes
    KQ, VQ,                       # Step and zero per cached token, for caches of codes: [NUM_SLOTS, NUM_HK, 2]
    Slots,                        # Destination slot per token (int64): [T]
    Cos, Sin,                     # Rotation tables: [T, R // 2]
    NUM_HQ, NUM_HK, NUM_SLOTS,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_qot, stride_qoh,
    stride_kcs, stride_kch,
    stride_vcs, stride_vch,
    stride_kqs, stride_kqh,
    stride_vqs, stride_vqh,
    stride_ct, stride_st,
    T_BUCKET,                     # autotune key only, unused in the body
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,        # next_power_of_2(D), for the V copy
    HALF: tl.constexpr,
    TAIL: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    K_BITS: tl.constexpr,         # 0 for a floating-point cache, or 8 or 4 for codes
    V_BITS: tl.constexpr,
    K_BAND: tl.constexpr,         # 0, or the number of K elements kept at 8 bits in a 4-bit row
    V_BLOCK: tl.constexpr,        # block size of a coded V stored [NUM_BLOCKS, NUM_HK, bytes, V_BLOCK], else 0
    # subhadipmitra@, 2026-12-30: BLOCK_H stays last. It comes from the autotune config, and
    # Triton 3.0 builds the tuning key from the arguments the caller passed, by position:
    # an autotuned argument placed before a key argument shifts every key after it.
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
                if K_BITS == 0:
                    _rotate_heads(K + pid_t * stride_kt, stride_kh,
                                  KCache + slot * stride_kcs, stride_kch,
                                  offs_h, NUM_HK, cos, sin, D, R, BLOCK_H, HALF, TAIL, INTERLEAVED)
                else:
                    _rotate_quantize_heads(K + pid_t * stride_kt, stride_kh,
                                           KCache + slot * stride_kcs, stride_kch,
                                           KQ + slot * stride_kqs, stride_kqh,
                                           offs_h, NUM_HK, cos, sin,
                                           D, R, BLOCK_H, HALF, TAIL, INTERLEAVED, K_BITS, K_BAND)

                # V carries no position information in RoPE, so it is a plain copy.
                offs_d = tl.arange(0, BLOCK_D)
                h_mask = offs_h[:, None] < NUM_HK
                v_mask = h_mask & (offs_d[None, :] < D)
                v = tl.load(V + pid_t * stride_vt + offs_h[:, None] * stride_vh + offs_d[None, :],
                            mask=v_mask, other=0.0)
                v_dst = VCache + slot * stride_vcs + offs_h[:, None] * stride_vch
                if V_BITS == 0:
                    tl.store(v_dst + offs_d[None, :], v.to(VCache.dtype.element_ty), mask=v_mask)
                else:
                    v = v.to(tl.float32)
                    lo, hi = _row_range(v, v_mask)
                    step, zero = _store_qparams(VQ + slot * stride_vqs + offs_h * stride_vqh, lo, hi,
                                                offs_h < NUM_HK, V_BITS)
                    if V_BLOCK > 0:
                        # subhadipmitra@, 2027-01-02: tokens last, so this token owns one
                        # byte in every V_BLOCK. The scattered store is the price of the
                        # faster read; there is no wide store for it.
                        v_dst = (VCache + (slot // V_BLOCK) * stride_vcs + offs_h[:, None] * stride_vch
                                 + slot % V_BLOCK)
                        _store_codes(v_dst, _codes(v, step, zero, V_BITS), h_mask, D, BLOCK_H, BLOCK_D, V_BITS, V_BLOCK)
                    else:
                        _store_codes(v_dst, _codes(v, step, zero, V_BITS), h_mask, D, BLOCK_H, BLOCK_D, V_BITS, 1)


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

    # subhadipmitra@, 2027-01-01: FP fusion is asked for, here and in the append below, because
    # Triton 3.10 turns the default off. Speed is the same either way, but the last bit of a
    # rotated value is not, and this keeps the one these kernels were tested with.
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
        enable_fp_fusion=True,
    )
    return q_out, k_out


# subhadipmitra@, 2026-12-30: elements a banded K row may keep at 8 bits: the 16 or 32
# slowest rotary pairs. The same values as in decode_attention.py, which reads the format.
_BANDS = (32, 64)


def _cache_bits(cache: torch.Tensor, qparams: Optional[torch.Tensor], num_hk: int, D: int,
                name: str) -> Tuple[int, int]:
    """Format of one cache: (0, 0) for floating point, else (code width, band). Raises on a bad layout."""
    if cache.dim() not in (3, 4) or cache.shape[-2] != num_hk:
        raise ValueError(f"{name}_cache must be (..., {num_hk}, head dim) with 3 or 4 dims, got {tuple(cache.shape)}")
    if cache.is_floating_point():
        if qparams is not None:
            raise ValueError(f"{name}_qparams was given, but {name}_cache is floating point")
        if cache.shape[-1] != D:
            raise ValueError(f"{name}_cache has head dim {cache.shape[-1]}, expected {D}")
        return 0, 0
    band = 0
    if cache.dtype == torch.int8 and cache.shape[-1] == D:
        bits = 8
    elif cache.dtype == torch.uint8 and 2 * cache.shape[-1] == D:
        bits = 4
    # A banded row is band + (D - band) / 2 bytes, so its width gives the band.
    elif (name == "k" and cache.dtype == torch.int8 and D % 4 == 0
            and 2 * cache.shape[-1] - D in _BANDS and D >= 2 * (2 * cache.shape[-1] - D)):
        bits, band = 4, 2 * cache.shape[-1] - D
    else:
        raise ValueError(f"{name}_cache must be floating point, int8 codes of head dim {D}, uint8 4-bit codes "
                         f"of {D // 2} bytes, or (K only) a banded int8 cache of band + (D - band) / 2 bytes "
                         f"for a band of 32 or 64; got {cache.dtype} with last dim {cache.shape[-1]}")
    width = 4 if band else 2
    if qparams is None or not qparams.is_floating_point() or qparams.shape != cache.shape[:-1] + (width,):
        raise ValueError(f"{name}_qparams must be a floating-point tensor of shape "
                         f"{tuple(cache.shape[:-1]) + (width,)}")
    return bits, band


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
    k_qparams: Optional[torch.Tensor] = None,
    v_qparams: Optional[torch.Tensor] = None,
    v_tokens_last: bool = False,
) -> torch.Tensor:
    """
    Rotate Q and K, and write rotated K and V into the KV cache, in one launch.

    `k_cache` and `v_cache` are modified in place, and so are `k_qparams` and `v_qparams`
    when given.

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
        (num_blocks, block_size, num_k_heads, D) caches. Either may instead be a cache of
        codes, which is then written quantized: int8 with last dim D for 8 bits, or uint8
        with last dim D // 2 for 4 bits. K and V need not use the same format. K may also
        be a banded 4-bit cache, int8 with last dim band + (D - band) // 2 for a band of
        32 or 64: that many of the slowest-rotating elements keep 8 bits and a range of
        their own. Prefer it to plain 4 bits for K; it needs the rotary dim to be the
        whole head dim, and a head dim of at least twice the band.
    slot_mapping : torch.Tensor
        Integer tensor of shape (T,) with each token's destination slot. For a paged
        cache, slot = block_id * block_size + offset. Slots outside [0, num_slots) are
        skipped; use -1 for tokens that should not be cached. Slots must be unique:
        if two tokens share one, the slot can end up with a mix of both tokens' K and V.
    interleaved : bool
        Pairing convention, as in `rope`.
    k_qparams, v_qparams : torch.Tensor, optional
        For a cache of codes: a floating-point tensor shaped like the cache with a last
        dim of 2, which receives the step and zero of every written token,
        `value = step * code + zero`. Each token of each head gets its own range. The
        result is the format `decode_attention` reads, and the same bytes as appending in
        FP16 and then calling `quantize_kv` on the cache. For a banded K cache the last
        dim is 4: step and zero of the 4-bit elements, then of the band.
    v_tokens_last : bool
        Write V codes in the layout (num_blocks, kv_heads, bytes, block_size), which
        `decode_attention(..., v_tokens_last=True)` reads faster on current Triton. Both
        caches must then be paged. `v_qparams` and the slots do not change.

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
    k_bits, k_band = _cache_bits(k_cache, k_qparams, num_hk, D, "k")
    if v_tokens_last and (v_cache.dim() != 4 or v_cache.is_floating_point() or not v_cache.is_contiguous()):
        raise ValueError("v_tokens_last needs a contiguous v_cache of codes with shape "
                         "(num_blocks, kv_heads, bytes, block_size)")
    # A view in the usual dim order, so that one set of checks covers both layouts.
    v_rows = v_cache.movedim(-1, 1) if v_tokens_last else v_cache
    v_bits, _ = _cache_bits(v_rows, v_qparams, num_hk, D, "v")
    if k_cache.shape[:-1] != v_rows.shape[:-1]:
        raise ValueError(f"caches must have the same slots and heads, got {tuple(k_cache.shape)} "
                         f"and {tuple(v_cache.shape)}")
    # subhadipmitra@, 2026-12-30: two 4-bit elements share a byte, and the kernel packs
    # each rotated half by itself. With an odd half, the last element of one half and the
    # first of the next would meet in one byte.
    if k_bits == 4 and not interleaved and R % 4 != 0:
        raise ValueError(f"a 4-bit half-split cache needs a rotary dim that is a multiple of 4, got {R}")
    # subhadipmitra@, 2026-12-30: the band is defined by rotation speed. Elements past the
    # rotary dim do not rotate at all, so a partly rotated head would need a different band.
    if k_band and R != D:
        raise ValueError(f"a banded K cache needs the rotary dim ({R}) to be the whole head dim ({D})")
    # A floating-point cache has no step and zero; the kernel never touches the stand-in.
    k_qp = q if k_qparams is None else k_qparams
    v_qp = q if v_qparams is None else v_qparams
    written = [k_cache, v_cache] + [t for t in (k_qparams, v_qparams) if t is not None]
    # subhadipmitra@, 2026-12-30: caches are written in place, so a non-contiguous cache
    # has to be an error. Quietly calling .contiguous(), as we do for inputs, would write
    # into a temporary copy and lose the update. Same reason for .view over .reshape.
    if any(t.stride(-1) != 1 for t in written):
        raise ValueError("k_cache, v_cache and their qparams must be contiguous in the last dim")
    k_flat = k_cache.view(-1, num_hk, k_cache.shape[-1])
    v_flat = v_cache if v_tokens_last else v_cache.view(-1, num_hk, v_cache.shape[-1])
    k_qp = k_qp.view(-1, num_hk, 4 if k_band else 2) if k_bits else k_qp
    v_qp = v_qp.view(-1, num_hk, 2) if v_bits else v_qp

    if any(t.device != q.device for t in [v, slot_mapping] + written):
        raise ValueError("all tensors must be on the same device")

    q_out = q.new_empty(q.shape)
    if T == 0:
        return q_out
    # subhadipmitra@, 2026-12-30: compare whole allocations, not exact ranges. It is cheap,
    # and an input living in the same allocation as a cache is almost always the in-place
    # case this is meant to catch.
    cache_memory = {t.untyped_storage().data_ptr() for t in written}
    if any(t.untyped_storage().data_ptr() in cache_memory for t in (q, k, v)):
        raise ValueError("q, k and v must not share memory with k_cache or v_cache")
    q, k, v, cos, sin = (_unit_stride(t) for t in (q, k, v, cos, sin))
    slots = slot_mapping.to(torch.int64).contiguous()
    HALF, TAIL = _block_sizes(D, R)

    def grid(meta):
        return (T * triton.cdiv(num_hq, meta['BLOCK_H']),)

    _rope_kv_append_kernel[grid](
        q, k, v, q_out, k_flat, v_flat, k_qp, v_qp, slots, cos, sin,
        num_hq, num_hk, k_flat.shape[0],
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        q_out.stride(0), q_out.stride(1),
        k_flat.stride(0), k_flat.stride(1),
        v_flat.stride(0), v_flat.stride(1),
        k_qp.stride(0), k_qp.stride(1),
        v_qp.stride(0), v_qp.stride(1),
        cos.stride(0), sin.stride(0),
        triton.next_power_of_2(T),
        D=D, R=R, BLOCK_D=triton.next_power_of_2(D),
        HALF=HALF, TAIL=TAIL, INTERLEAVED=interleaved,
        K_BITS=k_bits, V_BITS=v_bits, K_BAND=k_band,
        V_BLOCK=v_cache.shape[-1] if v_tokens_last else 0,
        enable_fp_fusion=True,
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
