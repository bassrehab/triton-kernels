"""
Decode-time attention over a paged KV cache, in Triton.

During decoding each sequence has one new query, and it attends over everything cached so
far. The work is almost entirely reading K and V: at long context this is the
memory-bound step of a decode layer.

    out[b, h] = softmax_t(scale * q[b, h] . K[t, h // G]) @ V[t, h // G]      for t < seq_lens[b]

A single query row cannot fill a GPU by itself, so the context is split: several programs
each attend over one chunk of the cache and keep a partial softmax (running max, running
sum, weighted V), and a second small kernel merges the partials. This is the
"flash-decoding" scheme.

The cache is paged: `(num_blocks, block_size, kv_heads, D)`, addressed through a block
table, so it reads the same cache `rope_kv_append` writes. With grouped-query attention
(GQA) the G query heads that share a KV head are processed together, so K and V are read
once per KV head, not once per query head.

The cache can also hold 8-bit or 4-bit codes with a scale and an offset per cached token
(`quantize_kv`), which is 2x or 4x fewer bytes to read. Codes are never converted to
floating point: the query and the attention weights are split into 8-bit digits, and the
matrix products run on integer tensor cores on the stored bytes. Coded V can also be stored
with the tokens of a block contiguous (`v_tokens_last`), which is faster to read on current
Triton.

Plain 4-bit codes are too coarse for K: much of a key is a part that is the same for every
token, and the largest of it sits in the elements the rotary embedding turns most slowly.
A "banded" K cache keeps the 32 or 64 slowest elements at 8 bits with a range of their own
and stores the others at 4 bits. See "Accuracy on a model" in docs/decode_attention.md.

Performance characteristics:
- Per KV head: 4 * G * L * D FLOPs against 4 * L * D bytes of FP16 K and V, so arithmetic
  intensity is G FLOPs/byte (4-8 for common GQA ratios). Memory-bound at every shape.
- A 4-bit cache is L * D bytes plus 8 bytes of scale and offset per token, so the
  bandwidth ceiling is close to 4x higher. The kernel does not reach it: on A100 a coded
  cache is bound by instructions per element, not by bandwidth. With 8 sequences and 32k
  or more tokens a 4-bit cache is 1.33-1.47x faster than FP16 on Triton 3.9.0 (1.12-1.32x
  on Triton 3.0.0); with one sequence it is about level on GQA shapes. See
  docs/decode_attention.md for where the instructions go.

Reference: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
"""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# Query rows per program. tl.dot needs at least 16 rows, and a GQA group is usually 4-8,
# so one tile covers a whole group; larger groups (MQA) take several tiles.
_BLOCK_G = 16

# subhadipmitra@, 2026-12-30: a large finite number stands in for -inf in the running
# max. With real infinities, merging two empty partials computes inf - inf = NaN.
# It must be a tl.constexpr: a compiled kernel may not read a plain module-level value.
# The CPU interpreter does not enforce that, so only a real compile catches it.
_NEG = tl.constexpr(-1.0e30)

# subhadipmitra@, 2026-12-30: split rule, fitted to a sweep on A100 (1-8 sequences, 8 and 32
# KV heads, 2k-131k tokens). More splits fill the GPU, but each split costs a fixed start-up
# and a partial to merge, so the best count grows with the context and shrinks with the
# number of rows already running. Past 16 splits nothing improved.
_TARGET_PROGRAMS = 1024
_MAX_SPLITS = 16
_MIN_CHUNK = 256


def default_num_splits(rows: int, max_len: int) -> int:
    """Splits per row: enough programs to fill the GPU, without chunks shorter than _MIN_CHUNK."""
    return max(min(_MAX_SPLITS, triton.cdiv(_TARGET_PROGRAMS, rows), triton.cdiv(max_len, _MIN_CHUNK)), 1)


# subhadipmitra@, 2026-12-30: the query and the attention weights are rounded to 15 bits
# (relative to their largest entry) and split into two 7-bit digits, value = hi * 128 + lo,
# so each fits a signed 8-bit tensor-core operand. The rounding error is about a thousand
# times smaller than the error of 4-bit codes themselves.
_DIGIT_LEVELS = tl.constexpr(16383.0)


# subhadipmitra@, 2027-01-02: `v_tokens_last` needs this Triton. On 3.0 and 3.1 the layout is
# slower than the usual one at every shape, and the compiler aborts the whole process on
# tiles of 16 or more blocks, which autotune cannot recover from. 3.2 was not checked.
_TOKENS_LAST_MIN_TRITON = (3, 3)

# subhadipmitra@, 2026-12-30: elements a banded K row may keep at 8 bits. 32 is the 16
# slowest rotary pairs: the fewest an 8-bit tensor-core product can contract, and enough
# to stop 4-bit keys breaking a model (16 elements was not). 64 costs 16 more bytes per
# row at head dim 128 and was needed for Llama-3.1-8B to match 8-bit keys.
_BANDS = (32, 64)


@triton.jit
def _digits(x, unit):
    """Round x / unit to an integer and split it into two int8 digits: hi * 128 + lo."""
    xi = tl.floor(x / unit + 0.5).to(tl.int32)
    return (xi >> 7).to(tl.int8), (xi & 127).to(tl.int8), xi


@triton.jit
def _digits_dot_codes(hi, lo, codes):
    """(hi * 128 + lo) @ codes for int8 operands, as FP32."""
    # Combined in FP32: the integer total can pass 2^31 once a product contracts 1024 elements.
    return (128.0 * tl.dot(hi, codes, out_dtype=tl.int32).to(tl.float32)
            + tl.dot(lo, codes, out_dtype=tl.int32).to(tl.float32))


@triton.jit
def _split_nibbles(packed):
    """A tile of packed 4-bit codes as two int8 tiles: the even elements, and 16 * (odd elements - 8)."""
    # A banded cache is an int8 container; the masks below are written for unsigned bytes.
    packed = packed.to(tl.uint8, bitcast=True)
    # subhadipmitra@, 2026-12-30: masks only, no shifts. In the A100 code Triton 3.0
    # generates, a shift is done one byte at a time, while an AND or XOR with a constant
    # covers four bytes per instruction: a masked product compiled to 118 instructions
    # where the shifted one took 286. So the high nibble stays in the top of its byte, and
    # flipping its top bit makes the byte read, as a signed integer, 16 * (code - 8). The
    # caller divides by 16 and adds the 8 back.
    even = (packed & 0x0F).to(tl.uint8).to(tl.int8, bitcast=True)
    odd16 = ((packed ^ 0x80) & 0xF0).to(tl.uint8).to(tl.int8, bitcast=True)
    return even, odd16


@triton.jit
def _load_nibbles(Cache, slot, stride_s, head_offset, t_mask, D: tl.constexpr, BLOCK_D: tl.constexpr):
    """Load a 4-bit tile as two int8 tiles: the even elements, and 16 * (odd elements - 8)."""
    offs_b = tl.arange(0, BLOCK_D // 2)
    packed = tl.load(Cache + slot[:, None] * stride_s + head_offset + offs_b[None, :],
                     mask=t_mask[:, None] & (offs_b[None, :] < D // 2), other=0)
    return _split_nibbles(packed)


@triton.jit
def _load_qparams(QParams, slot, stride_s, head_offset, t_mask):
    """Scale and offset of each cached token of one KV head, as FP32; zero where masked."""
    ptr = QParams + slot * stride_s + head_offset
    step = tl.load(ptr, mask=t_mask, other=0.0).to(tl.float32)
    zero = tl.load(ptr + 1, mask=t_mask, other=0.0).to(tl.float32)
    return step, zero


# subhadipmitra@, 2026-12-30: three or more pipeline stages only. The K and V addresses come
# from the block table, and with two stages Triton 3.0 cannot pipeline those loads: it
# prints "operation scheduled before its operands" and compiles the loop unpipelined, which
# measured 15-40% slower on A100. Eight warps never won, so they are not listed.
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_T': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_T': 32}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_T': 64}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_T': 64}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_T': 64}, num_warps=4, num_stages=5),
        triton.Config({'BLOCK_T': 128}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_T': 128}, num_warps=4, num_stages=4),
        # subhadipmitra@, 2026-12-30: 256 tokens per tile is for 4-bit caches, where a tile
        # is a quarter of the FP16 bytes. On A100 with 8 sequences and 32k tokens it was 12%
        # faster than the next best config.
        triton.Config({'BLOCK_T': 256}, num_warps=4, num_stages=3),
    ],
    # subhadipmitra@, 2026-12-30: keyed on a power-of-two bucket of the context length,
    # not the exact length, which grows by one on every decode step. The split count and
    # the number of rows are in the key because the best tile size depends on how long each
    # program's chunk is and how many programs run at once: tuned once per context length
    # only, a config chosen for one batch size ran up to 16% slow at another.
    key=['L_BUCKET', 'NUM_SPLITS', 'ROWS_BUCKET', 'D', 'BLOCK_SIZE', 'K_BITS', 'V_BITS', 'K_BAND', 'V_TLAST'],
)
@triton.jit
def _decode_split_kernel(
    Q,                          # Queries: [B, NUM_HK * G, D]
    K, V,                       # Paged caches: [NUM_BLOCKS, BLOCK_SIZE, NUM_HK, D], or D / 2 bytes at 4 bits
    KQ, VQ,                     # Scale and offset per cached token: [NUM_BLOCKS, BLOCK_SIZE, NUM_HK, 2]
    BlockTable,                 # Physical block per logical block: [B, MAX_BLOCKS]
    SeqLens,                    # Cached tokens per sequence: [B]
    PAcc, PMax, PSum,           # Partials: [rows * NUM_SPLITS, BLOCK_G, (BLOCK_D)]
    scale,
    NUM_HK, G, NUM_GT,          # KV heads, query heads per KV head, query tiles per KV head
    NUM_SPLITS, CHUNK,          # Splits per row, and tokens per split
    NUM_BLOCKS, CAPACITY,       # Physical blocks in the cache; tokens the block table can address
    stride_qb, stride_qh,
    stride_ks, stride_kh,       # Cache strides per slot (block * BLOCK_SIZE + offset) and per head
    stride_vs, stride_vh,
    stride_kqs, stride_kqh,
    stride_vqs, stride_vqh,
    stride_btb,
    L_BUCKET, ROWS_BUCKET,      # autotune key only, unused in the body
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,      # next_power_of_2(D)
    BLOCK_G: tl.constexpr,
    K_BITS: tl.constexpr,       # 0 for a floating-point cache, or 8 or 4 for codes
    V_BITS: tl.constexpr,
    K_BAND: tl.constexpr,       # 0, or the number of K elements kept at 8 bits in a 4-bit row
    INTERLEAVED: tl.constexpr,  # rotary pairing; only decides which elements form the band
    BLOCK_N: tl.constexpr,      # width of the 4-bit K tile, in bytes
    V_TLAST: tl.constexpr,      # coded V is stored [NUM_BLOCKS, NUM_HK, bytes, BLOCK_SIZE]
    # subhadipmitra@, 2026-12-30: BLOCK_T stays last. It comes from the autotune config, and
    # Triton 3.0 builds the tuning key from the arguments the caller passed, by position:
    # an autotuned argument placed before a key argument shifts every key after it.
    BLOCK_T: tl.constexpr,
):
    """Attend one tile of query heads over one chunk of the context; store the partial."""
    # subhadipmitra@, 2026-12-30: one flat grid dim and 64-bit indices, for the reasons
    # recorded in rope.py: CUDA caps the other grid dims at 65535 programs, and offsets
    # into a large cache pass 2^31.
    row = tl.program_id(0).to(tl.int64)
    s = row % NUM_SPLITS
    row = row // NUM_SPLITS
    gt = row % NUM_GT
    row = row // NUM_GT
    j = row % NUM_HK
    b = row // NUM_HK

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    offs_g = gt * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = offs_g < G
    heads = j * G + offs_g
    q_ptr = Q + b * stride_qb + heads[:, None] * stride_qh
    offs_b = tl.arange(0, BLOCK_N)

    # subhadipmitra@, 2026-12-30: a coded token is value = step * code + zero, with one step
    # and one zero per token, so both come out of the sum over the head dim:
    #     q . k_t = step_t * (q . code_t) + zero_t * sum_d(q)
    # The product q . code_t runs on integer tensor cores, on the stored bytes. For that
    # the query becomes integers too: q ~ q_unit * (hi * 128 + lo). sum_d(q) is taken from
    # the same rounded integers, so the result is exactly attention with a rounded query.
    if K_BITS == 0:
        q = tl.load(q_ptr + offs_d[None, :], mask=g_mask[:, None] & d_mask[None, :], other=0.0)
    elif K_BITS == 8:
        qf = tl.load(q_ptr + offs_d[None, :], mask=g_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        q_unit = tl.maximum(tl.max(tl.abs(qf), axis=1), 1e-30) / _DIGIT_LEVELS
        q_hi, q_lo, q_int = _digits(qf, q_unit[:, None])
        q_sum = tl.sum(q_int, axis=1).to(tl.float32)
    else:
        # subhadipmitra@, 2026-12-30: a banded row holds its 4-bit elements in ascending
        # order with the band taken out. With pairs (i, i + D / 2) the band is the end of
        # each half, so the 4-bit elements skip over the first half's band; with pairs
        # (2i, 2i + 1) the band is the end of the row and nothing is skipped.
        offs_e = 2 * offs_b
        if K_BAND > 0 and not INTERLEAVED:
            offs_e += tl.where(offs_e >= D // 2 - K_BAND // 2, K_BAND // 2, 0)
        e_mask = g_mask[:, None] & (offs_b[None, :] < (D - K_BAND) // 2)
        qe = tl.load(q_ptr + offs_e[None, :], mask=e_mask, other=0.0).to(tl.float32)
        qo = tl.load(q_ptr + offs_e[None, :] + 1, mask=e_mask, other=0.0).to(tl.float32)
        q_max = tl.maximum(tl.max(tl.abs(qe), axis=1), tl.max(tl.abs(qo), axis=1))
        if K_BAND > 0:
            offs_w = tl.arange(0, K_BAND)
            if INTERLEAVED:
                band = D - K_BAND + offs_w
            else:
                band = D // 2 - K_BAND // 2 + offs_w + tl.where(offs_w >= K_BAND // 2, D // 2 - K_BAND // 2, 0)
            qw = tl.load(q_ptr + band[None, :], mask=g_mask[:, None], other=0.0).to(tl.float32)
            q_max = tl.maximum(q_max, tl.max(tl.abs(qw), axis=1))
        q_unit = tl.maximum(q_max, 1e-30) / _DIGIT_LEVELS
        qe_hi, qe_lo, qe_int = _digits(qe, q_unit[:, None])
        qo_hi, qo_lo, qo_int = _digits(qo, q_unit[:, None])
        qo_sum = tl.sum(qo_int, axis=1).to(tl.float32)
        q_sum = tl.sum(qe_int, axis=1).to(tl.float32) + qo_sum
        if K_BAND > 0:
            qw_hi, qw_lo, qw_int = _digits(qw, q_unit[:, None])
            qw_sum = tl.sum(qw_int, axis=1).to(tl.float32)

    # subhadipmitra@, 2026-12-30: clamp to what the block table can address. A too-large
    # seq_len would otherwise read past the table; checking on the host would cost a
    # device sync on every decode step.
    seq_len = tl.minimum(tl.load(SeqLens + b).to(tl.int64), CAPACITY)
    start = s * CHUNK
    end = tl.minimum(start + CHUNK, seq_len)

    m = tl.full((BLOCK_G,), _NEG, dtype=tl.float32)
    l = tl.zeros((BLOCK_G,), dtype=tl.float32)
    # subhadipmitra@, 2026-12-30: the same split for V, sum_t p_t * (step_t * code_t + zero_t):
    # the codes go through the tensor cores against the digits of p_t * step_t, and the
    # zeros add one running sum per query row. A 4-bit cache keeps even and odd head dims
    # in separate accumulators, because they come from separate tiles.
    if V_BITS == 4:
        acc_e = tl.zeros((BLOCK_G, BLOCK_D // 2), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_G, BLOCK_D // 2), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)
    if V_BITS > 0:
        acc_zero = tl.zeros((BLOCK_G,), dtype=tl.float32)

    for t0 in range(start, end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < end
        block = tl.load(BlockTable + b * stride_btb + offs_t // BLOCK_SIZE, mask=t_mask, other=0).to(tl.int64)
        # A block id outside the cache is skipped, like a bad slot in rope_kv_append.
        t_mask = t_mask & (block >= 0) & (block < NUM_BLOCKS)
        slot = block * BLOCK_SIZE + offs_t % BLOCK_SIZE
        kv_mask = t_mask[:, None] & d_mask[None, :]

        # subhadipmitra@, 2026-12-30: each cached token is one contiguous row of D
        # elements, so the gather over tokens still loads with wide vector instructions.
        if K_BITS == 0:
            k = tl.load(K + slot[:, None] * stride_ks + j * stride_kh + offs_d[None, :], mask=kv_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        else:
            if K_BAND > 0:
                # subhadipmitra@, 2026-12-30: the four qparams of a banded row in one load.
                # Pinned-config timings on A100 (Triton 3.9.0): 6% faster on GQA shapes than
                # four scalar loads, 7% slower with 32 KV heads. Doing the same for the two
                # qparams of the other formats made the 4-bit paths 7-14% slower, so those
                # keep their scalar loads.
                qp = tl.load(KQ + slot[:, None] * stride_kqs + j * stride_kqh + tl.arange(0, 4)[None, :],
                             mask=t_mask[:, None], other=0.0).to(tl.float32)
                steps, zeros = tl.split(tl.reshape(qp, (BLOCK_T, 2, 2)))
                k_step, kw_step = tl.split(steps)
                k_zero, kw_zero = tl.split(zeros)
            else:
                k_step, k_zero = _load_qparams(KQ, slot, stride_kqs, j * stride_kqh, t_mask)
            if K_BITS == 8:
                k = tl.load(K + slot[:, None] * stride_ks + j * stride_kh + offs_d[None, :], mask=kv_mask, other=0)
                # subhadipmitra@, 2026-12-30: an 8-bit K tile is never converted to FP16. On
                # A100 it is copied from global to shared memory without going through
                # registers (cp.async), then loaded from there into registers, where the
                # matrix instruction (mma.sync) takes its inputs. With no conversion in
                # between, a coded K stays close to its bandwidth bound.
                q_code = _digits_dot_codes(q_hi, q_lo, tl.trans(k))
            else:
                k_even, k_odd16 = _load_nibbles(K, slot, stride_ks, j * stride_kh + K_BAND, t_mask,
                                                D - K_BAND, 2 * BLOCK_N)
                q_code = (_digits_dot_codes(qe_hi, qe_lo, tl.trans(k_even))
                          + _digits_dot_codes(qo_hi, qo_lo, tl.trans(k_odd16)) * 0.0625 + 8.0 * qo_sum[:, None])
            qk = q_code * k_step[None, :] + q_sum[:, None] * k_zero[None, :]
            if K_BAND > 0:
                # subhadipmitra@, 2026-12-30: the band is a second, narrow product with its
                # own step and zero. Its bytes are the first of the row and are 8-bit
                # codes, so like an 8-bit K tile they need no unpacking or conversion.
                kw = tl.load(K + slot[:, None] * stride_ks + j * stride_kh + offs_w[None, :],
                             mask=t_mask[:, None], other=0)
                qk += (_digits_dot_codes(qw_hi, qw_lo, tl.trans(kw)) * kw_step[None, :]
                       + qw_sum[:, None] * kw_zero[None, :])
            qk = q_unit[:, None] * qk
        qk = tl.where(t_mask[None, :], qk * scale, _NEG)

        # Online softmax: rescale what has been accumulated whenever the running max grows.
        m_new = tl.maximum(m, tl.max(qk, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(qk - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        if V_BITS == 0:
            v = tl.load(V + slot[:, None] * stride_vs + j * stride_vh + offs_d[None, :], mask=kv_mask, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        else:
            v_step, v_zero = _load_qparams(VQ, slot, stride_vqs, j * stride_vqh, t_mask)
            # subhadipmitra@, 2026-12-30: the weights are rounded relative to the largest
            # one in this tile, per query row, so a tile of small weights keeps 15 bits.
            # Codes are centred before they meet the rounded weights (4-bit codes on 7.5,
            # 8-bit codes on -0.5) and the centre moves into the offset, which uses the
            # exact weights. Otherwise the rounding error would multiply a code that is
            # always positive, and add up instead of averaging out.
            pv = p * v_step[None, :]
            p_unit = tl.maximum(tl.max(pv, axis=1), 1e-30) / _DIGIT_LEVELS
            p_hi, p_lo, p_int = _digits(pv, p_unit[:, None])
            p_sum = tl.sum(p_int, axis=1).to(tl.float32)[:, None]
            # subhadipmitra@, 2026-12-30: this product is what bounds a coded cache. It
            # contracts over tokens, so it reads the V tile down its columns, and a tile is
            # stored by rows. FP16 has a transposing 16-bit load for that; bytes do not, and
            # Triton fetches them from shared memory one at a time. On A100 that gather, not
            # the digit arithmetic around it, is most of the gap to the bandwidth bound.
            # subhadipmitra@, 2027-01-02: V_TLAST removes that gather. The tokens of a block
            # are then the contiguous dim, as the head dim is for K, so the bytes are loaded
            # from shared memory into registers with wide loads, not one at a time.
            if V_TLAST:
                # One table entry per block, not per token: chunks start on a block boundary.
                t_blk = t0 + tl.arange(0, BLOCK_T // BLOCK_SIZE) * BLOCK_SIZE
                blk = tl.load(BlockTable + b * stride_btb + t_blk // BLOCK_SIZE, mask=t_blk < end, other=0).to(tl.int64)
                # subhadipmitra@, 2027-01-02: no token mask on the V load. With one, Triton
                # 3.9.0 no longer copies the tile straight to shared memory, and the loop is
                # longer than with the other layout. It is safe without: the step of a masked
                # token is loaded as 0, so the digits its bytes meet are exactly 0. The
                # bytes only have to be readable, hence block 0 for a bad block id.
                blk = tl.where((blk >= 0) & (blk < NUM_BLOCKS), blk, 0)
                offs_o = tl.arange(0, BLOCK_SIZE)
                v_ptr = V + blk[None, :, None] * stride_vs + j * stride_vh + offs_o[None, None, :]
                if V_BITS == 8:
                    v_ptr += offs_d[:, None, None] * BLOCK_SIZE
                    if BLOCK_D == D:
                        v = tl.load(v_ptr)
                    else:
                        v = tl.load(v_ptr, mask=d_mask[:, None, None], other=0)
                    v = tl.trans(tl.reshape(v, (BLOCK_D, BLOCK_T)))
                else:
                    offs_h = tl.arange(0, BLOCK_D // 2)
                    v_ptr += offs_h[:, None, None] * BLOCK_SIZE
                    if BLOCK_D == D:
                        v = tl.load(v_ptr)
                    else:
                        v = tl.load(v_ptr, mask=(offs_h < D // 2)[:, None, None], other=0)
                    v_even, v_odd16 = _split_nibbles(tl.reshape(v, (BLOCK_D // 2, BLOCK_T)))
                    v_even, v_odd16 = tl.trans(v_even), tl.trans(v_odd16)
            elif V_BITS == 8:
                v = tl.load(V + slot[:, None] * stride_vs + j * stride_vh + offs_d[None, :], mask=kv_mask, other=0)
            else:
                v_even, v_odd16 = _load_nibbles(V, slot, stride_vs, j * stride_vh, t_mask, D, BLOCK_D)
            if V_BITS == 8:
                part = _digits_dot_codes(p_hi, p_lo, v) + 0.5 * p_sum
                acc = acc * alpha[:, None] + part * p_unit[:, None]
                acc_zero = acc_zero * alpha + tl.sum(p * (v_zero - 0.5 * v_step)[None, :], axis=1)
            else:
                part_e = _digits_dot_codes(p_hi, p_lo, v_even) - 7.5 * p_sum
                part_o = _digits_dot_codes(p_hi, p_lo, v_odd16) * 0.0625 + 0.5 * p_sum
                acc_e = acc_e * alpha[:, None] + part_e * p_unit[:, None]
                acc_o = acc_o * alpha[:, None] + part_o * p_unit[:, None]
                acc_zero = acc_zero * alpha + tl.sum(p * (v_zero + 7.5 * v_step)[None, :], axis=1)
        m = m_new

    if V_BITS == 4:
        acc = tl.interleave(acc_e, acc_o)
    if V_BITS > 0:
        acc += acc_zero[:, None]

    # The partial index is the program id: ((b * NUM_HK + j) * NUM_GT + gt) * NUM_SPLITS + s.
    part = tl.program_id(0).to(tl.int64)
    offs_r = tl.arange(0, BLOCK_G)
    tl.store(PMax + part * BLOCK_G + offs_r, m)
    tl.store(PSum + part * BLOCK_G + offs_r, l)
    tl.store(PAcc + part * (BLOCK_G * BLOCK_D) + offs_r[:, None] * BLOCK_D + offs_d[None, :], acc)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
    ],
    key=['D', 'S_BUCKET'],
)
@triton.jit
def _decode_reduce_kernel(
    PAcc, PMax, PSum,           # Partials written by _decode_split_kernel
    Out,                        # Output: [B, NUM_HK * G, D]
    NUM_HK, G, NUM_GT, NUM_SPLITS,
    stride_ob, stride_oh,
    S_BUCKET,                   # autotune key only, unused in the body
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Merge the partial softmaxes of all splits for one tile of query heads."""
    row = tl.program_id(0).to(tl.int64)
    gt = row % NUM_GT
    j = (row // NUM_GT) % NUM_HK
    b = row // (NUM_GT * NUM_HK)

    offs_r = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_D)
    m = tl.full((BLOCK_G,), _NEG, dtype=tl.float32)
    l = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)

    # subhadipmitra@, 2026-12-30: the same rescale-and-add as the online softmax, applied
    # across splits. An empty split holds (max = _NEG, sum = 0), which merges as a no-op.
    for s in range(NUM_SPLITS):
        part = row * NUM_SPLITS + s
        m_s = tl.load(PMax + part * BLOCK_G + offs_r)
        l_s = tl.load(PSum + part * BLOCK_G + offs_r)
        acc_s = tl.load(PAcc + part * (BLOCK_G * BLOCK_D) + offs_r[:, None] * BLOCK_D + offs_d[None, :])
        m_new = tl.maximum(m, m_s)
        a = tl.exp(m - m_new)
        c = tl.exp(m_s - m_new)
        l = l * a + l_s * c
        acc = acc * a[:, None] + acc_s * c[:, None]
        m = m_new

    # A sequence with no cached tokens has sum = 0 and acc = 0; give it zeros, not 0 / 0.
    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    offs_g = gt * BLOCK_G + offs_r
    heads = j * G + offs_g
    tl.store(Out + b * stride_ob + heads[:, None] * stride_oh + offs_d[None, :],
             out.to(Out.dtype.element_ty), mask=(offs_g[:, None] < G) & (offs_d[None, :] < D))


def _band_elements(D: int, band: int, interleaved: bool) -> Tuple[list, list]:
    """Elements of a banded K row kept at 8 bits (the slowest rotary pairs), and the others."""
    if band not in _BANDS or D < 2 * band or D % 4:
        raise ValueError(f"band must be 32 or 64, with a head dim at least twice as wide and a multiple of 4; "
                         f"got band {band} and head dim {D}")
    # Pair i turns by base ** (-2 * i / D) radians per token, so the last pairs are the slowest.
    if interleaved:
        wide = list(range(D - band, D))
    else:
        wide = list(range(D // 2 - band // 2, D // 2)) + list(range(D - band // 2, D))
    return wide, sorted(set(range(D)) - set(wide))


def quantize_kv(cache: torch.Tensor, bits: int = 4, band: int = 0,
                interleaved: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a K or V cache to 8-bit or 4-bit codes, with a scale and offset per token.

    Each cached token of each KV head (one row of D values) gets its own range, from its
    minimum to its maximum, and `value = step * code + zero`.

    Parameters
    ----------
    cache : torch.Tensor
        Floating-point tensor of shape (..., D), usually (num_blocks, block_size, kv_heads, D).
    bits : int
        8 or 4. D must be even for 4 bits.
    band : int
        0, 32 or 64. For a 4-bit K cache: keep that many of the elements the rotary
        embedding turns most slowly (the last pairs) at 8 bits, with a range of their own.
        Use it for K: plain 4-bit keys lose accuracy on every model measured, and break
        some. The head dim must be at least twice the band.
    interleaved : bool
        Pairing convention of the rotary embedding, as given to `rope_kv_append`: pairs
        (2i, 2i + 1) if True, (i, i + D / 2) if False. Only used with `band`.

    Returns
    -------
    codes : torch.Tensor
        For 8 bits, an int8 tensor of shape (..., D) with codes from -128 to 127. For 4
        bits, a uint8 tensor of shape (..., D // 2) with codes from 0 to 15: element 2i is
        the low nibble of byte i and element 2i + 1 the high nibble. With `band`, an int8
        tensor of shape (..., band + (D - band) // 2): the 8-bit codes of the band elements
        in ascending order, then the other elements in ascending order as packed 4-bit codes.
    qparams : torch.Tensor
        Tensor of shape (..., 2) holding (step, zero), in the dtype of `cache`. With
        `band`, (..., 4): (step, zero) of the 4-bit elements, then of the band.
    """
    if bits not in (4, 8) or not cache.is_floating_point():
        raise ValueError(f"expected a floating-point cache and bits of 4 or 8, got {cache.dtype} and {bits}")
    if bits == 4 and cache.shape[-1] % 2:
        raise ValueError(f"a 4-bit cache needs an even head dim, got {cache.shape[-1]}")
    if band:
        if bits != 4:
            raise ValueError("a band is part of a 4-bit format")
        wide, rest = _band_elements(cache.shape[-1], band, interleaved)
        wide_codes, wide_qparams = quantize_kv(cache[..., wide], 8)
        rest_codes, rest_qparams = quantize_kv(cache[..., rest], 4)
        # subhadipmitra@, 2026-12-30: one int8 container for both parts, so the band's bytes
        # reach the signed tensor-core product as stored. The packed 4-bit bytes are kept
        # bit for bit; the kernel masks the nibbles out of them whatever their sign.
        return (torch.cat([wide_codes, rest_codes.view(torch.int8)], dim=-1).contiguous(),
                torch.cat([rest_qparams, wide_qparams], dim=-1).contiguous())
    # subhadipmitra@, 2026-12-30: 8-bit codes are signed because the kernel hands the stored
    # bytes to a signed 8-bit tensor-core product as they are. 4-bit codes are masked out
    # of their byte anyway, so they stay unsigned.
    low, high = (-128, 127) if bits == 8 else (0, 15)
    x = cache.float()
    lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
    # subhadipmitra@, 2026-12-30: times a constant, not divided by one, so that
    # `rope_kv_append` can reproduce the step bit for bit. See _store_qparams in rope.py.
    step = (hi - lo) * (1.0 / (high - low))
    # subhadipmitra@, 2026-12-30: round the step and offset to their stored dtype before
    # choosing codes, so the codes are the best ones for the numbers the kernel will read.
    qparams = torch.cat([step, lo - low * step], dim=-1).to(cache.dtype)
    step, zero = qparams[..., :1].float(), qparams[..., 1:].float()
    # A constant row has step 0; its codes do not matter and the value is the offset.
    # subhadipmitra@, 2026-12-30: floor(x + 0.5), not round(): torch rounds ties to even,
    # and `rope_kv_append`, which writes this format from a kernel, has only floor.
    codes = ((x - zero) / step.clamp_min(1e-30)).add_(0.5).floor_().clamp_(low, high)
    if bits == 8:
        return codes.to(torch.int8), qparams
    codes = codes.to(torch.uint8)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous(), qparams


def _cache_bits(cache: torch.Tensor, qparams: Optional[torch.Tensor], D: int, name: str) -> Tuple[int, int]:
    """Format of one cache: (0, 0) for floating point, else (code width, band); raises on a bad layout."""
    if cache.is_floating_point():
        if qparams is not None:
            raise ValueError(f"{name}_qparams was given, but {name}_cache is floating point")
        if cache.shape[-1] != D:
            raise ValueError(f"{name}_cache has head dim {cache.shape[-1]}, q has {D}")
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
                         f"of {D // 2} bytes, or (K only) a banded int8 cache from quantize_kv(..., band=32 or "
                         f"64); got {cache.dtype} with last dim {cache.shape[-1]}")
    width = 4 if band else 2
    if (qparams is None or not qparams.is_floating_point() or qparams.shape != cache.shape[:3] + (width,)
            or not qparams.is_contiguous()):
        raise ValueError(f"{name}_qparams must be a contiguous floating-point tensor of shape "
                         f"{tuple(cache.shape[:3]) + (width,)}, as returned by quantize_kv")
    return bits, band


def decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: Optional[float] = None,
    max_seq_len: Optional[int] = None,
    num_splits: Optional[int] = None,
    k_qparams: Optional[torch.Tensor] = None,
    v_qparams: Optional[torch.Tensor] = None,
    interleaved: bool = False,
    v_tokens_last: bool = False,
) -> torch.Tensor:
    """
    Decode attention: one query per sequence over that sequence's paged KV cache.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape (B, q_heads, D), one decode step per sequence.
    k_cache, v_cache : torch.Tensor
        Paged caches of shape (num_blocks, block_size, kv_heads, D). q_heads must be a
        multiple of kv_heads (GQA / MQA); query head h reads KV head
        h // (q_heads // kv_heads). A contiguous cache is the same layout with consecutive
        block ids in the table. Either cache may instead hold codes from `quantize_kv`:
        int8 with last dim D for 8 bits, uint8 with last dim D // 2 for 4 bits. K and V
        need not use the same format. K may also be a banded 4-bit cache: int8 with last
        dim band + (D - band) // 2, from `quantize_kv(..., band=32)` or `band=64`.
    block_table : torch.Tensor
        Integer tensor (B, max_blocks): physical block of each logical block. Tokens in a
        block id outside [0, num_blocks) are skipped.
    seq_lens : torch.Tensor
        Integer tensor (B,): cached tokens per sequence. A sequence with 0 tokens gets
        zeros. Lengths beyond max_blocks * block_size are clamped.
    scale : float, optional
        Score scale. Defaults to D ** -0.5.
    max_seq_len : int, optional
        Upper bound on `seq_lens`, used only to size the splits. Pass it when you have it:
        the default reads `seq_lens.max()`, which forces a device sync.
    num_splits : int, optional
        Chunks the context is split into. Defaults to a heuristic.
    k_qparams, v_qparams : torch.Tensor, optional
        Scale and offset per cached token, shape (num_blocks, block_size, kv_heads, 2), as
        returned by `quantize_kv`. Required for a cache of codes, and only then. A banded
        K cache has 4 values per token.
    interleaved : bool
        Pairing convention of the rotary embedding that produced K, as given to
        `rope_kv_append` and `quantize_kv`. It only says which query elements meet the
        band of a banded K cache, and is ignored for every other format.
    v_tokens_last : bool
        The V cache holds codes in the layout (num_blocks, kv_heads, bytes, block_size),
        which is `v_codes.permute(0, 2, 3, 1).contiguous()` of the usual one; the other
        arguments, `v_qparams` included, do not change. Needs a block size that is a power
        of two up to 32. With an 8-bit K cache it reads 1.20-1.34x faster on A100 (Triton
        3.9.0, 8 sequences, 32,768 or more tokens); short contexts can be slower. Needs
        Triton 3.3 or later.

    Returns
    -------
    torch.Tensor
        Output of shape (B, q_heads, D), same dtype as `q`.
    """
    # subhadipmitra@, 2027-01-02: a view of a tokens-last cache in the usual dim order, so that
    # one set of checks covers both layouts. The kernel gets the cache itself.
    v_rows = v_cache.movedim(-1, 1) if v_tokens_last and v_cache.dim() == 4 else v_cache
    if q.dim() != 3 or k_cache.dim() != 4 or v_cache.dim() != 4 or k_cache.shape[:3] != v_rows.shape[:3]:
        raise ValueError(f"expected q (B, q_heads, D) and 4-D caches with the same blocks and heads, got "
                         f"{tuple(q.shape)}, {tuple(k_cache.shape)} and {tuple(v_cache.shape)}")
    B, num_hq, D = q.shape
    num_blocks, block_size, num_hk, _ = k_cache.shape
    if num_hk == 0 or num_hq % num_hk != 0:
        raise ValueError(f"q_heads ({num_hq}) must be a multiple of kv_heads ({num_hk})")
    k_bits, k_band = _cache_bits(k_cache, k_qparams, D, "k")
    v_bits, _ = _cache_bits(v_rows, v_qparams, D, "v")
    if v_tokens_last:
        if v_bits == 0:
            raise ValueError("v_tokens_last is a layout for codes; v_cache is floating point")
        if tuple(int(x) for x in triton.__version__.split(".")[:2]) < _TOKENS_LAST_MIN_TRITON:
            raise RuntimeError(f"v_tokens_last needs Triton 3.3 or later, found {triton.__version__}")
        # A tile is a whole number of blocks, and the smallest tile is 32 tokens.
        if block_size not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"v_tokens_last needs a block size that is a power of two up to 32, got {block_size}")
        if not v_cache.is_contiguous():
            raise ValueError("a tokens-last v_cache must be contiguous")
    if block_table.dim() != 2 or block_table.shape[0] != B or block_table.is_floating_point():
        raise ValueError(f"block_table must be an integer tensor of shape ({B}, max_blocks)")
    if seq_lens.shape != (B,) or seq_lens.is_floating_point():
        raise ValueError(f"seq_lens must be an integer tensor of shape ({B},)")
    # A floating-point cache has no scale and offset; the kernel never reads the stand-in.
    k_qparams = q if k_qparams is None else k_qparams
    v_qparams = q if v_qparams is None else v_qparams
    if any(t.device != q.device for t in (k_cache, v_cache, block_table, seq_lens, k_qparams, v_qparams)):
        raise ValueError("all tensors must be on the same device")
    # subhadipmitra@, 2026-12-30: the kernel addresses a token as one slot index times one
    # stride, which needs the block and offset dims to be laid out back to back. Copying a
    # cache to fix its layout would cost more than the attention, so refuse instead.
    for cache in (k_cache,) if v_tokens_last else (k_cache, v_cache):
        if cache.stride(-1) != 1 or cache.stride(0) != block_size * cache.stride(1):
            raise ValueError("k_cache and v_cache must be contiguous over blocks, offsets and the head dim")

    out = q.new_empty(q.shape)
    if B == 0:
        return out
    if num_blocks == 0:
        return out.zero_()                # no token is readable
    q = q if q.stride(-1) == 1 else q.contiguous()
    block_table = block_table.contiguous()
    seq_lens = seq_lens.to(torch.int64).contiguous()
    scale = D ** -0.5 if scale is None else scale
    max_len = max(int(seq_lens.max()) if max_seq_len is None else int(max_seq_len), 1)

    group = num_hq // num_hk
    num_gt = triton.cdiv(group, _BLOCK_G)
    rows = B * num_hk * num_gt
    num_splits = default_num_splits(rows, max_len) if num_splits is None else max(int(num_splits), 1)
    chunk = triton.cdiv(max_len, num_splits)
    if v_tokens_last:
        chunk = triton.cdiv(chunk, block_size) * block_size       # so that every tile starts on a block

    block_d = triton.next_power_of_2(D)
    # subhadipmitra@, 2026-12-30: an 8-bit tensor-core product contracts 32 elements at a
    # time, and a 4-bit tile is half as wide as the head dim. Pad small head dims up to
    # that; the padding is masked like any head dim that is not a power of two.
    if k_bits == 4 or v_bits == 4:
        block_d = max(block_d, 64)
    elif k_bits == 8 or v_bits == 8:
        block_d = max(block_d, 32)
    # subhadipmitra@, 2026-12-30: the 4-bit part of a banded K row is narrower than half the
    # head dim, so it gets a tile of its own width. At head dim 128 a band of 64 leaves 32
    # bytes, and reading them through a 64-wide masked tile was 15-19% slower on A100.
    block_n = max(32, triton.next_power_of_2((D - k_band) // 2)) if k_band else block_d // 2
    p_acc = torch.empty((rows * num_splits, _BLOCK_G, block_d), device=q.device, dtype=torch.float32)
    p_max = torch.empty((rows * num_splits, _BLOCK_G), device=q.device, dtype=torch.float32)
    p_sum = torch.empty_like(p_max)

    # subhadipmitra@, 2027-01-01: ask for FP fusion instead of taking the default, which Triton
    # 3.10 turns off. With it off, 8-bit K and 4-bit V tokens last was about 4% slower on A100.
    # Every Triton from 3.0 takes this option, on NVIDIA and AMD.
    _decode_split_kernel[(rows * num_splits,)](
        q, k_cache, v_cache, k_qparams, v_qparams, block_table, seq_lens,
        p_acc, p_max, p_sum,
        scale,
        num_hk, group, num_gt,
        num_splits, chunk,
        num_blocks, block_table.shape[1] * block_size,
        q.stride(0), q.stride(1),
        k_cache.stride(1), k_cache.stride(2),
        # Per token slot and KV head, or per block and KV head for a tokens-last cache.
        v_cache.stride(0 if v_tokens_last else 1), v_cache.stride(1 if v_tokens_last else 2),
        k_qparams.stride(1), k_qparams.stride(2),
        v_qparams.stride(1), v_qparams.stride(2),
        block_table.stride(0),
        triton.next_power_of_2(max_len), triton.next_power_of_2(rows),
        BLOCK_SIZE=block_size, D=D, BLOCK_D=block_d, BLOCK_G=_BLOCK_G,
        K_BITS=k_bits, V_BITS=v_bits, K_BAND=k_band, INTERLEAVED=bool(interleaved) and k_band > 0,
        BLOCK_N=block_n, V_TLAST=bool(v_tokens_last),
        enable_fp_fusion=True,
    )
    _decode_reduce_kernel[(rows,)](
        p_acc, p_max, p_sum, out,
        num_hk, group, num_gt, num_splits,
        out.stride(0), out.stride(1),
        triton.next_power_of_2(num_splits),
        D=D, BLOCK_D=block_d, BLOCK_G=_BLOCK_G,
        enable_fp_fusion=True,
    )
    return out
