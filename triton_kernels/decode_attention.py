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

Performance characteristics:
- Per KV head: 4 * G * L * D FLOPs against 4 * L * D bytes of FP16 K and V, so arithmetic
  intensity is G FLOPs/byte (4-8 for common GQA ratios). Memory-bound at every shape.

Reference: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
"""
from typing import Optional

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
    ],
    # subhadipmitra@, 2026-12-30: keyed on a power-of-two bucket of the context length,
    # not the exact length, which grows by one on every decode step. The split count and
    # the number of rows are in the key because the best tile size depends on how long each
    # program's chunk is and how many programs run at once: tuned once per context length
    # only, a config chosen for one batch size ran up to 16% slow at another.
    key=['L_BUCKET', 'NUM_SPLITS', 'ROWS_BUCKET', 'D', 'BLOCK_SIZE'],
)
@triton.jit
def _decode_split_kernel(
    Q,                          # Queries: [B, NUM_HK * G, D]
    K, V,                       # Paged caches: [NUM_BLOCKS, BLOCK_SIZE, NUM_HK, D]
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
    stride_btb,
    L_BUCKET, ROWS_BUCKET,      # autotune key only, unused in the body
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,      # next_power_of_2(D)
    BLOCK_G: tl.constexpr,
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
    q = tl.load(Q + b * stride_qb + heads[:, None] * stride_qh + offs_d[None, :],
                mask=g_mask[:, None] & d_mask[None, :], other=0.0)

    # subhadipmitra@, 2026-12-30: clamp to what the block table can address. A too-large
    # seq_len would otherwise read past the table; checking on the host would cost a
    # device sync on every decode step.
    seq_len = tl.minimum(tl.load(SeqLens + b).to(tl.int64), CAPACITY)
    start = s * CHUNK
    end = tl.minimum(start + CHUNK, seq_len)

    m = tl.full((BLOCK_G,), _NEG, dtype=tl.float32)
    l = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)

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
        k = tl.load(K + slot[:, None] * stride_ks + j * stride_kh + offs_d[None, :], mask=kv_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        qk = tl.where(t_mask[None, :], qk, _NEG)

        # Online softmax: rescale what has been accumulated whenever the running max grows.
        m_new = tl.maximum(m, tl.max(qk, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(qk - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        v = tl.load(V + slot[:, None] * stride_vs + j * stride_vh + offs_d[None, :], mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m = m_new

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


def decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: Optional[float] = None,
    max_seq_len: Optional[int] = None,
    num_splits: Optional[int] = None,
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
        block ids in the table.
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

    Returns
    -------
    torch.Tensor
        Output of shape (B, q_heads, D), same dtype as `q`.
    """
    if q.dim() != 3 or k_cache.dim() != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(f"expected q (B, q_heads, D) and matching 4-D caches, got {tuple(q.shape)}, "
                         f"{tuple(k_cache.shape)} and {tuple(v_cache.shape)}")
    B, num_hq, D = q.shape
    num_blocks, block_size, num_hk, cache_d = k_cache.shape
    if cache_d != D or num_hk == 0 or num_hq % num_hk != 0:
        raise ValueError(f"q_heads ({num_hq}) must be a multiple of kv_heads ({num_hk}), and head dims "
                         f"must match ({D} vs {cache_d})")
    if block_table.dim() != 2 or block_table.shape[0] != B or block_table.is_floating_point():
        raise ValueError(f"block_table must be an integer tensor of shape ({B}, max_blocks)")
    if seq_lens.shape != (B,) or seq_lens.is_floating_point():
        raise ValueError(f"seq_lens must be an integer tensor of shape ({B},)")
    if any(t.device != q.device for t in (k_cache, v_cache, block_table, seq_lens)):
        raise ValueError("all tensors must be on the same device")
    # subhadipmitra@, 2026-12-30: the kernel addresses a token as one slot index times one
    # stride, which needs the block and offset dims to be laid out back to back. Copying a
    # cache to fix its layout would cost more than the attention, so refuse instead.
    for cache in (k_cache, v_cache):
        if cache.stride(-1) != 1 or cache.stride(0) != block_size * cache.stride(1):
            raise ValueError("k_cache and v_cache must be contiguous over blocks, offsets and the head dim")

    out = q.new_empty(q.shape)
    if B == 0:
        return out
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

    block_d = triton.next_power_of_2(D)
    p_acc = torch.empty((rows * num_splits, _BLOCK_G, block_d), device=q.device, dtype=torch.float32)
    p_max = torch.empty((rows * num_splits, _BLOCK_G), device=q.device, dtype=torch.float32)
    p_sum = torch.empty_like(p_max)

    _decode_split_kernel[(rows * num_splits,)](
        q, k_cache, v_cache, block_table, seq_lens,
        p_acc, p_max, p_sum,
        scale,
        num_hk, group, num_gt,
        num_splits, chunk,
        num_blocks, block_table.shape[1] * block_size,
        q.stride(0), q.stride(1),
        k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0),
        triton.next_power_of_2(max_len), triton.next_power_of_2(rows),
        BLOCK_SIZE=block_size, D=D, BLOCK_D=block_d, BLOCK_G=_BLOCK_G,
    )
    _decode_reduce_kernel[(rows,)](
        p_acc, p_max, p_sum, out,
        num_hk, group, num_gt, num_splits,
        out.stride(0), out.stride(1),
        triton.next_power_of_2(num_splits),
        D=D, BLOCK_D=block_d, BLOCK_G=_BLOCK_G,
    )
    return out
