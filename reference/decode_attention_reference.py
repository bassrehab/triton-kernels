"""
PyTorch reference for decode-time attention over a paged KV cache.

Ground truth for the Triton kernel in `triton_kernels/decode_attention.py`. Plain PyTorch,
so it runs on CPU and defines the numerics the kernel must match.

One query per sequence attends over that sequence's cached keys and values:

    out[b, h] = softmax_t(scale * q[b, h] . K[t, h // G]) @ V[t, h // G]      for t < seq_lens[b]

The cache is paged: `(num_blocks, block_size, kv_heads, D)`. Token t of sequence b lives in
physical block `block_table[b, t // block_size]` at offset `t % block_size`.
"""
from typing import Optional

import torch


def decode_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Reference decode attention: one softmax over the whole context, no splitting.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape (B, q_heads, D), one decode step per sequence.
    k_cache, v_cache : torch.Tensor
        Paged caches of shape (num_blocks, block_size, kv_heads, D). q_heads must be a
        multiple of kv_heads; query head h reads KV head h // (q_heads // kv_heads).
    block_table : torch.Tensor
        Integer tensor (B, max_blocks): physical block of each logical block.
    seq_lens : torch.Tensor
        Integer tensor (B,): cached tokens per sequence. A sequence with 0 tokens gets zeros.
    scale : float, optional
        Score scale. Defaults to D ** -0.5.

    Returns
    -------
    torch.Tensor
        Output of shape (B, q_heads, D), same dtype as `q`.
    """
    B, num_hq, D = q.shape
    block_size, num_hk = k_cache.shape[1], k_cache.shape[2]
    group = num_hq // num_hk
    scale = D ** -0.5 if scale is None else scale
    k_flat = k_cache.reshape(-1, num_hk, D)
    v_flat = v_cache.reshape(-1, num_hk, D)

    out = torch.zeros(B, num_hq, D, dtype=torch.float32, device=q.device)
    for b in range(B):
        length = int(seq_lens[b])
        if length == 0:
            continue
        t = torch.arange(length, device=q.device)
        slots = block_table[b, t // block_size] * block_size + t % block_size
        # subhadipmitra@, 2026-12-30: expand KV heads to one per query head. The kernel
        # never materializes this; doing it here keeps the reference independent of how
        # the kernel groups query heads.
        k = k_flat[slots].float().repeat_interleave(group, dim=1)      # (L, q_heads, D)
        v = v_flat[slots].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[b].float(), k) * scale
        out[b] = torch.einsum("hl,lhd->hd", scores.softmax(dim=-1), v)
    return out.to(q.dtype)
