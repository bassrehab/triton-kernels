"""
PyTorch reference for decode-time attention over a paged KV cache.

Ground truth for the Triton kernel in `triton_kernels/decode_attention.py`. Plain PyTorch,
so it runs on CPU and defines the numerics the kernel must match.

One query per sequence attends over that sequence's cached keys and values:

    out[b, h] = softmax_t(scale * q[b, h] . K[t, h // G]) @ V[t, h // G]      for t < seq_lens[b]

The cache is paged: `(num_blocks, block_size, kv_heads, D)`. Token t of sequence b lives in
physical block `block_table[b, t // block_size]` at offset `t % block_size`.

A cache may be stored as 8-bit or 4-bit codes. `dequantize_kv_reference` defines what the
codes mean; attention over a coded cache is attention over the dequantized cache.

A K cache may also be "banded": 4-bit codes, except for the 32 or 64 elements that the
rotary embedding turns most slowly, which keep 8 bits and a range of their own.
"""
from typing import List, Optional, Tuple

import torch

BANDS = (32, 64)        # elements a banded K row may keep at 8 bits: the 16 or 32 slowest rotary pairs


def band_elements(D: int, band: int, interleaved: bool = False) -> List[int]:
    """
    The `band` elements of a rotated key that the rotary embedding turns most slowly.

    Pair i turns by `base ** (-2 * i / D)` radians per token, so the last pairs are the
    slowest. With `interleaved` a pair is elements (2i, 2i + 1); otherwise (i, i + D / 2).
    """
    if band not in BANDS or D < 2 * band or D % 4:
        raise ValueError(f"a band is 32 or 64 elements of a head dim at least twice as wide and a multiple "
                         f"of 4, got band {band} and head dim {D}")
    if interleaved:
        return list(range(D - band, D))
    return list(range(D // 2 - band // 2, D // 2)) + list(range(D - band // 2, D))


def _split_band(D: int, band: int, interleaved: bool) -> Tuple[List[int], List[int]]:
    wide = band_elements(D, band, interleaved)
    return wide, sorted(set(range(D)) - set(wide))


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


def quantize_kv_reference(cache: torch.Tensor, bits: int = 4, band: int = 0,
                          interleaved: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a cache to `bits`-bit codes with one scale and one offset per row of D values.

    Parameters
    ----------
    cache : torch.Tensor
        Floating-point tensor of shape (..., D).
    bits : int
        8 or 4.
    band : int
        0, 32 or 64. Only with 4 bits, for a K cache: keep that many of the
        slowest-rotating elements (`band_elements`) at 8 bits with a range of their own.
    interleaved : bool
        Pairing convention of the rotary embedding; only used with `band`.

    Returns
    -------
    codes : torch.Tensor
        For 8 bits, int8 codes from -128 to 127, shape (..., D). For 4 bits, codes from 0
        to 15 packed two to a uint8, shape (..., D // 2): element 2i in the low nibble of
        byte i and element 2i + 1 in the high nibble. With `band`, int8 of shape
        (..., band + (D - band) // 2): the 8-bit codes of the band elements in ascending
        order, then the other elements in ascending order as packed 4-bit codes.
    qparams : torch.Tensor
        (..., 2) tensor of (step, zero) in the dtype of `cache`: value = step * code + zero.
        With `band`, (..., 4): (step, zero) of the 4-bit elements, then of the band.
    """
    if band:
        if bits != 4:
            raise ValueError("a banded cache is a 4-bit format")
        wide, rest = _split_band(cache.shape[-1], band, interleaved)
        wide_codes, wide_qp = quantize_kv_reference(cache[..., wide], 8)
        rest_codes, rest_qp = quantize_kv_reference(cache[..., rest], 4)
        # The packed bytes are kept bit for bit; int8 is only the type of the container.
        return (torch.cat([wide_codes, rest_codes.view(torch.int8)], dim=-1),
                torch.cat([rest_qp, wide_qp], dim=-1))
    low, high = (-128, 127) if bits == 8 else (0, 15)
    x = cache.float()
    lo = x.min(dim=-1, keepdim=True).values
    hi = x.max(dim=-1, keepdim=True).values
    step = (hi - lo) * (1.0 / (high - low))             # a product, so every implementation agrees on it
    qparams = torch.cat([step, lo - low * step], dim=-1).to(cache.dtype)
    step, zero = qparams[..., :1].float(), qparams[..., 1:].float()
    # Ties round up, so the format can be written by a kernel that only has floor.
    codes = torch.clamp(torch.floor((x - zero) / torch.clamp(step, min=1e-30) + 0.5), low, high)
    if bits == 8:
        return codes.to(torch.int8), qparams
    codes = codes.to(torch.uint8)
    return codes[..., 0::2] + 16 * codes[..., 1::2], qparams


def dequantize_kv_reference(codes: torch.Tensor, qparams: torch.Tensor, bits: int, band: int = 0,
                            interleaved: bool = False) -> torch.Tensor:
    """
    Values a coded cache stands for, in FP32: `step * code + zero`.

    Parameters
    ----------
    codes : torch.Tensor
        Codes as returned by `quantize_kv_reference`.
    qparams : torch.Tensor
        (..., 2) tensor of (step, zero), or (..., 4) for a banded cache.
    bits : int
        8 or 4.
    band : int
    interleaved : bool
        As given to `quantize_kv_reference`.

    Returns
    -------
    torch.Tensor
        FP32 tensor of shape (..., D).
    """
    if band:
        D = 2 * codes.shape[-1] - band
        wide, rest = _split_band(D, band, interleaved)
        out = torch.empty(*codes.shape[:-1], D, dtype=torch.float32, device=codes.device)
        out[..., wide] = dequantize_kv_reference(codes[..., :band], qparams[..., 2:], 8)
        out[..., rest] = dequantize_kv_reference(codes[..., band:].contiguous().view(torch.uint8), qparams[..., :2], 4)
        return out
    if bits == 4:
        # Element 2i is the low nibble of byte i, element 2i + 1 the high nibble.
        codes = torch.stack([codes % 16, codes // 16], dim=-1).flatten(-2)
    return codes.float() * qparams[..., :1].float() + qparams[..., 1:].float()
