"""
PyTorch reference for fused RoPE and RoPE + KV-cache append.

Ground truth for the Triton kernels in `triton_kernels/rope.py`. Plain PyTorch (no
Triton), so it runs on CPU and defines the numerics the kernels must match.

Tensors use the packed-token layout (T, H, D): T tokens, H heads, D head dim. cos / sin
are (T, R // 2), one row per token, where R <= D is the number of rotated dims.
"""
from typing import Optional, Tuple

import torch


def rope_reference(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
) -> torch.Tensor:
    """
    Rotate the first ``R = 2 * cos.shape[-1]`` dims of `x`; pass the rest through.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape (T, H, D).
    cos, sin : torch.Tensor
        Rotation tables of shape (T, R // 2).
    interleaved : bool
        False pairs dim i with i + R // 2 (GPT-NeoX / Llama-HF, "half-split").
        True pairs dim 2i with 2i + 1 (GPT-J / original RoFormer).

    Returns
    -------
    torch.Tensor
        Rotated tensor, same shape and dtype as `x`.
    """
    half = cos.shape[-1]
    rot, tail = x[..., : 2 * half].float(), x[..., 2 * half:]

    # subhadipmitra@, 2026-12-30: written as a complex multiply on purpose. The kernel
    # uses the expanded real formula, so sharing that formula here would let a sign or
    # pairing mistake pass the tests by being wrong in both places.
    if interleaved:
        pairs = rot.reshape(*rot.shape[:-1], half, 2)
    else:
        pairs = torch.stack((rot[..., :half], rot[..., half:]), dim=-1)
    z = torch.view_as_complex(pairs.contiguous())
    z = z * torch.complex(cos.float(), sin.float())[:, None, :]
    out = torch.view_as_real(z)

    if interleaved:
        out = out.reshape(rot.shape)
    else:
        out = torch.cat((out[..., 0], out[..., 1]), dim=-1)
    return torch.cat((out.to(x.dtype), tail), dim=-1)


def rope_kv_append_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rotate Q and K, then write K and V into copies of the caches.

    Returns ``(q_rot, k_cache, v_cache)``. The input caches are left untouched, unlike
    the kernel, so a test can compare against the original state. Tokens with a negative
    slot are not written.
    """
    q_rot = rope_reference(q, cos, sin, interleaved)
    k_rot = rope_reference(k, cos, sin, interleaved)
    k_new, v_new = k_cache.clone(), v_cache.clone()
    k_flat = k_new.view(-1, *k.shape[1:])
    v_flat = v_new.view(-1, *v.shape[1:])
    keep = slot_mapping >= 0
    k_flat[slot_mapping[keep]] = k_rot[keep].to(k_flat.dtype)
    v_flat[slot_mapping[keep]] = v[keep].to(v_flat.dtype)
    return q_rot, k_new, v_new


def rope_kv_append_coded_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: Optional[torch.Tensor],
    v_qparams: Optional[torch.Tensor],
    slot_mapping: torch.Tensor,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """
    Rotate Q and K, then write K and V into copies of the caches, quantizing where a cache
    holds codes.

    A cache of int8 is written as 8-bit codes and a cache of uint8 as packed 4-bit codes,
    in the format of `quantize_kv_reference`; its qparams tensor receives the step and zero
    of every written token. A K cache whose qparams have a last dim of 4 is written banded. A floating-point cache is written as is and its qparams must be
    None.

    Returns ``(q_rot, k_cache, v_cache, k_qparams, v_qparams)``, all copies.
    """
    from reference.decode_attention_reference import quantize_kv_reference

    q_rot = rope_reference(q, cos, sin, interleaved)
    k_rot = rope_reference(k, cos, sin, interleaved)
    keep = slot_mapping >= 0
    slots = slot_mapping[keep]
    out = []
    for rows, cache, qparams in ((k_rot[keep], k_cache, k_qparams), (v[keep], v_cache, v_qparams)):
        cache = cache.clone()
        flat = cache.view(-1, *cache.shape[-2:])
        if cache.is_floating_point():
            flat[slots] = rows.to(flat.dtype)
        else:
            qparams = qparams.clone()
            # A banded K cache: 4 qparams, and band + (D - band) / 2 bytes per row.
            band = 2 * cache.shape[-1] - rows.shape[-1] if qparams.shape[-1] == 4 else 0
            bits = 4 if band or cache.dtype == torch.uint8 else 8
            codes, qp = quantize_kv_reference(rows, bits, band=band, interleaved=interleaved)
            flat[slots] = codes
            qparams.view(-1, cache.shape[-2], qparams.shape[-1])[slots] = qp.to(qparams.dtype)
        out.append((cache, qparams))
    return q_rot, out[0][0], out[1][0], out[0][1], out[1][1]
