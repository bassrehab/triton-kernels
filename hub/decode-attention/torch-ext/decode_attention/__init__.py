"""Decode-time attention over a paged KV cache (Triton, universal).

One query per sequence attends over that sequence's cached keys and values, read through
a block table, with grouped-query attention handled without expanding the cache. The cache
can be FP16 / BF16, or 8-bit or 4-bit codes with a step and an offset per cached token.
Ships as a "universal" (torch-noarch) Kernel Hub build - one pure-Triton artifact, validated
on NVIDIA A100 (AMD MI300X validation pending). The kernel lives in kernel.py, a copy of
triton_kernels/decode_attention.py from https://github.com/bassrehab/triton-kernels.

Loading from the Hub::

    import torch
    from kernels import get_kernel

    attn = get_kernel("bassrehab/decode-attention", version=1, trust_remote_code=True)

    out = attn.decode_attention(q, k_cache, v_cache, block_table, seq_lens)

``trust_remote_code=True`` is required until the publisher is on the Kernel Hub
trusted-publisher list.
"""

# subhadipmitra@, 2026-12-30: the submodule is kernel.py, not decode_attention.py. A
# submodule named after its own package collided on the Hub for w4a16, which is why that
# one is gemm.py.
from .kernel import decode_attention, quantize_kv

# subhadipmitra@, 2026-12-30: __all__ is the versioned public API on the Hub. Adding a name
# is fine within version 1; removing or changing one needs a new version.
__all__ = [
    "decode_attention",
    "quantize_kv",
]
