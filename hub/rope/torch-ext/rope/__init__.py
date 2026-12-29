"""Fused RoPE and KV-cache append (Triton, universal).

Rotates Q and K by token position and, with `rope_kv_append`, writes rotated K and V
straight into the KV cache in the same launch. Ships as a "universal" (torch-noarch) Kernel
Hub build - one pure-Triton artifact, validated on NVIDIA A100 (AMD MI300X validation
pending). The kernel lives in kernel.py, a copy of triton_kernels/rope.py from
https://github.com/bassrehab/triton-kernels.

Loading from the Hub::

    import torch
    from kernels import get_kernel

    rope = get_kernel("bassrehab/rope", version=1, trust_remote_code=True)

    cos, sin = rope.rope_cos_sin(positions, rotary_dim=128)
    q_rot = rope.rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping)

``trust_remote_code=True`` is required until the publisher is on the Kernel Hub
trusted-publisher list.
"""

# subhadipmitra@, 2026-12-30: the submodule is kernel.py, not rope.py. A submodule named
# after its own package collided on the Hub for w4a16, which is why that one is gemm.py.
from .kernel import rope, rope_cos_sin, rope_kv_append

# subhadipmitra@, 2026-12-30: __all__ is the versioned public API on the Hub. Adding a name
# is fine within version 1; removing or changing one needs a new version.
__all__ = [
    "rope",
    "rope_kv_append",
    "rope_cos_sin",
]
