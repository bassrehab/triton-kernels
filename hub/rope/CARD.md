---
license: mit
tags:
- kernel
- triton
- rope
- kv-cache
- llm-inference
---

# Fused RoPE + KV-cache append (Triton, universal)

A cross-platform, Triton-native **rotary position embedding** kernel that also writes the
KV cache. Every attention layer rotates Q and K by position and then stores K and V. Done
as separate ops, rotated K is written to a temporary, read back, and written again into the
cache. `rope_kv_append` does all of it in one launch.

On an A100 it is **4.5-8.0x faster than the equivalent PyTorch ops** and 1.10-1.33x faster
than an unfused Triton pipeline. At 16,384 tokens it moves data at 94-98% of the rate a
plain memory copy reaches on the same card (Llama shapes).

It can also write the cache as **8-bit or 4-bit codes** with a step and an offset per
cached token, so K and V are never stored at full precision.

## Usage

```python
import torch
from kernels import get_kernel

# trust_remote_code=True is required until the publisher is on the trusted list.
rope = get_kernel("bassrehab/rope", version=1, trust_remote_code=True)

T, D = 16, 128                                                   # 16 tokens, head dim 128
q = torch.randn(T, 32, D, device="cuda", dtype=torch.float16)    # (tokens, heads, head_dim)
k = torch.randn(T, 8, D, device="cuda", dtype=torch.float16)     # GQA: fewer K/V heads
v = torch.randn_like(k)
k_cache = torch.zeros(1024, 8, D, device="cuda", dtype=torch.float16)
v_cache = torch.zeros_like(k_cache)

positions = torch.arange(T, device="cuda")
cos, sin = rope.rope_cos_sin(positions, rotary_dim=D, base=500000.0)
q_rot = rope.rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions)
```

`rope_cos_sin` builds the standard tables from a base. Models that scale their frequencies
(Llama 3.1 and 3.2 with `rope_type: llama3`, YaRN models) need tables built from the model's
own frequencies; tables from the base alone do not raise an error and broke Llama-3.1-8B at
32,768 tokens:

```python
inv_freq = model.model.rotary_emb.inv_freq.double()              # Hugging Face Llama-style models
angles = positions.double()[:, None] * inv_freq[None, :]
cos, sin = angles.cos().float(), angles.sin().float()
```

## Writing a quantized cache

```python
k_cache = torch.zeros(1024, 8, D // 2, device="cuda", dtype=torch.uint8)     # 4-bit codes
v_cache = torch.zeros_like(k_cache)
k_qparams = torch.zeros(1024, 8, 2, device="cuda", dtype=torch.float16)      # step and zero
v_qparams = torch.zeros_like(k_qparams)
q_rot = rope.rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions,
                            k_qparams=k_qparams, v_qparams=v_qparams)
```

- An `int8` cache with last dim `D` is written as 8-bit codes (-128 to 127). A `uint8` cache
  with last dim `D // 2` is written as 4-bit codes (0 to 15), element `2i` in the low nibble
  of byte `i`. K and V can use different formats.
- Each token of each head gets its own range: `value = step * code + zero`, with `step` and
  `zero` stored in the qparams tensor.
- On A100 with Triton 3.9.0, with Llama shapes and 1,024 tokens or more, this is 0.94-1.16x
  the speed of the FP16 append, and 5-27x faster than quantizing the appended tokens in
  PyTorch. With a partial-rotary model whose unrotated tail is not a power of two wide
  (gpt-neox-20b), the 4-bit append runs at about half the speed of the FP16 one.
- Half-split pairing needs a rotary dim that is a multiple of 4 for a 4-bit K cache.
- The 8-bit format is linear integer codes, not FP8.
- **Do not use plain 4-bit codes for K.** They cost accuracy and break some models. Use
  8-bit K, or a banded 4-bit K: an `int8` cache with last dim `band + (D - band) // 2` for a
  band of 32 or 64, and qparams with a last dim of 4. The band keeps that many of the
  slowest-rotating key elements at 8 bits. It needs the rotary dim to be the whole head dim.
  Writing it costs the same as the FP16 append from 4,096 tokens up. See the
  [decode-attention card](https://huggingface.co/kernels/bassrehab/decode-attention).
- **V with tokens last**: with `v_tokens_last=True` and paged caches, V codes are written as
  `(num_blocks, kv_heads, bytes, block_size)`. `bassrehab/decode-attention` reads that layout
  1.20-1.34x faster on Triton 3.3 or later (8-bit K, 8 sequences, 32k or more tokens). The bytes
  are the same, only placed differently. From 4,096 tokens the append takes 1.04x the time with
  4-bit V and 1.21-1.26x with 8-bit V on llama3-8b, and 1.28-1.36x and 1.76-1.90x without GQA.

## Public API

| Symbol | Purpose |
|--------|---------|
| `rope(q, k, cos, sin, interleaved=False)` | Rotate Q and K in one launch. Returns `(q_rot, k_rot)`. |
| `rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping, interleaved=False, k_qparams=None, v_qparams=None, v_tokens_last=False)` | Rotate Q and K, write rotated K and V into the caches in place. Returns `q_rot`. |
| `rope_cos_sin(positions, rotary_dim, base=10000.0)` | Build the `(T, rotary_dim // 2)` rotation tables. |

## Conventions and layouts

- **Tensors** are `(tokens, heads, head_dim)`. K and V may have fewer heads than Q (GQA / MQA).
- **Pairing**: `interleaved=False` pairs dim `i` with `i + R/2` (GPT-NeoX, Llama in Hugging
  Face format). `interleaved=True` pairs `2i` with `2i + 1` (GPT-J, Llama in Meta format).
  The wrong choice does not raise an error; the model runs and produces garbage.
- **Partial rotary**: tables covering fewer dims than the head rotate only the first `R`
  dims and copy the rest.
- **Caches**: contiguous `(num_slots, kv_heads, D)` or paged
  `(num_blocks, block_size, kv_heads, D)` with `slot = block_id * block_size + offset`.
  Slots outside the cache are skipped; use `-1` for tokens that should not be cached.

## Supported hardware

| Backend | Status |
|---------|--------|
| NVIDIA A100 (SM80) | Correctness + benchmarks |
| NVIDIA H100 (SM90) | Correctness validated; not benchmarked |
| AMD MI300X (ROCm via Triton) | Compiles; pending correctness validation |

## Status

**Version 1.** Load with `version=1`. Correctness validated on A100 and H100: 126/126 tests on
Triton 3.9.0, and 124 on Triton 3.0.0 (A100 only), where the other 2 need a reader that Triton 3.3 brings.
That includes more than 65,535 tokens and tensors past 2^31 elements. The quantized append
adds three optional arguments; existing calls are unchanged. Source, roofline analysis, and writeup:
<https://github.com/bassrehab/triton-kernels>.
