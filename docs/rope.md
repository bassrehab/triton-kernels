# Fused RoPE and KV-Cache Append in Triton

## Overview

Every attention layer rotates Q and K by token position, then writes K and V into the KV
cache. As separate ops, rotated K is written to a temporary, read back, and written again
into the cache. `rope_kv_append` does all of it in one launch, so rotated K goes from
registers straight to its cache slot.

On an A100 it runs 4.5-8.0x faster than the equivalent PyTorch ops and 1.10-1.33x faster
than an unfused Triton pipeline, and at large token counts it moves data at 88-98% of the
rate a plain memory copy reaches on the same card.

| Function | What it does |
|---|---|
| `rope(q, k, cos, sin)` | Rotate Q and K in one launch |
| `rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping)` | Rotate Q and K, write K and V into the cache in place, in FP16 or as 8-bit / 4-bit codes |
| `rope_cos_sin(positions, rotary_dim, base)` | Build the rotation tables (plain PyTorch) |

```python
import torch
from triton_kernels import rope_cos_sin, rope_kv_append

T, D = 16, 128                                                   # 16 tokens, head dim 128
q = torch.randn(T, 32, D, device="cuda", dtype=torch.float16)    # (tokens, heads, head_dim)
k = torch.randn(T, 8, D, device="cuda", dtype=torch.float16)     # GQA: fewer K/V heads
v = torch.randn_like(k)
k_cache = torch.zeros(1024, 8, D, device="cuda", dtype=torch.float16)
v_cache = torch.zeros_like(k_cache)

positions = torch.arange(T, device="cuda")
cos, sin = rope_cos_sin(positions, rotary_dim=D, base=500000.0)
q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions)
```

`rope_cos_sin` builds the standard tables from a base. Some models scale their frequencies:
Llama 3.1 and 3.2 divide the slow ones by a factor (`rope_type: llama3` in the Hugging Face
config), and YaRN models do something similar. For those, build the tables from the
model's own frequencies. Tables from the base alone do not raise an error: inside
Llama-3.1-8B they cost 0.3% of perplexity over 1,024 tokens and broke the model at 32,768
(see [decode_attention.md](decode_attention.md#in-a-model)).

```python
inv_freq = model.model.rotary_emb.inv_freq.double()              # Hugging Face Llama-style models
angles = positions.double()[:, None] * inv_freq[None, :]
cos, sin = angles.cos().float(), angles.sin().float()
```

## Pairing conventions

RoPE rotates pairs of dims, and there are two incompatible ways to choose the pairs:

| `interleaved` | Pairs | Used by |
|---|---|---|
| `False` (default) | `i` with `i + R/2` | GPT-NeoX, Llama in Hugging Face format |
| `True` | `2i` with `2i + 1` | GPT-J, original RoFormer, Llama in Meta format |

The wrong choice does not raise an error. The model runs and produces garbage.

If the tables cover fewer dims than the head (`R < D`), only the first `R` dims are rotated
and the rest are copied unchanged (partial rotary).

## Cache layouts

- **Contiguous**: `(num_slots, num_kv_heads, D)`.
- **Paged**: `(num_blocks, block_size, num_kv_heads, D)`, with
  `slot = block_id * block_size + offset`.

Tokens with a slot outside `[0, num_slots)` are skipped; use `-1` for padding or
prefix-cache hits. Slots must be unique within a call. `q`, `k` and `v` must not share
memory with the caches; the call raises if they do.

## Design decisions

1. **Unit stride on the head dim.** The kernels assume the last dim is contiguous instead of
   taking its stride as an argument. Compiled for A100, this gives 128-bit loads
   (`ld.global.v4.b32`); with a runtime stride, the same loads become 16-bit scalars.
2. **De-interleave in registers.** The interleaved layout loads each head as one contiguous
   tile and separates the pairs with `reshape` + `split`. Loading even and odd dims through
   two stride-2 pointers also compiles to 16-bit scalar loads.
3. **Tables loaded once per program.** cos / sin depend on position, not on the head, so one
   load serves every Q and K head in the tile.
4. **Tables are an input.** All layers share them, and scaled variants (YaRN, Llama 3
   long-context) work without a kernel change.
5. **Autotune per power-of-two bucket of T.** Under continuous batching T changes almost
   every step; keying on the exact value would re-run the config sweep each time.
6. **One flat, token-major grid.** CUDA caps the second and third grid dims at 65535
   programs, fewer than a large prefill batch has tokens, so tokens cannot go there. A 2-D
   (token, head tile) grid also avoids the cap but was 3-8% slower with 64 heads, because
   consecutive programs no longer touch neighbouring memory.
7. **64-bit offsets.** `token * stride` passes 2^31 once a tensor holds 2^31 elements (4 GB
   in FP16). A 32-bit product wraps and writes outside the output.

## Writing a quantized cache

`rope_kv_append` can write K and V as 8-bit or 4-bit codes, the format `decode_attention`
reads, so the cache never holds them at full precision. Pass caches of codes and a tensor
for the step and zero of each cached token:

```python
num_slots, kv_heads = 1024, 8
k_cache = torch.zeros(num_slots, kv_heads, D // 2, device="cuda", dtype=torch.uint8)    # 4-bit
v_cache = torch.zeros_like(k_cache)
k_qparams = torch.zeros(num_slots, kv_heads, 2, device="cuda", dtype=torch.float16)
v_qparams = torch.zeros_like(k_qparams)

q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions,
                       k_qparams=k_qparams, v_qparams=v_qparams)
```

An `int8` cache with last dim `D` is written as 8-bit codes, a `uint8` cache with last dim
`D // 2` as 4-bit codes, and a floating-point cache as before. K and V can differ. Each
token of each head gets its own range, `value = step * code + zero`; see
[decode_attention.md](decode_attention.md#format) for the format.

**The result is the same bytes as appending in FP16 and quantizing the cache afterwards**
with `quantize_kv`. On A100 that held with zero differences, in codes and in step and zero,
across 16 comparisons of up to 10 million elements each.

Getting there took three decisions:

1. **Rotated values are rounded to the input dtype before they are quantized.** Those are
   the values an FP16 cache would have held.
2. **The step is the range times a constant, and codes use an exactly rounded division.**
   On NVIDIA, Triton compiles `/` to a fast division that can be off in the last bit. With
   it, about 1 8-bit code in 20,000 was one off. With an exact division everywhere, 1 row in
   200 had a different 8-bit zero, because PyTorch does not compute `x / 255` as an exactly
   rounded division either. A multiplication by a constant is the same everywhere.
3. **4-bit codes are packed half by half.** Half-split pairing keeps each rotated half in
   its own tile, so a rotary dim must be a multiple of 4 for the halves to fill whole
   bytes. With interleaved pairing a rotation pair is exactly one byte.

### Banded keys

Plain 4-bit keys lose accuracy on a model, and break some: see
[decode_attention.md](decode_attention.md#accuracy-on-a-model). A banded K cache keeps the
32 or 64 elements that turn most slowly (the last 16 or 32 rotary pairs) at 8 bits with a
range of their own, and `rope_kv_append` writes it directly:

```python
band = 32
k_cache = torch.zeros(num_slots, kv_heads, band + (D - band) // 2, device="cuda", dtype=torch.int8)
k_qparams = torch.zeros(num_slots, kv_heads, 4, device="cuda", dtype=torch.float16)

q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions,
                       k_qparams=k_qparams, v_qparams=v_qparams)
```

The kernel recognises the format by the row width, and the four qparams are the step and
zero of the 4-bit elements, then of the band. The band's codes come first in the row. With
pairs `(i, i + D / 2)` the band is the end of each half; with pairs `(2i, 2i + 1)` it is
the end of the row. `decode_attention` takes the same `interleaved` flag to read it.

- **Same bytes as `quantize_kv(..., band=band)` on an FP16 cache.** On A100, on both Triton
  versions: zero differing bytes and zero differing qparams in 8 comparisons of up to 15
  million bytes each (both pairings, both band widths, head dims 64, 96 and 128).
- **It costs what the FP16 append costs** from 4,096 tokens up: 0.99-1.06x on the Llama
  shapes (A100, Triton 3.9.0), the same as the other coded formats. Below that the call is
  launch-bound and a banded append takes 32-38 microseconds against 20-25.
- **It needs the rotary dim to be the whole head dim**, and a head dim of at least twice
  the band. The band is defined by rotation speed, and elements past the rotary dim do not
  rotate at all.

### V with tokens last

`decode_attention` reads coded V faster on Triton 3.3 and later when each block stores the
bytes of one element for consecutive tokens next to each other: see
[decode_attention.md](decode_attention.md#v-with-tokens-last). `rope_kv_append` writes that
layout when asked:

```python
num_blocks, block_size = 64, 16
k_cache = torch.zeros(num_blocks, block_size, kv_heads, D, device="cuda", dtype=torch.int8)         # 8-bit K, as usual
v_cache = torch.zeros(num_blocks, kv_heads, D // 2, block_size, device="cuda", dtype=torch.uint8)   # 4-bit V, tokens last
k_qparams = torch.zeros(num_blocks, block_size, kv_heads, 2, device="cuda", dtype=torch.float16)
v_qparams = torch.zeros_like(k_qparams)

q_rot = rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slot_mapping=positions,
                       k_qparams=k_qparams, v_qparams=v_qparams, v_tokens_last=True)
```

Both caches must be paged, and V must be codes. The bytes, steps and zeros are the same as in
the usual layout, only placed differently. Any block size works, and any Triton version can
write it, but only 3.3 and later can read it.

A token's V row is now spread over its block, so it is stored a byte at a time and the
append costs more. A100, Triton 3.9.0, 8-bit K, blocks of 16 tokens, two passes.
Tokens-last time divided by usual time:

| Shape (Q / KV heads) | Tokens | 8-bit V | 4-bit V |
|---|---|---|---|
| llama3-8b (32 / 8) | 4,096 | 1.21-1.22x | 1.04x |
| llama3-8b (32 / 8) | 32,768 | 1.25-1.26x | 1.04x |
| llama2-7b (32 / 32) | 4,096 | 1.76-1.77x | 1.28-1.29x |
| llama2-7b (32 / 32) | 32,768 | 1.90x | 1.35-1.36x |

Up to 64 tokens, which is what a decode step appends, the call is launch-bound: between
0.01 ms faster and 0.01 ms slower, and inside Llama-3.1-8B about 0.1-0.2 ms more over all 32
layers. The faster read is worth far more at long context: 13 ms a step there with 35
sequences at 32,768 tokens.

### Cost of quantizing on append

A100-SXM4-80GB, Triton 3.0.0 with PyTorch 2.4.1, random slots. Ratios are FP16 append time
divided by coded append time, same kernel. "PyTorch" is `rope` (the Triton kernel), then `quantize_kv` and
`index_copy_` for the appended tokens.

| Shape (Q / KV heads) | Tokens | FP16 | 8-bit | 4-bit | 8-bit vs FP16 | 4-bit vs FP16 | 4-bit vs PyTorch |
|---|---|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 1,024 | 0.026 ms | 0.028 ms | 0.029 ms | 0.93x | 0.91x | 20.0x |
| llama3-8b (32 / 8) | 16,384 | 0.249 ms | 0.238 ms | 0.235 ms | 1.05x | 1.06x | 8.4x |
| llama3-70b (64 / 8) | 16,384 | 0.402 ms | 0.386 ms | 0.381 ms | 1.04x | 1.05x | 5.5x |
| llama2-7b (32 / 32) | 16,384 | 0.489 ms | 0.429 ms | 0.444 ms | 1.14x | 1.10x | 15.4x |
| gpt-neox-20b (64 / 64, 25% rotary) | 16,384 | 0.784 ms | 1.285 ms | 1.512 ms | 0.61x | 0.52x | 7.1x |

- **Llama shapes, 1,024 tokens and above**: quantizing costs about what the FP16 append
  costs, 0.91-1.14x. At 16,384 tokens it is slightly faster, because fewer bytes are written.
- **Against quantizing in PyTorch**: 5-47x faster across all 24 points.
- **gpt-neox-20b** is the exception: 0.52-0.65x of the FP16 append at 1,024 tokens and
  above. See below.
- **Below 1,024 tokens** the call is launch-bound and the timings are noisy. A single
  token takes about 9-10 microseconds in FP16 and 11-16 in codes.

Two passes agree within 2% at 1,024 tokens and above. The FP16 append is unchanged: at
those sizes it is within 2.5% of the earlier run.

**On Triton 3.9.0 with PyTorch 2.16.0** the picture at 1,024 tokens and above is the same:
0.94-1.16x on the Llama shapes, the FP16 append within 2.2% of its Triton 3.0.0 time, and
5-27x over quantizing in PyTorch. Launch-bound calls are slower there: a single token takes
14-17 microseconds in FP16 and 23-29 in codes.

**The slow case is a rotary tail that does not fill its tile.** Partial-rotary models copy
the unrotated dims as a "tail". At 16,384 tokens with 64 Q and 64 KV heads:

| Head dim, rotary dim | Tail | 8-bit vs FP16 | 4-bit vs FP16 | 8-bit, Triton 3.9.0 | 4-bit, Triton 3.9.0 |
|---|---|---|---|---|---|
| 96, 24 (gpt-neox-20b) | 72 of a 128-wide tile | 0.61x | 0.51x | 1.00x | 0.53x |
| 128, 32 | 96 of a 128-wide tile | 0.76x | 0.65x | 1.14x | 0.69x |
| 128, 64 | 64, fills its tile | 1.08x | 0.96x | 1.17x | 1.15x |
| 96, 96 | none | 1.04x | 0.86x | 1.07x | 0.90x |
| 128, 128 | none | 1.15x | 1.11x | 1.16x | 1.13x |

A tail that is a power of two wide costs nothing extra. One that is not is slow in both
formats on Triton 3.0.0, and only in 4 bits on Triton 3.9.0. Splitting such a tail into
power-of-two pieces would be the fix; it is not done.

## Benchmark results

A100-SXM4-80GB, FP16, Triton 3.0.0, `triton.testing.do_bench`. Two baselines:

- **PyTorch**: half-split RoPE as Hugging Face writes it, plus `index_copy_` for the cache.
  The cos / sin tables are expanded once, outside the timed region.
- **Unfused Triton**: `rope`, then a Triton kernel that copies K and V into the cache. This
  isolates what fusion adds over simply using Triton.

At 16,384 tokens:

| Shape (Q / KV heads) | `rope` vs PyTorch | `rope_kv_append` vs PyTorch | vs unfused Triton | Traffic limit | % of peak bandwidth |
|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 8.3x | 7.6x | 1.17x | 1.16x | 81% |
| llama3-70b (64 / 8) | 8.4x | 8.0x | 1.10x | 1.10x | 83% |
| llama2-7b (32 / 32) | 8.4x | 7.0x | 1.31x | 1.33x | 82% |
| gpt-neox-20b (64 / 64, 25% rotary) | 5.7x | 5.1x | 1.28x | 1.33x | 76% |

The traffic limit is the most that fusion can gain from moving fewer bytes (see the
roofline section). The measured gain matches it.

llama3-8b across token counts:

| T | `rope` | vs PyTorch | `rope_kv_append` | vs PyTorch | vs unfused Triton |
|---|---|---|---|---|---|
| 1 | 7.4 us | 5.9x | 8.9 us | 6.0x | 1.17x |
| 256 | 11.4 us | 6.0x | 12.9 us | 6.2x | 1.18x |
| 4096 | 60.9 us | 7.5x | 70.8 us | 7.1x | 1.17x |
| 16384 | 206.8 us | 8.3x | 248.3 us | 7.6x | 1.17x |

Across all four shapes and six token counts, `rope` is 4.5-8.4x faster than PyTorch and
`rope_kv_append` is 4.5-8.0x faster. Two passes agree within 1% at 4,096 tokens and above,
and within 10% below that, where a call takes about 10 microseconds.

The interleaved convention runs at the same speed as half-split: within 1% at 4,096 tokens
and above on every shape.

Several autotune configs are within a few percent of each other, so the winner changes
between runs. The llama3-70b `rope` time at 16,384 tokens was 0.358 ms in one process and
0.368 ms in another.

## Roofline analysis

![RoPE roofline](figures/rope_roofline.png)

Each rotated element costs 3 FLOPs and moves 4 bytes (FP16 read + write), so arithmetic
intensity is at most 0.75 FLOPs/byte, against an A100 ridge point of about 153. RoPE is
memory-bound at every shape, and the only ways to speed it up are to move fewer bytes or
launch fewer kernels.

**Moving fewer bytes.** Fusion removes one write and one read of K. What that is worth
depends on how large K is next to Q:

| Shape | Q / KV heads | Traffic per token (fused) | Max gain from fusion |
|---|---|---|---|
| llama3-70b | 64 / 8 | 41.5 KB | 1.10x |
| llama3-8b | 32 / 8 | 25.1 KB | 1.16x |
| llama2-7b (no GQA) | 32 / 32 | 49.7 KB | 1.33x |

**How close to the ceiling.** A plain 1 GB copy on this card reaches 1756 GB/s, 86% of the
2039 GB/s theoretical peak, so 86% is the practical ceiling. At 16,384 tokens the Llama
shapes reach 81-84% of the theoretical peak, which is 94-98% of the plain-copy rate. The
partial-rotary shape reaches 76%, or 88% of plain copy. At 65,536 and 262,144 tokens the
two GQA Llama shapes reach 84-86%, the plain-copy rate itself.

**Small token counts are launch-bound.** Moving one token's data at peak bandwidth would
take about 0.01 microseconds, but a call takes 7-9 microseconds whatever the size up to
about 32 tokens. Bandwidth use there is under 10%, and that says nothing about the memory
access pattern. Fusion still helps at these sizes (1.17-1.33x over unfused Triton), from
fixed per-call costs: one launch and one output allocation fewer.

## Correctness

`tests/test_rope.py` checks both kernels against a PyTorch reference that uses complex
multiplication, a different formula from the kernel's. It covers both conventions, GQA /
MQA, partial rotary, head dims that are not powers of two, contiguous and paged caches,
skipped slots, every autotune config, more than 65,535 tokens, and tensors past 2^31
elements. One more test checks that the Hub copy of the kernel matches the source.

The quantizing append is checked three ways: against a PyTorch reference, bit for bit
against "append in FP16, then `quantize_kv`", and end to end by appending in codes and
reading the same cache back through `decode_attention`. Rows chosen to stress it are
included: all-positive rows next to masked padding, rows a few FP16 subnormals wide, and
rows whose step rounds to zero.

Rotated queries are compared within a tolerance and cache contents exactly. The compiler
may fuse either product of a rotation into the addition, and which one can change with the
autotune config: on A100 about 1 query value in 15,000 then differs in its last one or two
bits. Codes, steps and zeros were identical under every config.

All 126 tests pass on A100 and on H100 with Triton 3.9.0 and PyTorch 2.16.0; 118 of them also run without
a GPU. On Triton 3.0.0 with PyTorch 2.4.1, 124 pass and 2 are skipped, because they read V
tokens last through `decode_attention`, which needs Triton 3.3.

```bash
pytest tests/test_rope.py -v                      # GPU
TRITON_INTERPRET=1 pytest tests/test_rope.py -v   # no GPU (Linux)
```

With Triton 3.0.0, the interpreter needs `numpy<2`. On NumPy 2 its loads and stores do
nothing, so every kernel test fails.

## Reproducing results

```bash
python benchmarks/bench_rope.py
python benchmarks/bench_rope.py --coded            # append into 8-bit and 4-bit caches
python benchmarks/bench_rope.py --tokens-last      # V codes: usual layout vs tokens last
python benchmarks/roofline/rope_roofline.py --output docs/figures/rope_roofline.png
```

## Limitations and future work

- **AMD MI300X**: the kernels compile for it, but have not run on the hardware.
- **Multiple GPUs**: not tested with tensors on a GPU other than the current device.
- **vLLM**: no comparison yet with its rotary + append path.
- **Quantized append on partial-rotary shapes**: about half the speed of the FP16 append
  when the unrotated tail is not a power of two wide, as on gpt-neox-20b.
- **Accuracy of the quantized cache**: 4-bit V with 8-bit K, or with a banded 4-bit K, costs
  1-3% perplexity on the three models measured. Plain 4-bit K costs much more. See
  [decode_attention.md](decode_attention.md#accuracy-on-a-model).
- **Banded keys on a partly rotated head** (gpt-neox-20b) are not supported.
