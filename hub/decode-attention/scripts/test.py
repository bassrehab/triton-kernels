# /// script
# dependencies = ["kernels", "torch"]
# ///
"""Post-publish GPU test: load decode-attention from the Hub and attend over a paged cache.

Run by the test workflow on an HF Jobs GPU. Pulls the exact published artifacts, so it
validates the published kernel end to end. It also pulls bassrehab/rope, appends a sequence
to a 4-bit cache with it, and reads that cache back here: the two published kernels have to
agree on the format.
"""
import torch
from kernels import get_kernel

# trust_remote_code=True is required until bassrehab is a trusted publisher.
attn = get_kernel("bassrehab/decode-attention", version=1, trust_remote_code=True)
rope = get_kernel("bassrehab/rope", version=1, trust_remote_code=True)


def torch_attention(q, k_cache, v_cache, block_table, seq_lens):
    """One softmax over the whole context, with KV heads repeated for their query heads."""
    B, HQ, D = q.shape
    block_size, HK = k_cache.shape[1], k_cache.shape[2]
    out = torch.zeros(B, HQ, D, device=q.device)
    for b in range(B):
        t = torch.arange(int(seq_lens[b]), device=q.device)
        slots = block_table[b, t // block_size] * block_size + t % block_size
        k = k_cache.reshape(-1, HK, D)[slots].float().repeat_interleave(HQ // HK, dim=1)
        v = v_cache.reshape(-1, HK, D)[slots].float().repeat_interleave(HQ // HK, dim=1)
        p = (torch.einsum("hd,lhd->hl", q[b].float(), k) * D ** -0.5).softmax(dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", p, v)
    return out


torch.manual_seed(0)
B, HQ, HK, D, block_size, blocks = 2, 32, 8, 128, 16, 8
q = torch.randn(B, HQ, D, dtype=torch.float16, device="cuda")
k_cache = torch.randn(B * blocks + 3, block_size, HK, D, dtype=torch.float16, device="cuda")
v_cache = torch.randn_like(k_cache)
block_table = torch.randperm(B * blocks + 3, device="cuda")[: B * blocks].view(B, blocks)
seq_lens = torch.tensor([100, 37], device="cuda")

# 1. FP16 cache against plain PyTorch.
out = attn.decode_attention(q, k_cache, v_cache, block_table, seq_lens)
ref = torch_attention(q, k_cache, v_cache, block_table, seq_lens)
torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)

# 2. The same cache as 4-bit codes.
k_codes, k_qparams = attn.quantize_kv(k_cache, bits=4)
v_codes, v_qparams = attn.quantize_kv(v_cache, bits=4)
coded = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens,
                              k_qparams=k_qparams, v_qparams=v_qparams)
assert (coded.float() - ref).abs().max() < 0.3
# The same codes with V stored tokens last.
last = attn.decode_attention(q, k_codes, v_codes.permute(0, 2, 3, 1).contiguous(), block_table, seq_lens,
                             k_qparams=k_qparams, v_qparams=v_qparams, v_tokens_last=True)
torch.testing.assert_close(last, coded, rtol=1e-2, atol=1e-2)

# 3. A 4-bit cache written by the published rope kernel, read back by this one.
L = 100
kq = torch.randn(L, HQ, D, dtype=torch.float16, device="cuda")
kk = torch.randn(L, HK, D, dtype=torch.float16, device="cuda")
kv = torch.randn_like(kk)
positions = torch.arange(L, device="cuda")
cos, sin = rope.rope_cos_sin(positions, D)
slots = block_table[0, positions // block_size] * block_size + positions % block_size
k4 = torch.zeros(B * blocks + 3, block_size, HK, D // 2, dtype=torch.uint8, device="cuda")
v4 = torch.zeros_like(k4)
k4_qp = torch.zeros(B * blocks + 3, block_size, HK, 2, dtype=torch.float16, device="cuda")
v4_qp = torch.zeros_like(k4_qp)
q_rot = rope.rope_kv_append(kq, kk, kv, cos, sin, k4, v4, slots, k_qparams=k4_qp, v_qparams=v4_qp)
# The same append in FP16 is the reference: the 4-bit read must land close to it.
k_fp = torch.zeros(B * blocks + 3, block_size, HK, D, dtype=torch.float16, device="cuda")
v_fp = torch.zeros_like(k_fp)
rope.rope_kv_append(kq, kk, kv, cos, sin, k_fp, v_fp, slots)
one = torch.tensor([L], device="cuda")
read = attn.decode_attention(q_rot[-1:], k4, v4, block_table[:1], one, k_qparams=k4_qp, v_qparams=v4_qp)
exact = torch_attention(q_rot[-1:], k_fp, v_fp, block_table[:1], one)
assert (read.float() - exact).abs().max() < 0.3
# And the appended codes are exactly what quantize_kv gives on the FP16 append.
codes, qparams = attn.quantize_kv(k_fp.view(-1, HK, D)[slots], bits=4)
assert torch.equal(k4.view(-1, HK, D // 2)[slots], codes) and torch.equal(k4_qp.view(-1, HK, 2)[slots], qparams)

print("OK", tuple(out.shape))
