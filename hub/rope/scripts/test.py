# /// script
# dependencies = ["kernels", "torch"]
# ///
"""Post-publish GPU test: load rope from the Hub, rotate a batch and append it to a cache.

Run by the test workflow on an HF Jobs GPU. Pulls the exact published artifacts, so it
validates the published kernel end to end.
"""
import torch
from kernels import get_kernel

# trust_remote_code=True is required until bassrehab is a trusted publisher.
rope = get_kernel("bassrehab/rope", version=1, trust_remote_code=True)

T, HQ, HK, D = 16, 32, 8, 128
q = torch.randn(T, HQ, D, dtype=torch.float16, device="cuda")
k = torch.randn(T, HK, D, dtype=torch.float16, device="cuda")
v = torch.randn_like(k)
k_cache = torch.zeros(64, HK, D, dtype=torch.float16, device="cuda")
v_cache = torch.zeros_like(k_cache)
positions = torch.arange(T, device="cuda")
slots = positions + 8

cos, sin = rope.rope_cos_sin(positions, D)
q_rot = rope.rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots)

assert q_rot.shape == q.shape
assert torch.isfinite(q_rot).all()
# Position 0 is the identity rotation, and a rotation never changes a vector's length.
close = dict(rtol=1e-2, atol=1e-2)
torch.testing.assert_close(q_rot[0], q[0], **close)
torch.testing.assert_close(q_rot.float().norm(dim=-1), q.float().norm(dim=-1), **close)
torch.testing.assert_close(k_cache[slots].float().norm(dim=-1), k.float().norm(dim=-1), **close)
# V is copied, and slots that were not named stay untouched.
assert torch.equal(v_cache[slots], v)
assert not k_cache[:8].any() and not k_cache[8 + T:].any()
# V as 8-bit codes in blocks of 16, in the usual layout and tokens last: the same bytes.
k_paged = torch.zeros(4, 16, HK, D, dtype=torch.float16, device="cuda")
usual = torch.zeros(4, 16, HK, D, dtype=torch.int8, device="cuda")
last = torch.zeros(4, HK, D, 16, dtype=torch.int8, device="cuda")
qparams = torch.zeros(4, 16, HK, 2, dtype=torch.float16, device="cuda")
rope.rope_kv_append(q, k, v, cos, sin, k_paged, usual, slots, v_qparams=qparams)
rope.rope_kv_append(q, k, v, cos, sin, k_paged, last, slots, v_qparams=qparams, v_tokens_last=True)
assert usual.any() and torch.equal(last.permute(0, 3, 1, 2), usual)
print("OK", tuple(q_rot.shape))
