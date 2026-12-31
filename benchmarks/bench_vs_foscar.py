"""Time decode attention against FOSCAR (arXiv 2611.09722) with FOSCAR's own harness.

Runs on Hopper or Blackwell, from a clone of https://github.com/FutureMLS-Lab/FOSCAR
installed with its `bench` extra. Every kernel decodes the same K, V and queries and is
timed by FOSCAR's `timer.measure`: GPU kernel time against a cold L2, host launches
excluded. `do_bench` times are reported next to it.

Page sizes differ because they have to: FOSCAR's is fixed at 64 tokens and our tokens-last
layout stops at 32. Each kernel gets its own table of scattered pages.

Every row carries its page size and the bytes one cached token of one KV head takes, K and V
with their scales. FOSCAR INT4 stores both K and V in 4 bits, so "ours K4 V4" is the like-for-
like format; plain 4-bit K costs accuracy and breaks some models. "ours K8 V4 last" is the
format we recommend.

    python benchmarks/bench_vs_foscar.py --foscar /path/to/FOSCAR --out vs_foscar.json
"""
import argparse
import json
import os
import sys

import torch
import triton
import triton.testing

from benchmarks.bench_decode_attention import quantize_cache, row_bytes
from triton_kernels.decode_attention import decode_attention

# (label, K bits, V bits, V tokens last)
FORMATS = [("FP16", 0, 0, False), ("K8 V8 last", 8, 8, True), ("K8 V4", 8, 4, False),
           ("K8 V4 last", 8, 4, True), ("K4 V4", 4, 4, False), ("K4 V4 last", 4, 4, True)]
NOTES = {"K8 V4 last": "recommended", "K4 V4": "same bits as FOSCAR INT4; unsafe for accuracy",
         "K4 V4 last": "same bits as FOSCAR INT4; unsafe for accuracy"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--foscar", required=True)
    p.add_argument("--block-size", type=int, default=16, help="page size of our cache")
    p.add_argument("--contexts", default="8192,32768,131072")
    p.add_argument("--batches", default="1,8")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    sys.path.insert(0, os.path.join(args.foscar, "benchmarks"))
    import flashinfer
    import foscar
    import kernels
    import run_bench
    import timer

    dev = torch.device("cuda")
    arch = run_bench.arch_of(dev)
    meta = dict(gpu=torch.cuda.get_device_name(0), arch=arch, torch=torch.__version__, triton=triton.__version__,
                flashinfer=flashinfer.__version__, foscar=getattr(foscar, "__version__", None), args=vars(args))
    print(meta, flush=True)
    shape = dict(num_qo_heads=32, num_kv_heads=8, head_dim=128)
    rows = []

    def add(case, name, fn, page: int, token_bytes: float) -> None:
        m = timer.measure(fn)
        rows.append(dict(case, kernel=name, note=NOTES.get(name.replace("ours ", ""), ""), page_size=page, bytes_per_token_head=token_bytes, kernel_us=m.median_us, n_kernels=m.n_kernels, samples_us=m.samples_us,
                         do_bench_us=1e3 * triton.testing.do_bench(fn)))
        print({k: v for k, v in rows[-1].items() if k != "samples_us"}, flush=True)

    for B in (int(x) for x in args.batches.split(",")):
        for L in (int(x) for x in args.contexts.split(",")):
            case = dict(batch=B, context=L)
            problem = run_bench.make_problem(shape, B, L, 64, dev, arch)
            # Token-wise FOSCAR codes: 4 or 2 bits an element, and an FP32 scale and offset for K and for V.
            for name, token_bytes in (("flashinfer_bf16", 512), ("ours_int4", 2 * (64 + 8)), ("ours_int2", 2 * (32 + 8))):
                label = name.replace("ours", "FOSCAR").replace("flashinfer", "FlashInfer")
                try:
                    add(case, label, kernels.build(name, problem), 64, token_bytes)
                except Exception as e:
                    rows.append(dict(case, kernel=label, error=repr(e)[:300]))
                    print(rows[-1], flush=True)
                torch.cuda.empty_cache()
            # The same tokens in our layout, pages scattered.
            bs, blocks = args.block_size, L // args.block_size
            table = torch.randperm(B * blocks, device=dev).view(B, blocks)
            lens = torch.full((B,), L, device=dev)
            q = problem["q"].to(torch.float16)
            k, v = (torch.empty(B * blocks, bs, 8, 128, device=dev, dtype=torch.float16) for _ in range(2))
            k[table.view(-1)] = problem["k"].view(B * blocks, bs, 8, 128).to(torch.float16)
            v[table.view(-1)] = problem["v"].view(B * blocks, bs, 8, 128).to(torch.float16)
            del problem
            for label, kb, vb, last in FORMATS:
                kc, kq = (k, None) if kb == 0 else quantize_cache(k.clone(), kb)[:2]
                vc, vq = (v, None) if vb == 0 else quantize_cache(v.clone(), vb)[:2]
                if last:
                    vc = vc.permute(0, 2, 3, 1).contiguous()

                def fn():
                    return decode_attention(q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq,
                                            v_tokens_last=last)
                for _ in range(3):
                    fn()                          # let autotuning finish outside the measurement
                add(case, f"ours {label}", fn, bs, row_bytes(128, kb) + row_bytes(128, vb))
                del kc, kq, vc, vq
            del k, v
            torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(dict(meta=meta, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
