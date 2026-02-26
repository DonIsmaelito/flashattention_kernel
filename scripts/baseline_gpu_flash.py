#!/usr/bin/env python3
# Origin: new file for this project (naive, no-class GPU FlashAttention baseline harness).

import argparse
import time

import torch
import torch.nn.functional as F


# Parse benchmark command line options
def parse_args():
    p = argparse.ArgumentParser(description="Naive GPU FlashAttention baseline harness")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# Map dtype name to torch
def dtype_from_name(name):
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError("Unsupported dtype")


# Estimate dominant forward attention flops
def estimate_attention_flops(batch, heads, seq, dim):
    # Forward pass dominant FLOPs: QK^T and PV.
    return 4.0 * batch * heads * seq * seq * dim


# Run flash backend attention kernel
def run_flash_attention(q, k, v, causal):
    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=causal,
        )


# Compute naive materialized attention reference
def run_naive_reference(q, k, v, causal):
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if causal:
        seq = scores.shape[-1]
        mask = torch.triu(torch.ones(seq, seq, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float())
    return out


# Measure kernel only flash latency
def time_kernel_only(q, k, v, causal, warmup, iters):
    for _ in range(warmup):
        _ = run_flash_attention(q, k, v, causal)
    torch.cuda.synchronize()

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    start_evt.record()
    for _ in range(iters):
        _ = run_flash_attention(q, k, v, causal)
    end_evt.record()
    torch.cuda.synchronize()

    total_ms = start_evt.elapsed_time(end_evt)
    return total_ms / iters


# Measure transfer plus kernel latency
def time_end_to_end(cpu_q, cpu_k, cpu_v, device_dtype, causal, warmup, iters):
    for _ in range(warmup):
        q = cpu_q.to(device="cuda", dtype=device_dtype, non_blocking=True)
        k = cpu_k.to(device="cuda", dtype=device_dtype, non_blocking=True)
        v = cpu_v.to(device="cuda", dtype=device_dtype, non_blocking=True)
        out = run_flash_attention(q, k, v, causal)
        _ = out.to(device="cpu", non_blocking=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        q = cpu_q.to(device="cuda", dtype=device_dtype, non_blocking=True)
        k = cpu_k.to(device="cuda", dtype=device_dtype, non_blocking=True)
        v = cpu_v.to(device="cuda", dtype=device_dtype, non_blocking=True)
        out = run_flash_attention(q, k, v, causal)
        _ = out.to(device="cpu", non_blocking=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    return ((t1 - t0) * 1000.0) / iters


# Run full baseline benchmark flow
def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not found. GPU FlashAttention baseline requires CUDA.")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    dtype = dtype_from_name(args.dtype)
    b, h, s, d = args.batch, args.heads, args.seq, args.dim

    q = torch.randn((b, h, s, d), device="cuda", dtype=dtype)
    k = torch.randn((b, h, s, d), device="cuda", dtype=dtype)
    v = torch.randn((b, h, s, d), device="cuda", dtype=dtype)

    flash_out = run_flash_attention(q, k, v, args.causal)
    ref_out = run_naive_reference(q, k, v, args.causal)

    abs_err = (flash_out.float() - ref_out).abs().max().item()
    rel_err = ((flash_out.float() - ref_out).abs() / (ref_out.abs() + 1e-6)).max().item()

    kernel_ms = time_kernel_only(q, k, v, args.causal, args.warmup, args.iters)

    cpu_q = torch.randn((b, h, s, d), device="cpu", dtype=torch.float32, pin_memory=True)
    cpu_k = torch.randn((b, h, s, d), device="cpu", dtype=torch.float32, pin_memory=True)
    cpu_v = torch.randn((b, h, s, d), device="cpu", dtype=torch.float32, pin_memory=True)
    e2e_ms = time_end_to_end(cpu_q, cpu_k, cpu_v, dtype, args.causal, args.warmup, args.iters)

    tokens_per_s_kernel = (b * s) / (kernel_ms * 1e-3)
    tokens_per_s_e2e = (b * s) / (e2e_ms * 1e-3)

    flops = estimate_attention_flops(b, h, s, d)
    kernel_tflops = flops / (kernel_ms * 1e-3) / 1e12
    e2e_tflops = flops / (e2e_ms * 1e-3) / 1e12

    print("=== GPU FlashAttention Baseline (Naive Harness) ===")
    print(f"shape: B={b}, H={h}, S={s}, D={d}")
    print(f"dtype={args.dtype}, causal={args.causal}, dropout=0")
    print(f"max_abs_err={abs_err:.6e}")
    print(f"max_rel_err={rel_err:.6e}")
    print("--- kernel-only ---")
    print(f"latency_ms={kernel_ms:.6f}")
    print(f"tokens_per_s={tokens_per_s_kernel:.3f}")
    print(f"tflops={kernel_tflops:.3f}")
    print("--- end-to-end (H2D + kernel + D2H) ---")
    print(f"latency_ms={e2e_ms:.6f}")
    print(f"tokens_per_s={tokens_per_s_e2e:.3f}")
    print(f"tflops={e2e_tflops:.3f}")


if __name__ == "__main__":
    main()
