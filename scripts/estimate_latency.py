#!/usr/bin/env python3
"""Analytical latency model for the Flash Attention FPGA kernel.

Computes cycle-accurate latency estimates from design parameters and
optionally compares them against CPU baseline measurements. Produces
tables and a breakdown suitable for embedding in reports.

Usage:
    python3 scripts/estimate_latency.py [--freq 250]
    python3 scripts/estimate_latency.py [--freq 250 --cpu-naive-us 1800 --cpu-opt-us 420]
"""

import argparse
import math


# ---------------------------------------------------------------------------
# Design parameters (must match FlashAttnSpec.h)
# ---------------------------------------------------------------------------
HEAD_DIM     = 64
TILE_Q       = 32    # Br (was 16)
TILE_K       = 32    # Bc (was 16)
MAX_SEQ_LEN  = 512   # N  (was 1024)
DATA_BYTES   = 2     # 16-bit fixed point
NUM_PES      = 16    # Row-parallel: 16 PEs, 2 batches per Q-tile


def compute_tile_counts(seq_len):
    """Number of Q tiles and K/V tiles."""
    n_q_tiles = math.ceil(seq_len / TILE_Q)
    n_kv_tiles = math.ceil(seq_len / TILE_K)
    return n_q_tiles, n_kv_tiles


def compute_inner_loop_cycles():
    """Cycles per tile-pair (one Q-tile x one K/V-tile interaction).

    With Br=32 and NUM_PES=16, each tile-pair requires Br/NUM_PES = 2 batches.
    Each batch pipelines over Bc=32 key columns at II=1.

    Per batch:
      Stage 1 (Score):  Bc cycles (16 PEs x 1 dot product x 64 MACs per cycle)
      Stage 2 (Max+Exp): Unrolled over PEs, ~1-2 cycles
      Stage 3 (Accum):  Unrolled over PEs, ~1-2 cycles

    Total per tile-pair = num_batches * (Bc + stage2 + stage3)
    """
    num_batches = TILE_Q // NUM_PES  # 32/16 = 2
    stage2_3_overhead = 4  # max/exp + rescale+accum (unrolled, but still a few cycles)
    cycles_per_batch = TILE_K + stage2_3_overhead
    cycles_per_tile_pair = num_batches * cycles_per_batch
    return cycles_per_tile_pair


def compute_load_cycles():
    """Cycles to load one Q tile from on-chip memory.

    With BRAM partitioning (factor=64 on dim 2), entire row loaded in 1 cycle.
    Br rows = Br cycles, but with unrolling can be done in 1 cycle.
    Conservative: Br cycles (sequential row load).
    """
    q_load_cycles = TILE_Q  # 16 cycles to load 16 Q rows
    return q_load_cycles


def compute_kv_load_cycles():
    """Cycles to load one K/V tile pair from on-chip memory.

    With double-buffering, this overlaps with compute.
    But the first tile must be loaded before compute starts.
    """
    kv_load_cycles = TILE_K  # 16 cycles for preload
    return kv_load_cycles


def compute_finalize_cycles():
    """Cycles to normalize output and compute checksum.

    Division (1/l) via Newton-Raphson: ~5 cycles.
    Multiply O * inv_l: 1 cycle per row (16 rows).
    Write-back: 16 cycles.
    """
    return 5 + TILE_Q + TILE_Q  # 5 + 32 + 32 = 69 cycles


def compute_total_cycles(seq_len, freq_mhz):
    """Full kernel latency breakdown."""
    n_q_tiles, n_kv_tiles = compute_tile_counts(seq_len)
    cycles_per_tile_pair = compute_inner_loop_cycles()
    q_load = compute_load_cycles()
    kv_preload = compute_kv_load_cycles()
    finalize = compute_finalize_cycles()

    # Per Q-tile:
    #   1. Load Q tile: q_load cycles
    #   2. Reset softmax state: ~1 cycle (parallel)
    #   3. Preload first K/V tile: kv_preload cycles
    #   4. Inner loop: (n_kv_tiles - 1) iterations * cycles_per_tile_pair
    #      (first tile already loaded, last tile has no overlap -> +1 drain)
    #   5. Process last tile: cycles_per_tile_pair
    #   6. Finalize: finalize cycles

    inner_iterations = n_kv_tiles  # Process all KV tiles
    # With double-buffering, load overlaps with compute for iterations 2..N
    # First iteration: preload + process (sequential)
    # Iterations 2..N: max(load, process) per iteration
    first_iter_cycles = kv_preload + cycles_per_tile_pair
    remaining_iters = inner_iterations - 1
    # Double-buffer: load and process overlap. Effective = max(kv_preload, cycles_per_tile_pair)
    overlap_cycles = max(kv_preload, cycles_per_tile_pair)
    inner_total = first_iter_cycles + remaining_iters * overlap_cycles

    per_q_tile = q_load + 1 + inner_total + finalize

    total_cycles = n_q_tiles * per_q_tile
    total_us = total_cycles / freq_mhz  # freq in MHz -> cycles/us

    return {
        "seq_len": seq_len,
        "freq_mhz": freq_mhz,
        "n_q_tiles": n_q_tiles,
        "n_kv_tiles": n_kv_tiles,
        "cycles_per_tile_pair": cycles_per_tile_pair,
        "q_load_cycles": q_load,
        "kv_preload_cycles": kv_preload,
        "finalize_cycles": finalize,
        "inner_loop_total": inner_total,
        "per_q_tile_cycles": per_q_tile,
        "total_cycles": total_cycles,
        "total_us": total_us,
    }


def compute_data_transfer_us(seq_len):
    """PCIe + HBM transfer overhead."""
    total_bytes = 4 * seq_len * HEAD_DIM * DATA_BYTES  # Q + K + V + O
    pcie_bw_gbps = 25.0  # PCIe Gen4 x16 effective
    hbm_bw_gbps = 460.0  # HBM2 aggregate

    pcie_us = (total_bytes / (pcie_bw_gbps * 1e9)) * 1e6
    hbm_us = (total_bytes / (hbm_bw_gbps * 1e9)) * 1e6

    return {
        "total_bytes": total_bytes,
        "pcie_us": pcie_us,
        "hbm_us": hbm_us,
        "total_transfer_us": pcie_us + hbm_us,
    }


def compute_flops(seq_len):
    """Total FLOPs for attention forward pass."""
    # QK^T: 2 * N * N * d (multiply + add for each element)
    # PV:   2 * N * N * d
    # Softmax overhead: ~5 * N * N (exp, sub, div, add, max)
    qkt_flops = 2 * seq_len * seq_len * HEAD_DIM
    pv_flops = 2 * seq_len * seq_len * HEAD_DIM
    softmax_flops = 5 * seq_len * seq_len
    total = qkt_flops + pv_flops + softmax_flops
    return {
        "qkt_flops": qkt_flops,
        "pv_flops": pv_flops,
        "softmax_flops": softmax_flops,
        "total_flops": total,
    }


def print_report(seq_len, freq_mhz, cpu_naive_us, cpu_opt_us):
    """Print latency analysis report."""
    lat = compute_total_cycles(seq_len, freq_mhz)
    xfer = compute_data_transfer_us(seq_len)
    flops = compute_flops(seq_len)

    fpga_compute_us = lat["total_us"]
    fpga_e2e_us = fpga_compute_us + xfer["total_transfer_us"]
    fpga_e2e_ms = fpga_e2e_us / 1000.0

    fpga_tflops = flops["total_flops"] / (fpga_compute_us * 1e-6) / 1e12
    fpga_tokens_per_s = seq_len / (fpga_e2e_us * 1e-6)

    print("\n" + "=" * 70)
    print(f"FPGA Latency Estimate: N={seq_len}, d={HEAD_DIM}, {freq_mhz} MHz")
    print("=" * 70)

    print(f"\nCycles:")
    print(f"  Total: {lat['total_cycles']:,} ({fpga_compute_us:.1f} us)")
    print(f"  Q tiles: {lat['n_q_tiles']}, K/V tiles: {lat['n_kv_tiles']}")

    print(f"\nData Transfer:")
    print(f"  {xfer['total_bytes']/1024:.0f} KB total")
    print(f"  PCIe: {xfer['pcie_us']:.1f} us, HBM: {xfer['hbm_us']:.1f} us")

    print(f"\nLatency:")
    print(f"  Compute: {fpga_compute_us:.1f} us")
    print(f"  Transfer: {xfer['total_transfer_us']:.1f} us")
    print(f"  Total: {fpga_e2e_ms:.3f} ms")
    print(f"  Throughput: {fpga_tflops:.2f} TFLOPS")

    print(f"  Tokens/sec: {fpga_tokens_per_s:,.0f}")

    if cpu_naive_us is not None or cpu_opt_us is not None:
        print(f"\nCPU Baseline:")
        if cpu_naive_us is not None:
            print(f"  Naive: {cpu_naive_us:.1f} us")
        if cpu_opt_us is not None:
            print(f"  Optimized: {cpu_opt_us:.1f} us")

        print(f"\nSpeedup vs CPU:")
        if cpu_naive_us is not None:
            print(f"  Naive / FPGA E2E: {cpu_naive_us / fpga_e2e_us:.2f}x")
        if cpu_opt_us is not None:
            print(f"  Optimized / FPGA E2E: {cpu_opt_us / fpga_e2e_us:.2f}x")

    if freq_mhz >= 250:
        lat_200 = compute_total_cycles(seq_len, 200)
        fallback_us = lat_200["total_us"]
        fallback_e2e_us = fallback_us + xfer["total_transfer_us"]
        fallback_ms = fallback_e2e_us / 1000.0
        print(f"\n200 MHz fallback:")
        print(f"  {fallback_ms:.3f} ms end-to-end")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="FPGA latency estimation")
    parser.add_argument("--freq", type=int, default=250, help="Clock frequency in MHz")
    parser.add_argument("--seq", type=int, default=512, help="Sequence length")
    parser.add_argument("--cpu-naive-us", type=float, default=None,
                        help="Measured naive CPU baseline latency in microseconds")
    parser.add_argument("--cpu-opt-us", type=float, default=None,
                        help="Measured optimized CPU baseline latency in microseconds")
    args = parser.parse_args()

    print_report(args.seq, args.freq, args.cpu_naive_us, args.cpu_opt_us)


if __name__ == "__main__":
    main()
