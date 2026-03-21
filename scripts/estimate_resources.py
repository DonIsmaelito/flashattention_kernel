#!/usr/bin/env python3
"""Bottom-up FPGA resource estimation for the Flash Attention kernel.

Computes DSP, BRAM, LUT, and FF estimates from design parameters and
prints a formatted table suitable for embedding in reports. The methodology
is transparent: every number traces back to a hardware primitive count.

Usage:
    python3 scripts/estimate_resources.py [--json]
"""

import argparse
import json
import math
import sys


# ---------------------------------------------------------------------------
# Target device: Xilinx Virtex UltraScale+ VU47P (AWS F2)
# ---------------------------------------------------------------------------
DEVICE = {
    "name": "xcvu47p (AWS F2)",
    "dsp48e2": 9024,
    "bram36k": 2016,
    "uram288k": 1280,
    "lut": 432000,
    "ff": 864000,
    "bram36k_bits": 36 * 1024,
    "uram288k_bits": 288 * 1024,
}

# ---------------------------------------------------------------------------
# Design parameters (must match FlashAttnSpec.h)
# ---------------------------------------------------------------------------
HEAD_DIM     = 64      # d
TILE_Q       = 32      # Br (was 16)
TILE_K       = 32      # Bc (was 16)
MAX_SEQ_LEN  = 512     # N  (was 1024)

DATA_BITS    = 16      # ac_fixed<16,6>
SCORE_BITS   = 24      # ac_fixed<24,10>
EXP_BITS     = 24      # ac_fixed<24,8>
ACC_BITS     = 32      # ac_fixed<32,12>

# Parallelism: row-parallel PE design (16 PEs, batch over Br/NUM_PES groups)
NUM_PES      = 16

# Anomaly detection parameters
NUM_FEATURES = 32      # Raw packet features
MLP_HIDDEN   = 128     # Classification head hidden dim


def estimate_dsps():
    """Count DSP48E2 slices required.

    DSP48E2 can do one 27x18 signed multiply per cycle.
    A 16-bit x 16-bit multiply fits in one DSP48E2.
    A 24-bit x 24-bit multiply requires up to 2 DSP48E2 (or 1 + LUT fabric).
    """
    records = []

    # --- Stage 1: Dot product (score computation) ---
    # Each PE computes one dot product per cycle: d=64 MACs.
    # With full unroll of d dimension: 64 multipliers per PE.
    # Each 16b x 16b multiply -> 1 DSP48E2.
    dot_dsps_per_pe = HEAD_DIM  # 64
    dot_dsps = NUM_PES * dot_dsps_per_pe
    records.append(("Score dot products (16 PEs x 64 MACs)", dot_dsps))

    # Reduction tree: 64 -> 1 addition. Uses carry chains, not DSPs.
    # But Catapult may use DSP adders for wide accumulation.
    # Conservative: 0 extra DSPs (adder tree maps to LUTs/carry).
    records.append(("Reduction tree adders", 0))

    # --- Stage 2: Exponential approximation ---
    # ac_exp_pwl uses piecewise-linear: 1 multiply + adds per exp.
    # 16 rows x 1 exp per cycle (Bc=16 columns processed over 16 cycles).
    exp_dsps = NUM_PES * 1  # 1 DSP per PE for PWL multiply
    records.append(("Exp PWL units (16 PEs x 1)", exp_dsps))

    # --- Stage 3: Softmax rescale + V accumulation ---
    # ScaleAccVector: 64 multiplies (alpha * O[d]) per PE.
    # But this can be time-shared with dot product DSPs if pipelined.
    # Conservative estimate: assume 50% sharing with Stage 1.
    scale_dsps = NUM_PES * HEAD_DIM // 2  # 512 (shared)
    records.append(("Scale+V accum (shared w/ Stage 1)", scale_dsps))

    # --- Control / misc ---
    # Address calculation, comparisons, etc. Minor.
    records.append(("Control/misc (attention)", 8))

    # --- Anomaly Detection Modules ---

    # EmbeddingProjection: 64-wide unrolled dot product, reused across 4 matvecs
    # Feature embed (64×32): 32 MACs unrolled → 32 DSPs
    # QKV projections (64×64): 64 MACs unrolled → 64 DSPs (reused sequentially)
    embed_dsps = HEAD_DIM  # 64 DSPs (FIFO-paced, reused for all 4 matvecs)
    records.append(("EmbeddingProjection (64 MACs reused)", embed_dsps))

    # ClassificationHead: 2-layer MLP
    # Layer 1 (128×64): 64 MACs unrolled → 64 DSPs
    # Layer 2 (1×128): reuses same DSPs
    mlp_dsps = HEAD_DIM  # 64 DSPs (reused across layers)
    records.append(("ClassificationHead MLP (64 MACs reused)", mlp_dsps))

    # Tier1Screening: pure LUT, 0 DSPs
    records.append(("Tier1Screening (LUT only)", 0))

    # TriggerController: pure FSM, 0 DSPs
    records.append(("TriggerController FSM", 0))

    total = sum(r[1] for r in records)
    return records, total


def estimate_brams():
    """Count BRAM36K blocks required.

    One BRAM36K stores 36,864 bits = 4,608 bytes in simple dual-port mode.
    In true dual-port mode each port can read/write independently.
    """
    records = []
    bytes_per_bram = DEVICE["bram36k_bits"] // 8  # 4608 bytes

    # Full sequence memory banks (Q, K, V, O)
    seq_bank_bytes = MAX_SEQ_LEN * HEAD_DIM * (DATA_BITS // 8)  # 1024 x 64 x 2 = 128 KB
    seq_bank_brams = math.ceil(seq_bank_bytes / bytes_per_bram)
    for name in ["Q bank", "K bank", "V bank", "O bank"]:
        records.append((f"{name} ({seq_bank_bytes // 1024} KB)", seq_bank_brams))

    # Tile buffers (working set)
    q_tile_bytes = TILE_Q * HEAD_DIM * (DATA_BITS // 8)  # 16 x 64 x 2 = 2 KB
    q_tile_brams = math.ceil(q_tile_bytes / bytes_per_bram)
    records.append((f"Q tile buffer ({q_tile_bytes} B)", q_tile_brams))

    # K/V double buffers: 2 copies each
    kv_tile_bytes = TILE_K * HEAD_DIM * (DATA_BITS // 8)  # 2 KB each
    kv_brams = math.ceil(kv_tile_bytes / bytes_per_bram) * 4  # curr+next for K and V
    records.append((f"K/V double buffers (4 x {kv_tile_bytes} B)", kv_brams))

    # Output accumulator tile (wider: ACC_BITS)
    o_tile_bytes = TILE_Q * HEAD_DIM * (ACC_BITS // 8)  # 16 x 64 x 4 = 4 KB
    o_tile_brams = math.ceil(o_tile_bytes / bytes_per_bram)
    records.append((f"O accumulator tile ({o_tile_bytes} B)", o_tile_brams))

    # Score buffer (completely partitioned into registers, but if BRAM:)
    score_bytes = TILE_Q * TILE_K * (SCORE_BITS // 8)  # 16 x 16 x 3 = 768 B
    # Fully partitioned -> registers, 0 BRAMs
    records.append(("Score buffer (registers)", 0))

    # Softmax state: m[32], l[32] -> registers
    records.append(("Softmax state m[], l[] (registers)", 0))

    # --- Anomaly Detection Module Storage ---

    # EmbeddingProjection weights in BRAM:
    # W_embed: 64×32 × 2B = 4 KB
    # W_q, W_k, W_v: 64×64 × 2B = 8 KB each = 24 KB
    embed_weight_bytes = HEAD_DIM * NUM_FEATURES * (DATA_BITS // 8) + \
                         3 * HEAD_DIM * HEAD_DIM * (DATA_BITS // 8)  # 4 + 24 = 28 KB
    embed_brams = math.ceil(embed_weight_bytes / bytes_per_bram)
    records.append((f"Embed weights ({embed_weight_bytes // 1024} KB)", embed_brams))

    # ClassificationHead weights in BRAM:
    # W1: 128×64 × 2B = 16 KB, b1: 128 × 2B = 256 B
    # W2: 128 × 2B = 256 B, b2: 2B
    mlp_weight_bytes = MLP_HIDDEN * HEAD_DIM * (DATA_BITS // 8) + \
                       MLP_HIDDEN * (DATA_BITS // 8) + \
                       MLP_HIDDEN * (DATA_BITS // 8) + (DATA_BITS // 8)  # ~16.5 KB
    mlp_brams = math.ceil(mlp_weight_bytes / bytes_per_bram)
    records.append((f"MLP weights ({mlp_weight_bytes // 1024} KB)", mlp_brams))

    # CircularWindowBuffer: 3 buffers (Q, K, V), each 64 KB
    # These target URAM, not BRAM. Listed separately.
    records.append(("CircularWindowBuffers (URAM, 3x64 KB)", 0))

    # Input FIFO (256-deep): absorbs packets during attention stall
    # 256 entries × 32 features × 2 bytes = 16 KB → 4 BRAM36K
    fifo_bytes = 256 * NUM_FEATURES * (DATA_BITS // 8)  # 16 KB
    fifo_brams = math.ceil(fifo_bytes / bytes_per_bram)
    records.append((f"Input FIFO (256-deep, {fifo_bytes // 1024} KB)", fifo_brams))

    # Reciprocal LUT: 512 entries × 2 bytes = 1 KB
    recip_brams = 1
    records.append(("Reciprocal LUT (1 KB)", recip_brams))

    total = sum(r[1] for r in records)
    return records, total


def estimate_luts_ffs():
    """Rough LUT and FF estimates.

    These are harder to predict without synthesis, but we can bound them.
    """
    # Adder trees: 64-input reduction per PE, ~63 adders per PE
    # Each 24-bit adder: ~24 LUTs (carry chain)
    adder_tree_luts = NUM_PES * 63 * (SCORE_BITS // 2)  # ~12,096

    # Muxes for data routing: tile buffer selects, double-buffer swap
    mux_luts = NUM_PES * HEAD_DIM * 4  # ~4,096

    # Control FSM + TriggerController + Tier1Screening
    control_luts = 200 + 500 + 300  # FSM + Tier1 comparators + trigger logic

    # Pipeline registers (FFs)
    # Each pipeline stage boundary: NUM_PES x HEAD_DIM x data_width bits
    pipeline_stages = 5  # approximate: load, score, max, exp, accum
    pipeline_ffs = pipeline_stages * NUM_PES * HEAD_DIM * DATA_BITS  # 5 x 16 x 64 x 16 = 81,920

    # Score buffer in registers (fully partitioned)
    score_ffs = TILE_Q * TILE_K * SCORE_BITS  # 16 x 16 x 24 = 6,144

    # Softmax state registers
    state_ffs = TILE_Q * (SCORE_BITS + EXP_BITS)  # m + l per row = 16 x 48 = 768

    total_luts = adder_tree_luts + mux_luts + control_luts
    total_ffs = pipeline_ffs + score_ffs + state_ffs

    return total_luts, total_ffs


def print_table(dsp_records, dsp_total, bram_records, bram_total, lut_total, ff_total):
    """Print resource estimation."""
    print("\n" + "=" * 70)
    print(f"FPGA Resources: {DEVICE['name']}")
    print(f"Design: {NUM_PES} PEs, Br={TILE_Q}, Bc={TILE_K}, N={MAX_SEQ_LEN}")
    print("=" * 70)

    print("\nDSP Breakdown:")
    for name, count in dsp_records:
        print(f"  {name:<45s} {count:>5d}")
    print(f"  {'TOTAL':<45s} {dsp_total:>5d}  ({100*dsp_total/DEVICE['dsp48e2']:.1f}%)")

    print(f"\nBRAM Breakdown:")
    for name, count in bram_records:
        print(f"  {name:<45s} {count:>5d}")
    print(f"  {'TOTAL':<45s} {bram_total:>5d}  ({100*bram_total/DEVICE['bram36k']:.1f}%)")

    print(f"\nLogic:")
    print(f"  LUT: {lut_total:,} ({100*lut_total/DEVICE['lut']:.1f}%)")
    print(f"  FF:  {ff_total:,} ({100*ff_total/DEVICE['ff']:.1f}%)")

    uram_bytes = 3 * MAX_SEQ_LEN * HEAD_DIM * (DATA_BITS // 8)
    uram_288k_used = math.ceil(uram_bytes / (DEVICE["uram288k_bits"] // 8))
    print(f"\nURAM: {uram_288k_used} blocks ({100*uram_288k_used/DEVICE['uram288k']:.1f}%) - circular buffers")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="FPGA resource estimation")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    dsp_records, dsp_total = estimate_dsps()
    bram_records, bram_total = estimate_brams()
    lut_total, ff_total = estimate_luts_ffs()

    if args.json:
        result = {
            "device": DEVICE["name"],
            "design": {
                "num_pes": NUM_PES,
                "tile_q": TILE_Q,
                "tile_k": TILE_K,
                "head_dim": HEAD_DIM,
                "max_seq_len": MAX_SEQ_LEN,
            },
            "resources": {
                "dsp48e2": {"used": dsp_total, "available": DEVICE["dsp48e2"]},
                "bram36k": {"used": bram_total, "available": DEVICE["bram36k"]},
                "lut": {"used": lut_total, "available": DEVICE["lut"]},
                "ff": {"used": ff_total, "available": DEVICE["ff"]},
            },
            "dsp_breakdown": {name: count for name, count in dsp_records},
            "bram_breakdown": {name: count for name, count in bram_records},
        }
        json.dump(result, sys.stdout, indent=2)
        print()
    else:
        print_table(dsp_records, dsp_total, bram_records, bram_total, lut_total, ff_total)


if __name__ == "__main__":
    main()
