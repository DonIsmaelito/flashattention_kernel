#!/usr/bin/env python3
"""Reference Flash Attention implementation matching the HLS fixed-point kernel.

This script replicates the tiled online-softmax attention exactly as the
FlashAttnCore computes it, using the same:
  - Deterministic tensor init (modular arithmetic patterns)
  - Tile sizes (Br=Bc=32)
  - Row-parallel PE batching (conceptually — math is identical)
  - Online softmax rescaling

It does NOT replicate ac_fixed quantization or the piecewise-linear exp
approximation.  The purpose is to verify the *algorithm* is correct
(no off-by-one in tiling, no missing rescaling, etc.) before comparing
against HLS simulation output.

Usage:
    python3 scripts/reference_attention.py [--seq SEQ_LEN] [--head-dim D]
"""

import argparse
import math
import numpy as np


# --- Parameters matching FlashAttnSpec.h ---
HEAD_DIM = 64
TILE_Q = 32       # Br
TILE_K = 32       # Bc
MAX_SEQ_LEN = 512
NUM_PES = 16


def init_tensors(seq_len: int, d: int):
    """Deterministic init matching InitExampleTensorBank in FlashAttnKernel.h."""
    Q = np.zeros((seq_len, d), dtype=np.float64)
    K = np.zeros((seq_len, d), dtype=np.float64)
    V = np.zeros((seq_len, d), dtype=np.float64)

    for i in range(seq_len):
        for dd in range(d):
            Q[i, dd] = ((i + dd) % 29) * 0.03125
            K[i, dd] = ((3 * i + dd + 7) % 31) * 0.03125
            V[i, dd] = ((5 * i + 2 * dd + 11) % 37) * 0.015625

    return Q, K, V


def standard_attention(Q, K, V):
    """Standard dense attention (for comparison)."""
    scores = Q @ K.T  # (N, N)
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    return attn @ V


def flash_attention_tiled(Q, K, V, Br=TILE_Q, Bc=TILE_K):
    """Tiled Flash Attention with online softmax — mirrors the HLS kernel."""
    N, d = Q.shape
    O = np.zeros((N, d), dtype=np.float64)

    for q_base in range(0, N, Br):
        valid_rows = min(Br, N - q_base)
        q_tile = Q[q_base:q_base + valid_rows]  # (valid_rows, d)

        # Per-row running state
        row_max = np.full(valid_rows, -1e30)
        row_sum = np.zeros(valid_rows)
        row_out = np.zeros((valid_rows, d))

        for k_base in range(0, N, Bc):
            valid_cols = min(Bc, N - k_base)
            k_tile = K[k_base:k_base + valid_cols]  # (valid_cols, d)
            v_tile = V[k_base:k_base + valid_cols]  # (valid_cols, d)

            # Score computation: (valid_rows, valid_cols)
            scores = q_tile[:valid_rows] @ k_tile[:valid_cols].T

            # Per-row block max
            block_max = scores.max(axis=-1)  # (valid_rows,)

            # Exponentials
            exp_scores = np.exp(scores - block_max[:, None])  # (valid_rows, valid_cols)

            # Online softmax rescaling
            for r in range(valid_rows):
                m_old = row_max[r]
                m_new = block_max[r]
                alpha = math.exp(m_old - m_new)

                l_new = row_sum[r] * alpha
                row_out[r] *= alpha

                for c in range(valid_cols):
                    l_new += exp_scores[r, c]
                    row_out[r] += exp_scores[r, c] * v_tile[c]

                row_max[r] = m_new
                row_sum[r] = l_new

        # Finalize: divide by row sum
        for r in range(valid_rows):
            if row_sum[r] > 0:
                O[q_base + r] = row_out[r] / row_sum[r]

    return O


def compute_checksum(O, seq_len):
    """Replicate the HLS checksum: sum of |int(O[r][0] * 64)| over all rows."""
    total = 0
    for r in range(seq_len):
        contrib = int(O[r, 0] * 64)
        if contrib < 0:
            contrib = -contrib
        total += contrib
    return total


def main():
    parser = argparse.ArgumentParser(description="Reference Flash Attention")
    parser.add_argument("--seq", type=int, default=MAX_SEQ_LEN,
                        help=f"Sequence length (default: {MAX_SEQ_LEN})")
    parser.add_argument("--head-dim", type=int, default=HEAD_DIM,
                        help=f"Head dimension (default: {HEAD_DIM})")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-row output samples")
    args = parser.parse_args()

    seq_len = min(args.seq, MAX_SEQ_LEN)
    d = args.head_dim

    print(f"Reference Flash Attention: N={seq_len}, d={d}")
    print(f"Tile pairs: {(seq_len // TILE_Q) * (seq_len // TILE_K)}")
    print()

    Q, K, V = init_tensors(seq_len, d)

    # Standard attention (ground truth)
    O_standard = standard_attention(Q, K, V)

    # Tiled Flash Attention (should match)
    O_tiled = flash_attention_tiled(Q, K, V)

    max_diff = np.max(np.abs(O_standard - O_tiled))
    mean_diff = np.mean(np.abs(O_standard - O_tiled))
    print(f"Max diff vs standard: {max_diff:.2e}")
    print(f"Mean diff vs standard: {mean_diff:.2e}")

    if max_diff < 1e-10:
        print("PASS: Tiled matches standard")
    else:
        print("WARNING: Differences detected")

    checksum = compute_checksum(O_tiled, seq_len)
    print(f"Checksum: {checksum} (0x{checksum:08X})")

    if args.verbose:
        print(f"\nFirst 8 rows (column 0):")
        for r in range(min(8, seq_len)):
            print(f"  O[{r}][0] = {O_tiled[r, 0]:.6f}")

    n_q_tiles = (seq_len + TILE_Q - 1) // TILE_Q
    n_k_tiles = (seq_len + TILE_K - 1) // TILE_K
    print(f"\nTiling: {n_q_tiles}x{n_k_tiles} = {n_q_tiles * n_k_tiles} tile-pairs")


if __name__ == "__main__":
    main()
