/*
 * cpu_baseline_optimized.c -- Cache-friendlier CPU baseline for Flash Attention
 *
 * This keeps the same tiled online-softmax algorithm as the FPGA-oriented
 * kernel, but improves the CPU implementation with:
 *   - local Q/K/V tile copies for cache locality
 *   - manual 8-way unrolling of 64-element dot products
 *   - explicit row scaling and weighted accumulation helpers
 *
 * Build:
 *   cc -O3 -march=native -ffast-math -funroll-loops \
 *      -o cpu_baseline_optimized scripts/cpu_baseline_optimized.c -lm
 *
 * Run:
 *   ./cpu_baseline_optimized [seq_len] [iters]
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HEAD_DIM    64
#define TILE_Q      32
#define TILE_K      32
#define MAX_SEQ_LEN 512
#define NUM_PES     16

#if defined(__GNUC__) || defined(__clang__)
#define ALIGN64 __attribute__((aligned(64)))
#else
#define ALIGN64
#endif

static ALIGN64 float Q[MAX_SEQ_LEN][HEAD_DIM];
static ALIGN64 float K[MAX_SEQ_LEN][HEAD_DIM];
static ALIGN64 float V[MAX_SEQ_LEN][HEAD_DIM];
static ALIGN64 float O[MAX_SEQ_LEN][HEAD_DIM];

static void init_tensors(int seq_len) {
  int i;
  int d;

  for (i = 0; i < seq_len; i++) {
    for (d = 0; d < HEAD_DIM; d++) {
      Q[i][d] = (float)(((i + d) % 29) * 0.03125f);
      K[i][d] = (float)(((3 * i + d + 7) % 31) * 0.03125f);
      V[i][d] = (float)(((5 * i + 2 * d + 11) % 37) * 0.015625f);
    }
  }

  memset(O, 0, sizeof(O));
}

static inline float dot64_unrolled(const float *restrict a,
                                   const float *restrict b) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  float s4 = 0.0f;
  float s5 = 0.0f;
  float s6 = 0.0f;
  float s7 = 0.0f;
  int i;

  for (i = 0; i < HEAD_DIM; i += 8) {
    s0 += a[i + 0] * b[i + 0];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
    s4 += a[i + 4] * b[i + 4];
    s5 += a[i + 5] * b[i + 5];
    s6 += a[i + 6] * b[i + 6];
    s7 += a[i + 7] * b[i + 7];
  }

  return (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
}

static inline void scale_row(float *restrict row, float alpha) {
  int d;
  for (d = 0; d < HEAD_DIM; d += 8) {
    row[d + 0] *= alpha;
    row[d + 1] *= alpha;
    row[d + 2] *= alpha;
    row[d + 3] *= alpha;
    row[d + 4] *= alpha;
    row[d + 5] *= alpha;
    row[d + 6] *= alpha;
    row[d + 7] *= alpha;
  }
}

static inline void add_weighted_row(float *restrict row,
                                    const float *restrict value,
                                    float weight) {
  int d;
  for (d = 0; d < HEAD_DIM; d += 8) {
    row[d + 0] += weight * value[d + 0];
    row[d + 1] += weight * value[d + 1];
    row[d + 2] += weight * value[d + 2];
    row[d + 3] += weight * value[d + 3];
    row[d + 4] += weight * value[d + 4];
    row[d + 5] += weight * value[d + 5];
    row[d + 6] += weight * value[d + 6];
    row[d + 7] += weight * value[d + 7];
  }
}

static void flash_attention_optimized(int seq_len) {
  const float neg_inf = -1.0e30f;
  int q_base;

  for (q_base = 0; q_base < seq_len; q_base += TILE_Q) {
    float q_tile[TILE_Q][HEAD_DIM];
    float row_max[TILE_Q];
    float row_sum[TILE_Q];
    float row_out[TILE_Q][HEAD_DIM];
    int valid_rows = TILE_Q;
    int r;
    int k_base;

    if (q_base + TILE_Q > seq_len) {
      valid_rows = seq_len - q_base;
    }

    for (r = 0; r < valid_rows; r++) {
      int d;
      memcpy(q_tile[r], Q[q_base + r], sizeof(q_tile[r]));
      row_max[r] = neg_inf;
      row_sum[r] = 0.0f;
      for (d = 0; d < HEAD_DIM; d++) {
        row_out[r][d] = 0.0f;
      }
    }

    for (k_base = 0; k_base < seq_len; k_base += TILE_K) {
      float k_tile[TILE_K][HEAD_DIM];
      float v_tile[TILE_K][HEAD_DIM];
      int valid_cols = TILE_K;
      int c;
      int batch_start;

      if (k_base + TILE_K > seq_len) {
        valid_cols = seq_len - k_base;
      }

      for (c = 0; c < valid_cols; c++) {
        memcpy(k_tile[c], K[k_base + c], sizeof(k_tile[c]));
        memcpy(v_tile[c], V[k_base + c], sizeof(v_tile[c]));
      }

      for (batch_start = 0; batch_start < valid_rows; batch_start += NUM_PES) {
        float scores[NUM_PES][TILE_K];
        int pe;

        for (c = 0; c < valid_cols; c++) {
          for (pe = 0; pe < NUM_PES && batch_start + pe < valid_rows; pe++) {
            int row_idx = batch_start + pe;
            scores[pe][c] = dot64_unrolled(q_tile[row_idx], k_tile[c]);
          }
        }

        for (pe = 0; pe < NUM_PES && batch_start + pe < valid_rows; pe++) {
          int row_idx = batch_start + pe;
          float block_max = neg_inf;
          float alpha;
          float l_new;

          for (c = 0; c < valid_cols; c++) {
            if (scores[pe][c] > block_max) {
              block_max = scores[pe][c];
            }
          }

          alpha = expf(row_max[row_idx] - block_max);
          l_new = row_sum[row_idx] * alpha;
          scale_row(row_out[row_idx], alpha);

          for (c = 0; c < valid_cols; c++) {
            float e = expf(scores[pe][c] - block_max);
            l_new += e;
            add_weighted_row(row_out[row_idx], v_tile[c], e);
          }

          row_max[row_idx] = block_max;
          row_sum[row_idx] = l_new;
        }
      }
    }

    for (r = 0; r < valid_rows; r++) {
      float inv = 0.0f;
      int d;
      if (row_sum[r] > 0.0f) {
        inv = 1.0f / row_sum[r];
      }
      for (d = 0; d < HEAD_DIM; d++) {
        O[q_base + r][d] = row_out[r][d] * inv;
      }
    }
  }
}

static int compute_checksum(int seq_len) {
  int total = 0;
  int r;

  for (r = 0; r < seq_len; r++) {
    int contrib = (int)(O[r][0] * 64.0f);
    if (contrib < 0) {
      contrib = -contrib;
    }
    total += contrib;
  }

  return total;
}

static double now_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

int main(int argc, char **argv) {
  int seq_len = MAX_SEQ_LEN;
  int iters = 100;
  int run_iters = 100;
  double t0;
  double t1;
  double avg_us;
  int checksum;

  if (argc > 1) {
    seq_len = atoi(argv[1]);
  }
  if (argc > 2) {
    iters = atoi(argv[2]);
    run_iters = iters;
  }

  if (seq_len < 1 || seq_len > MAX_SEQ_LEN) {
    fprintf(stderr, "seq_len must be in [1, %d]\n", MAX_SEQ_LEN);
    return 1;
  }
  if (iters < 1) {
    fprintf(stderr, "iters must be >= 1\n");
    return 1;
  }

  init_tensors(seq_len);
  flash_attention_optimized(seq_len);

  t0 = now_seconds();
  while (run_iters-- > 0) {
    init_tensors(seq_len);
    flash_attention_optimized(seq_len);
  }
  t1 = now_seconds();

  avg_us = ((t1 - t0) * 1.0e6) / (double)iters;
  checksum = compute_checksum(seq_len);

  printf("CPU Baseline (Optimized)\n");
  printf("shape: N=%d, D=%d, Br=%d, Bc=%d, PEs=%d\n",
         seq_len, HEAD_DIM, TILE_Q, TILE_K, NUM_PES);
  printf("checksum=%d (0x%08X)\n", checksum, checksum);
  printf("o00=%.6f\n", O[0][0]);
  printf("avg_latency_us=%.1f\n", avg_us);
  printf("tile_pairs=%d\n",
         ((seq_len + TILE_Q - 1) / TILE_Q) * ((seq_len + TILE_K - 1) / TILE_K));

  return 0;
}
