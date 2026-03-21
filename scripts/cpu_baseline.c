/*
 * cpu_baseline.c -- Portable CPU baseline for Flash Attention
 *
 * Implements the same tiled online-softmax algorithm and deterministic
 * tensor initialization as the HLS kernel, using float32 arithmetic.
 *
 * Build:
 *   cc -O2 -o cpu_baseline scripts/cpu_baseline.c -lm
 *
 * Run:
 *   ./cpu_baseline [seq_len] [iters]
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

static float Q[MAX_SEQ_LEN][HEAD_DIM];
static float K[MAX_SEQ_LEN][HEAD_DIM];
static float V[MAX_SEQ_LEN][HEAD_DIM];
static float O[MAX_SEQ_LEN][HEAD_DIM];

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

static float dot_product(const float *a, const float *b) {
  float sum = 0.0f;
  int d;

  for (d = 0; d < HEAD_DIM; d++) {
    sum += a[d] * b[d];
  }

  return sum;
}

static void flash_attention(int seq_len) {
  const float neg_inf = -1.0e30f;
  int q_base;

  for (q_base = 0; q_base < seq_len; q_base += TILE_Q) {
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
      row_max[r] = neg_inf;
      row_sum[r] = 0.0f;
      for (d = 0; d < HEAD_DIM; d++) {
        row_out[r][d] = 0.0f;
      }
    }

    for (k_base = 0; k_base < seq_len; k_base += TILE_K) {
      int valid_cols = TILE_K;
      int batch_start;

      if (k_base + TILE_K > seq_len) {
        valid_cols = seq_len - k_base;
      }

      for (batch_start = 0; batch_start < valid_rows; batch_start += NUM_PES) {
        float scores[NUM_PES][TILE_K];
        int pe;

        for (pe = 0; pe < NUM_PES && batch_start + pe < valid_rows; pe++) {
          int c;
          int row_idx = batch_start + pe;
          for (c = 0; c < valid_cols; c++) {
            scores[pe][c] = dot_product(Q[q_base + row_idx], K[k_base + c]);
          }
        }

        for (pe = 0; pe < NUM_PES && batch_start + pe < valid_rows; pe++) {
          float block_max = neg_inf;
          int row_idx = batch_start + pe;
          float alpha;
          float l_new;
          int c;

          for (c = 0; c < valid_cols; c++) {
            if (scores[pe][c] > block_max) {
              block_max = scores[pe][c];
            }
          }

          alpha = expf(row_max[row_idx] - block_max);
          l_new = row_sum[row_idx] * alpha;

          for (c = 0; c < HEAD_DIM; c++) {
            row_out[row_idx][c] *= alpha;
          }

          for (c = 0; c < valid_cols; c++) {
            float e = expf(scores[pe][c] - block_max);
            int d;

            l_new += e;
            for (d = 0; d < HEAD_DIM; d++) {
              row_out[row_idx][d] += e * V[k_base + c][d];
            }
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
  flash_attention(seq_len);

  t0 = now_seconds();
  while (run_iters-- > 0) {
    init_tensors(seq_len);
    flash_attention(seq_len);
  }
  t1 = now_seconds();

  avg_us = ((t1 - t0) * 1.0e6) / (double)iters;
  checksum = compute_checksum(seq_len);

  printf("CPU Baseline (Naive)\n");
  printf("shape: N=%d, D=%d, Br=%d, Bc=%d, PEs=%d\n",
         seq_len, HEAD_DIM, TILE_Q, TILE_K, NUM_PES);
  printf("checksum=%d (0x%08X)\n", checksum, checksum);
  printf("o00=%.6f\n", O[0][0]);
  printf("avg_latency_us=%.1f\n", avg_us);
  printf("tile_pairs=%d\n",
         ((seq_len + TILE_Q - 1) / TILE_Q) * ((seq_len + TILE_K - 1) / TILE_K));

  return 0;
}
