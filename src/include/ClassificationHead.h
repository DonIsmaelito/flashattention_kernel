// ClassificationHead — MLP-based anomaly score computation
//
// Streams attention output rows, mean-pools to [D], then runs a 2-layer MLP:
//   hidden = ReLU(W1 * pooled + b1)   (128x64 -> 128)
//   score  = W2 * hidden + b2         (1x128 -> scalar)
//
// Mean pooling uses a reciprocal LUT (512 entries, 1 KB) for correct
// division at any window fill level.
//
// Resource budget: 64 DSPs (reused), ~17 KB BRAM (weights), ~200 cycles.

#ifndef __CLASSIFICATIONHEAD__
#define __CLASSIFICATIONHEAD__

#include <nvhls_module.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "FlashAttnSpec.h"

class ClassificationHead : public match::Module {
  SC_HAS_PROCESS(ClassificationHead);

public:
  Connections::In<spec::OVecType> row_in;
  Connections::In<spec::IndexType> seq_len_in;
  Connections::Out<spec::ScoreType> score_out;

  spec::DataType w1[spec::kMlpHidden][spec::kHeadDim];
  spec::DataType b1[spec::kMlpHidden];
  spec::DataType w2[spec::kMlpHidden];
  spec::DataType b2;
  spec::DataType reciprocal_lut[spec::kMaxSeqLen + 1];

  ClassificationHead(sc_module_name nm) :
      match::Module(nm),
      row_in("row_in"),
      seq_len_in("seq_len_in"),
      score_out("score_out") {
    SC_THREAD(Run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void ResetPorts() {
    row_in.Reset();
    seq_len_in.Reset();
    score_out.Reset();
  }

  void ResetState() {
    reciprocal_lut[0] = spec::DataType(0);
    for (int n = 1; n <= spec::kMaxSeqLen; n++) {
      reciprocal_lut[n] = spec::DataType(1.0 / (double)n);
    }

    for (int r = 0; r < spec::kMlpHidden; r++) {
      for (int c = 0; c < spec::kHeadDim; c++) {
        w1[r][c] = spec::DataType(((r + c + 5) % 13) * 0.015625);
      }
      b1[r] = spec::DataType(0.0);
      w2[r] = spec::DataType(((r + 3) % 11) * 0.015625);
    }
    b2 = spec::DataType(0.0);
  }

  void Run() {
    ResetPorts();
    ResetState();
    wait();

    while (1) {
      spec::IndexType actual_n = seq_len_in.Pop();

      // Mean-pool: accumulate rows then multiply by reciprocal
      spec::AccType pool_acc[spec::kHeadDim];
#pragma hls_array_partition variable=pool_acc type=complete
#pragma hls_unroll yes
      for (int d = 0; d < spec::kHeadDim; d++) {
        pool_acc[d] = 0;
      }

#pragma hls_pipeline_init_interval 1
      for (int i = 0; i < spec::kMaxSeqLen; i++) {
        if (spec::IndexType(i) < actual_n) {
          spec::OVecType row = row_in.Pop();
#pragma hls_unroll yes
          for (int d = 0; d < spec::kHeadDim; d++) {
            pool_acc[d] += spec::AccType(row[d]);
          }
        }
      }

      spec::DataType recip = reciprocal_lut[actual_n];
      spec::DataType pooled[spec::kHeadDim];
#pragma hls_unroll yes
      for (int d = 0; d < spec::kHeadDim; d++) {
        pooled[d] = spec::DataType(pool_acc[d] * spec::AccType(recip));
      }

      // Layer 1: Linear(64->128) + ReLU
      spec::DataType hidden[spec::kMlpHidden];
#pragma hls_pipeline_init_interval 1
      for (int r = 0; r < spec::kMlpHidden; r++) {
        spec::AccType sum = spec::AccType(b1[r]);
#pragma hls_unroll yes
        for (int c = 0; c < spec::kHeadDim; c++) {
          sum += spec::AccType(w1[r][c]) * spec::AccType(pooled[c]);
        }
        spec::DataType val = spec::DataType(sum);
        hidden[r] = (val > spec::DataType(0)) ? val : spec::DataType(0);
      }

      // Layer 2: Linear(128->1)
      spec::AccType out_sum = spec::AccType(b2);
#pragma hls_unroll yes
      for (int c = 0; c < spec::kMlpHidden; c++) {
        out_sum += spec::AccType(w2[c]) * spec::AccType(hidden[c]);
      }

      score_out.Push(spec::ScoreType(out_sum));
      wait();
    }
  }
};

#endif
