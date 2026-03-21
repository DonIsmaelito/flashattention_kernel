// EmbeddingProjection — Feature-to-QKV transformation pipeline
//
// Transforms a 32-element raw feature vector into Q, K, V (64-element each)
// via four sequential matrix-vector multiplies. A single 64-DSP dot-product
// unit is reused across all products, pipelined at II=1.
//
// Total: ~260 cycles per packet. Weight storage: 28 KB in BRAM.

#ifndef __EMBEDDINGPROJECTION__
#define __EMBEDDINGPROJECTION__

#include <nvhls_module.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "FlashAttnSpec.h"

class EmbeddingProjection : public match::Module {
  SC_HAS_PROCESS(EmbeddingProjection);

public:
  Connections::In<spec::FeatureVecType> features_in;
  Connections::Out<spec::QVecType> q_out;
  Connections::Out<spec::KVecType> k_out;
  Connections::Out<spec::VVecType> v_out;

  // Idle status for TriggerController's DRAIN_FIFO state
  sc_out<bool> idle;

  spec::DataType w_embed[spec::kHeadDim][spec::kNumFeatures];
  spec::DataType w_q[spec::kHeadDim][spec::kHeadDim];
  spec::DataType w_k[spec::kHeadDim][spec::kHeadDim];
  spec::DataType w_v[spec::kHeadDim][spec::kHeadDim];

  EmbeddingProjection(sc_module_name nm) :
      match::Module(nm),
      features_in("features_in"),
      q_out("q_out"),
      k_out("k_out"),
      v_out("v_out"),
      idle("idle") {
    SC_THREAD(Run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void ResetPorts() {
    features_in.Reset();
    q_out.Reset();
    k_out.Reset();
    v_out.Reset();
  }

  void ResetState() {
    for (int r = 0; r < spec::kHeadDim; r++) {
      for (int c = 0; c < spec::kNumFeatures; c++) {
        w_embed[r][c] = spec::DataType(((r + c) % 17) * 0.015625);
      }
      for (int c = 0; c < spec::kHeadDim; c++) {
        w_q[r][c] = spec::DataType(((r + c + 3) % 19) * 0.015625);
        w_k[r][c] = spec::DataType(((r + c + 7) % 23) * 0.015625);
        w_v[r][c] = spec::DataType(((r + c + 11) % 29) * 0.015625);
      }
    }
  }

  // Pipelined matrix-vector multiply at II=1
  template <int OutDim, int InDim>
  void MatVecMultiply(
      const spec::DataType weights[OutDim][InDim],
      const nvhls::nvhls_vector<spec::DataType, InDim>& input,
      nvhls::nvhls_vector<spec::DataType, OutDim>& output) {
#pragma hls_pipeline_init_interval 1
    for (int r = 0; r < OutDim; r++) {
      spec::AccType sum = 0;
#pragma hls_unroll yes
      for (int c = 0; c < InDim; c++) {
        sum += spec::AccType(weights[r][c]) * spec::AccType(input[c]);
      }
      output[r] = spec::DataType(sum);
    }
  }

  void Run() {
    ResetPorts();
    ResetState();
    idle.write(true);
    wait();

    while (1) {
      spec::FeatureVecType features;
      if (features_in.PopNB(features)) {
        idle.write(false);

        spec::QVecType embed;
        MatVecMultiply<spec::kHeadDim, spec::kNumFeatures>(w_embed, features, embed);

        spec::QVecType q_vec;
        spec::KVecType k_vec;
        spec::VVecType v_vec;
        MatVecMultiply<spec::kHeadDim, spec::kHeadDim>(w_q, embed, q_vec);
        MatVecMultiply<spec::kHeadDim, spec::kHeadDim>(w_k, embed, k_vec);
        MatVecMultiply<spec::kHeadDim, spec::kHeadDim>(w_v, embed, v_vec);

        q_out.Push(q_vec);
        k_out.Push(k_vec);
        v_out.Push(v_vec);

        idle.write(true);
      }
      wait();
    }
  }
};

#endif
