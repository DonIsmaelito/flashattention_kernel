// CircularWindowBuffer — Sliding window storage for Q/K/V embeddings
//
// Stores up to N=512 vectors of dimension D=64 in a circular buffer.
// Transposed layout: D separate arrays of depth N, each mappable to one
// URAM column. Total: 64 KB per buffer.
//
// Write path: one new vector per packet (append).
// Read path: random-access row reads relative to a frozen snapshot pointer.
// Writes are gated by write_enable to prevent corruption during attention.

#ifndef __CIRCULARWINDOWBUFFER__
#define __CIRCULARWINDOWBUFFER__

#include <nvhls_module.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "FlashAttnSpec.h"

class CircularWindowBuffer : public match::Module {
  SC_HAS_PROCESS(CircularWindowBuffer);

public:
  Connections::In<spec::QVecType> write_in;
  Connections::In<spec::IndexType> read_idx_in;
  Connections::Out<spec::QVecType> read_data_out;
  Connections::In<bool> freeze_cmd;
  Connections::Out<spec::IndexType> frozen_len_out;
  sc_in<bool> write_enable;

  spec::DataType data_bank[spec::kHeadDim][spec::kMaxSeqLen];

  spec::IndexType write_ptr;
  spec::IndexType count;
  spec::IndexType frozen_base;
  spec::IndexType frozen_count;

  CircularWindowBuffer(sc_module_name nm) :
      match::Module(nm),
      write_in("write_in"),
      read_idx_in("read_idx_in"),
      read_data_out("read_data_out"),
      freeze_cmd("freeze_cmd"),
      frozen_len_out("frozen_len_out"),
      write_enable("write_enable") {
    SC_THREAD(Run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void ResetPorts() {
    write_in.Reset();
    read_idx_in.Reset();
    read_data_out.Reset();
    freeze_cmd.Reset();
    frozen_len_out.Reset();
  }

  void ResetState() {
    write_ptr = 0;
    count = 0;
    frozen_base = 0;
    frozen_count = 0;
  }

  void AppendVector(const spec::QVecType& vec) {
#pragma hls_unroll yes
    for (int d = 0; d < spec::kHeadDim; d++) {
      data_bank[d][write_ptr] = vec[d];
    }

    if (write_ptr == spec::IndexType(spec::kMaxSeqLen - 1)) {
      write_ptr = 0;
    } else {
      write_ptr = write_ptr + 1;
    }

    if (count < spec::IndexType(spec::kMaxSeqLen)) {
      count = count + 1;
    }
  }

  // Read by logical index relative to frozen snapshot
  spec::QVecType ReadRow(const spec::IndexType& logical_idx) {
    spec::QVecType result;

    spec::IndexType phys;
    spec::IndexType offset = frozen_base + logical_idx;
    if (offset >= spec::IndexType(spec::kMaxSeqLen)) {
      phys = offset - spec::IndexType(spec::kMaxSeqLen);
    } else {
      phys = offset;
    }

#pragma hls_unroll yes
    for (int d = 0; d < spec::kHeadDim; d++) {
      result[d] = data_bank[d][phys];
    }

    return result;
  }

  void Run() {
    ResetPorts();
    ResetState();
    wait();

    while (1) {
#pragma hls_pipeline_init_interval 1

      spec::QVecType write_vec;
      if (write_enable.read() && write_in.PopNB(write_vec)) {
        AppendVector(write_vec);
      }

      bool freeze;
      if (freeze_cmd.PopNB(freeze) && freeze) {
        if (count >= spec::IndexType(spec::kMaxSeqLen)) {
          frozen_base = write_ptr;
          frozen_count = spec::IndexType(spec::kMaxSeqLen);
        } else {
          frozen_base = 0;
          frozen_count = count;
        }
        frozen_len_out.Push(frozen_count);
      }

      spec::IndexType read_idx;
      if (read_idx_in.PopNB(read_idx)) {
        spec::QVecType row = ReadRow(read_idx);
        read_data_out.Push(row);
      }

      wait();
    }
  }
};

#endif
