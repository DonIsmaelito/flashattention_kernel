// Origin: adapted from Lab 3 GBModule structure (module shell + Connections routing style).
#ifndef __FLASHATTNKERNEL__
#define __FLASHATTNKERNEL__

#include <ac_math/ac_exp_pwl.h>
#include <nvhls_connections.h>
#include <nvhls_module.h>
#include <systemc.h>

#include "AxiSpec.h"
#include "FlashAttnSpec.h"

namespace flash {

static const spec::ScoreType kScoreNegInf = spec::ScoreType(-64.0);

template <int D>
// Compute vector dot product for score
inline spec::ScoreType DotProduct(
    const nvhls::nvhls_vector<spec::DataType, D>& q,
    const nvhls::nvhls_vector<spec::DataType, D>& k) {
  spec::ScoreType sum = 0;
#pragma hls_unroll yes
  for (int d = 0; d < D; d++) {
    sum += spec::ScoreType(q[d]) * spec::ScoreType(k[d]);
  }
  return sum;
}

// Approximate exponential for online softmax
inline spec::ExpType ExpApprox(const spec::ScoreType& x) {
  spec::ExpType y;
  ac_math::ac_exp_pwl(x, y);
  return y;
}

template <int D>
// Scale accumulator vector by alpha
inline void ScaleAccVector(
    spec::AccType vec[D],
    const spec::ExpType& alpha) {
#pragma hls_unroll yes
  for (int d = 0; d < D; d++) {
    vec[d] *= spec::AccType(alpha);
  }
}

template <int D>
// Accumulate weighted value into output
inline void AddWeightedValue(
    spec::AccType vec[D],
    const nvhls::nvhls_vector<spec::DataType, D>& value,
    const spec::ExpType& weight) {
#pragma hls_unroll yes
  for (int d = 0; d < D; d++) {
    vec[d] += spec::AccType(weight) * spec::AccType(value[d]);
  }
}

} // namespace flash

class FlashAttnCore : public match::Module {
  SC_HAS_PROCESS(FlashAttnCore);

public:
  Connections::In<spec::KernelConfig> cfg_in;
  Connections::In<bool> start;
  Connections::Out<bool> done;
  Connections::Out<spec::CoreStatus> status_out;

  spec::QVecType q_mem[spec::kMaxSeqLen];
  spec::KVecType k_mem[spec::kMaxSeqLen];
  spec::VVecType v_mem[spec::kMaxSeqLen];
  spec::OVecType o_mem[spec::kMaxSeqLen];

  spec::KernelConfig cfg_reg;
  bool mem_initialized;

  FlashAttnCore(sc_module_name nm) :
      match::Module(nm),
      cfg_in("cfg_in"),
      start("start"),
      done("done"),
      status_out("status_out") {
    SC_THREAD(CoreRun);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  // Reset all core channel interfaces
  void ResetPorts() {
    cfg_in.Reset();
    start.Reset();
    done.Reset();
    status_out.Reset();
  }

  // Reset core runtime state fields
  void ResetState() {
    cfg_reg.Reset();
    mem_initialized = false;
  }

  // Initialize deterministic internal tensor banks
  void InitExampleTensorBank() {
    if (mem_initialized) {
      return;
    }

    for (int i = 0; i < spec::kMaxSeqLen; i++) {
#pragma hls_pipeline_init_interval 1
      for (int d = 0; d < spec::kHeadDim; d++) {
        const spec::DataType qv = spec::DataType(((i + d) % 29) * 0.03125);
        const spec::DataType kv = spec::DataType(((3 * i + d + 7) % 31) * 0.03125);
        const spec::DataType vv = spec::DataType(((5 * i + 2 * d + 11) % 37) * 0.015625);
        q_mem[i][d] = qv;
        k_mem[i][d] = kv;
        v_mem[i][d] = vv;
        o_mem[i][d] = 0;
      }
    }
    mem_initialized = true;
  }

  template <int Rows>
  // Load one query tile onchip
  void LoadQTile(
      const spec::IndexType q_base,
      const int valid_rows,
      spec::QVecType q_tile[Rows]) {
#pragma hls_unroll yes
    for (int r = 0; r < Rows; r++) {
      if (r < valid_rows) {
        q_tile[r] = q_mem[q_base + r];
      }
    }
  }

  template <int Cols>
  // Load key value tile onchip
  void LoadKVTile(
      const spec::IndexType k_base,
      const int valid_cols,
      spec::KVecType k_tile[Cols],
      spec::VVecType v_tile[Cols]) {
#pragma hls_unroll yes
    for (int c = 0; c < Cols; c++) {
      if (c < valid_cols) {
        k_tile[c] = k_mem[k_base + c];
        v_tile[c] = v_mem[k_base + c];
      }
    }
  }

  template <int Rows>
  // Reset running online softmax state
  void ResetRowState(
      const int valid_rows,
      spec::ScoreType row_max[Rows],
      spec::ExpType row_sum[Rows],
      spec::AccType row_out[Rows][spec::kHeadDim]) {
#pragma hls_unroll yes
    for (int r = 0; r < Rows; r++) {
      row_max[r] = flash::kScoreNegInf;
      row_sum[r] = 0;
#pragma hls_unroll yes
      for (int d = 0; d < spec::kHeadDim; d++) {
        row_out[r][d] = 0;
      }
      if (r >= valid_rows) {
        row_max[r] = flash::kScoreNegInf;
      }
    }
  }

  template <int Rows, int Cols>
  // Process one score block update
  void ProcessScoreBlock(
      const int valid_rows,
      const int valid_cols,
      const spec::QVecType q_tile[Rows],
      const spec::KVecType k_tile[Cols],
      const spec::VVecType v_tile[Cols],
      spec::ScoreType row_max[Rows],
      spec::ExpType row_sum[Rows],
      spec::AccType row_out[Rows][spec::kHeadDim]) {
    spec::ScoreType score_buf[Rows][Cols];

#pragma hls_unroll yes
    for (int r = 0; r < Rows; r++) {
#pragma hls_unroll yes
      for (int c = 0; c < Cols; c++) {
        if (r < valid_rows && c < valid_cols) {
          score_buf[r][c] = flash::DotProduct<spec::kHeadDim>(q_tile[r], k_tile[c]);
        } else {
          score_buf[r][c] = flash::kScoreNegInf;
        }
      }
    }

#pragma hls_unroll yes
    for (int r = 0; r < Rows; r++) {
      if (r >= valid_rows) {
        continue;
      }

      spec::ScoreType block_max = row_max[r];
#pragma hls_unroll yes
      for (int c = 0; c < Cols; c++) {
        if (c < valid_cols && score_buf[r][c] > block_max) {
          block_max = score_buf[r][c];
        }
      }

      const spec::ScoreType m_new = block_max;
      const spec::ExpType alpha = flash::ExpApprox(row_max[r] - m_new);
      spec::ExpType l_new = row_sum[r] * alpha;

      flash::ScaleAccVector<spec::kHeadDim>(row_out[r], alpha);

#pragma hls_unroll yes
      for (int c = 0; c < Cols; c++) {
        if (c >= valid_cols) {
          continue;
        }
        const spec::ExpType w = flash::ExpApprox(score_buf[r][c] - m_new);
        l_new += w;
        flash::AddWeightedValue<spec::kHeadDim>(row_out[r], v_tile[c], w);
      }

      row_max[r] = m_new;
      row_sum[r] = l_new;
    }
  }

  template <int Rows>
  // Finalize normalized outputs and checksum
  void FinalizeRows(
      const spec::IndexType q_base,
      const int valid_rows,
      const spec::AccType row_out[Rows][spec::kHeadDim],
      const spec::ExpType row_sum[Rows],
      spec::CoreStatus& status) {
#pragma hls_unroll yes
    for (int r = 0; r < Rows; r++) {
      if (r >= valid_rows) {
        continue;
      }

      const spec::ExpType inv_sum =
          (row_sum[r] > spec::ExpType(0)) ? (spec::ExpType(1.0) / row_sum[r]) : spec::ExpType(0);

#pragma hls_unroll yes
      for (int d = 0; d < spec::kHeadDim; d++) {
        const spec::DataType out_v = spec::DataType(row_out[r][d] * spec::AccType(inv_sum));
        o_mem[q_base + r][d] = out_v;
      }

      // Lightweight checksum to allow testbench-level functional smoke checks.
      int contrib = (int)(o_mem[q_base + r][0] * spec::DataType(64));
      if (contrib < 0) {
        contrib = -contrib;
      }
      status.checksum = status.checksum + NVUINT32(contrib);
    }
  }

  // Run fused forward attention kernel
  void RunForwardKernel(const spec::IndexType seq_len, spec::CoreStatus& status) {
    const spec::IndexType n = spec::clamp_seq_len(seq_len);

    status.valid = 0;
    status.checksum = 0;

    for (spec::IndexType q_base = 0; q_base < n; q_base += spec::kTileQ) {
      const int valid_rows = ((q_base + spec::kTileQ) <= n) ? spec::kTileQ : int(n - q_base);
      spec::QVecType q_tile[spec::kTileQ];
      spec::ScoreType row_max[spec::kTileQ];
      spec::ExpType row_sum[spec::kTileQ];
      spec::AccType row_out[spec::kTileQ][spec::kHeadDim];

      LoadQTile<spec::kTileQ>(q_base, valid_rows, q_tile);
      ResetRowState<spec::kTileQ>(valid_rows, row_max, row_sum, row_out);

      for (spec::IndexType k_base = 0; k_base < n; k_base += spec::kTileK) {
        const int valid_cols = ((k_base + spec::kTileK) <= n) ? spec::kTileK : int(n - k_base);
        spec::KVecType k_tile[spec::kTileK];
        spec::VVecType v_tile[spec::kTileK];

        LoadKVTile<spec::kTileK>(k_base, valid_cols, k_tile, v_tile);
        ProcessScoreBlock<spec::kTileQ, spec::kTileK>(
            valid_rows,
            valid_cols,
            q_tile,
            k_tile,
            v_tile,
            row_max,
            row_sum,
            row_out);
      }

      FinalizeRows<spec::kTileQ>(q_base, valid_rows, row_out, row_sum, status);
    }

    status.valid = 1;
  }

  // Execute core control compute loop
  void CoreRun() {
    ResetPorts();
    ResetState();
    wait();

    while (1) {
#pragma hls_pipeline_init_interval 1
      InitExampleTensorBank();

      spec::KernelConfig cfg_new;
      if (cfg_in.PopNB(cfg_new)) {
        cfg_reg = cfg_new;
      }

      bool launch = false;
      bool start_reg;
      if (start.PopNB(start_reg)) {
        launch = (start_reg && cfg_reg.is_valid);
      }

      if (launch) {
        spec::CoreStatus status;
        status.Reset();
        RunForwardKernel(cfg_reg.seq_len, status);
        done.Push(1);
        status_out.Push(status);
      }

      wait();
    }
  }
};

class FlashAttnKernel : public match::Module {
  SC_HAS_PROCESS(FlashAttnKernel);

public:
  Connections::In<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Out<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::In<bool> start;
  Connections::Out<bool> done;

  Connections::Combinational<spec::KernelConfig> cfg_to_core;
  Connections::Combinational<bool> start_to_core;
  Connections::Combinational<bool> done_from_core;
  Connections::Combinational<spec::CoreStatus> status_from_core;

  sc_signal<NVUINT32> cfg_seq_len_reg;
  sc_signal<NVUINT32> checksum_reg;

  FlashAttnCore core;
  spec::KernelConfig cfg_shadow;

  FlashAttnKernel(sc_module_name nm) :
      match::Module(nm),
      rva_in("rva_in"),
      rva_out("rva_out"),
      start("start"),
      done("done"),
      cfg_to_core("cfg_to_core"),
      start_to_core("start_to_core"),
      done_from_core("done_from_core"),
      status_from_core("status_from_core"),
      cfg_seq_len_reg("cfg_seq_len_reg"),
      checksum_reg("checksum_reg"),
      core("core") {
    core.clk(clk);
    core.rst(rst);
    core.cfg_in(cfg_to_core);
    core.start(start_to_core);
    core.done(done_from_core);
    core.status_out(status_from_core);

    SC_THREAD(ControlRun);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  // Reset top level channel interfaces
  void ResetPorts() {
    rva_in.Reset();
    rva_out.Reset();
    start.Reset();
    done.Reset();

    cfg_to_core.ResetWrite();
    start_to_core.ResetWrite();
    done_from_core.ResetRead();
    status_from_core.ResetRead();
  }

  // Reset top level register state
  void ResetState() {
    cfg_shadow.Reset();
    cfg_seq_len_reg.write(0);
    checksum_reg.write(0);
  }

  // Handle host configuration write request
  void HandleAxiWrite(const spec::Axi::SubordinateToRVA::Write& cmd) {
    const NVUINT4 region = nvhls::get_slc<4>(cmd.addr, 20);
    if (region == NVUINT4(0x1)) {
      cfg_shadow.is_valid = 1;
      cfg_shadow.seq_len = spec::clamp_seq_len(nvhls::get_slc<16>(cmd.data, 0));
      cfg_seq_len_reg.write(NVUINT32(cfg_shadow.seq_len));
      cfg_to_core.Push(cfg_shadow);
    }
  }

  // Handle host status read request
  void HandleAxiRead(const spec::Axi::SubordinateToRVA::Write& cmd) {
    spec::Axi::SubordinateToRVA::Read rsp;
    rsp.data = 0;

    const NVUINT4 region = nvhls::get_slc<4>(cmd.addr, 20);
    if (region == NVUINT4(0x1)) {
      rsp.data.set_slc<32>(0, cfg_seq_len_reg.read());
    } else if (region == NVUINT4(0x2)) {
      rsp.data.set_slc<32>(0, checksum_reg.read());
    } else {
      rsp.data.set_slc<32>(0, NVUINT32(0xDEADBEEF));
    }

    rva_out.Push(rsp);
  }

  // Run top level control loop
  void ControlRun() {
    ResetPorts();
    ResetState();
    wait();

    while (1) {
#pragma hls_pipeline_init_interval 1
      spec::Axi::SubordinateToRVA::Write cmd;
      if (rva_in.PopNB(cmd)) {
        if (cmd.rw) {
          HandleAxiWrite(cmd);
        } else {
          HandleAxiRead(cmd);
        }
      }

      bool start_reg;
      if (start.PopNB(start_reg) && start_reg && cfg_shadow.is_valid) {
        start_to_core.Push(1);
      }

      bool done_reg;
      if (done_from_core.PopNB(done_reg)) {
        done.Push(done_reg);
      }

      spec::CoreStatus status;
      if (status_from_core.PopNB(status) && status.valid) {
        checksum_reg.write(status.checksum);
      }

      wait();
    }
  }
};

#endif
