// Flash Attention Engine — Row-Parallel PE Architecture
//
// 16 PEs process 16 query rows simultaneously, pipelined over K columns at II=1.
// Each PE has 64 parallel MACs (fully unrolled dot product).
// Tile sizes: Br=Bc=32. Batch loop: BR/NUM_PES = 2 batches per tile-pair.
//
// DSP budget: 1024 DSPs per head (11% of VU47P's 9,024).
// BRAM: tile buffers only (~12 KB working set).
// Cycle estimate: 256 tile-pairs x ~200 cycles = ~51,200 cycles per head.

#ifndef __FLASHATTNKERNEL__
#define __FLASHATTNKERNEL__

#include <nvhls_connections.h>
#include <nvhls_module.h>
#include <systemc.h>

#include "AxiSpec.h"
#include "FlashAttnSpec.h"

namespace flash {

static const spec::ScoreType kScoreNegInf = spec::ScoreType(-64.0);

// Fully unrolled dot product: 64 parallel multiplies + reduction tree
template <int D>
inline spec::ScoreType DotProduct(
    const nvhls::nv_scvector<spec::DataType, D>& q,
    const nvhls::nv_scvector<spec::DataType, D>& k) {
  spec::ScoreType sum = 0;
#pragma hls_unroll yes
  for (int d = 0; d < D; d++) {
    sum += spec::ScoreType(q[d]) * spec::ScoreType(k[d]);
  }
  return sum;
}

// Piecewise-linear exp approximation for online softmax
// 4-segment PWL on [-8, 0], clamped outside that range
// Sufficient for softmax where inputs are shifted by row-max (<= 0)
inline spec::ExpType ExpApprox(const spec::ScoreType& x) {
  spec::ExpType y;
  if (x >= spec::ScoreType(0.0)) {
    y = spec::ExpType(1.0);
  } else if (x >= spec::ScoreType(-1.0)) {
    spec::ScoreType t = x + spec::ScoreType(1.0);
    y = spec::ExpType(0.6321) * spec::ExpType(t) + spec::ExpType(0.3679);
  } else if (x >= spec::ScoreType(-2.0)) {
    spec::ScoreType t = x + spec::ScoreType(2.0);
    y = spec::ExpType(0.2325) * spec::ExpType(t) + spec::ExpType(0.1353);
  } else if (x >= spec::ScoreType(-4.0)) {
    spec::ScoreType t = x + spec::ScoreType(4.0);
    y = spec::ExpType(0.0677) * spec::ExpType(t) + spec::ExpType(0.0183);
  } else if (x >= spec::ScoreType(-8.0)) {
    spec::ScoreType t = x + spec::ScoreType(8.0);
    y = spec::ExpType(0.0183) * spec::ExpType(t) + spec::ExpType(0.000335);
  } else {
    y = spec::ExpType(0.0);
  }
  return y;
}

template <int D>
inline void ScaleAccVector(
    spec::AccType vec[D],
    const spec::ExpType& alpha) {
#pragma hls_unroll yes
  for (int d = 0; d < D; d++) {
    vec[d] *= spec::AccType(alpha);
  }
}

template <int D>
inline void AddWeightedValue(
    spec::AccType vec[D],
    const nvhls::nv_scvector<spec::DataType, D>& value,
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

  // Sequence memory banks (N=512, d=64, 16-bit = 256 KB total)
  spec::QVecType q_mem[spec::kMaxSeqLen];
  spec::KVecType k_mem[spec::kMaxSeqLen];
  spec::VVecType v_mem[spec::kMaxSeqLen];
  spec::OVecType o_mem[spec::kMaxSeqLen];

  // External data source for circular buffer mode.
  // SYNTH_DIRECT_MEMORY: local arrays populated by CopyWindowToLocal().
  // Default: pointer-based access to CircularWindowBuffer arrays.
#ifdef SYNTH_DIRECT_MEMORY
  spec::DataType local_q_bank[spec::kHeadDim][spec::kMaxSeqLen];
  spec::DataType local_k_bank[spec::kHeadDim][spec::kMaxSeqLen];
  spec::DataType local_v_bank[spec::kHeadDim][spec::kMaxSeqLen];
  spec::IndexType read_base;
  bool use_external_source;

  void CopyWindowToLocal(
      spec::DataType src_q_bank[][spec::kMaxSeqLen],
      spec::DataType src_k_bank[][spec::kMaxSeqLen],
      spec::DataType src_v_bank[][spec::kMaxSeqLen],
      spec::IndexType frozen_base, spec::IndexType actual_n) {
    for (int n = 0; n < spec::kMaxSeqLen; n++) {
      if (spec::IndexType(n) < actual_n) {
        spec::IndexType phys = (frozen_base + spec::IndexType(n))
                               & spec::IndexType(spec::kMaxSeqLen - 1);
#pragma hls_unroll yes
        for (int d = 0; d < spec::kHeadDim; d++) {
          local_q_bank[d][n] = src_q_bank[d][phys];
          local_k_bank[d][n] = src_k_bank[d][phys];
          local_v_bank[d][n] = src_v_bank[d][phys];
        }
      }
    }
    read_base = 0;
    use_external_source = true;
  }
#else
  spec::DataType (*ext_q_bank)[spec::kMaxSeqLen];
  spec::DataType (*ext_k_bank)[spec::kMaxSeqLen];
  spec::DataType (*ext_v_bank)[spec::kMaxSeqLen];
  spec::IndexType read_base;
  bool use_external_source;
#endif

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

  void ResetPorts() {
    cfg_in.Reset();
    start.Reset();
    done.Reset();
    status_out.Reset();
  }

  void ResetState() {
    cfg_reg.Reset();
    mem_initialized = false;
#ifndef SYNTH_DIRECT_MEMORY
    ext_q_bank = 0;
    ext_k_bank = 0;
    ext_v_bank = 0;
#endif
    read_base = 0;
    use_external_source = false;
  }

#ifndef SYNTH_DIRECT_MEMORY
  // Configure external data source (circular buffer mode)
  void SetExternalSource(
      spec::DataType (*q_bank)[spec::kMaxSeqLen],
      spec::DataType (*k_bank)[spec::kMaxSeqLen],
      spec::DataType (*v_bank)[spec::kMaxSeqLen],
      spec::IndexType base) {
    ext_q_bank = q_bank;
    ext_k_bank = k_bank;
    ext_v_bank = v_bank;
    read_base = base;
    use_external_source = true;
  }
#endif

  // Initialize deterministic tensor banks for testbench verification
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

  // Circular address: (read_base + idx) mod kMaxSeqLen via bitmask
  inline spec::IndexType CircularAddr(const spec::IndexType logical_idx) {
    return (read_base + logical_idx) & spec::IndexType(spec::kMaxSeqLen - 1);
  }

  // Read one vector from external transposed banks
  inline void ReadExtVector(
      spec::DataType (*bank)[spec::kMaxSeqLen],
      const spec::IndexType phys_addr,
      spec::QVecType& out) {
#pragma hls_unroll yes
    for (int d = 0; d < spec::kHeadDim; d++) {
      out[d] = bank[d][phys_addr];
    }
  }

  template <int Rows>
  void LoadQTile(
      const spec::IndexType q_base,
      const int valid_rows,
      spec::QVecType q_tile[Rows]) {
#pragma hls_pipeline_init_interval 1
    for (int r = 0; r < Rows; r++) {
      if (r < valid_rows) {
        if (use_external_source) {
#ifdef SYNTH_DIRECT_MEMORY
          ReadExtVector(local_q_bank, q_base + spec::IndexType(r), q_tile[r]);
#else
          spec::IndexType phys = CircularAddr(q_base + spec::IndexType(r));
          ReadExtVector(ext_q_bank, phys, q_tile[r]);
#endif
        } else {
          q_tile[r] = q_mem[q_base + r];
        }
      }
    }
  }

  template <int Cols>
  void LoadKVTile(
      const spec::IndexType k_base,
      const int valid_cols,
      spec::KVecType k_tile[Cols],
      spec::VVecType v_tile[Cols]) {
#pragma hls_pipeline_init_interval 1
    for (int c = 0; c < Cols; c++) {
      if (c < valid_cols) {
        if (use_external_source) {
#ifdef SYNTH_DIRECT_MEMORY
          ReadExtVector(local_k_bank, k_base + spec::IndexType(c), k_tile[c]);
          ReadExtVector(local_v_bank, k_base + spec::IndexType(c), v_tile[c]);
#else
          spec::IndexType phys = CircularAddr(k_base + spec::IndexType(c));
          ReadExtVector(ext_k_bank, phys, k_tile[c]);
          ReadExtVector(ext_v_bank, phys, v_tile[c]);
#endif
        } else {
          k_tile[c] = k_mem[k_base + c];
          v_tile[c] = v_mem[k_base + c];
        }
      }
    }
  }

  template <int Rows>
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
    }
  }

  // Row-Parallel PE score computation and online softmax update.
  // NUM_PES x kHeadDim = 16 x 64 = 1,024 DSPs.
  template <int Rows, int Cols>
  void ProcessScoreBlock(
      const int valid_rows,
      const int valid_cols,
      const spec::QVecType q_tile[Rows],
      const spec::KVecType k_tile[Cols],
      const spec::VVecType v_tile[Cols],
      spec::ScoreType row_max[Rows],
      spec::ExpType row_sum[Rows],
      spec::AccType row_out[Rows][spec::kHeadDim]) {

    for (int batch_start = 0; batch_start < Rows; batch_start += spec::kNumPEs) {

      // Stage 1: Score computation (row-parallel, pipelined over columns)
      spec::ScoreType score_buf[spec::kNumPEs][Cols];
#pragma hls_array_partition variable=score_buf type=complete dim=0

#pragma hls_pipeline_init_interval 1
      for (int c = 0; c < Cols; c++) {
#pragma hls_unroll yes
        for (int pe = 0; pe < spec::kNumPEs; pe++) {
          const int r = batch_start + pe;
          if (r < valid_rows && c < valid_cols) {
            score_buf[pe][c] = flash::DotProduct<spec::kHeadDim>(q_tile[r], k_tile[c]);
          } else {
            score_buf[pe][c] = flash::kScoreNegInf;
          }
        }
      }

      // Stage 2: Row max + exponentials
      spec::ScoreType row_max_new[spec::kNumPEs];
      spec::ExpType score_exp[spec::kNumPEs][Cols];
#pragma hls_array_partition variable=row_max_new type=complete
#pragma hls_array_partition variable=score_exp type=complete dim=0

#pragma hls_unroll yes
      for (int pe = 0; pe < spec::kNumPEs; pe++) {
        const int r = batch_start + pe;
        if (r >= valid_rows) {
          row_max_new[pe] = flash::kScoreNegInf;
          continue;
        }

        spec::ScoreType block_max = flash::kScoreNegInf;
#pragma hls_unroll yes
        for (int c = 0; c < Cols; c++) {
          if (c < valid_cols && score_buf[pe][c] > block_max) {
            block_max = score_buf[pe][c];
          }
        }
        row_max_new[pe] = block_max;

#pragma hls_unroll yes
        for (int c = 0; c < Cols; c++) {
          if (c < valid_cols) {
            score_exp[pe][c] = flash::ExpApprox(score_buf[pe][c] - block_max);
          } else {
            score_exp[pe][c] = 0;
          }
        }
      }

      // Stage 3: Online softmax update with previous state
#pragma hls_unroll yes
      for (int pe = 0; pe < spec::kNumPEs; pe++) {
        const int r = batch_start + pe;
        if (r >= valid_rows) {
          continue;
        }

        const spec::ScoreType m_old = row_max[r];
        const spec::ScoreType m_new = row_max_new[pe];
        const spec::ExpType alpha = flash::ExpApprox(m_old - m_new);
        spec::ExpType l_new = row_sum[r] * alpha;

        flash::ScaleAccVector<spec::kHeadDim>(row_out[r], alpha);

#pragma hls_unroll yes
        for (int c = 0; c < Cols; c++) {
          if (c < valid_cols) {
            l_new += score_exp[pe][c];
            flash::AddWeightedValue<spec::kHeadDim>(row_out[r], v_tile[c], score_exp[pe][c]);
          }
        }

        row_max[r] = m_new;
        row_sum[r] = l_new;
      }
    }
  }

  template <int Rows>
  void FinalizeRows(
      const spec::IndexType q_base,
      const int valid_rows,
      const spec::AccType row_out[Rows][spec::kHeadDim],
      const spec::ExpType row_sum[Rows],
      spec::CoreStatus& status) {
#pragma hls_pipeline_init_interval 1
    for (int r = 0; r < Rows; r++) {
      if (r >= valid_rows) {
        continue;
      }

      spec::ExpType inv_sum = spec::ExpType(0);
      if (row_sum[r] > spec::ExpType(0)) {
        inv_sum = spec::ExpType(spec::ExpType(1.0) / row_sum[r]);
      }

#pragma hls_unroll yes
      for (int d = 0; d < spec::kHeadDim; d++) {
        const spec::DataType out_v = spec::DataType(row_out[r][d] * spec::AccType(inv_sum));
        o_mem[q_base + r][d] = out_v;
      }

      spec::AccType tmp = spec::AccType(o_mem[q_base + r][0]) * spec::AccType(64);
      int contrib = tmp.to_int();
      if (contrib < 0) {
        contrib = -contrib;
      }
      status.checksum = status.checksum + NVUINT32(contrib);
    }
  }

  // Fused forward attention kernel with cycle counting
  void RunForwardKernel(const spec::IndexType seq_len, spec::CoreStatus& status) {
    const spec::IndexType n = spec::clamp_seq_len(seq_len);

    status.valid = 0;
    status.checksum = 0;
    status.cycle_count = 0;

    NVUINT32 tile_count = 0;
    for (spec::IndexType q_base = 0; q_base < n; q_base += spec::kTileQ) {
      const int valid_rows = ((q_base + spec::kTileQ) <= n) ? spec::kTileQ : int(n - q_base);

      spec::QVecType q_tile[spec::kTileQ];
      spec::ScoreType row_max[spec::kTileQ];
      spec::ExpType row_sum[spec::kTileQ];
      spec::AccType row_out[spec::kTileQ][spec::kHeadDim];

#pragma hls_array_partition variable=q_tile type=cyclic factor=64 dim=2
#pragma hls_array_partition variable=row_max type=complete
#pragma hls_array_partition variable=row_sum type=complete
#pragma hls_array_partition variable=row_out type=cyclic factor=64 dim=2

      LoadQTile<spec::kTileQ>(q_base, valid_rows, q_tile);
      ResetRowState<spec::kTileQ>(valid_rows, row_max, row_sum, row_out);

      // Double-buffered K/V tiles
      spec::KVecType k_tile_curr[spec::kTileK];
      spec::VVecType v_tile_curr[spec::kTileK];
      spec::KVecType k_tile_next[spec::kTileK];
      spec::VVecType v_tile_next[spec::kTileK];

#pragma hls_array_partition variable=k_tile_curr type=cyclic factor=64 dim=2
#pragma hls_array_partition variable=v_tile_curr type=cyclic factor=64 dim=2
#pragma hls_array_partition variable=k_tile_next type=cyclic factor=64 dim=2
#pragma hls_array_partition variable=v_tile_next type=cyclic factor=64 dim=2

      int curr_valid_cols = 0;
      spec::IndexType k_base = 0;

      if (k_base < n) {
        curr_valid_cols = ((k_base + spec::kTileK) <= n) ? spec::kTileK : int(n - k_base);
        LoadKVTile<spec::kTileK>(k_base, curr_valid_cols, k_tile_curr, v_tile_curr);
        k_base += spec::kTileK;
      }

      while (k_base < n || curr_valid_cols > 0) {
        int next_valid_cols = 0;
        if (k_base < n) {
          next_valid_cols = ((k_base + spec::kTileK) <= n) ? spec::kTileK : int(n - k_base);
          LoadKVTile<spec::kTileK>(k_base, next_valid_cols, k_tile_next, v_tile_next);
          k_base += spec::kTileK;
        }

        ProcessScoreBlock<spec::kTileQ, spec::kTileK>(
            valid_rows,
            curr_valid_cols,
            q_tile,
            k_tile_curr,
            v_tile_curr,
            row_max,
            row_sum,
            row_out);

        tile_count++;

        if (k_base < n || next_valid_cols > 0) {
#pragma hls_pipeline_init_interval 1
          for (int i = 0; i < spec::kTileK; i++) {
            k_tile_curr[i] = k_tile_next[i];
            v_tile_curr[i] = v_tile_next[i];
          }
          curr_valid_cols = next_valid_cols;
        } else {
          curr_valid_cols = 0;
        }
      }

      FinalizeRows<spec::kTileQ>(q_base, valid_rows, row_out, row_sum, status);
    }

    status.cycle_count = tile_count;
    status.valid = 1;
  }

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
  sc_signal<NVUINT32> cycle_count_reg;
  sc_signal<NVUINT1> anomaly_alert_reg;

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
      cycle_count_reg("cycle_count_reg"),
      anomaly_alert_reg("anomaly_alert_reg"),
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

  void ResetState() {
    cfg_shadow.Reset();
    cfg_seq_len_reg.write(0);
    checksum_reg.write(0);
    cycle_count_reg.write(0);
    anomaly_alert_reg.write(0);
  }

  void HandleAxiWrite(const spec::Axi::SubordinateToRVA::Write& cmd) {
    const NVUINT4 region = nvhls::get_slc<4>(cmd.addr, 20);
    if (region == NVUINT4(0x1)) {
      cfg_shadow.is_valid = 1;
      cfg_shadow.seq_len = spec::clamp_seq_len(nvhls::get_slc<16>(cmd.data, 0));
      cfg_seq_len_reg.write(NVUINT32(cfg_shadow.seq_len));
      cfg_to_core.Push(cfg_shadow);
    }
  }

  void HandleAxiRead(const spec::Axi::SubordinateToRVA::Write& cmd) {
    spec::Axi::SubordinateToRVA::Read rsp;
    rsp.data = 0;

    const NVUINT4 region = nvhls::get_slc<4>(cmd.addr, 20);
    const NVUINT8 offset = nvhls::get_slc<8>(cmd.addr, 0);
    if (region == NVUINT4(0x1)) {
      rsp.data.set_slc<32>(0, cfg_seq_len_reg.read());
    } else if (region == NVUINT4(0x2)) {
      if (offset == NVUINT8(0x00)) {
        rsp.data.set_slc<32>(0, checksum_reg.read());
      } else if (offset == NVUINT8(0x04)) {
        rsp.data.set_slc<32>(0, cycle_count_reg.read());
      } else if (offset == NVUINT8(0x08)) {
        NVUINT32 alert32 = NVUINT32(anomaly_alert_reg.read());
        rsp.data.set_slc<32>(0, alert32);
      } else {
        rsp.data.set_slc<32>(0, NVUINT32(0));
      }
    } else {
      rsp.data.set_slc<32>(0, NVUINT32(0xDEADBEEF));
    }

    rva_out.Push(rsp);
  }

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
        cycle_count_reg.write(status.cycle_count);
        anomaly_alert_reg.write(status.anomaly_alert);
      }

      wait();
    }
  }
};

#endif
