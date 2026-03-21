// NetworkAnomalyDetector — Top-level module for packet anomaly detection
//
// Module hierarchy (1-head configuration, replicable to N heads):
//   NetworkAnomalyDetector (top)
//   +-- TriggerController      (FSM — coordinates all modules)
//   +-- EmbeddingProjection    (feature -> QKV, 64 DSPs)
//   +-- CircularWindowBuffer   (Q buffer, URAM-backed, 64 KB)
//   +-- CircularWindowBuffer   (K buffer, URAM-backed, 64 KB)
//   +-- CircularWindowBuffer   (V buffer, URAM-backed, 64 KB)
//   +-- FlashAttnCore          (attention engine, 1024 DSPs)
//   +-- ClassificationHead     (MLP, 64 DSPs)
//
// AXI Register Map:
//   Region 0x1 (Config — Write):
//     0x00: Control      Bit 0=start, Bit 1=stop, Bit 2=force_trigger
//     0x04: trigger_interval   (default 500)
//     0x08: anomaly_threshold  (fixed-point)
//   Region 0x2 (Status — Read):
//     0x00: total_packets
//     0x04: total_triggers
//     0x08: total_alerts
//     0x0C: last_alert         (1 if last score > threshold)
//     0x10: running            (1 if system active)
//
// Resource budget (1 head):
//   DSPs:  1,024 (attention) + 64 (embed) + 64 (MLP) + 16 (exp) = 1,168
//   BRAM:  256 KB (sequence banks) + 28 KB (weights) + 17 KB (MLP) = 301 KB
//   URAM:  192 KB (3 x 64 KB circular buffers)
//   LUTs:  ~17K (attention) + 500 (Tier1) + ~2K (control) = 20K

#ifndef __NETWORKANOMALYDETECTOR__
#define __NETWORKANOMALYDETECTOR__

#include <nvhls_module.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "FlashAttnSpec.h"
#include "AxiSpec.h"
#include "CircularWindowBuffer.h"
#include "EmbeddingProjection.h"
#include "ClassificationHead.h"
#include "TriggerController.h"
#include "FlashAttnKernel.h"

class NetworkAnomalyDetector : public match::Module {
  SC_HAS_PROCESS(NetworkAnomalyDetector);

public:
  Connections::In<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Out<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::In<spec::FeatureVecType> packet_in;
  Connections::Out<bool> interrupt_out;

  TriggerController trigger;
  EmbeddingProjection embed;
  CircularWindowBuffer q_buffer;
  CircularWindowBuffer k_buffer;
  CircularWindowBuffer v_buffer;
  FlashAttnCore attn_core;
  ClassificationHead classifier;

  Connections::Combinational<spec::FeatureVecType> trigger_to_embed;

  Connections::Combinational<spec::QVecType> embed_q_to_buf;
  Connections::Combinational<spec::KVecType> embed_k_to_buf;
  Connections::Combinational<spec::VVecType> embed_v_to_buf;

  Connections::Combinational<bool> freeze_to_q;
  Connections::Combinational<bool> freeze_to_k;
  Connections::Combinational<bool> freeze_to_v;
  Connections::Combinational<spec::IndexType> frozen_len_from_q;

  sc_signal<bool> embed_idle_sig;

  Connections::Combinational<spec::KernelConfig> cfg_to_core;
  Connections::Combinational<bool> start_to_core;
  Connections::Combinational<bool> done_from_core;
  Connections::Combinational<spec::CoreStatus> status_from_core;

  Connections::Combinational<spec::OVecType> attn_row_to_class;
  Connections::Combinational<spec::IndexType> seq_len_to_class;
  Connections::Combinational<spec::ScoreType> score_from_class;

  Connections::Combinational<bool> host_start_chan;
  Connections::Combinational<bool> host_stop_chan;
  Connections::Combinational<bool> force_trigger_chan;
  Connections::Combinational<spec::CoreStatus> status_chan;

  sc_signal<bool> window_write_enable_sig;

  Connections::Combinational<bool> trigger_freeze_cmd;
  Connections::Combinational<spec::IndexType> trigger_frozen_len;

  sc_signal<NVUINT32> reg_total_packets;
  sc_signal<NVUINT32> reg_total_triggers;
  sc_signal<NVUINT32> reg_total_alerts;
  sc_signal<NVUINT1>  reg_last_alert;
  sc_signal<NVUINT1>  reg_running;

  NetworkAnomalyDetector(sc_module_name nm) :
      match::Module(nm),
      rva_in("rva_in"),
      rva_out("rva_out"),
      packet_in("packet_in"),
      interrupt_out("interrupt_out"),
      trigger("trigger"),
      embed("embed"),
      q_buffer("q_buffer"),
      k_buffer("k_buffer"),
      v_buffer("v_buffer"),
      attn_core("attn_core"),
      classifier("classifier"),
      trigger_to_embed("trigger_to_embed"),
      embed_q_to_buf("embed_q_to_buf"),
      embed_k_to_buf("embed_k_to_buf"),
      embed_v_to_buf("embed_v_to_buf"),
      freeze_to_q("freeze_to_q"),
      freeze_to_k("freeze_to_k"),
      freeze_to_v("freeze_to_v"),
      frozen_len_from_q("frozen_len_from_q"),
      cfg_to_core("cfg_to_core"),
      start_to_core("start_to_core"),
      done_from_core("done_from_core"),
      status_from_core("status_from_core"),
      attn_row_to_class("attn_row_to_class"),
      seq_len_to_class("seq_len_to_class"),
      score_from_class("score_from_class"),
      host_start_chan("host_start_chan"),
      host_stop_chan("host_stop_chan"),
      force_trigger_chan("force_trigger_chan"),
      status_chan("status_chan"),
      window_write_enable_sig("window_write_enable_sig"),
      trigger_freeze_cmd("trigger_freeze_cmd"),
      trigger_frozen_len("trigger_frozen_len"),
      reg_total_packets("reg_total_packets"),
      reg_total_triggers("reg_total_triggers"),
      reg_total_alerts("reg_total_alerts"),
      reg_last_alert("reg_last_alert"),
      reg_running("reg_running") {

    trigger.clk(clk);
    trigger.rst(rst);
    trigger.host_start(host_start_chan);
    trigger.host_stop(host_stop_chan);
    trigger.force_trigger(force_trigger_chan);
    trigger.status_out(status_chan);
    trigger.packet_in(packet_in);
    trigger.embed_out(trigger_to_embed);
    trigger.embedding_idle(embed_idle_sig);
    trigger.window_write_enable(window_write_enable_sig);
    trigger.freeze_cmd(trigger_freeze_cmd);
    trigger.frozen_len_in(trigger_frozen_len);
    trigger.attn_cfg_out(cfg_to_core);
    trigger.attn_start(start_to_core);
    trigger.attn_done(done_from_core);
    trigger.class_score_in(score_from_class);

    embed.clk(clk);
    embed.rst(rst);
    embed.features_in(trigger_to_embed);
    embed.q_out(embed_q_to_buf);
    embed.k_out(embed_k_to_buf);
    embed.v_out(embed_v_to_buf);
    embed.idle(embed_idle_sig);

    q_buffer.clk(clk);
    q_buffer.rst(rst);
    q_buffer.write_in(embed_q_to_buf);
    q_buffer.freeze_cmd(freeze_to_q);
    q_buffer.frozen_len_out(frozen_len_from_q);
    q_buffer.write_enable(window_write_enable_sig);

    k_buffer.clk(clk);
    k_buffer.rst(rst);
    k_buffer.write_in(embed_k_to_buf);
    k_buffer.freeze_cmd(freeze_to_k);
    k_buffer.write_enable(window_write_enable_sig);

    v_buffer.clk(clk);
    v_buffer.rst(rst);
    v_buffer.write_in(embed_v_to_buf);
    v_buffer.freeze_cmd(freeze_to_v);
    v_buffer.write_enable(window_write_enable_sig);

    attn_core.clk(clk);
    attn_core.rst(rst);
    attn_core.cfg_in(cfg_to_core);
    attn_core.start(start_to_core);
    attn_core.done(done_from_core);
    attn_core.status_out(status_from_core);

    classifier.clk(clk);
    classifier.rst(rst);
    classifier.row_in(attn_row_to_class);
    classifier.seq_len_in(seq_len_to_class);
    classifier.score_out(score_from_class);

    SC_THREAD(AxiControlThread);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

    SC_THREAD(FreezeDistributor);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  // Fan out single freeze command to all three buffers
  void FreezeDistributor() {
    trigger_freeze_cmd.ResetRead();
    freeze_to_q.ResetWrite();
    freeze_to_k.ResetWrite();
    freeze_to_v.ResetWrite();
    frozen_len_from_q.ResetRead();
    trigger_frozen_len.ResetWrite();
    wait();

    while (1) {
      bool cmd;
      if (trigger_freeze_cmd.PopNB(cmd) && cmd) {
        freeze_to_q.Push(true);
        freeze_to_k.Push(true);
        freeze_to_v.Push(true);

        spec::IndexType len = frozen_len_from_q.Pop();
        trigger_frozen_len.Push(len);
      }
      wait();
    }
  }

  // AXI register interface for host control and status
  void AxiControlThread() {
    rva_in.Reset();
    rva_out.Reset();
    interrupt_out.Reset();
    host_start_chan.ResetWrite();
    host_stop_chan.ResetWrite();
    force_trigger_chan.ResetWrite();
    status_chan.ResetRead();
    reg_total_packets.write(0);
    reg_total_triggers.write(0);
    reg_total_alerts.write(0);
    reg_last_alert.write(0);
    reg_running.write(0);
    wait();

    while (1) {
#pragma hls_pipeline_init_interval 1
      spec::Axi::SubordinateToRVA::Write cmd;
      if (rva_in.PopNB(cmd)) {
        const NVUINT4 region = nvhls::get_slc<4>(cmd.addr, 20);
        const NVUINT8 offset = nvhls::get_slc<8>(cmd.addr, 0);

        if (cmd.rw) {
          if (region == NVUINT4(0x1)) {
            if (offset == NVUINT8(0x00)) {
              NVUINT32 ctrl = nvhls::get_slc<32>(cmd.data, 0);
              if (nvhls::get_slc<1>(ctrl, 0)) {
                host_start_chan.Push(true);
                reg_running.write(1);
              }
              if (nvhls::get_slc<1>(ctrl, 1)) {
                host_stop_chan.Push(true);
                reg_running.write(0);
              }
              if (nvhls::get_slc<1>(ctrl, 2)) {
                force_trigger_chan.Push(true);
              }
            }
          }
        } else {
          spec::Axi::SubordinateToRVA::Read rsp;
          rsp.data = 0;

          if (region == NVUINT4(0x2)) {
            if (offset == NVUINT8(0x00)) {
              rsp.data.set_slc<32>(0, reg_total_packets.read());
            } else if (offset == NVUINT8(0x04)) {
              rsp.data.set_slc<32>(0, reg_total_triggers.read());
            } else if (offset == NVUINT8(0x08)) {
              rsp.data.set_slc<32>(0, reg_total_alerts.read());
            } else if (offset == NVUINT8(0x0C)) {
              NVUINT32 alert32 = NVUINT32(reg_last_alert.read());
              rsp.data.set_slc<32>(0, alert32);
            } else if (offset == NVUINT8(0x10)) {
              NVUINT32 running32 = NVUINT32(reg_running.read());
              rsp.data.set_slc<32>(0, running32);
            }
          }

          rva_out.Push(rsp);
        }
      }

      spec::CoreStatus st;
      if (status_chan.PopNB(st) && st.valid) {
        reg_total_packets.write(st.cycle_count);
        NVUINT32 trig_cnt = reg_total_triggers.read();
        reg_total_triggers.write(trig_cnt + 1);

        if (st.anomaly_alert) {
          NVUINT32 alert_cnt = reg_total_alerts.read();
          reg_total_alerts.write(alert_cnt + 1);
          reg_last_alert.write(1);
          interrupt_out.Push(true);
        } else {
          reg_last_alert.write(0);
        }
      }

      wait();
    }
  }
};

#endif
