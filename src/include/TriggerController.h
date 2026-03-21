// TriggerController — FSM for continuous packet ingestion with
// periodic and alert-driven attention triggers.
//
// States:
//   IDLE        — Waiting for host "start" command
//   ARMED       — Counting packets, screening each one
//   DRAIN_FIFO  — Draining embedding FIFO before freezing window
//   COMPUTING   — Attention engine running on frozen window
//   CLASSIFYING — Classification head computing anomaly score
//   SCORE_READY — Score available, threshold check done

#ifndef __TRIGGERCONTROLLER__
#define __TRIGGERCONTROLLER__

#include <nvhls_module.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "FlashAttnSpec.h"
#include "Tier1Screening.h"

class TriggerController : public match::Module {
  SC_HAS_PROCESS(TriggerController);

public:
  Connections::In<bool> host_start;
  Connections::In<bool> host_stop;
  Connections::In<bool> force_trigger;
  Connections::Out<spec::CoreStatus> status_out;

  Connections::In<spec::FeatureVecType> packet_in;
  Connections::Out<spec::FeatureVecType> embed_out;

  sc_in<bool> embedding_idle;

  Connections::Out<bool> freeze_cmd;
  Connections::In<spec::IndexType> frozen_len_in;

  Connections::Out<spec::KernelConfig> attn_cfg_out;
  Connections::Out<bool> attn_start;
  Connections::In<bool> attn_done;

  Connections::In<spec::ScoreType> class_score_in;

  // LOW during COMPUTING/CLASSIFYING to prevent buffer corruption
  sc_out<bool> window_write_enable;

  spec::DataType anomaly_threshold;
  NVUINT32 trigger_interval;

  enum State { IDLE, ARMED, DRAIN_FIFO, COMPUTING, CLASSIFYING, SCORE_READY };
  State state;
  NVUINT32 packet_count;
  NVUINT32 total_packets;
  NVUINT32 total_triggers;
  NVUINT32 total_alerts;
  NVUINT1 last_anomaly_alert;
  spec::ScoreType last_score;

  TriggerController(sc_module_name nm) :
      match::Module(nm),
      host_start("host_start"),
      host_stop("host_stop"),
      force_trigger("force_trigger"),
      status_out("status_out"),
      packet_in("packet_in"),
      embed_out("embed_out"),
      embedding_idle("embedding_idle"),
      freeze_cmd("freeze_cmd"),
      frozen_len_in("frozen_len_in"),
      attn_cfg_out("attn_cfg_out"),
      attn_start("attn_start"),
      attn_done("attn_done"),
      class_score_in("class_score_in"),
      window_write_enable("window_write_enable") {
    SC_THREAD(Run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void ResetPorts() {
    host_start.Reset();
    host_stop.Reset();
    force_trigger.Reset();
    status_out.Reset();
    packet_in.Reset();
    embed_out.Reset();
    freeze_cmd.Reset();
    frozen_len_in.Reset();
    attn_cfg_out.Reset();
    attn_start.Reset();
    attn_done.Reset();
    class_score_in.Reset();
  }

  void ResetState() {
    state = IDLE;
    packet_count = 0;
    total_packets = 0;
    total_triggers = 0;
    total_alerts = 0;
    last_anomaly_alert = 0;
    last_score = 0;
    anomaly_threshold = spec::DataType(0.5);
    trigger_interval = NVUINT32(spec::kTriggerInterval);
  }

  void Run() {
    ResetPorts();
    ResetState();
    window_write_enable.write(true);
    wait();

    while (1) {
      window_write_enable.write(state != COMPUTING && state != CLASSIFYING);

      switch (state) {

      case IDLE: {
        bool start_cmd;
        if (host_start.PopNB(start_cmd) && start_cmd) {
          state = ARMED;
          packet_count = 0;
        }
        break;
      }

      case ARMED: {
        bool stop_cmd;
        if (host_stop.PopNB(stop_cmd) && stop_cmd) {
          state = IDLE;
          break;
        }

        bool force;
        if (force_trigger.PopNB(force) && force) {
          state = DRAIN_FIFO;
          break;
        }

        spec::FeatureVecType features;
        if (packet_in.PopNB(features)) {
          embed_out.Push(features);
          packet_count++;
          total_packets++;

          tier1::Tier1Result screen = tier1::ScreenPacket(features);

          bool should_trigger = false;

          if (packet_count >= trigger_interval) {
            should_trigger = true;
          }

          if (screen.suspicious) {
            should_trigger = true;
          }

          if (should_trigger) {
            state = DRAIN_FIFO;
          }
        }
        break;
      }

      case DRAIN_FIFO: {
        if (embedding_idle.read()) {
          freeze_cmd.Push(true);
          spec::IndexType frozen_len = frozen_len_in.Pop();

          spec::KernelConfig cfg;
          cfg.is_valid = 1;
          cfg.seq_len = frozen_len;
          cfg.anomaly_threshold = anomaly_threshold;
          attn_cfg_out.Push(cfg);

          attn_start.Push(true);
          total_triggers++;
          packet_count = 0;
          state = COMPUTING;
        }
        break;
      }

      case COMPUTING: {
        bool done_sig;
        if (attn_done.PopNB(done_sig) && done_sig) {
          state = CLASSIFYING;
        }
        break;
      }

      case CLASSIFYING: {
        spec::ScoreType score;
        if (class_score_in.PopNB(score)) {
          last_score = score;
          state = SCORE_READY;
        }
        break;
      }

      case SCORE_READY: {
        spec::CoreStatus report;
        report.Reset();
        report.valid = 1;
        report.cycle_count = total_packets;

        if (last_score > spec::ScoreType(anomaly_threshold)) {
          report.anomaly_alert = 1;
          last_anomaly_alert = 1;
          total_alerts++;
        } else {
          report.anomaly_alert = 0;
          last_anomaly_alert = 0;
        }

        status_out.Push(report);
        state = ARMED;
        break;
      }

      }

      wait();
    }
  }
};

#endif
