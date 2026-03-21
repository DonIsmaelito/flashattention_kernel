// tb_trigger_fsm — Unit test for TriggerController FSM
//
// Tests:
//   1. Basic lifecycle (IDLE -> ARMED -> DRAIN_FIFO -> COMPUTING -> CLASSIFYING -> SCORE_READY -> ARMED)
//   2. Force trigger
//   3. Threshold alert (score above threshold)
//   4. Window write-enable signal behavior

#include <iostream>
#include <systemc.h>
#include <nvhls_connections.h>
#include "TriggerController.h"

SC_MODULE(tb_trigger_fsm) {
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<bool> host_start_chan;
  Connections::Combinational<bool> host_stop_chan;
  Connections::Combinational<bool> force_trigger_chan;
  Connections::Combinational<spec::CoreStatus> status_out_chan;
  Connections::Combinational<spec::FeatureVecType> packet_in_chan;
  Connections::Combinational<spec::FeatureVecType> embed_out_chan;
  sc_signal<bool> embedding_idle_sig;
  Connections::Combinational<bool> freeze_cmd_chan;
  Connections::Combinational<spec::IndexType> frozen_len_chan;
  Connections::Combinational<spec::KernelConfig> attn_cfg_chan;
  Connections::Combinational<bool> attn_start_chan;
  Connections::Combinational<bool> attn_done_chan;
  Connections::Combinational<spec::ScoreType> class_score_chan;
  sc_signal<bool> window_write_enable_sig;

  TriggerController dut;

  int test_pass;
  int test_fail;

  SC_HAS_PROCESS(tb_trigger_fsm);

  tb_trigger_fsm(sc_module_name nm) :
      sc_module(nm),
      clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
      rst("rst"),
      host_start_chan("host_start_chan"),
      host_stop_chan("host_stop_chan"),
      force_trigger_chan("force_trigger_chan"),
      status_out_chan("status_out_chan"),
      packet_in_chan("packet_in_chan"),
      embed_out_chan("embed_out_chan"),
      embedding_idle_sig("embedding_idle_sig"),
      freeze_cmd_chan("freeze_cmd_chan"),
      frozen_len_chan("frozen_len_chan"),
      attn_cfg_chan("attn_cfg_chan"),
      attn_start_chan("attn_start_chan"),
      attn_done_chan("attn_done_chan"),
      class_score_chan("class_score_chan"),
      window_write_enable_sig("window_write_enable_sig"),
      dut("dut"),
      test_pass(0),
      test_fail(0) {
    dut.clk(clk);
    dut.rst(rst);
    dut.host_start(host_start_chan);
    dut.host_stop(host_stop_chan);
    dut.force_trigger(force_trigger_chan);
    dut.status_out(status_out_chan);
    dut.packet_in(packet_in_chan);
    dut.embed_out(embed_out_chan);
    dut.embedding_idle(embedding_idle_sig);
    dut.freeze_cmd(freeze_cmd_chan);
    dut.frozen_len_in(frozen_len_chan);
    dut.attn_cfg_out(attn_cfg_chan);
    dut.attn_start(attn_start_chan);
    dut.attn_done(attn_done_chan);
    dut.class_score_in(class_score_chan);
    dut.window_write_enable(window_write_enable_sig);

    SC_THREAD(run_tests);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

    SC_THREAD(embed_consumer);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

    SC_THREAD(reset_driver);
  }

  void reset_driver() {
    rst.write(false);
    wait(2, SC_NS);
    rst.write(true);
  }

  // Consume embed_out so TriggerController doesn't block on Push
  void embed_consumer() {
    embed_out_chan.ResetRead();
    wait();
    while (1) {
      spec::FeatureVecType dummy;
      embed_out_chan.PopNB(dummy);
      wait();
    }
  }

  spec::FeatureVecType make_normal_packet() {
    spec::FeatureVecType f;
    for (int i = 0; i < spec::kNumFeatures; i++) f[i] = spec::DataType(0.0);
    f[tier1::kFeatTtl] = spec::DataType(0.5);
    f[tier1::kFeatInterArrival] = spec::DataType(0.5);
    f[tier1::kFeatDstPort] = spec::DataType(0.1);
    return f;
  }

  // Simulate the full attention cycle from the test harness side
  void simulate_attention_cycle(spec::ScoreType score) {
    bool freeze;
    while (!freeze_cmd_chan.PopNB(freeze)) wait();

    frozen_len_chan.Push(spec::IndexType(100));
    wait(2);

    spec::KernelConfig cfg;
    while (!attn_cfg_chan.PopNB(cfg)) wait();
    bool start_sig;
    while (!attn_start_chan.PopNB(start_sig)) wait();

    wait(10);

    attn_done_chan.Push(true);
    wait(2);

    class_score_chan.Push(score);
    wait(2);
  }

  void run_tests() {
    host_start_chan.ResetWrite();
    host_stop_chan.ResetWrite();
    force_trigger_chan.ResetWrite();
    status_out_chan.ResetRead();
    packet_in_chan.ResetWrite();
    freeze_cmd_chan.ResetRead();
    frozen_len_chan.ResetWrite();
    attn_cfg_chan.ResetRead();
    attn_start_chan.ResetRead();
    attn_done_chan.ResetWrite();
    class_score_chan.ResetWrite();
    embedding_idle_sig.write(true);
    wait(5);

    // Test 1: Basic lifecycle
    std::cout << "Test 1: Basic lifecycle..." << std::endl;

    host_start_chan.Push(true);
    wait(5);

    dut.trigger_interval = NVUINT32(10);

    for (int i = 0; i < 10; i++) {
      packet_in_chan.Push(make_normal_packet());
      wait(3);
    }

    simulate_attention_cycle(spec::ScoreType(0.1));

    spec::CoreStatus st;
    while (!status_out_chan.PopNB(st)) wait();

    bool pass = true;
    if (!st.valid) { std::cout << "  FAIL: status not valid" << std::endl; pass = false; }
    if (st.anomaly_alert) { std::cout << "  FAIL: unexpected alert" << std::endl; pass = false; }
    if (pass) { std::cout << "  PASS" << std::endl; test_pass++; }
    else { test_fail++; }
    wait(5);

    // Test 2: Force trigger
    std::cout << "Test 2: Force trigger..." << std::endl;
    force_trigger_chan.Push(true);
    wait(5);

    simulate_attention_cycle(spec::ScoreType(0.1));
    while (!status_out_chan.PopNB(st)) wait();
    if (st.valid) {
      std::cout << "  PASS (force trigger completed cycle)" << std::endl;
      test_pass++;
    } else {
      std::cout << "  FAIL" << std::endl;
      test_fail++;
    }
    wait(5);

    // Test 3: Threshold alert
    std::cout << "Test 3: Threshold alert..." << std::endl;
    force_trigger_chan.Push(true);
    wait(5);

    simulate_attention_cycle(spec::ScoreType(0.8));
    while (!status_out_chan.PopNB(st)) wait();

    if (st.anomaly_alert) {
      std::cout << "  PASS (alert triggered for score above threshold)" << std::endl;
      test_pass++;
    } else {
      std::cout << "  FAIL: no alert for high score" << std::endl;
      test_fail++;
    }
    wait(5);

    // Test 4: Write-enable signal
    std::cout << "Test 4: Window write-enable signal..." << std::endl;
    pass = true;
    if (!window_write_enable_sig.read()) {
      std::cout << "  FAIL: write_enable LOW in ARMED state" << std::endl;
      pass = false;
    }

    force_trigger_chan.Push(true);
    wait(3);

    bool freeze;
    while (!freeze_cmd_chan.PopNB(freeze)) wait();
    frozen_len_chan.Push(spec::IndexType(100));
    wait(2);

    spec::KernelConfig cfg;
    while (!attn_cfg_chan.PopNB(cfg)) wait();
    bool start_sig;
    while (!attn_start_chan.PopNB(start_sig)) wait();
    wait(2);

    if (window_write_enable_sig.read()) {
      std::cout << "  FAIL: write_enable HIGH during COMPUTING" << std::endl;
      pass = false;
    }

    attn_done_chan.Push(true);
    wait(2);

    if (window_write_enable_sig.read()) {
      std::cout << "  FAIL: write_enable HIGH during CLASSIFYING" << std::endl;
      pass = false;
    }

    class_score_chan.Push(spec::ScoreType(0.1));
    while (!status_out_chan.PopNB(st)) wait();
    wait(3);

    if (!window_write_enable_sig.read()) {
      std::cout << "  FAIL: write_enable LOW after returning to ARMED" << std::endl;
      pass = false;
    }

    if (pass) { std::cout << "  PASS" << std::endl; test_pass++; }
    else { test_fail++; }

    wait(5);
    std::cout << "\n=== tb_trigger_fsm: " << test_pass << " passed, "
              << test_fail << " failed ===" << std::endl;
    sc_stop();
  }
};

int sc_main(int argc, char* argv[]) {
  tb_trigger_fsm tb("tb");
  sc_start();
  return (tb.test_fail > 0) ? 1 : 0;
}
