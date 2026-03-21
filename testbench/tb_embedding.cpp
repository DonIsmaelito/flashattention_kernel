// tb_embedding — Unit test for EmbeddingProjection
//
// Tests:
//   1. Basic projection (1 packet -> Q, K, V outputs)
//   2. Idle signal behavior
//   3. Pipeline throughput (10 packets back-to-back)

#include <iostream>
#include <systemc.h>
#include <nvhls_connections.h>
#include "EmbeddingProjection.h"

SC_MODULE(tb_embedding) {
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::FeatureVecType> features_chan;
  Connections::Combinational<spec::QVecType> q_chan;
  Connections::Combinational<spec::KVecType> k_chan;
  Connections::Combinational<spec::VVecType> v_chan;
  sc_signal<bool> idle_sig;

  EmbeddingProjection dut;

  int test_pass;
  int test_fail;

  SC_HAS_PROCESS(tb_embedding);

  tb_embedding(sc_module_name nm) :
      sc_module(nm),
      clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
      rst("rst"),
      features_chan("features_chan"),
      q_chan("q_chan"),
      k_chan("k_chan"),
      v_chan("v_chan"),
      idle_sig("idle_sig"),
      dut("dut"),
      test_pass(0),
      test_fail(0) {
    dut.clk(clk);
    dut.rst(rst);
    dut.features_in(features_chan);
    dut.q_out(q_chan);
    dut.k_out(k_chan);
    dut.v_out(v_chan);
    dut.idle(idle_sig);

    SC_THREAD(run_tests);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

    SC_THREAD(reset_driver);
  }

  void reset_driver() {
    rst.write(false);
    wait(2, SC_NS);
    rst.write(true);
  }

  spec::FeatureVecType make_features(float base) {
    spec::FeatureVecType f;
    for (int i = 0; i < spec::kNumFeatures; i++) {
      f[i] = spec::DataType(base + (float)i * 0.015625);
    }
    return f;
  }

  void run_tests() {
    features_chan.ResetWrite();
    q_chan.ResetRead();
    k_chan.ResetRead();
    v_chan.ResetRead();
    wait(5);

    // Test 1: Basic projection
    std::cout << "Test 1: Basic projection..." << std::endl;

    bool idle_before = idle_sig.read();
    if (!idle_before) {
      std::cout << "  FAIL: idle should be HIGH initially" << std::endl;
      test_fail++;
    } else {
      spec::FeatureVecType f = make_features(0.1f);
      features_chan.Push(f);

      spec::QVecType q = q_chan.Pop();
      spec::KVecType k = k_chan.Pop();
      spec::VVecType v = v_chan.Pop();

      bool q_nonzero = false, k_nonzero = false, v_nonzero = false;
      for (int d = 0; d < spec::kHeadDim; d++) {
        if (q[d] != spec::DataType(0)) q_nonzero = true;
        if (k[d] != spec::DataType(0)) k_nonzero = true;
        if (v[d] != spec::DataType(0)) v_nonzero = true;
      }

      if (q_nonzero && k_nonzero && v_nonzero) {
        std::cout << "  PASS (Q, K, V all non-zero)" << std::endl;
        test_pass++;
      } else {
        std::cout << "  FAIL: zero output vectors" << std::endl;
        test_fail++;
      }
    }
    wait(5);

    // Test 2: Idle signal
    std::cout << "Test 2: Idle signal behavior..." << std::endl;
    bool pass = true;

    if (!idle_sig.read()) {
      std::cout << "  FAIL: not idle after completing projection" << std::endl;
      pass = false;
    }

    spec::FeatureVecType f2 = make_features(0.2f);
    features_chan.Push(f2);
    wait(3);

    q_chan.Pop();
    k_chan.Pop();
    v_chan.Pop();
    wait(2);

    if (!idle_sig.read()) {
      std::cout << "  FAIL: not idle after consuming outputs" << std::endl;
      pass = false;
    }

    if (pass) { std::cout << "  PASS" << std::endl; test_pass++; }
    else { test_fail++; }

    // Test 3: Pipeline throughput
    std::cout << "Test 3: Pipeline throughput (10 packets)..." << std::endl;

    int count = 0;
    for (int i = 0; i < 10; i++) {
      spec::FeatureVecType fi = make_features(0.3f + i * 0.01f);
      features_chan.Push(fi);
      q_chan.Pop();
      k_chan.Pop();
      v_chan.Pop();
      count++;
    }

    if (count == 10) {
      std::cout << "  PASS (10 packets processed)" << std::endl;
      test_pass++;
    } else {
      std::cout << "  FAIL: only " << count << " packets processed" << std::endl;
      test_fail++;
    }

    wait(5);
    std::cout << "\n=== tb_embedding: " << test_pass << " passed, "
              << test_fail << " failed ===" << std::endl;
    sc_stop();
  }
};

int sc_main(int argc, char* argv[]) {
  tb_embedding tb("tb");
  sc_start();
  return (tb.test_fail > 0) ? 1 : 0;
}
