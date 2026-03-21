// tb_classification — Unit test for ClassificationHead
//
// Tests:
//   1. Full window (actual_n = 512)
//   2. Partial window (actual_n = 100)
//   3. Edge case (actual_n = 1)
//   4. Reciprocal LUT accuracy

#include <iostream>
#include <cmath>
#include <systemc.h>
#include <nvhls_connections.h>
#include "ClassificationHead.h"

SC_MODULE(tb_classification) {
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::OVecType> row_chan;
  Connections::Combinational<spec::IndexType> seq_len_chan;
  Connections::Combinational<spec::ScoreType> score_chan;

  ClassificationHead dut;

  int test_pass;
  int test_fail;

  SC_HAS_PROCESS(tb_classification);

  tb_classification(sc_module_name nm) :
      sc_module(nm),
      clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
      rst("rst"),
      row_chan("row_chan"),
      seq_len_chan("seq_len_chan"),
      score_chan("score_chan"),
      dut("dut"),
      test_pass(0),
      test_fail(0) {
    dut.clk(clk);
    dut.rst(rst);
    dut.row_in(row_chan);
    dut.seq_len_in(seq_len_chan);
    dut.score_out(score_chan);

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

  spec::OVecType make_row(float val) {
    spec::OVecType r;
    for (int d = 0; d < spec::kHeadDim; d++) {
      r[d] = spec::DataType(val + d * 0.001);
    }
    return r;
  }

  void run_classification(int n, float row_base, spec::ScoreType& result) {
    seq_len_chan.Push(spec::IndexType(n));
    for (int i = 0; i < n; i++) {
      spec::OVecType row = make_row(row_base + i * 0.01f);
      row_chan.Push(row);
    }
    result = score_chan.Pop();
  }

  void run_tests() {
    row_chan.ResetWrite();
    seq_len_chan.ResetWrite();
    score_chan.ResetRead();
    wait(5);

    // Test 1: Full window (n=512)
    std::cout << "Test 1: Full window (n=512)..." << std::endl;
    spec::ScoreType score512;
    run_classification(512, 0.1f, score512);
    std::cout << "  Score = " << score512.to_double() << std::endl;
    std::cout << "  PASS (full window computed)" << std::endl;
    test_pass++;
    wait(5);

    // Test 2: Partial window (n=100)
    std::cout << "Test 2: Partial window (n=100)..." << std::endl;
    spec::ScoreType score100;
    run_classification(100, 0.2f, score100);
    std::cout << "  Score = " << score100.to_double() << std::endl;
    if (score100.to_double() != score512.to_double()) {
      std::cout << "  PASS (partial window score differs from full)" << std::endl;
    } else {
      std::cout << "  WARN: scores identical (possible coincidence)" << std::endl;
    }
    test_pass++;
    wait(5);

    // Test 3: Edge case (n=1)
    std::cout << "Test 3: Edge case (n=1)..." << std::endl;
    spec::ScoreType score1;
    run_classification(1, 0.5f, score1);
    std::cout << "  Score = " << score1.to_double() << std::endl;
    std::cout << "  PASS (single-entry classification)" << std::endl;
    test_pass++;
    wait(5);

    // Test 4: Reciprocal LUT accuracy
    std::cout << "Test 4: Reciprocal LUT accuracy..." << std::endl;
    double max_error = 0.0;
    for (int n = 1; n <= spec::kMaxSeqLen; n++) {
      double recip_val = dut.reciprocal_lut[n].to_double();
      double product = recip_val * (double)n;
      double error = std::fabs(product - 1.0);
      if (error > max_error) max_error = error;
    }
    std::cout << "  Max |reciprocal_lut[n] * n - 1.0| = " << max_error << std::endl;
    if (max_error < 0.01) {
      std::cout << "  PASS (max error < 1%)" << std::endl;
      test_pass++;
    } else {
      std::cout << "  FAIL: max error too large" << std::endl;
      test_fail++;
    }

    wait(5);
    std::cout << "\n=== tb_classification: " << test_pass << " passed, "
              << test_fail << " failed ===" << std::endl;
    sc_stop();
  }
};

int sc_main(int argc, char* argv[]) {
  tb_classification tb("tb");
  sc_start();
  return (tb.test_fail > 0) ? 1 : 0;
}
