// FlashAttnKernel testbench — AXI config, kernel launch, checksum verification
#include "FlashAttnKernel.h"

#include <deque>
#include <iostream>

#include <mc_scverify.h>
#include <nvhls_connections.h>
#include <systemc.h>

#include "helper.h"

#define NVHLS_VERIFY_BLOCKS (FlashAttnKernel)
#include <nvhls_verify.h>

static std::deque<NVUINT32> expected_reads;
static int read_count = 0;

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::Out<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Out<bool> start;
  Connections::In<bool> done;

  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void WaitForDonePulse() {
    bool done_v = 0;
    while (!done.PopNB(done_v)) {
      wait();
    }
  }

  void run() {
    rva_in.Reset();
    start.Reset();
    done.Reset();
    wait();

    spec::Axi::SubordinateToRVA::Write cmd;

    // Program sequence length (N=512)
    cmd.rw = 1;
    cmd.addr = set_bytes<3>("10_00_00");
    cmd.data = 0;
    cmd.data.set_slc<16>(0, NVUINT16(spec::kMaxSeqLen));
    rva_in.Push(cmd);
    wait();

    // Read back sequence length
    cmd.rw = 0;
    cmd.addr = set_bytes<3>("10_00_00");
    cmd.data = 0;
    rva_in.Push(cmd);
    expected_reads.push_back(NVUINT32(spec::kMaxSeqLen));
    wait();

    // Launch kernel
    std::cout << sc_time_stamp() << " Launching kernel with N="
              << spec::kMaxSeqLen << ", Br=" << spec::kTileQ
              << ", Bc=" << spec::kTileK << ", PEs=" << spec::kNumPEs
              << std::endl;
    start.Push(1);
    wait(2);

    WaitForDonePulse();
    std::cout << sc_time_stamp() << " Kernel done signal received" << std::endl;

    // Read checksum
    cmd.rw = 0;
    cmd.addr = set_bytes<3>("20_00_00");
    cmd.data = 0;
    rva_in.Push(cmd);
    wait();

    // Read cycle count
    cmd.rw = 0;
    cmd.addr = set_bytes<3>("20_00_04");
    cmd.data = 0;
    rva_in.Push(cmd);

    wait(30);
  }
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<spec::Axi::SubordinateToRVA::Read> rva_out;

  SC_CTOR(Dest) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void run() {
    rva_out.Reset();
    read_count = 0;
    wait();

    while (1) {
      spec::Axi::SubordinateToRVA::Read rsp;
      if (rva_out.PopNB(rsp)) {
        const NVUINT32 data32 = nvhls::get_slc<32>(rsp.data, 0);

        if (read_count == 0) {
          std::cout << sc_time_stamp() << " [CONFIG] seq_len readback = "
                    << data32 << " (expected " << spec::kMaxSeqLen << ")"
                    << std::endl;
          if (expected_reads.empty()) {
            SC_REPORT_ERROR("FlashAttnKernelTB", "Missing expected config read value");
          } else {
            const NVUINT32 expected = expected_reads.front();
            expected_reads.pop_front();
            if (data32 != expected) {
              SC_REPORT_ERROR("FlashAttnKernelTB", "Config readback mismatch");
            }
          }
        } else if (read_count == 1) {
          std::cout << sc_time_stamp() << " [STATUS] checksum = 0x"
                    << std::hex << data32 << std::dec << std::endl;
          if (data32 == 0) {
            SC_REPORT_ERROR("FlashAttnKernelTB",
                "Checksum is zero; compute path likely not exercised");
          }
        } else if (read_count == 2) {
          std::cout << sc_time_stamp() << " [STATUS] cycle_count = "
                    << data32 << std::endl;
        }
        read_count++;
      }
      wait();
    }
  }
};

SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);

  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::Combinational<bool> start;
  Connections::Combinational<bool> done;

  NVHLS_DESIGN(FlashAttnKernel) dut;
  Source source;
  Dest dest;

  testbench(sc_module_name name) :
      sc_module(name),
      clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
      rst("rst"),
      dut("dut"),
      source("source"),
      dest("dest") {
    dut.clk(clk);
    dut.rst(rst);
    dut.rva_in(rva_in);
    dut.rva_out(rva_out);
    dut.start(start);
    dut.done(done);

    source.clk(clk);
    source.rst(rst);
    source.rva_in(rva_in);
    source.start(start);
    source.done(done);

    dest.clk(clk);
    dest.rst(rst);
    dest.rva_out(rva_out);

    SC_THREAD(run);
  }

  void run() {
    wait(2, SC_NS);
    rst.write(false);
    wait(2, SC_NS);
    rst.write(true);
    wait(120000, SC_NS);
    sc_stop();
  }
};

int sc_main(int argc, char* argv[]) {
  testbench tb("tb");
  sc_report_handler::set_actions(SC_ERROR, SC_DISPLAY);
  sc_start();

  const bool failed = (sc_report_handler::get_count(SC_ERROR) > 0);
  if (failed) {
    std::cout << "TESTBENCH FAIL" << std::endl;
  } else {
    std::cout << "TESTBENCH PASS (reads processed: " << read_count << ")" << std::endl;
  }
  return failed;
}
