// tb_tier1 — Unit test for Tier1Screening
//
// Tests:
//   1. Clean packets (no triggers)
//   2. Individual rule triggers (TTL, port, SYN, flood, payload)
//   3. Edge cases (threshold boundaries)

#include <iostream>
#include <systemc.h>
#include "Tier1Screening.h"

static int test_pass = 0;
static int test_fail = 0;

static void check(const char* name, bool condition) {
  if (condition) {
    std::cout << "  PASS: " << name << std::endl;
    test_pass++;
  } else {
    std::cout << "  FAIL: " << name << std::endl;
    test_fail++;
  }
}

static spec::FeatureVecType make_normal_packet() {
  spec::FeatureVecType f;
  for (int i = 0; i < spec::kNumFeatures; i++) {
    f[i] = spec::DataType(0.0);
  }
  f[tier1::kFeatDstPort]      = spec::DataType(0.1);
  f[tier1::kFeatPayloadLen]   = spec::DataType(0.3);
  f[tier1::kFeatTcpFlags]     = spec::DataType(0.0);
  f[tier1::kFeatTtl]          = spec::DataType(0.5);
  f[tier1::kFeatInterArrival] = spec::DataType(0.5);
  return f;
}

int sc_main(int argc, char* argv[]) {
  tier1::Tier1Config cfg;
  cfg.Reset();

  // Test 1: Clean packets
  std::cout << "Test 1: Clean packets..." << std::endl;
  bool all_clean = true;
  for (int i = 0; i < 100; i++) {
    spec::FeatureVecType f = make_normal_packet();
    f[0] = spec::DataType((float)i * 0.003);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    if (r.suspicious) {
      std::cout << "  FAIL: packet " << i << " falsely flagged, reason=0x"
                << std::hex << (int)r.reason_code << std::dec << std::endl;
      all_clean = false;
    }
  }
  check("100 normal packets pass screening", all_clean);

  // Test 2: Individual rule triggers
  std::cout << "Test 2: Individual rule triggers..." << std::endl;

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatTtl] = spec::DataType(0.05);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("Low TTL triggers", r.suspicious == 1);
    check("Low TTL reason code",
          (r.reason_code & tier1::kReasonTtlLow) != NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatDstPort] = spec::DataType(0.75);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("Suspicious port triggers", r.suspicious == 1);
    check("Suspicious port reason code",
          (r.reason_code & tier1::kReasonSuspiciousPort) != NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatTcpFlags] = spec::DataType(0.7);
    f[tier1::kFeatDstPort] = spec::DataType(0.75);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("SYN scan triggers", r.suspicious == 1);
    check("SYN scan reason code",
          (r.reason_code & tier1::kReasonSynScan) != NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatInterArrival] = spec::DataType(0.01);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("Flood detection triggers", r.suspicious == 1);
    check("Flood reason code",
          (r.reason_code & tier1::kReasonFloodRate) != NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatPayloadLen] = spec::DataType(0.96875);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("Payload anomaly triggers", r.suspicious == 1);
    check("Payload anomaly reason code",
          (r.reason_code & tier1::kReasonPayloadAnomaly) != NVUINT8(0));
  }

  // Test 3: Edge cases
  std::cout << "Test 3: Edge cases..." << std::endl;

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatTtl] = cfg.min_ttl;
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("TTL at threshold does NOT trigger",
          (r.reason_code & tier1::kReasonTtlLow) == NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatDstPort] = spec::DataType(0.5);
    tier1::Tier1Result r = tier1::ScreenPacket(f, cfg);
    check("Port below suspicious range does NOT trigger",
          (r.reason_code & tier1::kReasonSuspiciousPort) == NVUINT8(0));
  }

  {
    spec::FeatureVecType f = make_normal_packet();
    f[tier1::kFeatTtl] = spec::DataType(0.05);
    tier1::Tier1Result r = tier1::ScreenPacket(f);
    check("Default config overload works", r.suspicious == 1);
  }

  std::cout << "\n=== tb_tier1: " << test_pass << " passed, "
            << test_fail << " failed ===" << std::endl;
  return (test_fail > 0) ? 1 : 0;
}
