// Tier1Screening — Lightweight combinational packet filter
//
// Pure LUT-based logic (~500 LUTs, 0 DSPs, 0 BRAMs).
// Completes in a single cycle, called inline by TriggerController.

#ifndef __TIER1SCREENING__
#define __TIER1SCREENING__

#include "FlashAttnSpec.h"

namespace tier1 {

struct Tier1Config {
  spec::DataType min_ttl;
  spec::DataType max_payload_ratio;
  spec::DataType min_inter_arrival;
  spec::DataType sus_port_low;
  spec::DataType sus_port_high;
  spec::DataType syn_threshold;

  void Reset() {
    min_ttl           = spec::DataType(0.125);
    max_payload_ratio = spec::DataType(0.9375);
    min_inter_arrival = spec::DataType(0.03125);
    sus_port_low      = spec::DataType(0.625);
    sus_port_high     = spec::DataType(0.9375);
    syn_threshold     = spec::DataType(0.5);
  }
};

struct Tier1Result {
  NVUINT1 suspicious;
  NVUINT8 reason_code;

  void Reset() {
    suspicious = 0;
    reason_code = 0;
  }
};

// Reason codes (bit flags)
static const NVUINT8 kReasonTtlLow        = 0x01;
static const NVUINT8 kReasonSuspiciousPort = 0x02;
static const NVUINT8 kReasonSynScan        = 0x04;
static const NVUINT8 kReasonFloodRate      = 0x08;
static const NVUINT8 kReasonPayloadAnomaly = 0x10;

// Feature dimension indices (must match training data preprocessing)
static const int kFeatDstPort      = 9;
static const int kFeatPayloadLen   = 11;
static const int kFeatTcpFlags     = 12;
static const int kFeatTtl          = 13;
static const int kFeatInterArrival = 14;

// Screen a single packet against all rules in parallel
inline Tier1Result ScreenPacket(
    const spec::FeatureVecType& features,
    const Tier1Config& cfg) {
  Tier1Result result;
  result.suspicious = 0;
  result.reason_code = 0;

  if (features[kFeatTtl] < cfg.min_ttl) {
    result.reason_code = result.reason_code | kReasonTtlLow;
  }

  if (features[kFeatDstPort] > cfg.sus_port_low &&
      features[kFeatDstPort] < cfg.sus_port_high) {
    result.reason_code = result.reason_code | kReasonSuspiciousPort;
  }

  if (features[kFeatTcpFlags] > cfg.syn_threshold &&
      features[kFeatDstPort] > cfg.sus_port_low) {
    result.reason_code = result.reason_code | kReasonSynScan;
  }

  if (features[kFeatInterArrival] < cfg.min_inter_arrival) {
    result.reason_code = result.reason_code | kReasonFloodRate;
  }

  if (features[kFeatPayloadLen] > cfg.max_payload_ratio) {
    result.reason_code = result.reason_code | kReasonPayloadAnomaly;
  }

  if (result.reason_code != NVUINT8(0)) {
    result.suspicious = 1;
  }

  return result;
}

// Convenience overload with default config
inline Tier1Result ScreenPacket(const spec::FeatureVecType& features) {
  Tier1Config default_cfg;
  default_cfg.Reset();
  return ScreenPacket(features, default_cfg);
}

} // namespace tier1

#endif
