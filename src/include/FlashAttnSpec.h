// FlashAttnSpec — Shared types and constants for the Flash Attention kernel
// and anomaly detection pipeline.
#ifndef __FLASHATTN_SPEC__
#define __FLASHATTN_SPEC__

#include <ac_fixed.h>
#include <nvhls_int.h>
#include <nvhls_vector.h>

// Forward declaration for Connections marshalling support
template <unsigned int Size> class Marshaller;

namespace spec {

// Core attention parameters
static const int kHeadDim = 64;
static const int kTileQ = 32;
static const int kTileK = 32;
static const int kMaxSeqLen = 512;
static const int kNumPEs = 16;

// kMaxSeqLen must be power of 2 for circular buffer bitwise addressing
static_assert((kMaxSeqLen & (kMaxSeqLen - 1)) == 0,
              "kMaxSeqLen must be a power of 2 for circular buffer bitwise addressing");

// Multi-head configuration (compile-time, default 1)
#ifndef FLASH_NUM_HEADS
#define FLASH_NUM_HEADS 1
#endif
static const int kNumHeads = FLASH_NUM_HEADS;

// Anomaly detection parameters
static const int kNumFeatures = 32;
static const int kMlpHidden = 128;
static const int kTriggerInterval = 500;

// Fixed-point types
// 16-bit inputs map to one DSP48E2 per multiply.
// Wider intermediates prevent overflow in dot products and softmax.
using DataType = ac_fixed<16, 6, true, AC_RND, AC_SAT>;
using ScoreType = ac_fixed<24, 10, true, AC_RND, AC_SAT>;
using ExpType = ac_fixed<24, 8, false, AC_RND, AC_SAT>;
using AccType = ac_fixed<32, 12, true, AC_RND, AC_SAT>;
using IndexType = NVUINT16;

// Vector types
using QVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using KVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using VVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using OVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using FeatureVecType = nvhls::nvhls_vector<DataType, kNumFeatures>;

struct KernelConfig {
  NVUINT1 is_valid;
  IndexType seq_len;
  DataType anomaly_threshold;

  void Reset() {
    is_valid = 0;
    seq_len = 0;
    anomaly_threshold = DataType(0.5);
  }

  static const unsigned int width =
      NVUINT1::width + IndexType::width + DataType::width;

  template <unsigned int Size>
  void Marshall(Marshaller<Size>& m) {
    m& is_valid;
    m& seq_len;
    m& anomaly_threshold;
  }

  inline friend void sc_trace(sc_trace_file* tf,
                               const KernelConfig& v,
                               const std::string& name) {
    sc_trace(tf, v.is_valid, name + ".is_valid");
    sc_trace(tf, v.seq_len, name + ".seq_len");
    sc_trace(tf, v.anomaly_threshold, name + ".anomaly_threshold");
  }

  inline friend std::ostream& operator<<(std::ostream& os,
                                          const KernelConfig& v) {
    os << "valid=" << v.is_valid << " seq_len=" << v.seq_len;
    return os;
  }

  inline bool operator==(const KernelConfig& rhs) const {
    return is_valid == rhs.is_valid &&
           seq_len == rhs.seq_len &&
           anomaly_threshold == rhs.anomaly_threshold;
  }
};

struct CoreStatus {
  NVUINT1 valid;
  NVUINT32 checksum;
  NVUINT32 cycle_count;
  NVUINT1 anomaly_alert;

  void Reset() {
    valid = 0;
    checksum = 0;
    cycle_count = 0;
    anomaly_alert = 0;
  }

  static const unsigned int width =
      NVUINT1::width + NVUINT32::width + NVUINT32::width + NVUINT1::width;

  template <unsigned int Size>
  void Marshall(Marshaller<Size>& m) {
    m& valid;
    m& checksum;
    m& cycle_count;
    m& anomaly_alert;
  }

  inline friend void sc_trace(sc_trace_file* tf,
                               const CoreStatus& v,
                               const std::string& name) {
    sc_trace(tf, v.valid, name + ".valid");
    sc_trace(tf, v.checksum, name + ".checksum");
    sc_trace(tf, v.cycle_count, name + ".cycle_count");
    sc_trace(tf, v.anomaly_alert, name + ".anomaly_alert");
  }

  inline friend std::ostream& operator<<(std::ostream& os,
                                          const CoreStatus& v) {
    os << "valid=" << v.valid << " cycles=" << v.cycle_count;
    return os;
  }

  inline bool operator==(const CoreStatus& rhs) const {
    return valid == rhs.valid &&
           checksum == rhs.checksum &&
           cycle_count == rhs.cycle_count &&
           anomaly_alert == rhs.anomaly_alert;
  }
};

inline IndexType clamp_seq_len(IndexType seq_len) {
  if (seq_len > IndexType(kMaxSeqLen)) {
    return IndexType(kMaxSeqLen);
  }
  return seq_len;
}

} // namespace spec

#endif
