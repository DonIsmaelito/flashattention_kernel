// Origin: new file for this project, aligned to FlashAttention baseline assumptions.
#ifndef __FLASHATTN_SPEC__
#define __FLASHATTN_SPEC__

#include <ac_fixed.h>
#include <nvhls_int.h>
#include <nvhls_vector.h>

namespace spec {

static const int kHeadDim = 64;
static const int kTileQ = 16;
static const int kTileK = 16;
static const int kMaxSeqLen = 1024;

// Baseline fixed-point format for synthesizable v1 implementation.
using DataType = ac_fixed<16, 6, true, AC_RND, AC_SAT>;
using ScoreType = ac_fixed<24, 10, true, AC_RND, AC_SAT>;
using ExpType = ac_fixed<24, 8, false, AC_RND, AC_SAT>;
using AccType = ac_fixed<32, 12, true, AC_RND, AC_SAT>;
using IndexType = NVUINT16;

using QVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using KVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using VVecType = nvhls::nvhls_vector<DataType, kHeadDim>;
using OVecType = nvhls::nvhls_vector<DataType, kHeadDim>;

struct KernelConfig {
  NVUINT1 is_valid;
  IndexType seq_len;

  // Reset kernel configuration registers
  void Reset() {
    is_valid = 0;
    seq_len = 0;
  }
};

struct CoreStatus {
  NVUINT1 valid;
  NVUINT32 checksum;

  // Reset core status output fields
  void Reset() {
    valid = 0;
    checksum = 0;
  }
};

// Clamp runtime sequence length safely
inline IndexType clamp_seq_len(IndexType seq_len) {
  if (seq_len > IndexType(kMaxSeqLen)) {
    return IndexType(kMaxSeqLen);
  }
  return seq_len;
}

} // namespace spec

#endif
