// Origin: adapted from Lab 3 AxiSpec.h (retargeted to FlashAttention project types).
#ifndef __AXI_SPEC__
#define __AXI_SPEC__

#include <nvhls_int.h>
#include <nvhls_types.h>

#include "FlashAttnSpec.h"
#include "axi/AxiSubordinateToReadyValid.h"

namespace spec {
namespace Axi {

struct axiCfg {
  enum {
    dataWidth = 128,
    useVariableBeatSize = 0,
    useMisalignedAddresses = 0,
    useLast = 1,
    useWriteStrobes = 1,
    useBurst = 1,
    useFixedBurst = 0,
    useWrapBurst = 0,
    maxBurstSize = 256,
    useQoS = 0,
    useLock = 0,
    useProt = 0,
    useCache = 0,
    useRegion = 0,
    aUserWidth = 0,
    wUserWidth = 0,
    bUserWidth = 0,
    rUserWidth = 0,
    addrWidth = 32,
    idWidth = 10,
    useWriteResponses = 1,
  };
};

struct rvaCfg {
  enum {
    dataWidth = 128,
    addrWidth = 24,
    wstrbWidth = (dataWidth >> 3),
  };
};

typedef AxiSubordinateToReadyValid<axiCfg, rvaCfg> SubordinateToRVA;

} // namespace Axi
} // namespace spec

#endif
