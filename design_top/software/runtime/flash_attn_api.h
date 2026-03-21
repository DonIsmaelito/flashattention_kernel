/**
 * flash_attn_api.h — Host-side programming model for the Flash Attention
 * FPGA accelerator.
 *
 * This header defines the software interface that a host application uses
 * to configure, launch, and collect results from the Flash Attention kernel
 * running on an AWS F2 FPGA instance.
 *
 * Programming sequence:
 *   1. flash_attn_init()        — open FPGA device, map BARs
 *   2. flash_attn_load_inputs() — DMA Q, K, V from host to FPGA HBM
 *   3. flash_attn_configure()   — write seq_len to config register
 *   4. flash_attn_start()       — assert start signal
 *   5. flash_attn_wait()        — poll done register
 *   6. flash_attn_read_output() — DMA O from FPGA HBM to host
 *   7. flash_attn_read_status() — read checksum for verification
 *   8. flash_attn_cleanup()     — unmap and close
 *
 * Register map (matches FlashAttnKernel.h ControlRun):
 *   Region 0x1: Configuration (seq_len)   — write to configure, read to verify
 *   Region 0x2: Status (checksum)         — read-only after completion
 *
 * Data movement:
 *   Host DRAM --[PCIe DMA]--> FPGA HBM --[AXI burst]--> On-chip BRAM --> Compute
 *   Compute --> On-chip BRAM --[AXI burst]--> FPGA HBM --[PCIe DMA]--> Host DRAM
 */

#ifndef FLASH_ATTN_API_H
#define FLASH_ATTN_API_H

#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Constants (must match FlashAttnSpec.h)
 * -------------------------------------------------------------------------- */

#define FLASH_ATTN_HEAD_DIM      64
#define FLASH_ATTN_MAX_SEQ_LEN   1024
#define FLASH_ATTN_DATA_BYTES    2      /* 16-bit fixed-point */

/* AXI address regions (bits [23:20] of the 24-bit RVA address) */
#define FLASH_ATTN_REG_CONFIG    0x100000   /* Region 0x1: seq_len config */
#define FLASH_ATTN_REG_STATUS    0x200000   /* Region 0x2: checksum readback */

/* HBM base addresses for tensor storage (application-defined) */
#define FLASH_ATTN_HBM_Q_BASE   0x00000000
#define FLASH_ATTN_HBM_K_BASE   0x00020000  /* +128 KB */
#define FLASH_ATTN_HBM_V_BASE   0x00040000  /* +256 KB */
#define FLASH_ATTN_HBM_O_BASE   0x00060000  /* +384 KB */

/* --------------------------------------------------------------------------
 * Data types
 * -------------------------------------------------------------------------- */

/** Opaque handle to an opened FPGA device. */
typedef struct flash_attn_device* flash_attn_handle_t;

/** Kernel configuration passed from host to FPGA. */
typedef struct {
    uint32_t seq_len;      /**< Number of tokens (1..1024) */
    uint32_t head_dim;     /**< Dimension per head (fixed at 64) */
} flash_attn_config_t;

/** Status returned from FPGA after kernel completion. */
typedef struct {
    uint32_t checksum;     /**< Functional smoke-check value */
    uint32_t cycles;       /**< Cycle count (if instrumented) */
} flash_attn_status_t;

/** Error codes. */
typedef enum {
    FLASH_ATTN_OK = 0,
    FLASH_ATTN_ERR_DEVICE = -1,     /**< Device open/mmap failed */
    FLASH_ATTN_ERR_DMA = -2,        /**< DMA transfer failed */
    FLASH_ATTN_ERR_TIMEOUT = -3,    /**< Kernel did not complete */
    FLASH_ATTN_ERR_INVALID = -4,    /**< Invalid parameter */
} flash_attn_error_t;

/* --------------------------------------------------------------------------
 * Lifecycle
 * -------------------------------------------------------------------------- */

/**
 * Open the FPGA device and map BAR regions.
 *
 * On AWS F2, this opens /dev/xdma0_user (for registers) and
 * /dev/xdma0_h2c_0, /dev/xdma0_c2h_0 (for DMA channels).
 *
 * @param slot    FPGA slot number (0 on single-FPGA instances)
 * @param handle  Output: opaque device handle
 * @return FLASH_ATTN_OK on success
 */
flash_attn_error_t flash_attn_init(int slot, flash_attn_handle_t* handle);

/**
 * Release device resources.
 */
void flash_attn_cleanup(flash_attn_handle_t handle);

/* --------------------------------------------------------------------------
 * Data movement: Host <-> FPGA HBM
 * -------------------------------------------------------------------------- */

/**
 * DMA input tensors from host memory to FPGA HBM.
 *
 * Transfers Q, K, V matrices via PCIe DMA. Each matrix is
 * seq_len x head_dim x 2 bytes (16-bit fixed-point).
 *
 * The host-side buffers should be page-aligned for optimal DMA performance.
 * Use posix_memalign() or aligned_alloc() with 4096-byte alignment.
 *
 * @param handle   Device handle from flash_attn_init()
 * @param cfg      Kernel configuration (provides seq_len)
 * @param host_q   Host pointer to Q matrix [seq_len][head_dim], 16-bit
 * @param host_k   Host pointer to K matrix [seq_len][head_dim], 16-bit
 * @param host_v   Host pointer to V matrix [seq_len][head_dim], 16-bit
 * @return FLASH_ATTN_OK on success
 *
 * Implementation note:
 *   This issues three DMA H2C (host-to-card) transfers:
 *     xdma_write(h2c_fd, host_q, FLASH_ATTN_HBM_Q_BASE, nbytes)
 *     xdma_write(h2c_fd, host_k, FLASH_ATTN_HBM_K_BASE, nbytes)
 *     xdma_write(h2c_fd, host_v, FLASH_ATTN_HBM_V_BASE, nbytes)
 *   Each transfer is a single PCIe DMA burst. At 25 GB/s effective,
 *   128 KB takes ~5 us per tensor, ~15 us total.
 */
flash_attn_error_t flash_attn_load_inputs(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg,
    const void* host_q,
    const void* host_k,
    const void* host_v);

/**
 * DMA output tensor from FPGA HBM to host memory.
 *
 * @param handle   Device handle
 * @param cfg      Kernel configuration (provides seq_len)
 * @param host_o   Host pointer to receive O matrix [seq_len][head_dim], 16-bit
 * @return FLASH_ATTN_OK on success
 */
flash_attn_error_t flash_attn_read_output(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg,
    void* host_o);

/* --------------------------------------------------------------------------
 * Kernel control
 * -------------------------------------------------------------------------- */

/**
 * Write kernel configuration to FPGA registers.
 *
 * Sends seq_len to the config register (AXI region 0x1).
 * The kernel validates and clamps to MAX_SEQ_LEN internally.
 *
 * @param handle   Device handle
 * @param cfg      Configuration to write
 * @return FLASH_ATTN_OK on success
 *
 * Implementation:
 *   pwrite(user_fd, &cfg->seq_len, 4, FLASH_ATTN_REG_CONFIG);
 */
flash_attn_error_t flash_attn_configure(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg);

/**
 * Trigger kernel execution.
 *
 * Asserts the start signal. The kernel begins processing immediately.
 * This function returns as soon as the start signal is sent (non-blocking).
 *
 * @param handle   Device handle
 * @return FLASH_ATTN_OK on success
 */
flash_attn_error_t flash_attn_start(flash_attn_handle_t handle);

/**
 * Wait for kernel completion.
 *
 * Polls the done signal (or blocks on interrupt if available).
 * Returns when the kernel signals completion.
 *
 * @param handle      Device handle
 * @param timeout_ms  Maximum wait time in milliseconds (0 = infinite)
 * @return FLASH_ATTN_OK on completion, FLASH_ATTN_ERR_TIMEOUT on timeout
 */
flash_attn_error_t flash_attn_wait(
    flash_attn_handle_t handle,
    uint32_t timeout_ms);

/**
 * Read kernel status after completion.
 *
 * @param handle   Device handle
 * @param status   Output: checksum and optional cycle count
 * @return FLASH_ATTN_OK on success
 */
flash_attn_error_t flash_attn_read_status(
    flash_attn_handle_t handle,
    flash_attn_status_t* status);

/* --------------------------------------------------------------------------
 * Convenience: full inference in one call
 * -------------------------------------------------------------------------- */

/**
 * Run complete Flash Attention inference.
 *
 * Equivalent to: load_inputs -> configure -> start -> wait -> read_output.
 *
 * @param handle   Device handle
 * @param seq_len  Number of tokens
 * @param host_q   Input Q [seq_len][64], 16-bit fixed-point
 * @param host_k   Input K [seq_len][64], 16-bit fixed-point
 * @param host_v   Input V [seq_len][64], 16-bit fixed-point
 * @param host_o   Output O [seq_len][64], 16-bit fixed-point
 * @param status   Output: checksum for verification (may be NULL)
 * @return FLASH_ATTN_OK on success
 */
flash_attn_error_t flash_attn_run(
    flash_attn_handle_t handle,
    uint32_t seq_len,
    const void* host_q,
    const void* host_k,
    const void* host_v,
    void* host_o,
    flash_attn_status_t* status);

#ifdef __cplusplus
}
#endif

#endif /* FLASH_ATTN_API_H */
