/**
 * flash_attn_host.c — Host-side runtime for Flash Attention FPGA accelerator.
 *
 * This is a reference implementation of the programming model defined in
 * flash_attn_api.h. On AWS F2, it uses XDMA file descriptors for DMA
 * transfers and MMIO register access.
 *
 * Build:
 *   gcc -O2 -o flash_attn_host flash_attn_host.c -I.
 *
 * Usage:
 *   sudo ./flash_attn_host <slot> [seq_len]
 *
 * This file serves as a build artifact demonstrating the connection between
 * the HLS kernel source (FlashAttnKernel.h) and the host software layer.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "flash_attn_api.h"

/* --------------------------------------------------------------------------
 * Device handle internals
 * -------------------------------------------------------------------------- */

struct flash_attn_device {
    int user_fd;     /* /dev/xdma0_user — register MMIO */
    int h2c_fd;      /* /dev/xdma0_h2c_0 — host-to-card DMA */
    int c2h_fd;      /* /dev/xdma0_c2h_0 — card-to-host DMA */
    void* user_map;  /* mmap'd BAR region for registers */
};

/* --------------------------------------------------------------------------
 * Lifecycle
 * -------------------------------------------------------------------------- */

flash_attn_error_t flash_attn_init(int slot, flash_attn_handle_t* handle) {
    char path[64];
    struct flash_attn_device* dev = calloc(1, sizeof(*dev));
    if (!dev) return FLASH_ATTN_ERR_DEVICE;

    /* Open XDMA user (register) device */
    snprintf(path, sizeof(path), "/dev/xdma%d_user", slot);
    dev->user_fd = open(path, O_RDWR | O_SYNC);
    if (dev->user_fd < 0) {
        fprintf(stderr, "Cannot open %s: %s\n", path, strerror(errno));
        fprintf(stderr, "  (Expected on non-FPGA machines. "
                "This is a reference implementation.)\n");
        free(dev);
        return FLASH_ATTN_ERR_DEVICE;
    }

    /* Open DMA channels */
    snprintf(path, sizeof(path), "/dev/xdma%d_h2c_0", slot);
    dev->h2c_fd = open(path, O_WRONLY);

    snprintf(path, sizeof(path), "/dev/xdma%d_c2h_0", slot);
    dev->c2h_fd = open(path, O_RDONLY);

    if (dev->h2c_fd < 0 || dev->c2h_fd < 0) {
        fprintf(stderr, "Cannot open DMA channels\n");
        close(dev->user_fd);
        if (dev->h2c_fd >= 0) close(dev->h2c_fd);
        if (dev->c2h_fd >= 0) close(dev->c2h_fd);
        free(dev);
        return FLASH_ATTN_ERR_DMA;
    }

    *handle = dev;
    return FLASH_ATTN_OK;
}

void flash_attn_cleanup(flash_attn_handle_t handle) {
    if (!handle) return;
    if (handle->user_fd >= 0) close(handle->user_fd);
    if (handle->h2c_fd >= 0) close(handle->h2c_fd);
    if (handle->c2h_fd >= 0) close(handle->c2h_fd);
    free(handle);
}

/* --------------------------------------------------------------------------
 * Register I/O (MMIO through XDMA user device)
 * -------------------------------------------------------------------------- */

static flash_attn_error_t reg_write(flash_attn_handle_t dev, uint32_t offset, uint32_t value) {
    if (pwrite(dev->user_fd, &value, 4, offset) != 4) {
        return FLASH_ATTN_ERR_DEVICE;
    }
    return FLASH_ATTN_OK;
}

static flash_attn_error_t reg_read(flash_attn_handle_t dev, uint32_t offset, uint32_t* value) {
    if (pread(dev->user_fd, value, 4, offset) != 4) {
        return FLASH_ATTN_ERR_DEVICE;
    }
    return FLASH_ATTN_OK;
}

/* --------------------------------------------------------------------------
 * DMA transfers
 *
 * Each transfer is a sequential write/read to the XDMA character device
 * at the appropriate HBM offset. The XDMA driver handles PCIe TLP
 * packetization and burst formation automatically.
 * -------------------------------------------------------------------------- */

static flash_attn_error_t dma_h2c(flash_attn_handle_t dev,
                                   const void* host_buf,
                                   uint64_t fpga_addr,
                                   size_t nbytes) {
    ssize_t written = pwrite(dev->h2c_fd, host_buf, nbytes, fpga_addr);
    if (written != (ssize_t)nbytes) {
        fprintf(stderr, "DMA H2C: expected %zu, wrote %zd\n", nbytes, written);
        return FLASH_ATTN_ERR_DMA;
    }
    return FLASH_ATTN_OK;
}

static flash_attn_error_t dma_c2h(flash_attn_handle_t dev,
                                   void* host_buf,
                                   uint64_t fpga_addr,
                                   size_t nbytes) {
    ssize_t rd = pread(dev->c2h_fd, host_buf, nbytes, fpga_addr);
    if (rd != (ssize_t)nbytes) {
        fprintf(stderr, "DMA C2H: expected %zu, read %zd\n", nbytes, rd);
        return FLASH_ATTN_ERR_DMA;
    }
    return FLASH_ATTN_OK;
}

/* --------------------------------------------------------------------------
 * API implementation
 * -------------------------------------------------------------------------- */

flash_attn_error_t flash_attn_load_inputs(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg,
    const void* host_q,
    const void* host_k,
    const void* host_v)
{
    size_t nbytes = cfg->seq_len * FLASH_ATTN_HEAD_DIM * FLASH_ATTN_DATA_BYTES;
    flash_attn_error_t err;

    err = dma_h2c(handle, host_q, FLASH_ATTN_HBM_Q_BASE, nbytes);
    if (err) return err;
    err = dma_h2c(handle, host_k, FLASH_ATTN_HBM_K_BASE, nbytes);
    if (err) return err;
    err = dma_h2c(handle, host_v, FLASH_ATTN_HBM_V_BASE, nbytes);
    return err;
}

flash_attn_error_t flash_attn_read_output(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg,
    void* host_o)
{
    size_t nbytes = cfg->seq_len * FLASH_ATTN_HEAD_DIM * FLASH_ATTN_DATA_BYTES;
    return dma_c2h(handle, host_o, FLASH_ATTN_HBM_O_BASE, nbytes);
}

flash_attn_error_t flash_attn_configure(
    flash_attn_handle_t handle,
    const flash_attn_config_t* cfg)
{
    if (cfg->seq_len == 0 || cfg->seq_len > FLASH_ATTN_MAX_SEQ_LEN) {
        return FLASH_ATTN_ERR_INVALID;
    }
    return reg_write(handle, FLASH_ATTN_REG_CONFIG, cfg->seq_len);
}

flash_attn_error_t flash_attn_start(flash_attn_handle_t handle) {
    /* The start signal is directly wired in the RTL design.
       On AWS F2, this maps to a specific register write. */
    return reg_write(handle, FLASH_ATTN_REG_CONFIG + 4, 1);
}

flash_attn_error_t flash_attn_wait(flash_attn_handle_t handle, uint32_t timeout_ms) {
    uint32_t done = 0;
    struct timespec ts = {0, 1000000}; /* 1 ms poll interval */
    uint32_t elapsed = 0;

    while (!done) {
        reg_read(handle, FLASH_ATTN_REG_STATUS, &done);
        if (done) break;
        nanosleep(&ts, NULL);
        elapsed++;
        if (timeout_ms > 0 && elapsed >= timeout_ms) {
            return FLASH_ATTN_ERR_TIMEOUT;
        }
    }
    return FLASH_ATTN_OK;
}

flash_attn_error_t flash_attn_read_status(
    flash_attn_handle_t handle,
    flash_attn_status_t* status)
{
    return reg_read(handle, FLASH_ATTN_REG_STATUS, &status->checksum);
}

flash_attn_error_t flash_attn_run(
    flash_attn_handle_t handle,
    uint32_t seq_len,
    const void* host_q,
    const void* host_k,
    const void* host_v,
    void* host_o,
    flash_attn_status_t* status)
{
    flash_attn_error_t err;
    flash_attn_config_t cfg = { .seq_len = seq_len, .head_dim = FLASH_ATTN_HEAD_DIM };

    err = flash_attn_load_inputs(handle, &cfg, host_q, host_k, host_v);
    if (err) return err;

    err = flash_attn_configure(handle, &cfg);
    if (err) return err;

    err = flash_attn_start(handle);
    if (err) return err;

    err = flash_attn_wait(handle, 10000); /* 10s timeout */
    if (err) return err;

    err = flash_attn_read_output(handle, &cfg, host_o);
    if (err) return err;

    if (status) {
        err = flash_attn_read_status(handle, status);
    }
    return err;
}

/* --------------------------------------------------------------------------
 * Main: standalone test driver
 * -------------------------------------------------------------------------- */

static double get_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

int main(int argc, char* argv[]) {
    int slot = 0;
    uint32_t seq_len = 1024;

    if (argc >= 2) slot = atoi(argv[1]);
    if (argc >= 3) seq_len = (uint32_t)atoi(argv[2]);

    printf("Flash Attention FPGA Host Driver\n");
    printf("  Slot: %d, seq_len: %u, head_dim: %d\n", slot, seq_len, FLASH_ATTN_HEAD_DIM);

    /* Allocate page-aligned host buffers */
    size_t nbytes = seq_len * FLASH_ATTN_HEAD_DIM * FLASH_ATTN_DATA_BYTES;
    void* host_q = NULL;
    void* host_k = NULL;
    void* host_v = NULL;
    void* host_o = NULL;

    posix_memalign(&host_q, 4096, nbytes);
    posix_memalign(&host_k, 4096, nbytes);
    posix_memalign(&host_v, 4096, nbytes);
    posix_memalign(&host_o, 4096, nbytes);

    if (!host_q || !host_k || !host_v || !host_o) {
        fprintf(stderr, "Failed to allocate host buffers\n");
        return 1;
    }

    /* Initialize with deterministic pattern matching FlashAttnCore::InitExampleTensorBank */
    uint16_t* q16 = (uint16_t*)host_q;
    uint16_t* k16 = (uint16_t*)host_k;
    uint16_t* v16 = (uint16_t*)host_v;
    for (uint32_t i = 0; i < seq_len; i++) {
        for (int d = 0; d < FLASH_ATTN_HEAD_DIM; d++) {
            q16[i * FLASH_ATTN_HEAD_DIM + d] = (uint16_t)(((i + d) % 29) * 32);
            k16[i * FLASH_ATTN_HEAD_DIM + d] = (uint16_t)(((3 * i + d + 7) % 31) * 32);
            v16[i * FLASH_ATTN_HEAD_DIM + d] = (uint16_t)(((5 * i + 2 * d + 11) % 37) * 16);
        }
    }
    memset(host_o, 0, nbytes);

    /* Open FPGA device */
    flash_attn_handle_t handle = NULL;
    flash_attn_error_t err = flash_attn_init(slot, &handle);
    if (err != FLASH_ATTN_OK) {
        printf("  Device open failed (expected on non-FPGA machines).\n");
        printf("  This driver runs on AWS F2 instances with programmed FPGA.\n");
        printf("\n  Simulated flow (no hardware):\n");
        printf("    1. flash_attn_load_inputs: DMA %zu bytes Q+K+V to HBM\n", 3 * nbytes);
        printf("    2. flash_attn_configure:   seq_len=%u -> reg 0x%06X\n",
               seq_len, FLASH_ATTN_REG_CONFIG);
        printf("    3. flash_attn_start:       assert start signal\n");
        printf("    4. flash_attn_wait:        poll done register\n");
        printf("    5. flash_attn_read_output: DMA %zu bytes O from HBM\n", nbytes);
        printf("    6. flash_attn_read_status: read checksum from 0x%06X\n",
               FLASH_ATTN_REG_STATUS);
        printf("\n  Data movement summary:\n");
        printf("    H2D (PCIe):  %zu KB @ ~25 GB/s = %.1f us\n",
               3 * nbytes / 1024, 3.0 * nbytes / 25e9 * 1e6);
        printf("    Compute:     ~1000 us @ 250 MHz (estimated)\n");
        printf("    D2H (PCIe):  %zu KB @ ~25 GB/s = %.1f us\n",
               nbytes / 1024, (double)nbytes / 25e9 * 1e6);
        free(host_q); free(host_k); free(host_v); free(host_o);
        return 0;
    }

    /* Run full inference */
    flash_attn_status_t status = {0};
    double t0 = get_time_us();

    err = flash_attn_run(handle, seq_len, host_q, host_k, host_v, host_o, &status);

    double t1 = get_time_us();
    double elapsed_us = t1 - t0;

    if (err != FLASH_ATTN_OK) {
        fprintf(stderr, "Kernel execution failed: %d\n", err);
        flash_attn_cleanup(handle);
        free(host_q); free(host_k); free(host_v); free(host_o);
        return 1;
    }

    printf("\n  Results:\n");
    printf("    Checksum:    0x%08X\n", status.checksum);
    printf("    Wall time:   %.1f us (%.3f ms)\n", elapsed_us, elapsed_us / 1000.0);
    printf("    Status:      %s\n", status.checksum != 0 ? "PASS" : "FAIL (zero checksum)");

    flash_attn_cleanup(handle);
    free(host_q); free(host_k); free(host_v); free(host_o);
    return (status.checksum == 0) ? 1 : 0;
}
