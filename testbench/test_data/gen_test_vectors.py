#!/usr/bin/env python3
"""Generate test vectors for SystemC testbenches.

Produces:
  - packets.bin:  350 packets (200 normal + 50 scan + 100 normal)
  - weights.bin:  embedding + QKV projection + MLP weights

All values are quantized to ac_fixed<16, 6, true> format:
  6 integer bits + 10 fractional bits → scale factor 1024.
"""

import numpy as np
import struct
import os

np.random.seed(42)

NUM_FEATURES = 32
D = 64
MLP_HIDDEN = 128

def quantize_fp16_6(x):
    """Simulate ac_fixed<16, 6, true>: 6 integer bits, 10 fractional bits."""
    scale = 1024.0
    lo, hi = -32.0, 32.0 - 1.0 / scale
    return np.clip(np.round(x * scale) / scale, lo, hi)

def generate_normal_packet():
    features = np.zeros(NUM_FEATURES)
    features[0:4] = np.random.rand(4)
    features[4:8] = np.random.rand(4)
    features[8] = np.random.rand()
    features[9] = np.random.choice([80, 443, 8080]) / 65535.0
    features[10] = 0.024  # TCP
    features[11] = np.random.rand() * 0.5
    features[12] = 0.0  # normal flags
    features[13] = np.random.rand() * 0.5 + 0.3  # normal TTL
    features[14] = min(np.random.exponential(0.1), 1.0)  # inter-arrival
    features[15:] = np.random.randn(17) * 0.1
    return quantize_fp16_6(features)

def generate_scan_packet(port_idx):
    features = np.zeros(NUM_FEATURES)
    features[0:4] = [0.5, 0.5, 0.5, 0.5]  # fixed source
    features[4:8] = np.random.rand(4)
    features[8] = 0.8
    features[9] = port_idx / 65535.0  # sequential dst port
    features[10] = 0.024  # TCP
    features[11] = 0.0  # zero payload (SYN scan)
    features[12] = 0.5  # SYN flag
    features[13] = 0.1  # low TTL
    features[14] = 0.01  # regular fast interval
    features[15:] = np.zeros(17)
    return quantize_fp16_6(features)

# Generate packets
normal_packets = [generate_normal_packet() for _ in range(300)]
scan_packets = [generate_scan_packet(i) for i in range(50)]
all_packets = normal_packets[:200] + scan_packets + normal_packets[200:]

print(f"Generated {len(all_packets)} packets ({200} normal + {50} scan + {100} normal)")

# Save packets as binary (16-bit fixed-point)
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), 'packets.bin'), 'wb') as f:
    for pkt in all_packets:
        for val in pkt:
            fixed_val = int(round(val * 1024.0))
            fixed_val = max(-32768, min(32767, fixed_val))
            f.write(struct.pack('<h', fixed_val))

print(f"Saved packets.bin ({len(all_packets) * NUM_FEATURES * 2} bytes)")

# Generate weights (matching deterministic init in HLS modules)
W_embed = np.zeros((D, NUM_FEATURES))
W_q = np.zeros((D, D))
W_k = np.zeros((D, D))
W_v = np.zeros((D, D))

for r in range(D):
    for c in range(NUM_FEATURES):
        W_embed[r, c] = ((r + c) % 17) * 0.015625
    for c in range(D):
        W_q[r, c] = ((r + c + 3) % 19) * 0.015625
        W_k[r, c] = ((r + c + 7) % 23) * 0.015625
        W_v[r, c] = ((r + c + 11) % 29) * 0.015625

W1 = np.zeros((MLP_HIDDEN, D))
b1 = np.zeros(MLP_HIDDEN)
W2 = np.zeros(MLP_HIDDEN)
b2 = 0.0

for r in range(MLP_HIDDEN):
    for c in range(D):
        W1[r, c] = ((r + c + 5) % 13) * 0.015625
    W2[r] = ((r + 3) % 11) * 0.015625

# Save weights
def save_weights(filename, *arrays):
    with open(filename, 'wb') as f:
        for arr in arrays:
            flat = arr.flatten()
            for val in flat:
                fixed_val = int(round(val * 1024.0))
                fixed_val = max(-32768, min(32767, fixed_val))
                f.write(struct.pack('<h', fixed_val))

save_weights(
    os.path.join(os.path.dirname(__file__), 'weights.bin'),
    W_embed, W_q, W_k, W_v, W1, b1, W2, np.array([b2])
)

total_weight_bytes = (D * NUM_FEATURES + 3 * D * D + MLP_HIDDEN * D + MLP_HIDDEN + MLP_HIDDEN + 1) * 2
print(f"Saved weights.bin ({total_weight_bytes} bytes)")

# Quick verification: run one embedding projection
test_pkt = all_packets[0]
embed = quantize_fp16_6(W_embed @ test_pkt)
q = quantize_fp16_6(W_q @ embed)
k = quantize_fp16_6(W_k @ embed)
v = quantize_fp16_6(W_v @ embed)
print(f"\nVerification — first packet:")
print(f"  Q[0:4] = {q[:4]}")
print(f"  K[0:4] = {k[:4]}")
print(f"  V[0:4] = {v[:4]}")
print(f"  Q norm = {np.linalg.norm(q):.4f}")
