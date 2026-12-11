#!/usr/bin/env python3
"""Dequantize converted Wan q8 shards back to float32 tensors (the weights of the EXACT TWIN).

Producer: qis-wan-dequant. MLX affine, group 64, 8 bit: the packed uint32 words hold four little-endian bytes (element j of a group
is byte j of the group's words); value = q * scale + bias with scale/bias stored as bf16 and applied in float32. Non-quantized tensors are
passed through (cast to float32). Tensors are dequantized exactly as the engine's fp32 compute path reads them.

usage: wan_dequant.py <out.safetensors> [--only-prefix P ...] <shard.safetensors> ...
"""
import sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def dequant(wq, scales, biases, group=64, bits=8):
    assert bits == 8
    out, words = wq.shape
    q = wq.contiguous().view(torch.uint8).reshape(out, words * 4).to(torch.float32)  # little-endian bytes
    g = q.reshape(out, -1, group)
    return (g * scales.to(torch.float32).unsqueeze(-1) + biases.to(torch.float32).unsqueeze(-1)).reshape(out, -1)

def load_dequantized(paths, keep=None):
    raw = {}
    for p in paths:
        with safe_open(p, "pt") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)
    out = {}
    for k, v in raw.items():
        if k.endswith(".scales") or k.endswith(".biases") and k[:-7] + ".scales" in raw:
            continue
        if keep is not None and not keep(k):
            continue
        base = k[:-7]
        if k.endswith(".weight") and base + ".scales" in raw:
            out[k] = dequant(v, raw[base + ".scales"], raw[base + ".biases"])
        else:
            out[k] = v.to(torch.float32) if v.is_floating_point() else v
    return out

if __name__ == "__main__":
    out = sys.argv[1]
    t = load_dequantized(sys.argv[2:])
    save_file(t, out, metadata={"producer": "qis-wan-dequant"})
    print(len(t), "tensors ->", out)
