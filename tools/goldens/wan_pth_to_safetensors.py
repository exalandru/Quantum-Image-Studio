#!/usr/bin/env python3
"""Wan 2.2 checkpoints (.pth pickles) -> safetensors, tensor for tensor, dtype preserved.

Producer: qis-wan-pth-to-safetensors. The Swift converter reads safetensors only (no pickle in the engine).
usage: wan_pth_to_safetensors.py <in.pth> <out.safetensors> [vae2.1|vae2.2]

For a VAE the per-channel latent statistics that the OFFICIAL wrapper carries as Python literals (`Wan2_1_VAE.mean/std`, `Wan2_2_VAE.mean/std`;
latents are normalised as (mu - mean) / std and decoded as z * std + mean) are stored next to the weights as float32 tensors `latents_mean` and
`latents_std`, read from the official class (pinned commit), so the engine carries no copied numbers.
"""
import sys, os
import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else None
sd = torch.load(src, map_location="cpu", weights_only=True)
assert isinstance(sd, dict), type(sd)
out = {k: v.contiguous() for k, v in sd.items()}
if kind:
    sys.path.insert(0, (os.environ.get("QIS_WAN_REF") or (os.environ.get("QUANTUM_DEV_DATA") and os.path.join(os.environ["QUANTUM_DEV_DATA"], "QIS/ref/wan22")) or sys.exit("set QIS_WAN_REF (or QUANTUM_DEV_DATA) to the Wan 2.2 reference checkout")))
    torch.cuda.current_device = lambda: 0   # import shim, see wan_capture.py
    import types, importlib
    for _ in range(20):
        try:
            importlib.import_module("wan")
            break
        except ModuleNotFoundError as e:
            if e.name.split(".")[0] in ("torch", "einops", "diffusers", "numpy", "wan"):
                raise
            m = types.ModuleType(e.name)
            m.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith('__') else type(n, (), {})
            sys.modules[e.name] = m
    if kind == "vae2.1":
        from wan.modules.vae2_1 import Wan2_1_VAE as V
        w = V(z_dim=16, vae_pth=src, device="cpu")
    elif kind == "vae2.2":
        from wan.modules.vae2_2 import Wan2_2_VAE as V
        w = V(z_dim=48, c_dim=160, vae_pth=src, device="cpu")
    else:
        raise SystemExit("kind must be vae2.1 or vae2.2")
    # both wrappers keep `self.scale = [mean, 1.0 / std]`
    out["latents_mean"] = w.scale[0].detach().float().contiguous()
    out["latents_std"] = (1.0 / w.scale[1]).detach().float().contiguous()
save_file(out, dst, metadata={"producer": "qis-wan-pth-to-safetensors", "source": src.split("/")[-1], "format": "pt"})
dt = {}
for v in out.values():
    dt[str(v.dtype)] = dt.get(str(v.dtype), 0) + v.numel()
print(len(out), "tensors", dt)
