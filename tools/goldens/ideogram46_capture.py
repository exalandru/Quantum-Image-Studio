"""Dump Ideogram 4.6 dev goldens from the PyTorch reference, the ground truth of the MLX Swift port.

Dev tooling only. Run part by part (`--part vae`, `prompt`, `text`, `refs`, `block`, `sampler`, `e2e`); every part that comes out of a pipeline call reruns the pipeline. It needs a torch environment (torch, transformers >= 5.8, safetensors, pillow, numpy, opencv-python-headless):
the mflux virtualenv (`build/goldens-venv`) is MLX-only and has no 4.6 model, so a separate venv is required, e.g.

    uv venv --python 3.12 build/ideo46-venv && uv pip install --python build/ideo46-venv/bin/python torch "transformers>=5.8" safetensors pillow numpy opencv-python-headless accelerate einops sentencepiece requests peft bitsandbytes
    git -C <ref-repo> rev-parse HEAD     # a clone of github.com/ideogram-oss/ideogram4.6 (--ref-repo, else $QUANTUM_DEV_DATA/QIS/ref/ideogram46); must print 8d4685de27e2ba222dee8c757842c923f4cbb67d

    build/ideo46-venv/bin/python tools/goldens/ideogram46_capture.py --part all --device mps --dtype bf16 \\
        --out $QUANTUM_DEV_DATA/QIS/goldens/ideogram46

Reference: github.com/ideogram-oss/ideogram4.6 @ 8d4685de (src/ideogram4/*), weights `ideogram-ai/Ideogram-4.6-dev` @ 3293483f read from the local
directory (`--weights`). Nothing here touches the network.

Method. The reference pipeline is run unmodified; its methods are wrapped to record what goes in and out (the same pattern as
the capture scripts of the other families, which wrap mflux). Tensors are written as float32 / int64 safetensors (`save_file`, contiguous), except PNGs.

Parts (`--part`, repeatable or `all`):
  prompt   token ids, text positions, position ids, segment ids, indicator for a text-to-image prompt and for an edit prompt with two references
  text     the 13 tapped Qwen3-VL layers for the text positions only, the stacked `llm_features` (L_text, 53248), layers 0 and 35 separately
  refs     per reference: input PNG (kept), VAE encoder moments, normalized latents, reference tokens (N_ref, 512), reference position ids, indicator
  vae      VAE decode of a fixed latent (float output and uint8), and VAE encode of both reference fixtures
  block    transformer, one call: inputs and velocity; the INPUT and OUTPUT of all 34 blocks (512 px) and of blocks 0 and 33 (1024 px)
  sampler  t / s values of the 12 steps (mu 1.25, std 2.25, alpha 0.25) at 512 and 1024, z0, the packed z at each step and z after the last step
  e2e      text-to-image 512 and 1024 (seed 42), edit at the size of `fixtures/edit_ref_landscape.png` with snapback off then on (PNG + tensors)

Exact parts (`--part exact-vae|exact-transformer|exact-text`, written under `<out>/exact/`; they do not touch the bf16 goldens). The "q8 twin":
the official reference, unmodified, in float32 on the CPU, fed the tensors of the bf16 goldens, with the weights of the CONVERTED model
(`--converted`, a directory written by `qis-bench convert ideogram46`) loaded into it: every quantized Linear is dequantized from the
converted safetensors bytes (`mx.dequantize` on float32 scales and biases), every dense tensor is copied. The Swift port in float32 holds
exactly these weights, so its output must match the twin up to float32 rounding (the Ideogram 4 precedent: relative L2 1e-5).
  exact-vae          official VAE weights (unquantized) in float32: decode of the fixed 512 latent, encode of both reference fixtures (moments + tokens)
  exact-transformer  twin transformer on the golden inputs of `t2i_512` and `edit_nosnap`: input and output of all 34 blocks, the velocity, the rotary tables (cos, sin, inv_freq)
  exact-substeps     (localisation) input and output of every sub-module of blocks 1, 10 and 22 of the twin on the `t2i_512` call, plus q, k, v and the
                     attention output at the scaled-dot-product call (recorded by wrapping the reference's functions, never by editing them)
  exact-sensitivity  (evidence) the twin run again with the input of block 0 multiplied by 1 + 6e-8 * N(0, 1) (about half a float32 ulp): how far such a
                     rounding-level perturbation moves every block output and the velocity (`exact/sensitivity.json`)
  exact-sampler      twin velocity of the 12 sampler calls of `t2i_512` (image tokens), fed the golden `z_in_NN` and the golden schedule
  exact-text         twin Qwen3-VL language model: embedding output, the 13 taps and the stacked features for the text positions of `t2i_512` and `edit_nosnap`

Noise: torch and MLX random streams are not the same. `z0` (float32, (1, N, 128)) is saved and fed to the Swift port; the Swift tests never
rely on RNG parity.

Devices. `--device cpu --dtype fp32` is the exact reference for single blocks (one block is 264 M parameters, 1.06 GB in fp32) but the whole
transformer in fp32 is 37 GB and the text encoder 33 GB: run them one at a time and never beside a training job. `--device mps --dtype bf16`
is the full-model run (DiT 18.6 GB, TE 16.3 GB, loaded one after the other).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PINNED_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
PINNED_WEIGHTS_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


DEFAULT_REF_REPO_REL = "QIS/ref/ideogram46"
DEFAULT_WEIGHTS_REL = "Ideogram46/Ideogram-4.6-dev"
ALL_PARTS = ("prompt", "text", "refs", "vae", "block", "sampler", "e2e")
EXACT_PARTS = ("exact-vae", "exact-transformer", "exact-text", "exact-substeps", "exact-sensitivity", "exact-sampler")
DEFAULT_CONVERTED_REL = "QIS/converted/ideogram46-parity"   # below $QUANTUM_DEV_DATA

SEED = 42
PROMPT_T2I = (
    '{"high_level_description": "A retro synthwave concert poster with the title NIGHT DRIVE in neon pink letters over a purple sunset and a '
    'chrome convertible.", "compositional_deconstruction": {"background": "Purple to orange gradient sky with a striped neon sun.", '
    '"elements": [{"type": "text", "bbox": [80, 100, 220, 900], "text": "NIGHT DRIVE", "desc": "Huge neon pink retro script."}, '
    '{"type": "obj", "bbox": [520, 150, 900, 850], "desc": "Chrome convertible seen from behind on a grid highway."}]}}'
)
PROMPT_EDIT = (
    '{"instruction_caption": {"high_level_instruction": "Make the sky a deep purple sunset.", "content_change_instructions": '
    '[{"type": "recolor", "desc": "The sky becomes deep purple with orange near the horizon."}], "content_that_stay_the_same": '
    '[{"type": "obj", "desc": "Everything below the horizon."}], "style_change_instructions": [], "style_that_stay_the_same": '
    '[{"type": "lighting", "desc": "Soft natural light."}]}}'
)
FIXTURES = HERE / "fixtures"
REFERENCES = [FIXTURES / "edit_ref_landscape.png", FIXTURES / "edit_ref_portrait.png"]


def check_reference_checkout(ref_repo: Path) -> str:
    head = subprocess.run(["git", "-C", str(ref_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != PINNED_COMMIT:
        sys.exit(f"reference checkout is at {head}, expected {PINNED_COMMIT}")
    return head


def to_np(t):
    import torch

    if isinstance(t, torch.Tensor):
        t = t.detach().cpu()
        if t.dtype in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8, torch.bool):
            return np.ascontiguousarray(t.numpy().astype(np.int64))
        return np.ascontiguousarray(t.to(torch.float32).numpy())
    return np.ascontiguousarray(np.asarray(t))


def save(path: Path, tensors: dict) -> None:
    from safetensors.numpy import save_file

    out = {k: to_np(v) for k, v in tensors.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(path))
    print(f"  wrote {path.name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in out.items()))


class Recorder:
    """Wraps the pipeline's methods and the transformer to record what the Swift port must reproduce."""

    def __init__(self, pipe, keep_blocks: set[int] | None):
        import torch

        self.pipe = pipe
        self.torch = torch
        self.keep_blocks = keep_blocks  # None = every block
        self.calls: list[dict] = []  # one entry per transformer call
        self.encode: dict = {}
        self.inputs: dict = {}
        self.final_z = None
        self.block_io: dict[int, dict] = {}
        self._install()

    def _install(self) -> None:
        torch = self.torch
        pipe = self.pipe
        rec = self

        orig_build = pipe._build_inputs

        def build_inputs(*a, **k):
            r = orig_build(*a, **k)
            rec.inputs = {key: v for key, v in r.items() if isinstance(v, torch.Tensor)}
            rec.inputs.update({f"meta.{key}": int(v) for key, v in r.items() if isinstance(v, int)})
            return r

        pipe._build_inputs = build_inputs

        orig_encode = pipe._encode_text

        def encode_text(token_ids, text_position_ids, indicator):
            out = orig_encode(token_ids, text_position_ids, indicator)
            rec.encode["llm_features_full"] = out
            return out

        pipe._encode_text = encode_text

        orig_taps = pipe._get_qwen3_vl_embeddings

        def taps(token_ids, attention_mask, pos_2d):
            out = orig_taps(token_ids, attention_mask, pos_2d)
            rec.encode["taps"] = [t.detach() for t in out]
            return out

        pipe._get_qwen3_vl_embeddings = taps

        tr = pipe.conditional_transformer
        orig_forward = tr.forward

        def forward(**kw):
            idx = len(rec.calls)
            entry = {"in": {k: v.detach() for k, v in kw.items() if isinstance(v, torch.Tensor)}}
            rec.calls.append(entry)
            out = orig_forward(**kw)
            entry["out"] = out.detach()
            return out

        tr.forward = forward

        # Per-block input and output of the FIRST transformer call only.
        for i, layer in enumerate(tr.layers):
            if rec.keep_blocks is not None and i not in rec.keep_blocks:
                continue

            def hook(module, args, kwargs, output, i=i):
                if len(rec.calls) != 1 or i in rec.block_io:
                    return
                x = args[0] if args else kwargs["x"]
                rec.block_io[i] = {"in": x.detach(), "out": output.detach()}

            layer.register_forward_hook(hook, with_kwargs=True)

        orig_decode = pipe._decode

        def decode(z, *, grid_h, grid_w):
            rec.final_z = z.detach()
            return orig_decode(z, grid_h=grid_h, grid_w=grid_w)

        pipe._decode = decode


def load_pipeline(args):
    import torch
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    if args.device == "mps":
        # The reference schedule evaluates in float64, which MPS does not support, and the pipeline hands it a device tensor.
        # Evaluate the unchanged schedule on the CPU; the values are identical.
        import ideogram4.pipeline_ideogram4_6 as ref_pipeline

        real_schedule = ref_pipeline.get_schedule_for_resolution

        class CpuSchedule:
            def __init__(self, inner):
                self.inner = inner

            def __call__(self, t):
                return self.inner(t.cpu()).to(t.device)

        ref_pipeline.get_schedule_for_resolution = lambda *a, **k: CpuSchedule(real_schedule(*a, **k))
    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    return Ideogram4_6Pipeline.from_pretrained(config=config, device=args.device, dtype=dtype)


def schedule_values(height: int, width: int, steps: int = 12, mu: float = 1.25, std: float = 2.25, alpha: float = 0.25):
    import torch
    from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

    schedule = get_schedule_for_resolution((height, width), known_mean=mu, std=std, alpha=alpha)
    intervals = make_step_intervals(steps)
    t = [float(schedule(intervals[i + 1].unsqueeze(0)).item()) for i in range(steps)]
    s = [float(schedule(intervals[i].unsqueeze(0)).item()) for i in range(steps)]
    return intervals, t, s


def run_one(pipe, args, *, name: str, prompt: str, size: tuple[int, int] | None, refs, snapback: bool, keep_blocks, out_dir: Path, parts: set[str]):
    """One pipeline call with recording; writes the tensors of the requested parts."""
    from PIL import Image

    rec = Recorder(pipe, keep_blocks)
    images = [Image.open(p).convert("RGB") for p in refs]
    height, width = (None, None) if size is None else (size[1], size[0])
    t0 = time.perf_counter()
    out = pipe(
        prompt,
        reference_images=[images] if images else None,
        height=height,
        width=width,
        seed=SEED,
        snapback=snapback,
    )
    seconds = time.perf_counter() - t0
    out[0].save(out_dir / f"{name}.png")
    meta = {"name": name, "seconds": round(seconds, 1), "snapback": snapback, "refs": [p.name for p in refs], "seed": SEED, "transformer_calls": len(rec.calls)}

    first = rec.calls[0]
    inp = rec.inputs
    if "prompt" in parts:
        import torch

        save(out_dir / f"{name}.prompt.safetensors", {k: v for k, v in inp.items() if isinstance(v, torch.Tensor) and k != "ref_latents"})
    if "text" in parts:
        n_text = int((inp["indicator"][0] == 3).sum())
        taps = [t[0, :n_text] for t in rec.encode["taps"]]
        tensors = {f"tap_{i:02d}": t for i, t in zip(pipe_layers(), taps)}
        tensors["llm_features"] = rec.encode["llm_features_full"][0, :n_text]
        save(out_dir / f"{name}.text.safetensors", tensors)
    if "refs" in parts and refs:
        ref_idx = (inp["indicator"][0] == 5).nonzero().flatten()
        save(
            out_dir / f"{name}.refs.safetensors",
            {"ref_latents": inp["ref_latents"][0, ref_idx], "ref_position_ids": inp["position_ids"][0, ref_idx], "ref_indicator": inp["indicator"][0, ref_idx]},
        )
    if "block" in parts:
        tensors = {f"in.{k}": v for k, v in first["in"].items()}
        tensors["velocity"] = first["out"]
        for i, io in sorted(rec.block_io.items()):
            tensors[f"block_{i:02d}.in"] = io["in"]
            tensors[f"block_{i:02d}.out"] = io["out"]
        save(out_dir / f"{name}.transformer.safetensors", tensors)
    if "sampler" in parts:
        h, w = (int(inp["meta.grid_h"]) * 16, int(inp["meta.grid_w"]) * 16)
        intervals, t, s = schedule_values(h, w)
        cond_len = int(inp["meta.cond_len"])
        tensors = {"intervals": intervals, "t_values": np.array(t, dtype=np.float32), "s_values": np.array(s, dtype=np.float32)}
        for i, call in enumerate(rec.calls):
            tensors[f"z_in_{i:02d}"] = call["in"]["x"][:, cond_len:]
            tensors[f"v_{i:02d}"] = call["out"][:, cond_len:]
        tensors["z_final"] = rec.final_z
        tensors["z0"] = rec.calls[0]["in"]["x"][:, cond_len:]
        save(out_dir / f"{name}.sampler.safetensors", tensors)
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  {name}: {seconds:.1f}s, {len(rec.calls)} transformer calls")
    return rec


def pipe_layers():
    from ideogram4.constants import QWEN3_VL_ACTIVATION_LAYERS

    return QWEN3_VL_ACTIVATION_LAYERS


def vae_part(pipe, out_dir: Path) -> None:
    """VAE decode of a fixed latent and VAE encode of both reference fixtures."""
    import torch
    from PIL import Image

    g = torch.Generator(device="cpu").manual_seed(SEED)
    for side in (512, 1024):
        z = torch.randn(1, (side // 16) ** 2, 128, generator=g).to(pipe.device)
        grid = side // 16
        z_dev = z * pipe.latent_scale + pipe.latent_shift
        decoded = pipe.autoencoder.decoder(
            z_dev.view(1, grid, grid, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).contiguous().view(1, 32, grid * 2, grid * 2).to(pipe.dtype)
        ).float()
        uint8 = ((decoded.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
        save(out_dir / f"vae_decode_{side}.safetensors", {"latent_packed": z, "decoded": decoded, "uint8": uint8})
    for path in REFERENCES:
        image = Image.open(path).convert("RGB")
        w, h = pipe._snap_reference_size(image.size)
        if (w, h) != image.size:
            image = image.resize((w, h), Image.Resampling.BICUBIC)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1)[None].to(pipe.device, torch.float32)
        x = pixels / 127.5 - 1.0
        moments = pipe.autoencoder.encoder(x.to(pipe.dtype))
        tokens, grid = pipe._encode_reference_image(Image.open(path))
        save(
            out_dir / f"vae_encode_{path.stem}.safetensors",
            {"input": x, "moments": moments, "ref_tokens": tokens, "grid": torch.tensor(grid)},
        )



# ---------------------------------------------------------------------------------------------------------------------------------------
# Exact parts: the float32 CPU reference, optionally holding the weights of the converted (quantized) model
# ---------------------------------------------------------------------------------------------------------------------------------------


def converted_tensors(converted: Path, component: str):
    """Yields (name, mx.array) of every tensor of a converted component (all shards), lazily loaded."""
    import mlx.core as mx

    for shard in sorted((converted / component).glob("*.safetensors")):
        for name, array in mx.load(str(shard)).items():
            yield name, array


def load_converted_into(module, converted: Path, component: str, *, name_prefix: str = "", skip_missing_ok: tuple[str, ...] = ()) -> dict:
    """Overwrites the parameters of `module` with the weights of the converted model, as float32.

    A quantized Linear (`X.weight` uint32 + `X.scales` + `X.biases`) is dequantized by MLX from the stored bytes with its scales and biases
    widened to float32 (the group size and bit width come from the stored shapes and are checked against `qis-model.json`), so the
    product `scales * q + biases` is evaluated in float32. Every other tensor is copied. Returns a coverage report; any parameter of the
    module that the converted model does not provide, or the converted model provides but the module lacks, is listed.
    """
    import mlx.core as mx
    import torch

    manifest = json.loads((converted / "qis-model.json").read_text())
    comp = manifest["components"][component]
    bits, group = int(comp["bits"]), int(comp["groupSize"])
    params = dict(module.state_dict())
    seen: set[str] = set()
    quantized = dense = 0
    tensors = dict(converted_tensors(converted, component))
    for name in sorted(tensors):
        if name.endswith(".scales") or name.endswith(".biases") and name[: -len(".biases")] + ".scales" in tensors:
            continue
        if name.endswith(".weight") and name[: -len(".weight")] + ".scales" in tensors:
            prefix = name[: -len(".weight")]
            wq, scales, qb = tensors[name], tensors[prefix + ".scales"], tensors[prefix + ".biases"]
            assert wq.shape[-1] * 32 // bits == scales.shape[-1] * group, (name, wq.shape, scales.shape, bits, group)
            full = mx.dequantize(wq, scales.astype(mx.float32), qb.astype(mx.float32), group_size=group, bits=bits)
            assert full.dtype == mx.float32, full.dtype
            value = torch.from_numpy(np.array(full))
            quantized += 1
        else:
            value = torch.from_numpy(np.array(tensors[name].astype(mx.float32)))
            dense += 1
        target = name_prefix + name
        if target not in params:
            seen.add("EXTRA " + target)
            continue
        assert tuple(params[target].shape) == tuple(value.shape), (target, params[target].shape, value.shape)
        with torch.no_grad():
            params[target].copy_(value)
        seen.add(target)
    missing = sorted(k for k in params if k not in seen and not any(k.endswith(s) or k.startswith(s) for s in skip_missing_ok))
    extra = sorted(k for k in seen if k.startswith("EXTRA "))
    print(f"  converted {component}: bits {bits} group {group}, {quantized} quantized Linears dequantized, {dense} dense tensors copied, "
          f"{len(missing)} parameters not provided, {len(extra)} converted tensors without a parameter")
    if missing:
        print("   not provided (first 10):", missing[:10])
    if extra:
        print("   no parameter (first 10):", extra[:10])
    return {"quantized": quantized, "dense": dense, "missing": missing, "extra": extra, "bits": bits, "group": group}


def exact_vae_part(args, out_dir: Path) -> None:
    """Float32 CPU: official (unquantized) VAE; decode of the fixed 512 latent and encode of both reference fixtures."""
    import torch
    from PIL import Image
    from safetensors.numpy import load_file
    from types import SimpleNamespace
    from ideogram4.latent_norm import get_latent_norm
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig, _load_autoencoder, _resolve_weights_file

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    ae = _load_autoencoder(_resolve_weights_file(config.weights_repo, config.autoencoder_filename), torch.device("cpu"), torch.float32)
    shift, scale = get_latent_norm()
    exact = out_dir / "exact"
    # The pipeline's own `_encode_reference_image` / decode arithmetic, called unbound on a minimal holder (no text encoder, no transformer).
    pipe = Ideogram4_6Pipeline.__new__(Ideogram4_6Pipeline)
    pipe.autoencoder, pipe.config, pipe.device, pipe.dtype = ae, config, torch.device("cpu"), torch.float32
    pipe.latent_shift, pipe.latent_scale = shift, scale
    pipe.conditional_transformer = SimpleNamespace(config=Ideogram4_6Config())  # `_ae_channels` reads in_channels only
    with torch.no_grad():
        g = load_file(str(out_dir / "vae_decode_512.safetensors"))
        z = torch.from_numpy(g["latent_packed"])
        grid = 512 // 16
        z_dev = z * pipe.latent_scale + pipe.latent_shift
        decoded = ae.decoder(z_dev.view(1, grid, grid, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).contiguous().view(1, 32, grid * 2, grid * 2))
        save(exact / "vae_decode_512.safetensors", {"latent_packed": z, "decoded": decoded})
        for path in REFERENCES:
            image = Image.open(path).convert("RGB")
            w, h = pipe._snap_reference_size(image.size)
            if (w, h) != image.size:
                image = image.resize((w, h), Image.Resampling.BICUBIC)
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1)[None].to(torch.float32)
            x = pixels / 127.5 - 1.0
            moments = ae.encoder(x)
            tokens, grid_hw = pipe._encode_reference_image(Image.open(path))
            save(exact / f"vae_encode_{path.stem}.safetensors", {"input": x, "moments": moments, "ref_tokens": tokens, "grid": torch.tensor(grid_hw)})


def exact_transformer_part(args, out_dir: Path) -> None:
    """Float32 CPU twin transformer on the golden inputs: input and output of every block, and the velocity."""
    import torch
    from safetensors.numpy import load_file
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig, _build_transformer, _load_indexed_or_single_state_dict

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    sd = _load_indexed_or_single_state_dict(str(args.weights), config.conditional_index_filename)
    model = _build_transformer(Ideogram4_6Config(), sd, torch.device("cpu"), torch.float32)
    del sd
    report = load_converted_into(model, args.converted, "transformer")
    assert not report["missing"] and not report["extra"], report
    exact = out_dir / "exact"
    blocks: dict[int, dict] = {}

    def make_hook(i):
        def hook(module, a, kw, output):
            blocks[i] = {"in": (a[0] if a else kw["x"]).detach().numpy().copy(), "out": output.detach().numpy().copy()}

        return hook

    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(make_hook(i), with_kwargs=True)
    rotary: dict = {}
    model.rotary_emb.register_forward_hook(lambda m, a, o: rotary.update(cos=o[0].detach().numpy().copy(), sin=o[1].detach().numpy().copy()))
    for name in ("t2i_512", "edit_nosnap"):
        g = load_file(str(out_dir / f"{name}.transformer.safetensors"))
        kw = {k[len("in."):]: torch.from_numpy(v) for k, v in g.items() if k.startswith("in.")}
        blocks.clear()
        t0 = time.perf_counter()
        with torch.no_grad():
            v = model(**kw)
        tensors = {"velocity": v, "rotary.cos": rotary["cos"], "rotary.sin": rotary["sin"], "rotary.inv_freq": model.rotary_emb.inv_freq}
        for i, io in sorted(blocks.items()):
            tensors[f"block_{i:02d}.in"] = io["in"]
            tensors[f"block_{i:02d}.out"] = io["out"]
        save(exact / f"{name}.transformer.safetensors", tensors)
        print(f"  {name}: {time.perf_counter() - t0:.0f}s")


def exact_substeps_part(args, out_dir: Path) -> None:
    """Sub-step values of a few twin blocks, to localise a difference found by the per-block comparison."""
    import torch
    from safetensors.numpy import load_file
    import ideogram4.modeling_ideogram4_6 as modeling
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig, _build_transformer, _load_indexed_or_single_state_dict

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    sd = _load_indexed_or_single_state_dict(str(args.weights), config.conditional_index_filename)
    model = _build_transformer(Ideogram4_6Config(), sd, torch.device("cpu"), torch.float32)
    del sd
    report = load_converted_into(model, args.converted, "transformer")
    assert not report["missing"] and not report["extra"], report
    kept = (1, 10, 22)
    rec: dict[str, np.ndarray] = {}
    state = {"block": None}
    names = ("adaln_modulation", "attention_norm1", "attention.qkv", "attention.norm_q", "attention.norm_k", "attention.o", "attention_norm2",
             "ffn_norm1", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "ffn_norm2")

    def hook(tag):
        def fn(module, a, kw, output):
            rec[tag + ".in"] = (a[0] if a else next(iter(kw.values()))).detach().numpy().copy()
            rec[tag + ".out"] = output.detach().numpy().copy()
        return fn

    for i in kept:
        layer = model.layers[i]
        for n in names:
            module = layer.get_submodule(n)
            module.register_forward_hook(hook(f"b{i:02d}.{n}"), with_kwargs=True)

        def pre(module, a, kw, i=i):
            state["block"] = i
            rec[f"b{i:02d}.cos"] = kw["cos"].detach().numpy().copy()
            rec[f"b{i:02d}.sin"] = kw["sin"].detach().numpy().copy()
            rec[f"b{i:02d}.adaln_input"] = kw["adaln_input"].detach().numpy().copy()
            return None

        layer.register_forward_pre_hook(pre, with_kwargs=True)
        layer.register_forward_hook(lambda m, a, kw, o, i=i: state.__setitem__("block", None), with_kwargs=True)

    real_sdpa, real_rope = modeling.F.scaled_dot_product_attention, modeling._apply_rotary_pos_emb

    def sdpa(q, k, v, *a, **kw):
        out = real_sdpa(q, k, v, *a, **kw)
        b = state["block"]
        if b is not None:
            for n, t in (("q", q), ("k", k), ("v", v), ("out", out)):
                rec[f"b{b:02d}.sdpa.{n}"] = t.detach().numpy().copy()
        return out

    def rope(q, k, cos, sin):
        b = state["block"]
        if b is not None:
            rec[f"b{b:02d}.rope.q_in"], rec[f"b{b:02d}.rope.k_in"] = q.detach().numpy().copy(), k.detach().numpy().copy()
        return real_rope(q, k, cos, sin)

    modeling.F.scaled_dot_product_attention = sdpa  # F is torch.nn.functional: restored below
    modeling._apply_rotary_pos_emb = rope
    try:
        g = load_file(str(out_dir / "t2i_512.transformer.safetensors"))
        kw = {k[len("in."):]: torch.from_numpy(v) for k, v in g.items() if k.startswith("in.")}
        with torch.no_grad():
            model(**kw)
    finally:
        modeling.F.scaled_dot_product_attention = real_sdpa
        modeling._apply_rotary_pos_emb = real_rope
    save(out_dir / "exact" / "t2i_512.substeps.safetensors", rec)


def exact_sensitivity_part(args, out_dir: Path) -> None:
    """How much a float32-rounding-sized perturbation of the input of block 0 changes the outputs of the twin."""
    import torch
    from safetensors.numpy import load_file
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig, _build_transformer, _load_indexed_or_single_state_dict

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    sd = _load_indexed_or_single_state_dict(str(args.weights), config.conditional_index_filename)
    model = _build_transformer(Ideogram4_6Config(), sd, torch.device("cpu"), torch.float32)
    del sd
    report = load_converted_into(model, args.converted, "transformer")
    assert not report["missing"] and not report["extra"], report
    outs: dict[int, np.ndarray] = {}
    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(lambda m, a, kw, o, i=i: outs.__setitem__(i, o.detach().numpy().copy()), with_kwargs=True)
    noise_scale = 6e-8
    state = {"on": False, "seed": 0}

    def perturb(module, a, kw):
        if not state["on"]:
            return None
        gen = torch.Generator().manual_seed(state["seed"])
        x = a[0] if a else kw["x"]
        x = x * (1 + noise_scale * torch.randn(x.shape, generator=gen))
        return ((x,) + tuple(a[1:]), kw) if a else ((), {**kw, "x": x})

    model.layers[0].register_forward_pre_hook(perturb, with_kwargs=True)
    result: dict = {"noise_relative": noise_scale}
    cases = {}
    for name in ("t2i_512", "edit_nosnap"):
        g = load_file(str(out_dir / f"{name}.transformer.safetensors"))
        cases[name] = {k[len("in."):]: torch.from_numpy(v) for k, v in g.items() if k.startswith("in.")}
    samp = load_file(str(out_dir / "t2i_512.sampler.safetensors"))  # sampler step 2 of the text-to-image run (as `exact-sampler`)
    kw0 = cases["t2i_512"]
    cond_len = int((kw0["indicator"][0] != 2).sum())
    z = torch.from_numpy(samp["z_in_02"])
    cases["t2i_512_sampler_step02"] = {**kw0, "x": torch.cat([torch.zeros(1, cond_len, z.shape[-1]), z], dim=1),
                                       "t": torch.from_numpy(samp["t_values"][len(samp["t_values"]) - 3 : len(samp["t_values"]) - 2]).clone()}
    for name, kw in cases.items():
        state["on"] = False
        with torch.no_grad():
            base_v = model(**kw).numpy()
        base = {i: o for i, o in outs.items()}
        rows = []
        for seed in (1, 2):
            state["on"], state["seed"] = True, seed
            with torch.no_grad():
                v = model(**kw).numpy()
            rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
            rows.append({"seed": seed, "blocks": [rel(outs[i], base[i]) for i in range(len(base))], "velocity": rel(v, base_v)})
        result[name] = rows
        print(f"  {name}: perturbed vs unperturbed relL2, block 0 {rows[0]['blocks'][0]:.2e}, block 29 {rows[0]['blocks'][29]:.2e}, block 33 "
              f"{rows[0]['blocks'][33]:.2e}, velocity {rows[0]['velocity']:.2e}")
    (out_dir / "exact" / "sensitivity.json").write_text(json.dumps(result, indent=1))


def exact_sampler_part(args, out_dir: Path) -> None:
    """Twin velocities for the 12 sampler calls of `t2i_512`, from the golden latents of each step."""
    import torch
    from safetensors.numpy import load_file
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig, _build_transformer, _load_indexed_or_single_state_dict

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    sd = _load_indexed_or_single_state_dict(str(args.weights), config.conditional_index_filename)
    model = _build_transformer(Ideogram4_6Config(), sd, torch.device("cpu"), torch.float32)
    del sd
    report = load_converted_into(model, args.converted, "transformer")
    assert not report["missing"] and not report["extra"], report
    base = load_file(str(out_dir / "t2i_512.transformer.safetensors"))
    samp = load_file(str(out_dir / "t2i_512.sampler.safetensors"))
    kw = {k[len("in."):]: torch.from_numpy(v) for k, v in base.items() if k.startswith("in.")}
    cond_len = int((kw["indicator"][0] != 2).sum())  # text + reference positions precede the image tokens
    steps = len(samp["t_values"])
    out = {}
    for step in range(steps):
        z = torch.from_numpy(samp[f"z_in_{step:02d}"])
        x = torch.cat([torch.zeros(1, cond_len, z.shape[-1]), z], dim=1)
        call = {**kw, "x": x, "t": torch.from_numpy(samp["t_values"][steps - 1 - step : steps - step]).clone()}
        with torch.no_grad():
            v = model(**call)
        out[f"v_{step:02d}"] = v[:, cond_len:]
        print(f"  step {step}", flush=True)
    save(out_dir / "exact" / "t2i_512.sampler.safetensors", out)


def exact_text_part(args, out_dir: Path) -> None:
    """Float32 CPU twin Qwen3-VL language model: embedding output, the 13 taps and the stacked features, for two golden prompts."""
    import torch
    from safetensors.numpy import load_file
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig, _load_qwen3_vl

    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    _, text_encoder = _load_qwen3_vl(
        str(args.weights), torch.device("cpu"), torch.float32,
        tokenizer_subfolder=config.tokenizer_subfolder, text_encoder_subfolder=config.text_encoder_subfolder,
    )
    # The converted model keeps the language tower only (no vision tower, no final norm): those parameters keep the official values.
    report = load_converted_into(text_encoder, args.converted, "text_encoder", skip_missing_ok=("visual.", "language_model.norm."))
    assert not report["missing"] and not report["extra"], report
    pipe = Ideogram4_6Pipeline.__new__(Ideogram4_6Pipeline)
    pipe.text_encoder, pipe.device, pipe.dtype = text_encoder, torch.device("cpu"), torch.float32
    taps_seen: dict = {}
    orig = pipe._get_qwen3_vl_embeddings

    def taps(token_ids, attention_mask, pos_2d):
        out = orig(token_ids, attention_mask, pos_2d)
        taps_seen["taps"] = [t.detach() for t in out]
        return out

    pipe._get_qwen3_vl_embeddings = taps
    exact = out_dir / "exact"
    for name in ("t2i_512", "edit_nosnap"):
        g = load_file(str(out_dir / f"{name}.prompt.safetensors"))
        token_ids, tpos, indicator = (torch.from_numpy(g[k]) for k in ("token_ids", "text_position_ids", "indicator"))
        n_text = int((indicator[0] == 3).sum())
        t0 = time.perf_counter()
        with torch.no_grad():
            features = pipe._encode_text(token_ids, tpos, indicator)
            embeds = text_encoder.language_model.embed_tokens(token_ids)
        tensors = {f"tap_{i:02d}": t[0, :n_text] for i, t in zip(pipe_layers(), taps_seen["taps"])}
        tensors["llm_features"] = features[0, :n_text]
        tensors["embed"] = embeds[0, :n_text]
        save(exact / f"{name}.text.safetensors", tensors)
        print(f"  {name}: {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", action="append", choices=(*ALL_PARTS, *EXACT_PARTS, "all"), default=None)
    ap.add_argument("--converted", type=Path, default=None, help="converted model directory the exact parts take their weights from (default: $QUANTUM_DEV_DATA/" + DEFAULT_CONVERTED_REL + ")")
    ap.add_argument("--device", choices=("cpu", "mps"), default="mps")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--ref-repo", type=Path, default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_REF_REPO_REL)
    ap.add_argument("--weights", type=Path, default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_WEIGHTS_REL)
    args = ap.parse_args()
    args.converted = args.converted or Path(_dev_data(DEFAULT_CONVERTED_REL))
    args.ref_repo = args.ref_repo or Path(_dev_data(DEFAULT_REF_REPO_REL))
    args.weights = args.weights or Path(_dev_data(DEFAULT_WEIGHTS_REL))
    parts = set(ALL_PARTS) if not args.part or "all" in args.part else set(args.part)
    exact_parts = parts & set(EXACT_PARTS)
    parts -= exact_parts

    commit = check_reference_checkout(args.ref_repo)
    sys.path.insert(0, str(args.ref_repo / "src"))
    import torch
    import transformers

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "reference_commit": commit,
        "weights_revision": PINNED_WEIGHTS_REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "dtype": args.dtype,
        "seed": SEED,
        "preset": {"name": "V4_6_TURBO_12", "num_steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25},
        "activation_layers": list(pipe_layers()),
        "image_position_offset": 65536,
        "latent_norm": "ideogram4.latent_norm.get_latent_norm (identical to the Ideogram 4 arrays)",
        "rope": "mrope inv_freq kept in float32 (pipeline_ideogram4_6.py:239-242); HF Qwen3VLTextRotaryEmbedding casts cos/sin to the activation dtype",
        "parts": sorted(parts),
    }
    if parts:
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    if exact_parts:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        torch.set_grad_enabled(False)
        (args.out / "exact").mkdir(exist_ok=True)
        (args.out / "exact" / "meta.json").write_text(json.dumps({**meta, "parts": sorted(exact_parts), "device": "cpu", "dtype": "fp32", "converted": str(args.converted)}, indent=2))
        for part, fn in (("exact-vae", exact_vae_part), ("exact-transformer", exact_transformer_part), ("exact-substeps", exact_substeps_part), ("exact-sensitivity", exact_sensitivity_part), ("exact-sampler", exact_sampler_part), ("exact-text", exact_text_part)):
            if part in exact_parts:
                print(part, flush=True)
                fn(args, args.out)
    if not parts:
        print("done")
        return

    pipe = load_pipeline(args)

    if "vae" in parts:
        vae_part(pipe, args.out)

    # text-to-image and edit fixtures with every part that comes out of one pipeline call
    call_parts = parts & {"prompt", "text", "refs", "block", "sampler", "e2e"}
    if call_parts:
        for side in (512, 1024):
            keep = None if side == 512 else {0, 33}  # all 34 blocks at 512 px, blocks 0 and 33 at 1024 px
            run_one(pipe, args, name=f"t2i_{side}", prompt=PROMPT_T2I, size=(side, side), refs=[], snapback=False, keep_blocks=keep, out_dir=args.out, parts=call_parts)
        # edit at the size of the landscape reference (size omitted: the pipeline derives it), snapback off then on
        run_one(pipe, args, name="edit_nosnap", prompt=PROMPT_EDIT, size=None, refs=REFERENCES, snapback=False, keep_blocks=None, out_dir=args.out, parts=call_parts)
        if "e2e" in parts:
            run_one(pipe, args, name="edit_snap", prompt=PROMPT_EDIT, size=None, refs=REFERENCES, snapback=True, keep_blocks={0}, out_dir=args.out, parts={"e2e"})
    print("done")


if __name__ == "__main__":
    main()
