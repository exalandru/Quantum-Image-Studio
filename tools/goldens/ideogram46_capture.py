"""Dump Ideogram 4.6 dev goldens from the PyTorch reference, the ground truth of the MLX Swift port (plan track I, step I2l).

Dev tooling only. Run part by part (`--part vae`, `prompt`, `text`, `refs`, `block`, `sampler`, `e2e`); every part that comes out of a pipeline call reruns the pipeline. It needs a torch environment (torch, transformers >= 5.8, safetensors, pillow, numpy, opencv-python-headless):
the mflux virtualenv (`build/goldens-venv`) is MLX-only and has no 4.6 model, so a separate venv is required, e.g.

    uv venv --python 3.12 build/ideo46-venv && uv pip install --python build/ideo46-venv/bin/python torch "transformers>=5.8" safetensors pillow numpy opencv-python-headless accelerate einops sentencepiece requests peft bitsandbytes
    git -C ~/.notes/cache/scratch/ideo46/gh rev-parse HEAD     # must print 8d4685de27e2ba222dee8c757842c923f4cbb67d

    build/ideo46-venv/bin/python tools/goldens/ideogram46_capture.py --part all --device mps --dtype bf16 \\
        --out $QUANTUM_DEV_DATA/QIS/goldens/ideogram46

Reference: github.com/ideogram-oss/ideogram4.6 @ 8d4685de (src/ideogram4/*), weights `ideogram-ai/Ideogram-4.6-dev` @ 3293483f read from the local
directory (`--weights`). Nothing here touches the network.

Method. The reference pipeline is run unmodified; its methods are wrapped to record what goes in and out (the same pattern as
`ideogram4_capture.py`, which wraps mflux). Tensors are written as float32 / int64 safetensors (`save_file`, contiguous), except PNGs.

Parts (`--part`, repeatable or `all`):
  prompt   token ids, text positions, position ids, segment ids, indicator for a text-to-image prompt and for an edit prompt with two references
  text     the 13 tapped Qwen3-VL layers for the text positions only, the stacked `llm_features` (L_text, 53248), layers 0 and 35 separately
  refs     per reference: input PNG (kept), VAE encoder moments, normalized latents, reference tokens (N_ref, 512), reference position ids, indicator
  vae      VAE decode of a fixed latent (float output and uint8), and VAE encode of both reference fixtures
  block    transformer, one call: inputs and velocity; the INPUT and OUTPUT of all 34 blocks (512 px) and of blocks 0 and 33 (1024 px)
  sampler  t / s values of the 12 steps (mu 1.25, std 2.25, alpha 0.25) at 512 and 1024, z0, the packed z at each step and z after the last step
  e2e      text-to-image 512 and 1024 (seed 42), edit at the size of `fixtures/edit_ref_landscape.png` with snapback off then on (PNG + tensors)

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
DEFAULT_REF_REPO = Path.home() / ".hermes/cache/scratch/ideo46/gh"
DEFAULT_WEIGHTS = Path("$QUANTUM_DEV_DATA/Ideogram46/Ideogram-4.6-dev")
ALL_PARTS = ("prompt", "text", "refs", "vae", "block", "sampler", "e2e")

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", action="append", choices=(*ALL_PARTS, "all"), default=None)
    ap.add_argument("--device", choices=("cpu", "mps"), default="mps")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--ref-repo", type=Path, default=DEFAULT_REF_REPO)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = ap.parse_args()
    parts = set(ALL_PARTS) if not args.part or "all" in args.part else set(args.part)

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
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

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
