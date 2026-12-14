"""Capture MiniMax-H3-Image reference tensors for the Swift engine port.

The reference is diffusers' own modular pipeline (MiniMaxH3ImageBlocks), bf16, on MPS. The 96 GB
machine cannot hold the text encoder (Qwen3-VL 32B, ~62 GB) and the transformer (33B, ~62 GB)
together, so the capture runs as two processes:

  --part text   load the conditioner truncated to 51 decoder layers (hidden_states[50] is all
                H3 reads), encode the prompt, write h3image_text.safetensors, exit.
  --part dit    load transformer + VAE + scheduler, replace the text-encoder step with the saved
                embeddings, run the whole pipeline with recording hooks, write
                h3image_unit.safetensors (transformer inputs, refiner, blocks, every step) and
                h3image_vae.safetensors.

The text encoder shards come from `QIS_H3_TEXT_ENCODER` (default: the snapshot's own `text_encoder/`).
Environment: build/h3-ref-venv (torch + diffusers main, see h3-notes.md). Run:

  HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 \\
    build/h3-ref-venv/bin/python tools/goldens/h3image_capture.py --part text --out $QUANTUM_DEV_DATA/QIS/goldens/h3image
  (then --part dit --device cpu)
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


SNAPSHOT = Path(_dev_data(
    "AI Models/Diffusion/hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/"
    "8ced60068623def5b74b4d10558117cb61d6482d"
))
# Directory with the H3 text-encoder shards (identical files to the H3-Image repo's text_encoder/).
TEXT_ENCODER = Path(os.environ.get("QIS_H3_TEXT_ENCODER", SNAPSHOT / "text_encoder"))
PROMPT = (
    "A 2D vector illustration in an 80s synthwave style: the rear view of a convertible driving on an empty "
    "coastal highway at night, a huge neon sun striped with horizontal bands sinking behind the sea, palm tree "
    "silhouettes on both sides of the road, a purple and magenta sky full of small stars, and the words "
    '"NIGHT DRIVE" in chrome lettering above the sun.'
)
SEED = 42
HEIGHT = WIDTH = 1024
MIN_AREA = 1024  # generate at the requested size (default would upscale the canvas to 4 MP)
BLOCKS = (0, 1, 24, 49)
DEVICE = "mps"  # --device; the dit part runs on cpu: 62 GB of MPS buffers wedge the GPU on 96 GB


def sync() -> None:
    if DEVICE == "mps":
        torch.mps.synchronize()


def peak_gb() -> float:
    return round(torch.mps.driver_allocated_memory() / 1e9, 2) if DEVICE == "mps" else 0.0


def to_np(t: torch.Tensor) -> np.ndarray:
    # Always copy: on CPU `.to(float32)` of a float32 tensor is the tensor itself and `.numpy()` shares its
    # storage, and the scheduler step updates the latents in place — without the copy every recorded step
    # aliases the final latents.
    return np.array(t.detach().to("cpu", torch.float32).numpy(), copy=True)


def part_text(out: Path) -> None:
    from diffusers.modular_pipelines.minimax_h3_image.encoders import get_qwen3vl_prompt_embeds
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT / "tokenizer")
    processor = AutoProcessor.from_pretrained(SNAPSHOT / "processor")
    config = AutoConfig.from_pretrained(TEXT_ENCODER)
    config.text_config.num_hidden_layers = 51
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        TEXT_ENCODER, config=config, dtype=torch.bfloat16, device_map=DEVICE
    ).eval()
    t1 = time.perf_counter()
    token_ids = tokenizer(PROMPT, add_special_tokens=False)["input_ids"][:4096]
    with torch.no_grad():
        embeds = get_qwen3vl_prompt_embeds(
            encoder, processor, token_ids, {}, text_encoder_layer=50, device=torch.device(DEVICE), dtype=torch.bfloat16
        )
        sync()
    t2 = time.perf_counter()
    save_file(
        {"token_ids": np.asarray([token_ids], dtype=np.int32), "prompt_embeds": to_np(embeds)},
        str(out / "h3image_text.safetensors"),
    )
    meta = {"prompt": PROMPT, "num_tokens": len(token_ids), "text_load_s": round(t1 - t0, 1),
            "text_encode_s": round(t2 - t1, 2), "text_peak_mps_gb": peak_gb(), "device": DEVICE}
    (out / "meta_text.json").write_text(json.dumps(meta, indent=2))
    print("text", meta, "embeds", tuple(embeds.shape))


def part_dit(out: Path) -> None:
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.minimax_h3_image import encoders

    saved = load_file(str(out / "h3image_text.safetensors"))
    embeds = torch.from_numpy(saved["prompt_embeds"]).to(DEVICE, torch.bfloat16)
    num_tokens = embeds.shape[1]

    def text_step(self, components, state):
        block_state = self.get_block_state(state)
        block_state.prompt_embeds = embeds
        block_state.text_token_tags = torch.full((num_tokens,), components.text_tag, dtype=torch.long)
        self.set_block_state(state, block_state)
        return components, state

    encoders.MiniMaxH3ImageTextEncoderStep.__call__ = text_step

    t0 = time.perf_counter()
    pipe = ModularPipeline.from_pretrained(str(SNAPSHOT))
    pipe.load_components(names=["transformer", "vae", "scheduler", "tokenizer", "processor"],
                         torch_dtype=torch.bfloat16, device_map=DEVICE)
    t1 = time.perf_counter()

    tr = pipe.transformer
    vae = pipe.vae
    rec: dict[str, np.ndarray] = {}
    step = {"i": -1}

    def pre_hook(_m, _args, kwargs):
        step["i"] += 1
        i = step["i"]
        print(f"step {i} start {time.perf_counter() - t0:.1f} s", flush=True)
        rec[f"step{i}.hidden_states"] = to_np(kwargs["hidden_states"])
        rec[f"step{i}.timestep"] = to_np(kwargs["timestep"])
        if i == 0:
            for k in ("encoder_hidden_states",):
                rec[f"in.{k}"] = to_np(kwargs[k])
            for k in ("timestep_indices", "token_tags", "position_ids", "image_indices", "text_indices"):
                rec[f"in.{k}"] = kwargs[k].detach().cpu().numpy().astype(np.int32)

    def post_hook(_m, _args, _kwargs, output):
        rec[f"step{step['i']}.out"] = to_np(output[0] if isinstance(output, tuple) else output.sample)

    tr.register_forward_pre_hook(pre_hook, with_kwargs=True)
    tr.register_forward_hook(post_hook, with_kwargs=True)

    def capture(name):
        def hook(_m, _args, output):
            if step["i"] == 0:
                rec[name] = to_np(output)
        return hook

    tr.token_refiner.register_forward_hook(capture("step0.token_refiner"))
    for b in BLOCKS:
        tr.transformer_blocks[b].register_forward_hook(capture(f"step0.block_{b:02d}"))
    tr.norm_out.register_forward_hook(capture("step0.norm_out"))

    vae_rec: dict[str, np.ndarray] = {}
    orig_decode = vae.decode

    def decode(z, *a, **k):
        vae_rec["latents"] = to_np(z)
        result = orig_decode(z, *a, **k)
        vae_rec["decoded"] = to_np(result[0] if isinstance(result, tuple) else result.sample)
        return result

    vae.decode = decode

    t2 = time.perf_counter()
    image = pipe(prompt=PROMPT, height=HEIGHT, width=WIDTH, min_generation_area=MIN_AREA,
                 generator=torch.Generator().manual_seed(SEED), output="images")[0]
    sync()
    t3 = time.perf_counter()
    image.save(out / "h3image_reference.png")
    vae_rec["image_u8"] = np.asarray(image, dtype=np.uint8)
    save_file(rec, str(out / "h3image_unit.safetensors"))
    save_file(vae_rec, str(out / "h3image_vae.safetensors"))
    meta = {"seed": SEED, "height": HEIGHT, "width": WIDTH, "min_generation_area": MIN_AREA,
            "steps": step["i"] + 1, "blocks": list(BLOCKS), "dit_load_s": round(t1 - t0, 1),
            "generate_s": round(t3 - t2, 1), "dit_peak_mps_gb": peak_gb(), "device": DEVICE,
            "sample_sigmas": list(pipe.scheduler.config.get("sample_sigmas", []) or [])}
    (out / "meta_dit.json").write_text(json.dumps(meta, indent=2))
    print("dit", meta)
    for k, v in sorted(rec.items()):
        print(f"  {k}: {list(v.shape)} {v.dtype}")
    for k, v in vae_rec.items():
        print(f"  vae.{k}: {list(v.shape)} {v.dtype}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["text", "dit"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    {"text": part_text, "dit": part_dit}[args.part](args.out)


if __name__ == "__main__":
    main()
