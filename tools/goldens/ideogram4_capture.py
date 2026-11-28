"""Dump Ideogram 4 (FP8) goldens from mflux 0.19, the ground truth of the MLX Swift port.

Dev tooling only. Run with the goldens virtualenv (tools/goldens/setup-venv.sh: mflux 0.19 on MLX core 0.32.4):

    HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" build/goldens-venv/bin/python tools/goldens/ideogram4_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/ideogram4

Method: mflux's own `generate_image` is run twice. Run 1 is UNCOMPILED (AppleSiliconUtil.is_m1_or_m2
is patched to True, which is the switch mflux uses to skip `mx.compile`) and records, by wrapping
methods, the build_inputs dict, the text-encoder features, every denoise step's z, the first
conditional and unconditional transformer calls (inputs, a few layer outputs, output) and the
decoded image. Run 2 is mflux's default (compiled) path, saved as a PNG for the visual reference.
See krea2_capture.py for why compiled and uncompiled differ.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exact_rope
import mlx.core as mx
import numpy as np
from mflux.models.ideogram4.model.ideogram4_text_encoder import Ideogram4PromptEncoder
from mflux.models.ideogram4.variants.txt2img import ideogram4 as ideo_mod
from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4
from mflux.utils import apple_silicon
from safetensors.numpy import save_file

PROMPT = (
    '{"high_level_description": "A retro synthwave concert poster with the title NIGHT DRIVE in neon pink '
    'letters over a purple sunset and a chrome convertible.", "compositional_deconstruction": {"background": '
    '"Purple to orange gradient sky with a striped neon sun.", "elements": [{"type": "text", "bbox": [80, 100, '
    '220, 900], "text": "NIGHT DRIVE", "desc": "Huge neon pink retro script."}, {"type": "obj", "bbox": [520, '
    '150, 900, 850], "desc": "Chrome convertible seen from behind on a grid highway."}]}}'
)
SEED = 42
W = H = 512


def np32(a) -> np.ndarray:
    if isinstance(a, mx.array):
        r = np.array(a.astype(mx.float32)) if a.dtype not in (mx.int32, mx.int64, mx.uint32, mx.int8, mx.uint8) else np.array(a).astype(np.int64)
        return np.ascontiguousarray(r)  # see krea2_capture.f32: strides must not reach save_file
    return np.ascontiguousarray(np.asarray(a))


def save(path: Path, tensors: dict) -> None:
    out = {k: np32(v) for k, v in tensors.items() if isinstance(v, (mx.array, np.ndarray))}
    save_file(out, str(path))
    print(f"  wrote {path.name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preset", default="V4_DEFAULT_20")
    args = ap.parse_args()
    exact_rope.install()  # RoPE frequencies as the Swift engine computes them (host float64)
    args.out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"prompt": PROMPT, "seed": SEED, "w": W, "h": H, "preset": args.preset}

    t0 = time.perf_counter()
    model = Ideogram4()
    meta["load_s"] = round(time.perf_counter() - t0, 1)

    rec: dict = {}
    steps: dict = {}

    orig_build = Ideogram4PromptEncoder.build_inputs
    orig_encode = Ideogram4PromptEncoder.encode_prompt
    orig_step = Ideogram4._denoise_step

    def build_inputs(*a, **k):
        r = orig_build(*a, **k)
        for key, v in r.items():
            if isinstance(v, mx.array):
                rec[f"inputs.{key}"] = v
            else:
                meta[f"inputs.{key}"] = v if isinstance(v, (int, float, str)) else str(v)
        return r

    def encode_prompt(**k):
        r = orig_encode(**k)
        rec["llm_features"] = r
        return r

    def denoise_step(self, **k):
        i = len(steps) // 2  # two entries per step (z_i, t_i)
        if i == 0:
            rec["z0"] = k["z"]
            for key, v in k["negative_inputs"].items():
                rec[f"neg.{key}"] = v
            meta["step0"] = {"t": k["t_value"], "s": k["s_value"], "guidance": k["guidance_value"]}
        z = orig_step(self, **k)
        mx.eval(z)
        steps[f"z_{i}"] = z
        steps[f"t_{i}"] = mx.array([k["t_value"], k["s_value"], k["guidance_value"]])
        return z

    # First call of each transformer: record inputs, a few layer outputs and the output.
    def wrap_transformer(tr, tag):
        cls_call = type(tr).__call__
        seen = {"done": False}
        layers = tr.layers
        keep = {0, 1, len(layers) // 2, len(layers) - 1}

        def call(**kw):
            if seen["done"]:
                return cls_call(tr, **kw)
            seen["done"] = True
            for key, v in kw.items():
                rec[f"{tag}.in.{key}"] = v
            wrapped = []
            for idx, layer in enumerate(layers):
                def mk(layer=layer, idx=idx):
                    def f(*a, **k2):
                        o = layer(*a, **k2)
                        if idx in keep:
                            first = o[0] if isinstance(o, tuple) else o
                            mx.eval(first)
                            rec[f"{tag}.layer_{idx:02d}"] = first
                        return o
                    return f
                wrapped.append(mk())
            tr.layers = wrapped
            try:
                out = cls_call(tr, **kw)
            finally:
                tr.layers = layers
            mx.eval(out)
            rec[f"{tag}.out"] = out
            meta[f"{tag}.kept_layers"] = sorted(keep)
            meta[f"{tag}.num_layers"] = len(layers)
            return out
        return call

    Ideogram4PromptEncoder.build_inputs = staticmethod(build_inputs)
    Ideogram4PromptEncoder.encode_prompt = staticmethod(encode_prompt)
    Ideogram4._denoise_step = denoise_step
    orig_m12 = apple_silicon.AppleSiliconUtil.is_m1_or_m2
    apple_silicon.AppleSiliconUtil.is_m1_or_m2 = staticmethod(lambda: True)
    ideo_mod.AppleSiliconUtil.is_m1_or_m2 = staticmethod(lambda: True)
    cond_call = wrap_transformer(model.conditional_transformer, "cond")
    unc_call = wrap_transformer(model.unconditional_transformer, "uncond")
    model._predict_conditional = lambda tr: (lambda **kw: _pc(tr, cond_call, **kw))
    model._predict_unconditional = lambda tr: (lambda **kw: _pu(unc_call, **kw))

    t1 = time.perf_counter()
    img = model.generate_image(seed=SEED, prompt=PROMPT, height=H, width=W, preset=args.preset)
    meta["uncompiled_s"] = round(time.perf_counter() - t1, 1)
    img.image.save(args.out / "e2e_uncompiled.png")
    arr = np.asarray(img.image.convert("RGB")).astype(np.float32) / 255.0
    rec["image_u8_float"] = arr
    save(args.out / "ideogram4_unit.safetensors", rec)
    save(args.out / "ideogram4_steps.safetensors", steps)

    # Restore and run the default compiled path for the visual reference.
    Ideogram4PromptEncoder.build_inputs = staticmethod(orig_build)
    Ideogram4PromptEncoder.encode_prompt = staticmethod(orig_encode)
    Ideogram4._denoise_step = orig_step
    apple_silicon.AppleSiliconUtil.is_m1_or_m2 = orig_m12
    ideo_mod.AppleSiliconUtil.is_m1_or_m2 = orig_m12
    t2 = time.perf_counter()
    ref = Ideogram4().generate_image(seed=SEED, prompt=PROMPT, height=H, width=W, preset=args.preset)
    meta["compiled_fresh_model_s"] = round(time.perf_counter() - t2, 1)
    ref.image.save(args.out / "e2e_mflux_default.png")
    d = np.abs(np.asarray(ref.image.convert("RGB")).astype(np.int16) - (arr * 255).round().astype(np.int16))
    meta["uncompiled_vs_default_u8"] = {"max": int(d.max()), "mean": float(d.mean())}
    meta["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str)[:3000])


def _pc(tr, call, *, z, t, text_z_padding, llm_features, inputs):
    pos_z = mx.concatenate([text_z_padding, z], axis=1)
    out = call(llm_features=llm_features, x=pos_z, t=t, position_ids=inputs["position_ids"],
               segment_ids=inputs["segment_ids"], indicator=inputs["indicator"])
    return out[:, int(inputs["max_text_tokens"]):, :]


def _pu(call, *, z, t, negative_inputs):
    return call(llm_features=negative_inputs["llm_features"], x=z, t=t, position_ids=negative_inputs["position_ids"],
                segment_ids=negative_inputs["segment_ids"], indicator=negative_inputs["indicator"])


if __name__ == "__main__":
    main()
