#!/usr/bin/env python3
"""SkyReels V3 R2V goldens from the OFFICIAL code (SkyworkAI/SkyReels-V3 @28c771e8, unmodified), torch CPU, diffusers 0.34.0 / torch 2.8.0 / transformers 4.53.2
(the versions of its requirements.txt; env `$QUANTUM_DEV_DATA/QIS/ref/sky-venv`).

Producer: qis-skyreels-capture. Plain `.npy` + meta.json into <OUT>/<case>/ (refuses a folder it did not create).
Layout: OUT defaults to $QUANTUM_DEV_DATA/QIS/goldens/skyreels. Weights: $QUANTUM_DEV_DATA/QIS/weights/skyreels (Hub files, diffusers layout) and, for the exact twin,
the converted q8 transformer (original Wan key names) which is dequantized on access and renamed to the diffusers names the official module expects.

Subcommands:
  sizes    `get_height_width_from_image` + `resize_ref_images` on a set of image shapes (resolution table, letterbox) -> cases.json + canvases
  refs     reference latents of the official `prepare_latents` (VAE encode, normalisation, zero padding to 4 slots), mean and sampled posterior
  dit      whole-model forward of `SkyReelsA2WanI2v3DModel` (blocks streamed), noisy video + 4 reference frames, small and larger grid, 1 and 4 refs, zeros (unconditional)
  unipc    diffusers UniPCMultistepScheduler(flow, shift 5) fed with random model outputs
  e2e      `WanSkyReelsA2WanT2VPipeline.__call__` as written (tiny canvas), text context from the golden umT5 output; guidance 1 (the script default) and dual guidance
  text     HF UMT5EncoderModel (SkyReels shards, fp32) on the golden prompt vs the golden official-Wan umT5 output
"""
import argparse, glob, hashlib, importlib.util, json, os, sys, types
import numpy as np
import torch

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


REF = os.environ.get("QIS_SKY_REF") or _dev_data("QIS/ref/skyreels-v3")
WEIGHTS = os.environ.get("QIS_SKY_WEIGHTS") or _dev_data("QIS/weights/skyreels")
OUT = os.environ.get("QIS_SKY_GOLDENS") or _dev_data("QIS/goldens/skyreels")
WANOUT = os.environ.get("QIS_WAN_GOLDENS") or _dev_data("QIS/goldens/wan")
PRODUCER = "qis-skyreels-capture"
REF_COMMIT = "28c771e8456341be6a213e3d1133ed1fd19bf75d"
torch.set_num_threads(int(os.environ.get("QIS_SKY_THREADS", "8")))
import warnings
warnings.filterwarnings("ignore")

# `skyreels_v3/__init__` chains import flash_attn, xfuser, ...: the packages are registered empty (namespace only) so the two files that are needed import as written.
for name, sub in (("skyreels_v3", ""), ("skyreels_v3.modules", "modules"), ("skyreels_v3.modules.reference_to_video", "modules/reference_to_video"),
                  ("skyreels_v3.pipelines", "pipelines")):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(REF, "skyreels_v3", sub)]
    sys.modules[name] = m

PROMPT = "A red fox runs through deep snow at dawn, low sun, breath steaming, cinematic tracking shot."


def case_dir(name):
    d = os.path.join(OUT, name)
    meta = os.path.join(d, "meta.json")
    if os.path.isdir(d) and os.listdir(d):
        if not os.path.exists(meta) or json.load(open(meta)).get("producer") != PRODUCER:
            sys.exit(f"refusing to touch {d}: not created by {PRODUCER}")
    os.makedirs(d, exist_ok=True)
    return d


def save(d, name, t):
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    np.save(os.path.join(d, name + ".npy"), a)
    return {"name": name, "shape": list(a.shape), "dtype": str(a.dtype), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def write_meta(d, meta, files):
    import diffusers
    meta = dict(meta)
    meta.update({"producer": PRODUCER, "files": files, "torch": torch.__version__, "diffusers": diffusers.__version__, "ref_commit": REF_COMMIT})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1, sort_keys=True)


# ---------------------------------------------------------------- weights
def orig_name(k):
    """diffusers (SkyReels) tensor name -> the original Wan name the converted files use (the same map as `WanConverter` in Swift)."""
    for a, b in (("condition_embedder.text_embedder.linear_1.", "text_embedding.0."), ("condition_embedder.text_embedder.linear_2.", "text_embedding.2."),
                 ("condition_embedder.time_embedder.linear_1.", "time_embedding.0."), ("condition_embedder.time_embedder.linear_2.", "time_embedding.2."),
                 ("condition_embedder.time_proj.", "time_projection.1."), ("proj_out.", "head.head.")):
        if k.startswith(a):
            return b + k[len(a):]
    if k == "scale_shift_table":
        return "head.modulation"
    if k.startswith("blocks."):
        _, n, rest = k.split(".", 2)
        for a, b in (("attn1.to_q.", "self_attn.q."), ("attn1.to_k.", "self_attn.k."), ("attn1.to_v.", "self_attn.v."), ("attn1.to_out.0.", "self_attn.o."),
                     ("attn1.norm_q.", "self_attn.norm_q."), ("attn1.norm_k.", "self_attn.norm_k."),
                     ("attn2.to_q.", "cross_attn.q."), ("attn2.to_k.", "cross_attn.k."), ("attn2.to_v.", "cross_attn.v."), ("attn2.to_out.0.", "cross_attn.o."),
                     ("attn2.norm_q.", "cross_attn.norm_q."), ("attn2.norm_k.", "cross_attn.norm_k."),
                     ("ffn.net.0.proj.", "ffn.0."), ("ffn.net.2.", "ffn.2."), ("norm2.", "norm3.")):
            if rest.startswith(a):
                return f"blocks.{n}." + b + rest[len(a):]
        if rest == "scale_shift_table":
            return f"blocks.{n}.modulation"
    return k


class Source:
    """Tensors by diffusers name. `twin_dir`: converted q8 shards (original names), dequantized on access; otherwise the Hub bf16 file."""
    def __init__(self, twin_dir=None):
        from safetensors import safe_open
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        self.twin = twin_dir is not None
        files = sorted(glob.glob(twin_dir + "/model-*.safetensors")) if self.twin else [os.path.join(WEIGHTS, "transformer/diffusion_pytorch_model.safetensors")]
        self.h = [safe_open(f, "pt") for f in files]
        self.where = {k: i for i, h in enumerate(self.h) for k in h.keys()}

    def keys(self):
        if not self.twin:
            return [k for k in self.where]
        return [k for k in self.where if not (k.endswith(".scales") or k.endswith(".biases") and k[:-7] + ".scales" in self.where)]

    def raw(self, name):
        return self.h[self.where[name]].get_tensor(name)

    def get(self, k):
        if not self.twin:
            return self.raw(k).to(torch.float32)
        o = orig_name(k)
        t = self.raw(o)
        base = o[:-7]
        if o.endswith(".weight") and base + ".scales" in self.where:
            import wan_dequant
            return wan_dequant.dequant(t, self.raw(base + ".scales"), self.raw(base + ".biases"))
        return t.to(torch.float32)

    def dkeys(self, prefix):
        """diffusers names under `prefix` available in this source."""
        if not self.twin:
            return [k for k in self.where if k.startswith(prefix)]
        inv = getattr(self, "_inv", None)
        if inv is None:
            inv = self._inv = {orig_name(k): k for k in json.load(open(os.path.join(WEIGHTS, "dit_keys.json")))}
        return [inv[k] for k in self.keys() if k in inv and inv[k].startswith(prefix)]


class LazyBlocks(torch.nn.Module):
    """Stands in for `blocks`: the official forward iterates it; one real `WanTransformerBlock` receives block i's tensors on each pass."""
    def __init__(self, template, source, n):
        super().__init__()
        object.__setattr__(self, "template", template)     # not registered: the module has no parameters of its own
        self.source, self.n = source, n

    def __iter__(self):
        for i in range(self.n):
            p = f"blocks.{i}."
            sd = {k[len(p):]: self.source.get(k) for k in self.source.dkeys(p)}
            self.template.load_state_dict(sd)
            yield self.template

    def __len__(self):
        return self.n


def load_module(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REF, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def build_transformer(source):
    from skyreels_v3.modules.reference_to_video.transformer import SkyReelsA2WanI2v3DModel
    cfg = json.load(open(os.path.join(WEIGHTS, "transformer/config.json")))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    layers = cfg["num_layers"]
    cfg["num_layers"] = 1
    model = SkyReelsA2WanI2v3DModel(**cfg).to(torch.float32).eval().requires_grad_(False)
    sd = {k: source.get(k) for k in source.dkeys("") if not k.startswith("blocks.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert all(m.startswith("blocks.") for m in missing), missing
    model.blocks = LazyBlocks(model.blocks[0], source, layers)
    return model, cfg


def forward_with_taps(model, hidden, t, ctx, taps):
    rec, hooks = {}, []
    tb = model.blocks.template
    cnt = [0]
    hooks.append(model.patch_embedding.register_forward_hook(lambda m, i, o: rec.__setitem__("patch", o.clone())))
    hooks.append(model.proj_out.register_forward_hook(lambda m, i, o: rec.__setitem__("head", o.clone())))
    def bh(m, i, o):
        if cnt[0] in taps:
            rec[f"block{cnt[0]}"] = o.clone()
        cnt[0] += 1
    hooks.append(tb.register_forward_hook(bh))
    for nm, mod in (("self_attn", tb.attn1), ("cross_attn", tb.attn2), ("ffn", tb.ffn)):
        def mh(m, i, o, nm=nm):
            if cnt[0] == 0:
                rec[f"b0_{nm}_out"] = o.clone()
        hooks.append(mod.register_forward_hook(mh))
    with torch.no_grad():
        out = model(hidden_states=hidden, timestep=t, encoder_hidden_states=ctx, return_dict=False)[0]
    for h in hooks:
        h.remove()
    return out, rec


def golden_ctx():
    """umT5 output of the prompt (n, 4096) from the official-Wan twin goldens, zero padded to 512 as the pipeline does."""
    c = torch.from_numpy(np.load(os.path.join(WANOUT, "t5_twin/fox_out_f32.npy")))
    return torch.cat([c, c.new_zeros(512 - c.shape[0], c.shape[1])])[None]


# ---------------------------------------------------------------- sizes + letterbox
def cmd_sizes(a):
    cfgmod = load_module("skyreels_v3/config.py", "sky_config")
    from PIL import Image
    d = case_dir("sizes")
    # copy of utils.util.get_height_width_from_image / get_closest_ratio (that module imports `av` at top level; the bodies are verbatim)
    def get_closest_ratio(height, width, ratios):
        aspect_ratio = height / width
        return min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    def get_hw(image, resolution):
        ar = cfgmod.ASPECT_RATIO_CONFIG[resolution]
        width, height = image.size
        height, width = ar[get_closest_ratio(height, width, ar)]
        return height // 8 // 2 * 2 * 8, width // 8 // 2 * 2 * 8
    pipe = load_module("skyreels_v3/pipelines/reference_to_video_pipeline.py", "skyreels_v3.pipelines.reference_to_video_pipeline")
    rows = []
    for (w, h) in ((1920, 1080), (1080, 1920), (1000, 1000), (640, 480), (480, 640), (3000, 1000), (500, 1500), (1280, 720), (333, 777), (800, 600)):
        for res in ("480P", "540P", "720P"):
            hh, ww = get_hw(Image.new("RGB", (w, h)), res)
            rows.append({"w": w, "h": h, "resolution": res, "height": hh, "width": ww})
    json.dump(rows, open(os.path.join(d, "sizes.json"), "w"), indent=1)
    files = [{"name": "sizes.json"}]
    # letterbox: three images of different aspects onto a 128x96 canvas (width x height)
    g = torch.Generator().manual_seed(5)
    imgs = []
    for i, (w, h) in enumerate(((100, 100), (60, 120), (160, 70), (97, 55))):
        arr = (torch.rand(h, w, 3, generator=g) * 255).round().to(torch.uint8).numpy()
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        arr = (0.5 * arr + 0.5 * 255 * np.stack([xx, yy, xx * yy], -1)).astype(np.uint8)
        imgs.append(Image.fromarray(arr))
        files.append(save(d, f"img{i}", arr))
    for i, c in enumerate(pipe.resize_ref_images(imgs, (128, 96))):
        files.append(save(d, f"canvas{i}", np.array(c)))
    write_meta(d, {"case": "sizes", "canvas": [128, 96]}, files)
    print("sizes ok")


# ---------------------------------------------------------------- reference latents
def make_refs(W, H):
    """Four synthetic reference images of different aspect (smooth fields plus a mark), as PIL."""
    from PIL import Image
    g = torch.Generator().manual_seed(21)
    out = []
    for i, (w, h) in enumerate(((120, 90), (80, 140), (150, 150), (100, 60))):
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        arr = np.stack([0.5 + 0.4 * np.sin(5 * xx + i), 0.5 + 0.4 * np.cos(4 * yy + 2 * i), 0.5 + 0.4 * np.sin(3 * (xx + yy) + i)], -1)
        arr += 0.03 * torch.randn(h, w, 3, generator=g).numpy()
        arr[h // 3:h // 2, w // 3:w // 2] = [1.0, 0.1 * i, 0.2]
        out.append(Image.fromarray((arr.clip(0, 1) * 255).round().astype(np.uint8)))
    return out


def load_vae():
    from diffusers import AutoencoderKLWan
    return AutoencoderKLWan.from_pretrained(WEIGHTS, subfolder="vae", torch_dtype=torch.float32).eval()


def cmd_refs(a):
    pipe = load_module("skyreels_v3/pipelines/reference_to_video_pipeline.py", "skyreels_v3.pipelines.reference_to_video_pipeline")
    d = case_dir("refs")
    W, H = 128, 96
    vae = load_vae()
    imgs = make_refs(W, H)
    files = [save(d, f"src{i}", np.array(im)) for i, im in enumerate(imgs)]
    canv = pipe.resize_ref_images(imgs, (W, H))
    P = type("P", (pipe.WanSkyReelsA2WanT2VPipeline,), {"_execution_device": property(lambda s: torch.device("cpu"))})
    p = P(tokenizer=None, text_encoder=None, transformer=None, vae=vae, scheduler=None)
    res = {}
    for n in (1, 2, 4):
        for mode in ("mean", "sample"):
            real = pipe.retrieve_latents
            if mode == "mean":
                pipe.retrieve_latents = lambda e, generator=None, sample_mode="sample": real(e, generator, "argmax")
            g = torch.Generator().manual_seed(7)
            with torch.no_grad():
                _, ref = p.prepare_latents(canv[:n], 1, 16, H, W, 9, torch.float32, torch.device("cpu"), g, torch.zeros(1, 16, 3, H // 8, W // 8))
            pipe.retrieve_latents = real
            res[(n, mode)] = ref
            files.append(save(d, f"ref{n}_{mode}", ref[0]))
    for n in (1, 2, 4):
        m, s = res[(n, "mean")][0, :, :n], res[(n, "sample")][0, :, :n]
        print(f"refs n={n}: posterior sample vs mean relL2 {((s - m).norm() / m.norm()).item():.3e}")
    write_meta(d, {"case": "refs", "canvas": [W, H], "mode": "mean = latent_dist.mode() (what QIS uses); sample = official generator draw"}, files)


# ---------------------------------------------------------------- DiT
def cmd_dit(a):
    twin = a.weights.startswith("twin")
    source = Source(a.weights.split(":", 1)[1] if twin else None)
    grid = os.environ.get("QIS_SKY_GRID", "3x8x12")
    F, H, W = [int(v) for v in grid.split("x")]
    name = f"dit_{'twin' if twin else 'orig'}" + ("" if grid == "3x8x12" else "_grid" + grid)
    d = case_dir(name)
    model, cfg = build_transformer(source)
    g = torch.Generator().manual_seed(4321)
    latent = torch.randn(1, 16, F, H, W, generator=g)
    refs = torch.randn(1, 16, 4, H, W, generator=g) * 0.8
    ctx = golden_ctx()
    files = [save(d, "latent", latent[0]), save(d, "refs", refs[0]), save(d, "context", ctx[0])]
    cases = {"ref4": refs, "ref1": torch.cat([refs[:, :, :1], torch.zeros(1, 16, 3, H, W)], 2), "zeros": torch.zeros(1, 16, 4, H, W)}
    big = grid != "3x8x12"
    for mode, ref in ((("ref4", cases["ref4"]),) if big else cases.items()):
        for tag, pert in ((("f32", 0.0),) if big else (("f32", 0.0), ("f32b", 1e-6))):
            lat = latent * (1 + pert * torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))) if pert else latent
            hidden = torch.cat([lat, ref], dim=2)
            out, rec = forward_with_taps(model, hidden, torch.tensor([800.0]), ctx, taps={0, 20, 39})
            for k, v in rec.items():
                files.append(save(d, f"{mode}_{tag}_{k}", v))
            files.append(save(d, f"{mode}_{tag}_out", out[0]))     # (16, F + 4, H, W): the pipeline crops to the first F frames
            print(name, mode, tag, tuple(out.shape))
        if not big:
            o32 = np.load(os.path.join(d, f"{mode}_f32_out.npy")).astype(np.float64)
            o64 = np.load(os.path.join(d, f"{mode}_f32b_out.npy")).astype(np.float64)
            rel = np.linalg.norm(o32 - o64) / np.linalg.norm(o64)
            print(f"{mode}: perturbation 1e-6 -> output relL2 {rel:.3e} (amplification {rel / 1e-6:.2f})")
    write_meta(d, {"case": name, "weights": a.weights, "grid": [F, H, W], "t": 800.0, "config": cfg}, files)


# ---------------------------------------------------------------- scheduler
def cmd_unipc(a):
    from diffusers import UniPCMultistepScheduler
    d = case_dir("unipc")
    files, meta = [], {}
    for name, steps, shift in (("s8_shift5", 8, 5.0), ("s4_shift5", 4, 5.0), ("s2_shift5", 2, 5.0), ("s30_shift5", 30, 5.0)):
        s = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=shift)
        s.set_timesteps(steps, device="cpu")
        g = torch.Generator().manual_seed(99)
        x = torch.randn(1, 16, 3, 8, 8, generator=g)
        files += [save(d, f"{name}_timesteps", s.timesteps.to(torch.int64)), save(d, f"{name}_sigmas", s.sigmas), save(d, f"{name}_x0", x)]
        outs, samples = [], []
        for i, t in enumerate(s.timesteps):
            mo = torch.randn(1, 16, 3, 8, 8, generator=g) * 0.5
            outs.append(mo)
            x = s.step(mo, t, x, return_dict=False)[0]
            samples.append(x)
        files += [save(d, f"{name}_model_outputs", torch.cat(outs)), save(d, f"{name}_samples", torch.cat(samples))]
        meta[name] = {"steps": steps, "shift": shift}
    write_meta(d, {"case": "unipc", "runs": meta}, files)
    print("unipc ok")


# ---------------------------------------------------------------- end to end
def cmd_e2e(a):
    from diffusers import UniPCMultistepScheduler
    pipe = load_module("skyreels_v3/pipelines/reference_to_video_pipeline.py", "skyreels_v3.pipelines.reference_to_video_pipeline")
    twin = a.weights.startswith("twin")
    source = Source(a.weights.split(":", 1)[1] if twin else None)
    model, cfg = build_transformer(source)
    vae = load_vae()
    W, H = [int(v) for v in os.environ.get("QIS_SKY_E2E_SIZE", "128x96").split("x")]
    frames, steps = int(os.environ.get("QIS_SKY_E2E_FRAMES", "9")), int(os.environ.get("QIS_SKY_E2E_STEPS", "4"))
    nref = int(os.environ.get("QIS_SKY_E2E_REFS", "3"))
    gs, gsi = float(os.environ.get("QIS_SKY_E2E_GUIDE", "1.0")), float(os.environ.get("QIS_SKY_E2E_GUIDE_IMG", "1.0"))
    pert = float(os.environ.get("QIS_SKY_PERTURB", "0"))
    name = f"e2e_{W}x{H}_{frames}f_{steps}s_{nref}r" + ("" if gs == 1 and gsi == 1 else f"_g{gs:g}_{gsi:g}") + ("_pert" if pert else "")
    d = case_dir(name)
    P = type("P", (pipe.WanSkyReelsA2WanT2VPipeline,), {"_execution_device": property(lambda s: torch.device("cpu"))})
    p = P(tokenizer=None, text_encoder=None, transformer=model, vae=vae, scheduler=None)
    p.scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=5.0)
    real = pipe.retrieve_latents
    pipe.retrieve_latents = lambda e, generator=None, sample_mode="sample": real(e, generator, "argmax")   # mean of the posterior (QIS); the draw is measured in `refs`
    imgs = pipe.resize_ref_images(make_refs(W, H)[:nref], (W, H))
    files = [save(d, f"canvas{i}", np.array(c)) for i, c in enumerate(imgs)]
    g = torch.Generator().manual_seed(42)
    lat_f = (frames - 1) // 4 + 1
    noise = torch.randn(1, 16, lat_f, H // 8, W // 8, generator=g)
    if pert:
        noise = noise * (1 + pert * torch.randn(noise.shape, generator=torch.Generator().manual_seed(5)))
    files.append(save(d, "noise", noise[0]))
    ctx = golden_ctx()
    ctx_neg = torch.zeros_like(ctx)    # the official negative prompt is "": its umT5 output is not part of the golden set; zeros stand in (the DiT sees a fixed tensor)
    rec = {"steps": [], "preds": [], "cond": []}
    real_step = p.scheduler.step
    def step(model_output, timestep, sample, **kw):
        out = real_step(model_output, timestep, sample, **kw)
        rec["steps"].append(out[0].clone())
        return out
    p.scheduler.step = step
    real_fwd = model.forward
    def fwd(*args, **kw):
        out = real_fwd(*args, **kw)
        rec["preds"].append(out[0][0].clone())
        if not rec["cond"]:
            rec["cond"].append(kw["hidden_states"][0, :, lat_f:].clone())
        return out
    model.forward = fwd
    real_prep = P.prepare_latents
    def prep(self, *args, **kw):
        out = real_prep(self, *args, **kw)
        rec["ref"] = out[1][0].clone()
        return out
    P.prepare_latents = prep
    with torch.no_grad():
        vid = p(ref_imgs=imgs, prompt=None, prompt_embeds=ctx, negative_prompt_embeds=ctx_neg if (gs > 1) else None, height=H, width=W, num_frames=frames,
                num_inference_steps=steps, guidance_scale=gs, guidance_scale_img=gsi, generator=g, latents=noise.clone(), output_type="pt").frames
    files += [save(d, "steps", torch.stack(rec["steps"])), save(d, "preds", torch.stack(rec["preds"])), save(d, "ref_latents", rec["ref"]),
              save(d, "video", vid[0]), save(d, "context_neg", ctx_neg[0])]
    print(name, "video", tuple(vid.shape), "forwards", len(rec["preds"]))
    write_meta(d, {"case": name, "size": [W, H], "frames": frames, "steps": steps, "guidance": gs, "guidance_img": gsi, "weights": a.weights, "refs": nref,
                   "note": "video = postprocess_video(output_type='pt'): (F, 3, H, W) in [0, 1]"}, files)


# ---------------------------------------------------------------- text
def cmd_text(a):
    from transformers import AutoTokenizer, UMT5EncoderModel
    d = case_dir("text")
    tok = AutoTokenizer.from_pretrained(WEIGHTS, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(WEIGHTS, subfolder="text_encoder", torch_dtype=torch.float32).eval()
    pipe = load_module("skyreels_v3/pipelines/reference_to_video_pipeline.py", "skyreels_v3.pipelines.reference_to_video_pipeline")
    P = type("P", (pipe.WanSkyReelsA2WanT2VPipeline,), {"_execution_device": property(lambda s: torch.device("cpu"))})
    p = P(tokenizer=tok, text_encoder=enc, transformer=None, vae=None, scheduler=None)
    with torch.no_grad():
        emb = p._get_t5_prompt_embeds(prompt=PROMPT, max_sequence_length=512, device=torch.device("cpu"), dtype=torch.float32)
    off = torch.from_numpy(np.load(os.path.join(WANOUT, "t5/fox_out_f32.npy")))
    n = off.shape[0]
    rel = ((emb[0, :n] - off).norm() / off.norm()).item()
    print(f"SkyReels HF umT5 (fp32 shards as shipped) vs official-Wan umT5 (golden, bf16 weights): relL2 {rel:.3e}, rows beyond n are zero: {emb[0, n:].abs().max().item()}")
    # the official pipeline script loads the pipeline with torch_dtype=bfloat16: the encoder's weights are the fp32 shards rounded to bf16
    enc = enc.to(torch.bfloat16).to(torch.float32)
    p = P(tokenizer=tok, text_encoder=enc, transformer=None, vae=None, scheduler=None)
    with torch.no_grad():
        emb16 = p._get_t5_prompt_embeds(prompt=PROMPT, max_sequence_length=512, device=torch.device("cpu"), dtype=torch.float32)
    rel16 = ((emb16[0, :n] - off).norm() / off.norm()).item()
    print(f"SkyReels HF umT5 with the shards rounded to bf16 (what the script runs) vs official-Wan umT5: relL2 {rel16:.3e}")
    write_meta(d, {"case": "text", "rel_vs_official_wan_t5_fp32_shards": rel, "rel_vs_official_wan_t5_bf16_rounded": rel16, "n": n},
               [save(d, "embeds", emb[0]), save(d, "embeds_bf16w", emb16[0]), save(d, "official_wan", off)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--weights", default="orig")
    a = ap.parse_args()
    {"sizes": cmd_sizes, "refs": cmd_refs, "dit": cmd_dit, "unipc": cmd_unipc, "e2e": cmd_e2e, "text": cmd_text}[a.cmd](a)
