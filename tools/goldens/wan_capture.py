#!/usr/bin/env python3
"""Wan 2.2 goldens from the OFFICIAL code (Wan-Video/Wan2.2 @1ea34ff4, unmodified), torch CPU.

Producer: qis-wan-capture. Writes plain `.npy` + meta.json into <OUT>/<case>/ (refuses a folder it did not create).
Layout: OUT defaults to $QUANTUM_DEV_DATA/QIS/goldens/wan.   Weights: $QUANTUM_DEV_DATA/QIS/weights/wan.

Subcommands (each prints what it wrote):
  t5       umT5 encoder: tokens + outputs, fp32 (official full model), fp64 streamed layer by layer (sensitivity), optional twin
  (more are added with their phase)

`--weights orig` uses the shipped bf16 umT5 tensors; `--weights twin:<dir>` uses a dequantized copy of the converted q8 bytes
(written by wan_dequant.py), so the Swift q8 path can be compared at fp32 against an exact twin.
"""
import argparse, hashlib, json, os, sys, time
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


REF = os.environ.get("QIS_WAN_REF") or _dev_data("QIS/ref/wan22")
WEIGHTS = os.environ.get("QIS_WAN_WEIGHTS") or _dev_data("QIS/weights/wan")
OUT = os.environ.get("QIS_WAN_GOLDENS") or _dev_data("QIS/goldens/wan")
PRODUCER = "qis-wan-capture"
sys.path.insert(0, REF)
# Environment shim, not a change of the official code: t5.py evaluates `torch.cuda.current_device()` as a default argument at import,
# which raises on a CPU-only torch build. Nothing of the official computation depends on it (everything runs on CPU).
torch.cuda.current_device = lambda: 0
import warnings
warnings.filterwarnings("ignore", message=".*autocast.*")
# `wan/__init__` imports the speech/animate pipelines, which need packages without macOS wheels (decord, librosa, ...). None is on the
# path of the T2V / I2V / TI2V code; a missing one is replaced by an empty stub module so `import wan` succeeds.
import importlib, types
STUBBED = []
for _ in range(20):
    try:
        importlib.import_module("wan")
        break
    except ModuleNotFoundError as e:
        if e.name is None or e.name.split(".")[0] in ("torch", "einops", "diffusers", "numpy", "wan"):
            raise
        m = types.ModuleType(e.name)
        m.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else type(n, (), {})
        sys.modules[e.name] = m
        STUBBED.append(e.name)
torch.set_num_threads(int(os.environ.get("QIS_WAN_THREADS", "8")))

PROMPTS = {
    "fox": "A red fox runs through deep snow at dawn, low sun, breath steaming, cinematic tracking shot.",
    "neg": "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
}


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
    meta = dict(meta)
    meta.update({"producer": PRODUCER, "files": files, "torch": torch.__version__, "ref_commit": "1ea34ff48f87168174e12956e200b1d908b1c5ff", "stubbed_imports": STUBBED})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1, sort_keys=True)


def load_safetensors(path, keep=None):
    from safetensors import safe_open
    out = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if keep is None or keep(k):
                out[k] = f.get_tensor(k)
    return out


# ---------------------------------------------------------------- t5
def t5_tokens():
    from wan.modules.tokenizers import HuggingfaceTokenizer
    tok = HuggingfaceTokenizer(name=os.path.join(WEIGHTS, "t2v/google/umt5-xxl"), seq_len=512, clean="whitespace")
    res = {}
    for k, p in PROMPTS.items():
        ids, mask = tok([p], return_mask=True, add_special_tokens=True)
        res[k] = (ids, mask)
    return res


def t5_stream(state, ids, mask, dtype, record=()):
    """T5Encoder.forward (t5.py:303-312) with ONE official T5SelfAttention block resident: weights of layer i are loaded in turn.
    Identical operations; used for fp64 (a 24-layer fp64 encoder would need 45 GB) and validated against the full model in fp32."""
    from wan.modules.t5 import T5SelfAttention, T5RelativeEmbedding, T5LayerNorm
    dim, dim_attn, dim_ffn, heads, buckets = 4096, 4096, 10240, 64, 32
    emb = state["token_embedding.weight"].to(dtype)
    x = torch.nn.functional.embedding(ids, emb)
    block = T5SelfAttention(dim, dim_attn, dim_ffn, heads, buckets, shared_pos=False, dropout=0.0).to(dtype).eval()
    rec = {}
    for i in range(24):
        pre = f"blocks.{i}."
        block.load_state_dict({k[len(pre):]: v.to(dtype) for k, v in state.items() if k.startswith(pre)})
        x = block(x, mask, pos_bias=None)
        if i in record:
            rec[f"hidden_{i}"] = x.clone()
    norm = T5LayerNorm(dim).to(dtype)
    norm.load_state_dict({"weight": state["norm.weight"].to(dtype)})
    x = norm(x)
    rec["out"] = x
    return rec


def cmd_t5(a):
    from wan.modules.t5 import umt5_xxl
    d = case_dir("t5" if a.weights == "orig" else "t5_twin")
    toks = t5_tokens()
    twin = a.weights.startswith("twin")
    if twin:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import glob, wan_dequant
        state = wan_dequant.load_dequantized(sorted(glob.glob(a.weights.split(":", 1)[1] + "/model-*.safetensors")))
    else:
        state = load_safetensors(os.path.join(WEIGHTS, "ti2v/umt5-xxl-enc-bf16.safetensors"))
    files = []
    for k, (ids, mask) in toks.items():
        files.append(save(d, f"{k}_ids", ids.to(torch.int32)))
        files.append(save(d, f"{k}_mask", mask.to(torch.int32)))
    t0 = time.time()
    from wan.modules.t5 import T5RelativeEmbedding
    rp = torch.arange(512).unsqueeze(0) - torch.arange(512).unsqueeze(1)
    files.append(save(d, "bucket512", T5RelativeEmbedding(32, 64, bidirectional=True)._relative_position_bucket(rp).to(torch.int32)))
    if twin:
        # a full 24-layer fp32 model would hold a second 22 GB copy next to the dequantized state: the twin uses the streamed loop
        # (validated bit-identical to the full official model on the shipped weights in case `t5`, max abs 0.0)
        with torch.no_grad():
            for k, (ids, mask) in toks.items():
                n = int(mask.sum())
                r32 = t5_stream(state, ids, mask, torch.float32, record=(0, 11))
                files.append(save(d, f"{k}_out_f32", r32["out"][0, :n]))
                files.append(save(d, f"{k}_hidden0_f32", r32["hidden_0"][0]))
                files.append(save(d, f"{k}_hidden11_f32", r32["hidden_11"][0]))
    else:
        # fp32 full official model (T5Encoder via umt5_xxl)
        model = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.float32, device="cpu", dropout=0.0).eval().requires_grad_(False)
        model.load_state_dict(state)  # copy_ casts bf16 -> fp32 tensor by tensor (no second fp32 copy of the state)
        hidden = {}
        for li in (0, 11):
            model.blocks[li].register_forward_hook(lambda m, i, o, li=li: hidden.__setitem__(li, o.clone()))
        with torch.no_grad():
            for k, (ids, mask) in toks.items():
                out = model(ids, mask)
                n = int(mask.sum())
                files.append(save(d, f"{k}_out_f32", out[0, :n]))
                for li in (0, 11):
                    files.append(save(d, f"{k}_hidden{li}_f32", hidden[li][0]))
                if k == "fox":
                    st32 = t5_stream(state, ids, mask, torch.float32)
                    diff = (st32["out"][0, :n] - out[0, :n]).abs().max().item()
                    print("streamed fp32 vs full model max abs", diff)
                    assert diff == 0.0, "streaming orchestration must equal T5Encoder.forward"
        del model
    print("fp32 done", round(time.time() - t0, 1), "s")
    # fp64 streamed (sensitivity) ------------------------------------------------------------------------
    with torch.no_grad():
        for k, (ids, mask) in toks.items():
            n = int(mask.sum())
            r64 = t5_stream(state, ids, mask, torch.float64, record=(0, 11))
            files.append(save(d, f"{k}_out_f64", r64["out"][0, :n]))
            files.append(save(d, f"{k}_hidden0_f64", r64["hidden_0"][0]))
            files.append(save(d, f"{k}_hidden11_f64", r64["hidden_11"][0]))
            o32 = np.load(os.path.join(d, f"{k}_out_f32.npy")).astype(np.float64)
            o64 = r64["out"][0, :n].numpy()
            rel = np.linalg.norm(o32 - o64) / np.linalg.norm(o64)
            print(f"{k}: fp32 vs fp64 relL2 {rel:.3e}  maxAbs {np.abs(o32 - o64).max():.3e}")
    write_meta(d, {"case": "t5", "weights": a.weights, "prompts": PROMPTS, "text_len": 512}, files)


# ---------------------------------------------------------------- DiT (official WanModel.forward, unmodified, blocks streamed)
class TensorSource:
    """Tensors by official key from safetensors files; q8 triplets (`.weight` + `.scales` + `.biases`) are dequantized on access (the exact twin)."""
    def __init__(self, files):
        from safetensors import safe_open
        self.h = [safe_open(f, "pt") for f in files]
        self.where = {}
        for i, h in enumerate(self.h):
            for k in h.keys():
                self.where[k] = i

    def has(self, k):
        return k in self.where

    def get(self, k):
        t = self.h[self.where[k]].get_tensor(k)
        base = k[:-7]
        if k.endswith(".weight") and base + ".scales" in self.where:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import wan_dequant
            return wan_dequant.dequant(t, self.get(base + ".scales"), self.get(base + ".biases"))
        return t

    def prefix(self, p):
        return {k[len(p):]: self.get(k) for k in self.where if k.startswith(p) and not (k.endswith(".scales") or k.endswith(".biases") and k[:-7] + ".scales" in self.where)}


class LazyBlocks:
    """Stands in for `WanModel.blocks`: the official forward iterates it (`for block in self.blocks`), one real WanAttentionBlock is resident and
    receives block i's tensors (cast to `dtype`) on each step. The official forward runs unmodified."""
    def __init__(self, template, source, n, dtype, lora=None):
        self.template, self.source, self.n, self.dtype, self.lora = template, source, n, dtype, lora

    def __iter__(self):
        for i in range(self.n):
            sd = {k: v.to(self.dtype) for k, v in self.source.prefix(f"blocks.{i}.").items()}
            if self.lora is not None:
                self.lora(i, sd)
            self.template.load_state_dict(sd)
            yield self.template

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        raise IndexError


def official_attention_shim(dtype):
    """`wan.modules.model` imports `flash_attention`, which asserts CUDA. The official file's own fallback `attention()` (scaled_dot_product_attention) is
    used instead with `dtype` set to the golden's dtype (the official default casts q/k/v to bf16)."""
    import wan.modules.model as M
    import wan.modules.attention as A
    def fa(q, k, v, k_lens=None, window_size=(-1, -1), **kw):
        out = A.attention(q, k, v, dtype=dtype)
        return out.to(q.dtype)
    M.flash_attention = fa


def build_official_model(cfg_path, source, dtype, extra=None):
    from wan.modules.model import WanModel, WanAttentionBlock, rope_params
    cfg = json.load(open(cfg_path))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with torch.device("meta"):
        model = WanModel(**cfg)
    nonblock = {k: source.get(k).to(dtype) for k in model.state_dict() if not k.startswith("blocks.")}
    model.load_state_dict(nonblock, strict=False, assign=True)
    d = cfg["dim"] // cfg["num_heads"]
    model.freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))], dim=1)
    template = WanAttentionBlock(cfg["dim"], cfg["ffn_dim"], cfg["num_heads"], (-1, -1), True, True, cfg["eps"]).to(dtype).eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    model._modules["blocks"] = LazyBlocks(template, source, cfg["num_layers"], dtype)
    return model, cfg


def dit_forward(model, latent, t_tokens, ctx, seq_len, y=None, taps=None):
    """latent (C,F,H,W); t_tokens (seq_len,) per-token timesteps (the TI2V `temp_ts`); ctx (n,4096)."""
    hooks, rec = [], {}
    if taps:
        hooks.append(model.patch_embedding.register_forward_hook(lambda m, i, o: rec.__setitem__("patch", o.clone())))
        hooks.append(model.head.register_forward_hook(lambda m, i, o: rec.__setitem__("head", o.clone())))
        cnt = [0]
        tb = model.blocks.template
        def bh(m, i, o):
            if cnt[0] in taps:
                rec[f"block{cnt[0]}"] = o.clone()
            cnt[0] += 1
        hooks.append(tb.register_forward_hook(bh))
        # inside block 0 (bisection): module inputs and outputs
        for nm, mod in (("self_attn", tb.self_attn), ("cross_attn", tb.cross_attn), ("ffn", tb.ffn)):
            def mh(m, i, o, nm=nm):
                if cnt[0] == 0:
                    rec[f"b0_{nm}_in"] = i[0].clone()
                    rec[f"b0_{nm}_out"] = o.clone()
            hooks.append(mod.register_forward_hook(mh))
        hooks.append(tb.norm3.register_forward_hook(lambda m, i, o: rec.__setitem__("b0_norm3_out", o.clone()) if cnt[0] == 0 else None))
    with torch.no_grad():
        out = model([latent], t=t_tokens.unsqueeze(0), context=[ctx], seq_len=seq_len, y=None if y is None else [y])[0]
    for h in hooks:
        h.remove()
    return out, rec


def cmd_dit(a):
    """Whole-model TI2V-5B forward at a small grid, fp32 (and the same inputs in fp64 for the sensitivity)."""
    import glob
    twin = a.weights.startswith("twin")
    name = f"dit5b_{'twin' if twin else 'orig'}"
    big = os.environ.get("QIS_WAN_DIT_GRID")      # "FxHxW" latent grid: a larger asymmetric grid (RoPE axes at realistic extents); no perturbation run
    if big:
        name += "_grid" + big
    d = case_dir(name)
    if twin:
        files = sorted(glob.glob(a.weights.split(":", 1)[1] + "/model-*.safetensors"))
    else:
        files = sorted(glob.glob(os.path.join(WEIGHTS, "ti2v/diffusion_pytorch_model-*.safetensors")))
    source = TensorSource(files)
    cfg_path = os.path.join(WEIGHTS, "ti2v/config.json")
    official_attention_shim(torch.float32)
    g = torch.Generator().manual_seed(1234)
    F, H, W = [int(v) for v in big.split("x")] if big else (3, 8, 8)   # latent grid; tokens = 3 * 4 * 4 = 48
    latent = torch.randn(48, F, H, W, generator=g)
    ctx = torch.from_numpy(np.load(os.path.join(OUT, "t5/fox_out_f32.npy")))
    seq_len = F * (H // 2) * (W // 2)
    files_meta = [save(d, "latent", latent), save(d, "context", ctx)]
    cases = {"i2v": 500.0, "t2v": 500.0}
    # The official forward hard-codes float32 (`assert e.dtype == torch.float32`, `.float()` casts): it cannot run in float64 without editing it,
    # and a different thread count gives bit-identical results (measured). The fp32 sensitivity is measured by perturbation instead: the same
    # forward with the latent multiplied by (1 + 1e-6 * N(0,1)); amplification A = relL2(out) / relL2(in), expected fp32 roundoff of the
    # whole forward ~ A * 6e-8 * sqrt(#ops).
    for dtype, tag, pert in ((torch.float32, "f32", 0.0),) if big else ((torch.float32, "f32", 0.0), (torch.float32, "f32b", 1e-6)):
        model, cfg = build_official_model(cfg_path, source, dtype)
        latent_run = latent * (1 + pert * torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))) if pert else latent
        for mode, tv in cases.items():
            if mode == "i2v":    # TI2V first-frame conditioning: tokens of latent frame 0 have t = 0 (textimage2video.py:573)
                ts = torch.cat([torch.zeros(H // 2 * (W // 2)), torch.full((seq_len - (H // 2) * (W // 2),), tv)])
            else:
                ts = torch.full((seq_len,), tv)
            out, rec = dit_forward(model, latent_run.to(dtype), ts.to(dtype), ctx.to(dtype), seq_len, taps={0, 14, 29})
            for k, v in rec.items():
                files_meta.append(save(d, f"{mode}_{tag}_{k}", v))
            files_meta.append(save(d, f"{mode}_{tag}_out", out))
            files_meta.append(save(d, f"{mode}_timesteps", ts))
        del model
    for mode in (() if big else cases):
        o32 = np.load(os.path.join(d, f"{mode}_f32_out.npy")).astype(np.float64)
        o64 = np.load(os.path.join(d, f"{mode}_f32b_out.npy")).astype(np.float64)
        dl = np.load(os.path.join(d, "latent.npy")).astype(np.float64)
        rel_in = 1e-6 * 1.0  # relL2 of the multiplicative perturbation of unit-variance noise
        amp = np.linalg.norm(o32 - o64) / np.linalg.norm(o64) / rel_in
        print(f"{mode}: perturbation 1e-6 -> output relL2 {np.linalg.norm(o32 - o64) / np.linalg.norm(o64):.3e} (amplification A = {amp:.2f}); expected fp32 roundoff ~ {amp * 6e-8:.2e}")
    write_meta(d, {"case": name, "weights": a.weights, "grid": [F, H, W], "attention": "fallback attention() fp32 (shim)", "config": json.load(open(cfg_path))}, files_meta)


# ---------------------------------------------------------------- UniPC
def cmd_unipc(a):
    """FlowUniPCMultistepScheduler (official, fp32) driven by fed random model outputs: timesteps, sigmas and the sample after every step."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    d = case_dir("unipc")
    files, meta = [], {}
    for name, steps, shift in (("s50_shift5", 50, 5.0), ("s40_shift12", 40, 12.0), ("s4_shift5", 4, 5.0), ("s2_shift3", 2, 3.0)):
        sch = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        sch.set_timesteps(steps, device="cpu", shift=shift)
        g = torch.Generator().manual_seed(99)
        x = torch.randn(1, 16, 3, 8, 8, generator=g)
        files.append(save(d, f"{name}_timesteps", sch.timesteps.to(torch.int64)))
        files.append(save(d, f"{name}_sigmas", sch.sigmas))
        files.append(save(d, f"{name}_x0", x))
        outs, samples = [], []
        for i, t in enumerate(sch.timesteps):
            mo = torch.randn(1, 16, 3, 8, 8, generator=g) * 0.5
            outs.append(mo)
            x = sch.step(mo, t, x, return_dict=False, generator=None)[0]
            samples.append(x)
        files.append(save(d, f"{name}_model_outputs", torch.cat(outs)))
        files.append(save(d, f"{name}_samples", torch.cat(samples)))
        meta[name] = {"steps": steps, "shift": shift}
    write_meta(d, {"case": "unipc", "runs": meta}, files)
    print("unipc goldens written")


# ---------------------------------------------------------------- VAE
def cmd_vae(a):
    """Official Wan2_1_VAE / Wan2_2_VAE (fp32 and fp64 on the same inputs): encode of a clip, decode of latents, single-frame image paths."""
    kind = a.weights  # "2.1" or "2.2"
    from wan.modules.vae2_1 import Wan2_1_VAE
    from wan.modules.vae2_2 import Wan2_2_VAE
    d = case_dir(f"vae{kind.replace('.', '')}")
    if kind == "2.1":
        pth = os.path.join(WEIGHTS, "t2v/Wan2.1_VAE.pth")
        mk = lambda dt: Wan2_1_VAE(z_dim=16, vae_pth=pth, dtype=dt, device="cpu")
        zc, px_h, px_w, stride = 16, 80, 96, 8
    else:
        pth = os.path.join(WEIGHTS, "ti2v/Wan2.2_VAE.pth")
        mk = lambda dt: Wan2_2_VAE(z_dim=48, c_dim=160, vae_pth=pth, dtype=dt, device="cpu")
        zc, px_h, px_w, stride = 48, 128, 192, 16
    g = torch.Generator().manual_seed(2024)
    frames = 17
    # a smooth moving gradient plus noise: keeps the encoder away from the pure-noise regime
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, px_h), torch.linspace(-1, 1, px_w), indexing="ij")
    vid = torch.stack([torch.stack([torch.sin(3 * xx + 0.2 * t + c) * 0.5 + 0.3 * yy for c in range(3)]) for t in range(frames)], dim=1)
    vid = (vid + 0.1 * torch.randn(vid.shape, generator=g)).clamp(-1, 1)
    lat_t = (frames - 1) // 4 + 1
    z = torch.randn(zc, lat_t, px_h // stride, px_w // stride, generator=g)
    files = [save(d, "video", vid), save(d, "latents", z), save(d, "image", vid[:, :1])]
    res = {}
    for dt, tag in ((torch.float32, "f32"), (torch.float64, "f64")):
        w = mk(dt)
        if dt == torch.float64:
            w.model = w.model.double()
        with torch.no_grad():
            enc = w.encode([vid.to(dt)])[0]
            enc1 = w.encode([vid[:, :1].to(dt)])[0]
            dec = w.decode([z.to(dt)])[0]
            dec1 = w.decode([z[:, :1].to(dt)])[0]
        res[tag] = (enc, enc1, dec, dec1)
        for nm, v in zip(("encode_clip", "encode_image", "decode_clip", "decode_image"), res[tag]):
            files.append(save(d, f"{nm}_{tag}", v))
        del w
    for i, nm in enumerate(("encode_clip", "encode_image", "decode_clip", "decode_image")):
        x32, x64 = res["f32"][i].double(), res["f64"][i]
        print(f"vae{kind} {nm}: fp32 vs fp64 relL2 {((x32 - x64).norm() / x64.norm()).item():.3e} maxAbs {(x32 - x64).abs().max().item():.3e}")
    write_meta(d, {"case": "vae" + kind, "frames": frames, "px": [px_h, px_w]}, files)


# ---------------------------------------------------------------- end to end TI2V-5B (official WanTI2V.t2v / .i2v, unmodified)
def cmd_e2e5b(a):
    """`WanTI2V.t2v` / `WanTI2V.i2v` run as written (textimage2video.py) on CPU: the instance is built with `__new__` and its attributes injected
    (the constructor wants CUDA devices and the 11 GB umT5): official model (blocks streamed, weights = the twin), official `Wan2_2_VAE`, a text encoder
    stub that returns the golden umT5 outputs. torch.randn / the scheduler step / the model forward are wrapped to RECORD their results only."""
    import glob
    import wan.textimage2video as TI
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae2_2 import Wan2_2_VAE
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from PIL import Image
    twin = a.weights.startswith("twin")
    pert = float(os.environ.get("QIS_WAN_PERTURB", "0"))
    name = ("e2e5b_twin" if twin else "e2e5b_orig") + ("_pert" if pert else "")
    d = case_dir(name)
    files = sorted(glob.glob(a.weights.split(":", 1)[1] + "/model-*.safetensors")) if twin else sorted(glob.glob(os.path.join(WEIGHTS, "ti2v/diffusion_pytorch_model-*.safetensors")))
    source = TensorSource(files)
    official_attention_shim(torch.float32)
    cfg = WAN_CONFIGS["ti2v-5B"]
    model, _ = build_official_model(os.path.join(WEIGHTS, "ti2v/config.json"), source, torch.float32)
    t5dir = os.path.join(OUT, "t5_twin" if twin else "t5")
    ctx = {PROMPTS["fox"]: torch.from_numpy(np.load(os.path.join(t5dir, "fox_out_f32.npy"))),
           cfg.sample_neg_prompt: torch.from_numpy(np.load(os.path.join(t5dir, "neg_out_f32.npy")))}
    assert cfg.sample_neg_prompt == PROMPTS["neg"]

    class Stub:
        def __call__(self, texts, device):
            return [ctx[t].to(device) for t in texts]
    inst = TI.WanTI2V.__new__(TI.WanTI2V)
    inst.device = torch.device("cpu"); inst.config = cfg; inst.rank = 0; inst.t5_cpu = True; inst.init_on_cpu = False
    inst.num_train_timesteps = cfg.num_train_timesteps; inst.param_dtype = cfg.param_dtype
    inst.text_encoder = Stub(); inst.vae_stride = cfg.vae_stride; inst.patch_size = cfg.patch_size
    inst.vae = Wan2_2_VAE(z_dim=48, c_dim=160, vae_pth=os.path.join(WEIGHTS, "ti2v/Wan2.2_VAE.pth"), dtype=torch.float32, device="cpu")
    inst.model = model; inst.sp_size = 1; inst.sample_neg_prompt = cfg.sample_neg_prompt

    # recorders (the wrapped functions run unchanged)
    rec = {"noise": [], "steps": [], "preds": [], "z": []}
    real_randn = torch.randn
    def randn(*args, **kw):
        out = real_randn(*args, **kw)
        if out.dim() == 4 and out.shape[0] == 48:
            if pert:   # sensitivity run: the noise is multiplied by (1 + pert * N(0,1)) with an independent stream
                out = out * (1 + pert * real_randn(out.shape, generator=torch.Generator().manual_seed(5)))
            rec["noise"].append(out.clone())
        return out
    torch.randn = randn
    real_step = FlowUniPCMultistepScheduler.step
    def step(self, *args, **kw):
        out = real_step(self, *args, **kw)
        rec["steps"].append(out[0].clone())
        return out
    FlowUniPCMultistepScheduler.step = step
    real_fwd = model.forward
    def fwd(*args, **kw):
        out = real_fwd(*args, **kw)
        rec["preds"].append(out[0].clone())
        return out
    model.forward = fwd
    real_enc = inst.vae.encode
    def enc(x):
        out = real_enc(x)
        rec["z"].append(out[0].clone())
        return out
    inst.vae.encode = enc

    W, H = [int(v) for v in os.environ.get("QIS_WAN_E2E_SIZE", "160x160").split("x")]
    frames, steps, shift, guide, seed = int(os.environ.get("QIS_WAN_E2E_FRAMES", "9")), int(os.environ.get("QIS_WAN_E2E_STEPS", "6")), 5.0, 5.0, 42
    meta_files = []
    if os.environ.get("QIS_WAN_E2E_SIZE"):
        name = name + "_" + os.environ["QIS_WAN_E2E_SIZE"]
        d = case_dir(name)
    for mode in os.environ.get("QIS_WAN_E2E_MODES", "t2v,i2v").split(","):
        for k in rec:
            rec[k].clear()
        if mode == "t2v":
            vid = inst.t2v(PROMPTS["fox"], size=(W, H), frame_num=frames, shift=shift, sample_solver="unipc", sampling_steps=steps,
                           guide_scale=guide, n_prompt="", seed=seed, offload_model=False)
        else:
            yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
            arr = torch.stack([0.5 + 0.4 * torch.sin(6 * xx + c) * torch.cos(4 * yy) for c in range(3)], dim=-1)
            img_u8 = (arr * 255).round().clamp(0, 255).to(torch.uint8).numpy()
            meta_files.append(save(d, "image_u8", img_u8))
            vid = inst.i2v(PROMPTS["fox"], Image.fromarray(img_u8), max_area=W * H, frame_num=frames, shift=shift, sample_solver="unipc",
                           sampling_steps=steps, guide_scale=guide, n_prompt="", seed=seed, offload_model=False)
        meta_files.append(save(d, f"{mode}_noise", rec["noise"][0]))
        meta_files.append(save(d, f"{mode}_steps", torch.stack(rec["steps"])))
        meta_files.append(save(d, f"{mode}_preds", torch.stack(rec["preds"])))   # (2 * steps): cond, uncond per step
        if rec["z"]:
            meta_files.append(save(d, f"{mode}_z", rec["z"][0]))
        meta_files.append(save(d, f"{mode}_video", vid))
        print(mode, "video", tuple(vid.shape), "steps recorded", len(rec["steps"]), "preds", len(rec["preds"]))
    torch.randn = real_randn
    write_meta(d, {"case": name, "weights": a.weights, "size": [W, H], "frames": frames, "steps": steps, "shift": shift, "guide": guide, "seed": seed}, meta_files)


# ---------------------------------------------------------------- A14B experts: whole-model forward and end to end
class LoraSource(TensorSource):
    """The exact twin of a Lightning-patched expert: lightx2v's merge semantics on the twin's float32 tensors (`W + up @ down`, `diff` added to the
    weight / norm weight, `diff_b` to the bias, `diff_m` to the modulation; strength 1)."""
    def __init__(self, files, lora_path):
        super().__init__(files)
        from safetensors import safe_open
        self.lora = {}
        with safe_open(lora_path, "pt") as f:
            for k in f.keys():
                self.lora[k[len("diffusion_model."):]] = f.get_tensor(k).to(torch.float32)
        self.used = set()

    def _add(self, t, key):
        d = self.lora[key]
        self.used.add(key)
        return t + d

    def get(self, k):
        t = super().get(k)
        if k.endswith(".weight"):
            base = k[:-7]
            if base + ".lora_down.weight" in self.lora:
                self.used.update([base + ".lora_down.weight", base + ".lora_up.weight"])
                t = t + self.lora[base + ".lora_up.weight"] @ self.lora[base + ".lora_down.weight"]
            if base + ".diff" in self.lora:
                t = self._add(t, base + ".diff")
        elif k.endswith(".bias") and k[:-5] + ".diff_b" in self.lora:
            t = self._add(t, k[:-5] + ".diff_b")
        elif k.endswith("modulation") and k[:-10] + "diff_m" in self.lora:
            t = self._add(t, k[:-10] + "diff_m")
        return t

    def unused(self):
        return sorted(set(self.lora) - self.used)


def cmd_dita14(a):
    """Whole-model forward of one A14B expert (twin weights, blocks streamed) on a small asymmetric grid, fp32. Env: QIS_WAN_CASE (golden folder),
    QIS_WAN_CFG (the expert config.json), QIS_WAN_LORA (optional Lightning file merged into the twin), QIS_WAN_GRID (FxHxW latent grid)."""
    import glob
    case = os.environ["QIS_WAN_CASE"]
    d = case_dir(case)
    files = sorted(glob.glob(a.weights.split(":", 1)[1] + "/model-*.safetensors"))
    lora = os.environ.get("QIS_WAN_LORA")
    source = LoraSource(files, lora) if lora else TensorSource(files)
    cfg_path = os.environ["QIS_WAN_CFG"]
    official_attention_shim(torch.float32)
    model, cfg = build_official_model(cfg_path, source, torch.float32)
    F, H, W = [int(v) for v in os.environ.get("QIS_WAN_GRID", "3x12x16").split("x")]
    g = torch.Generator().manual_seed(4321)
    zc = cfg["out_dim"]
    latent = torch.randn(zc, F, H, W, generator=g)
    y = torch.randn(cfg["in_dim"] - zc, F, H, W, generator=g) if cfg["in_dim"] != zc else None
    ctx = torch.from_numpy(np.load(os.path.join(OUT, "t5_twin/fox_out_f32.npy")))
    seq_len = F * (H // 2) * (W // 2)
    meta = [save(d, "latent", latent), save(d, "context", ctx)]
    if y is not None:
        meta.append(save(d, "y", y))
    t = float(os.environ.get("QIS_WAN_T", "800"))
    out, rec = dit_forward(model, latent, torch.full((seq_len,), t), ctx, seq_len, y=y, taps={0, cfg["num_layers"] // 2, cfg["num_layers"] - 1})
    for k, v in rec.items():
        meta.append(save(d, k, v))
    meta.append(save(d, "out", out))
    if lora:
        print("LoRA tensors not consumed:", source.unused())
    write_meta(d, {"case": case, "weights": a.weights, "lora": lora, "grid": [F, H, W], "t": t, "config": cfg}, meta)
    print(case, "out", tuple(out.shape))


def cmd_e2ea14(a):
    """`WanT2V.generate` / `WanI2V.generate` (A14B, two experts, boundary switch, CFG tuple) run as written on CPU: instance built with `__new__`, the experts
    are the official model with streamed blocks (weights = the twins), official Wan2_1_VAE, text encoder stub returning the golden umT5 outputs.
    Env: QIS_WAN_KIND (t2v|i2v), QIS_WAN_HIGH / QIS_WAN_LOW (twin expert dirs), QIS_WAN_E2E_SIZE (WxH), _FRAMES, _STEPS."""
    import glob
    import wan.text2video as T2
    import wan.image2video as I2
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae2_1 import Wan2_1_VAE
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from PIL import Image
    kind = os.environ["QIS_WAN_KIND"]
    cfg = WAN_CONFIGS["t2v-A14B" if kind == "t2v" else "i2v-A14B"]
    W, H = [int(v) for v in os.environ.get("QIS_WAN_E2E_SIZE", "192x128").split("x")]
    frames, steps = int(os.environ.get("QIS_WAN_E2E_FRAMES", "9")), int(os.environ.get("QIS_WAN_E2E_STEPS", "4"))
    pert = float(os.environ.get("QIS_WAN_PERTURB", "0"))
    name = f"e2e_{kind}a14_{W}x{H}_{frames}f_{steps}s" + ("_pert" if pert else "")
    d = case_dir(name)
    official_attention_shim(torch.float32)
    sub = "t2v" if kind == "t2v" else "i2v"
    def expert(var):
        files = sorted(glob.glob(os.environ[var] + "/model-*.safetensors"))
        m, _ = build_official_model(os.path.join(WEIGHTS, f"{sub}/high_noise_model/config.json"), TensorSource(files), torch.float32)
        return m
    high, low = expert("QIS_WAN_HIGH"), expert("QIS_WAN_LOW")
    ctx = {PROMPTS["fox"]: torch.from_numpy(np.load(os.path.join(OUT, "t5_twin/fox_out_f32.npy"))),
           cfg.sample_neg_prompt: torch.from_numpy(np.load(os.path.join(OUT, "t5_twin/neg_out_f32.npy")))}

    class Stub:
        def __call__(self, texts, device):
            return [ctx[t].to(device) for t in texts]
    mod = T2.WanT2V if kind == "t2v" else I2.WanI2V
    inst = mod.__new__(mod)
    inst.device = torch.device("cpu"); inst.config = cfg; inst.rank = 0; inst.t5_cpu = True; inst.init_on_cpu = False
    inst.num_train_timesteps = cfg.num_train_timesteps; inst.param_dtype = cfg.param_dtype; inst.boundary = cfg.boundary
    inst.text_encoder = Stub(); inst.vae_stride = cfg.vae_stride; inst.patch_size = cfg.patch_size
    inst.vae = Wan2_1_VAE(z_dim=16, vae_pth=os.path.join(WEIGHTS, "t2v/Wan2.1_VAE.pth"), dtype=torch.float32, device="cpu")
    inst.high_noise_model = high; inst.low_noise_model = low; inst.sp_size = 1; inst.sample_neg_prompt = cfg.sample_neg_prompt

    rec = {"noise": [], "steps": [], "preds": [], "which": [], "y": []}
    real_randn = torch.randn
    def randn(*args, **kw):
        out = real_randn(*args, **kw)
        if out.dim() == 4 and out.shape[0] == 16:
            if pert:   # sensitivity run: noise * (1 + pert * N(0,1)), independent stream
                out = out * (1 + pert * real_randn(out.shape, generator=torch.Generator().manual_seed(5)))
            rec["noise"].append(out.clone())
        return out
    torch.randn = randn
    real_step = FlowUniPCMultistepScheduler.step
    def step(self, *args, **kw):
        out = real_step(self, *args, **kw)
        rec["steps"].append(out[0].clone())
        return out
    FlowUniPCMultistepScheduler.step = step
    for tag, m in (("high", high), ("low", low)):
        real_fwd = m.forward
        def fwd(*args, _f=real_fwd, _t=tag, **kw):
            out = _f(*args, **kw)
            rec["preds"].append(out[0].clone()); rec["which"].append(0 if _t == "high" else 1)
            if kw.get("y") is not None and not rec["y"]:
                rec["y"].append(kw["y"][0].clone())
            return out
        m.forward = fwd
    meta = []
    if kind == "t2v":
        vid = inst.generate(PROMPTS["fox"], size=(W, H), frame_num=frames, shift=cfg.sample_shift, sample_solver="unipc", sampling_steps=steps,
                            guide_scale=cfg.sample_guide_scale, n_prompt="", seed=42, offload_model=False)
    else:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 100), torch.linspace(0, 1, 150), indexing="ij")   # not the target size: exercises the resize
        arr = torch.stack([0.5 + 0.4 * torch.sin(6 * xx + c) * torch.cos(4 * yy) for c in range(3)], dim=-1)
        img_u8 = (arr * 255).round().clamp(0, 255).to(torch.uint8).numpy()
        meta.append(save(d, "image_u8", img_u8))
        vid = inst.generate(PROMPTS["fox"], Image.fromarray(img_u8), max_area=W * H, frame_num=frames, shift=cfg.sample_shift, sample_solver="unipc",
                            sampling_steps=steps, guide_scale=cfg.sample_guide_scale, n_prompt="", seed=42, offload_model=False)
    torch.randn = real_randn
    meta += [save(d, "noise", rec["noise"][0]), save(d, "steps", torch.stack(rec["steps"])), save(d, "preds", torch.stack(rec["preds"])),
             save(d, "which", torch.tensor(rec["which"])), save(d, "video", vid)]
    if rec["y"]:
        meta.append(save(d, "y", rec["y"][0]))
    write_meta(d, {"case": name, "kind": kind, "size": [W, H], "frames": frames, "steps": steps, "boundary": cfg.boundary, "guide": list(cfg.sample_guide_scale)}, meta)
    print(name, "video", tuple(vid.shape), "forwards", len(rec["preds"]), "experts used", rec["which"])


def cmd_cond(a):
    """Small official pieces of the A14B path: `torch.nn.functional.interpolate(mode='bicubic')` (the I2V first-frame resize, image2video.py) at a
    down and an up scale, and the lightx2v 4-step distill scheduler (`WanStepDistillScheduler`, copied formula for formula; float32 torch)."""
    d = case_dir("cond")
    meta = []
    g = torch.Generator().manual_seed(11)
    for tag, (h0, w0, h1, w1) in {"down": (100, 150, 48, 72), "up": (37, 29, 80, 64)}.items():
        img = torch.rand(3, h0, w0, generator=g) * 2 - 1
        out = torch.nn.functional.interpolate(img[None], size=(h1, w1), mode="bicubic")[0]
        meta += [save(d, f"bicubic_{tag}_in", img), save(d, f"bicubic_{tag}_out", out)]
    # lightx2v/models/schedulers/wan/step_distill/scheduler.py (set_denoising_timesteps, step_post)
    for shift in (5.0, 12.0):
        lst = [1000, 750, 500, 250]
        sigmas = torch.linspace(1.0, 0.0, 1001)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * 1000
        idx = [1000 - x for x in lst]
        timesteps, sigmas = timesteps[idx], sigmas[idx]
        lat = torch.randn(16, 3, 8, 8, generator=g)
        meta += [save(d, f"distill{int(shift)}_timesteps", timesteps), save(d, f"distill{int(shift)}_sigmas", sigmas), save(d, f"distill{int(shift)}_x0", lat)]
        chain = []
        for i in range(4):
            v = torch.randn(16, 3, 8, 8, generator=g)
            meta.append(save(d, f"distill{int(shift)}_v{i}", v))
            n = lat - sigmas[i].item() * v
            if i < 3:
                n = n + v * sigmas[i + 1].item()
            lat = n
            chain.append(lat.clone())
        meta.append(save(d, f"distill{int(shift)}_chain", torch.stack(chain)))
    write_meta(d, {"case": "cond", "source": "torch interpolate bicubic; lightx2v WanStepDistillScheduler formulas"}, meta)
    print("cond ok")


CLEAN_CASES = [
    "A red fox runs through deep snow at dawn.",
    "  leading   and   trailing  spaces \t and\ttabs\n\nnewlines  ",
    "\u201cCurly\u201d quotes, it\u2019s a \u2018test\u2019 \u2014 dash\u2026 ellipsis",
    "Fullwidth \uff21\uff22\uff23 \uff11\uff12\uff13 \uff0c \uff01 \uff1f and halfwidth \uff76\uff85",
    "Ligatures \ufb01nd \ufb02ow \ufb00 \ufb03 ok",
    "Entities &amp; &lt;b&gt; &quot;x&quot; &#39;y&#39; &amp;amp; &nbsp;z &eacute; &#x4e2d;",
    "caf\u00e9 vs cafe\u0301 (NFC) and Å vs A\u030a",
    "Controls \u0000\u0001\u0007 \u200b zero width \u00a0 nbsp \u3000 ideographic space",
    "\u4e00\u53ea\u7ea2\u8272\u7684\u72d0\u72f8\u5728\u96ea\u5730\u91cc\u5954\u8dd1\uff0c\u9ec4\u660f\u3002",
    "Emoji \U0001f98a in the snow \u2744\ufe0f and \U0001f1e9\U0001f1ea",
    "line\r\nbreaks\rhere\u2028and\u2029there",
    "<p>tags</p> stay? &lt;p&gt; \\n literal",
    PROMPTS["neg"],
    "ALL CAPS and MiXeD with numbers 12345 and symbols @#$%^&*()",
    "Tr\u00e8s long " + "word " * 700,
]

def cmd_tokens(a):
    import ftfy, html, re
    from wan.modules.tokenizers import HuggingfaceTokenizer, basic_clean, whitespace_clean
    d = case_dir("tokens")
    tok = HuggingfaceTokenizer(name=os.path.join(WEIGHTS, "t2v/google/umt5-xxl"), seq_len=512, clean="whitespace")
    rows = []
    for t in CLEAN_CASES:
        cleaned = whitespace_clean(basic_clean(t))
        ids, mask = tok([t], return_mask=True, add_special_tokens=True)
        n = int(mask.sum())
        rows.append({"input": t, "basic": basic_clean(t), "cleaned": cleaned, "ids": ids[0, :n].tolist(), "n": n})
    json.dump(rows, open(os.path.join(d, "cases.json"), "w"), ensure_ascii=False, indent=1)
    write_meta(d, {"case": "tokens", "ftfy": ftfy.__version__}, [{"name": "cases.json"}])
    print(len(rows), "cases; token counts", [r["n"] for r in rows])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--weights", default="orig")
    a = ap.parse_args()
    {"t5": cmd_t5, "tokens": cmd_tokens, "dit": cmd_dit, "unipc": cmd_unipc, "vae": cmd_vae, "e2e5b": cmd_e2e5b, "dita14": cmd_dita14, "e2ea14": cmd_e2ea14, "cond": cmd_cond}[a.cmd](a)
