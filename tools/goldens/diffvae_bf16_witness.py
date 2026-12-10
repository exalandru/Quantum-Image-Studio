"""bf16 witness of the DiffVAE decode: the official decoder in bf16 on CPU, same latent and same fed noise as the fp32 `diffvae`
goldens. Writes `diffvae_bf16/out_fhwc_bf16.npy` (float32 [F,H,W,3] in [0,1]) next to them. Used by the Swift bf16 parity test to
judge the Swift bf16 decode against the reference's own bf16-vs-fp32 distance.
Run: build/goldens-venv-ltx/bin/python tools/goldens/diffvae_bf16_witness.py"""
import os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ltx25_capture as cap  # noqa: E402

GOLD = Path(os.environ.get("QIS_GOLDENS", "$QUANTUM_DEV_DATA/QFM/goldens")) / "ltx25"
SRC = GOLD / "diffvae"
OUT = GOLD / "diffvae_bf16"


def main() -> None:
    torch.set_num_threads(int(os.environ.get("QIS_TORCH_THREADS", "8")))
    from ltx_core.loader.registry import ModelRegistry
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_core.model.video_vae import VideoDecoderConfigurator, video_decoder_sd_ops_for_checkpoint
    from ltx_core.model.video_vae.transformer import DiffVAEBlockKind, DiffVAEConfig, NAttentionKind, apply_diffvae_config

    z = torch.from_numpy(np.load(SRC / "in_latent.npy")).to(torch.bfloat16)
    noise = torch.from_numpy(np.load(SRC / "decode_noise.npy")).to(torch.bfloat16)
    sd_ops = video_decoder_sd_ops_for_checkpoint(str(cap.VIDEO_VAE_DIFF), diffusion_vae=True)
    dec = SimpleBuilder(VideoDecoderConfigurator, (cap.VIDEO_VAE_DIFF,), sd_ops, registry=ModelRegistry()).build(
        device=torch.device("cpu"), dtype=torch.bfloat16).eval()
    apply_diffvae_config(dec, DiffVAEConfig(block=DiffVAEBlockKind.COMBINED, w_chunks=1, natten_backend=None,
                                            attention=NAttentionKind.EAGER_SDPA, compile_blocks=False, compile_det_stages=False))
    calls = []
    o_randn = torch.randn

    def replay(*a, **k):
        shape = tuple(a[0]) if a and not isinstance(a[0], int) else tuple(a)
        calls.append(shape)
        assert shape == tuple(noise.shape), (shape, tuple(noise.shape))
        return noise.clone()

    torch.randn = replay
    t0 = time.time()
    try:
        with torch.inference_mode():
            frames = torch.cat(list(dec.decode_video(z, tiling_config=None, generator=torch.Generator().manual_seed(7))), dim=0)
    finally:
        torch.randn = o_randn
    out = frames.to(torch.float32).numpy()
    ref = np.load(SRC / "out_fhwc.npy")
    d = np.abs(out - ref)
    rel = float(np.linalg.norm((out - ref).ravel()) / np.linalg.norm(ref.ravel()))
    print(f"bf16 {out.shape} {frames.dtype} in {time.time()-t0:.0f}s; draws {calls}; vs fp32 golden: maxAbs {d.max():.3e} relL2 {rel:.3e}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "out_fhwc_bf16.npy", out)


if __name__ == "__main__":
    main()
