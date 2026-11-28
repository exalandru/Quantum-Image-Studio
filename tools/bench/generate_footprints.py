#!/usr/bin/env python3
"""
Generate src/app/Sources/QISCore/Resources/footprints.json from
build/agents/q1-results.json and src/engine/FOOTPRINTS.md.

Formula for missing (unmeasured) entries:
  - Quantized affine weights (group_size=64) take (bits + 0.5) bits/element
    (bits for packed weights + 0.5 bits/elem for bf16 scales and biases).
  - Converted disk size scales the quantized portion by (bits + 0.5) / (ref_bits + 0.5)
    while keeping unquantized components (VAE, embeddings, norms) constant.
  - Peak generating footprint at the model's default resolution =
    active_weights_gb(bits) + family_non_weight_overhead_gb
    where non_weight_overhead_gb is derived from the family's measured peak footprint
    minus its active weight size in q1-results.json or FOOTPRINTS.md.
  - All estimated entries are flagged "measured": false so the install sheet displays "~".
"""
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
Q1_RESULTS = REPO_ROOT / "build/agents/q1-results.json"
FOOTPRINTS_MD = REPO_ROOT / "src/engine/FOOTPRINTS.md"
OUT_JSON = REPO_ROOT / "src/app/Sources/QISCore/Resources/footprints.json"

FAMILY_TO_MODEL_ID = {
    "krea2": "krea-2-turbo",
    "ideogram4": "ideogram-4",
    "h3image": "h3-image",
    "qwen21": "qwen-image-2.1",
    "flux3": "flux-3-image-klein",
    "anima": "anima",
    "fibo2": "fibo-2",
    "moss": "moss-image",
}

DEFAULT_RES = {
    "krea2": 1024,
    "ideogram4": 1024,
    "h3image": 2048,
    "qwen21": 1024,
    "flux3": 1024,
    "anima": 1024,
    "fibo2": 1024,
    "moss": 1024,
}

ALLOWED_BITS = {
    "krea2": (8, 6, 4),
    "ideogram4": (8, 6, 4),
    "h3image": (8, 6, 4),
    "qwen21": (8, 6, 4),
    "flux3": (8, 6, 4),
    "anima": (8, 6),  # Anima never allows 4 bits
    "fibo2": (8, 6, 4),
    "moss": (8, 6, 4),
}

# Measured in Brief S9 (s9-convert-q8.log & s9-report.md):
#   converted q8 (both DiTs + shared text_encoder/text_conditioner/vae/tokenizers): 5,474,295,783 bytes
#   1024^2 q8 Aesthetic peak footprint (/usr/bin/time -l): 7.13 GB (Turbo: 7.15 GB)
ANIMA_Q8_BYTES = 5_474_295_783
ANIMA_Q8_PEAK_GB = 7.13


def estimate_anima(bits: int) -> tuple[int, float]:
    # Unquantized components: VAE (0.254 GB) + llm_adapter (0.27 GB) + embed_tokens (0.31 GB) + tokenizers (~0.016 GB)
    unquant_bytes = 850_000_000
    quant_q8_bytes = max(0, ANIMA_Q8_BYTES - unquant_bytes)
    scale = (bits + 0.5) / 8.5
    est_bytes = int(round(unquant_bytes + quant_q8_bytes * scale))
    # Only one 2B DiT (~2.05 GB at q8) is resident during denoising; text encoder is released first.
    single_dit_q8_gb = 2.05
    non_weight_overhead_gb = ANIMA_Q8_PEAK_GB - single_dit_q8_gb
    est_peak_gb = round(single_dit_q8_gb * scale + non_weight_overhead_gb, 2)
    return est_bytes, est_peak_gb


def parse_footprints_md(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    """Extracts (family, res) -> {mlx_peak_after_gb, footprint_after_gb} from FOOTPRINTS.md."""
    table: dict[tuple[str, int], dict[str, float]] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 12 or cols[0] in ("family", "---"):
            continue
        fam = cols[0]
        m = re.match(r"^(\d+)x\1$", cols[1])
        if not m:
            continue
        res = int(m.group(1))
        try:
            table[(fam, res)] = {
                "mlx_peak_after_gb": float(cols[9]),
                "footprint_after_gb": float(cols[11]),
            }
        except ValueError:
            continue
    return table


def max_measured_footprint(runs: dict, family: str, bits: int, res: int) -> float | None:
    prefix = f"{family}/q{bits}/{res}/"
    vals = [
        v["footprint_gb"]
        for k, v in runs.items()
        if k.startswith(prefix) and isinstance(v.get("footprint_gb"), (int, float))
    ]
    return max(vals) if vals else None


def estimate_ideogram4(bits: int, q8_bytes: int, q8_peak_gb: float) -> tuple[int, float]:
    # Ideogram 4 keeps dual transformers + VAE resident during denoising; text encoder is released first.
    # Unquantized portion (VAE 0.17 GB + non-quantized heads/embeddings ~0.50 GB) = 0.67 GB.
    unquant_bytes = 670_000_000
    quant_q8_bytes = max(0, q8_bytes - unquant_bytes)
    scale = (bits + 0.5) / 8.5
    est_bytes = int(round(unquant_bytes + quant_q8_bytes * scale))
    non_weight_overhead_gb = q8_peak_gb - (q8_bytes / 1e9)
    est_peak_gb = round((est_bytes / 1e9) + non_weight_overhead_gb, 2)
    return est_bytes, est_peak_gb


def estimate_qwen21(bits: int, md_row: dict[str, float]) -> tuple[int, float]:
    # Exact tensor counts from Qwen/Qwen-Image-2.1 safetensors headers:
    #   transformer: 7,115,112,448 quantized elements
    #   text_encoder: 6,945,767,424 quantized elements + ~1.25 GB embed_tokens/norms (visual/lm_head omitted)
    #   vae: 1,350,989,512 bytes (untouched F32)
    tr_elems = 7_115_112_448
    te_elems = 6_945_767_424
    te_unquant_bytes = 1_250_000_000
    vae_bytes = 1_350_989_512

    bpe = (bits + 0.5) / 8.0
    tr_bytes = int(round(tr_elems * bpe))
    te_bytes = int(round(te_elems * bpe)) + te_unquant_bytes
    total_bytes = tr_bytes + te_bytes + vae_bytes

    # Non-weight overhead at 1024^2 from FOOTPRINTS.md (footprint_after - mlx_peak_after = 21.77 - 16.74 = 5.03 GB).
    # Text encoder is released before denoising, so peak active weights = max(text_encoder, transformer + vae).
    overhead_gb = md_row["footprint_after_gb"] - md_row["mlx_peak_after_gb"]
    active_weights_gb = max(te_bytes, tr_bytes + vae_bytes) / 1e9
    est_peak_gb = round(active_weights_gb + overhead_gb, 2)
    return total_bytes, est_peak_gb


def estimate_h3image(bits: int, q4_bytes: int, q4_peak_gb: float) -> tuple[int, float]:
    # H3-Image releases its 51-layer text encoder before loading the DiT, so peak active weights are
    # max(text_encoder, transformer) ≈ half of the quantized portion.
    # VAE is untouched F32 = 2,336,973,400 bytes.
    vae_bytes = 2_336_973_400
    quant_q4_bytes = max(0, q4_bytes - vae_bytes)
    scale = (bits + 0.5) / 4.5
    est_bytes = int(round(vae_bytes + quant_q4_bytes * scale))

    active_q4_gb = (quant_q4_bytes * 0.5) / 1e9
    non_weight_overhead_gb = q4_peak_gb - active_q4_gb
    active_est_gb = ((est_bytes - vae_bytes) * 0.5) / 1e9
    est_peak_gb = round(active_est_gb + non_weight_overhead_gb, 2)
    return est_bytes, est_peak_gb


def estimate_fibo2(bits: int, md_row: dict[str, float]) -> tuple[int, float]:
    # Exact tensor counts from briaai/Fibo-2.0-dev & briaai/Fibo-2.0-edit-turbo safetensors headers:
    #   one 8.1B transformer: 8,124,104,704 quantized elements + 6,475,018 unquantized bytes (norms/biases/latent_queries)
    #   shared text_encoder (Qwen3-VL-4B, 35 decoder layers + 24-layer vision tower):
    #     3,943,432,192 quantized elements + 786,900,480 unquantized bytes (embed_tokens/pos_embed/conv3d/norms)
    #   shared vae (FLUX.2 VAE): 336,213,556 bytes + ~15 MB tokenizer
    tr_elems = 8_124_104_704
    tr_unquant_bytes = 6_475_018
    te_elems = 3_943_432_192
    te_unquant_bytes = 786_900_480
    vae_and_tok_bytes = 336_213_556 + 15_000_000

    bpe = (bits + 0.5) / 8.0
    one_tr_bytes = int(round(tr_elems * bpe)) + tr_unquant_bytes
    te_bytes = int(round(te_elems * bpe)) + te_unquant_bytes
    # One converted directory holds shared text_encoder/vae/tokenizer once + both transformers (dev + turbo).
    total_bytes = 2 * one_tr_bytes + te_bytes + vae_and_tok_bytes

    # Text encoder is released before denoising, and only one transformer is resident at a time.
    # Use Qwen-Image 2.1's measured 1024^2 non-weight overhead (5.03 GB) as the documented family reference.
    overhead_gb = md_row["footprint_after_gb"] - md_row["mlx_peak_after_gb"]
    active_weights_gb = max(te_bytes, one_tr_bytes + vae_and_tok_bytes) / 1e9
    est_peak_gb = round(active_weights_gb + overhead_gb, 2)
    return total_bytes, est_peak_gb


def estimate_moss(bits: int, md_row: dict[str, float]) -> tuple[int, float]:
    # Exact tensor counts from OpenMOSS-Team/MOSS-Image-SFT safetensors headers:
    #   transformer (4.9B, 42 layers, rope.bands omitted):
    #     5,081,923,584 quantized elements + 770,048 unquantized bytes (norms/biases)
    #   text_encoder (Qwen3.5-9B hybrid, visual.* omitted):
    #     6,918,504,448 quantized elements + 2,036,360,192 unquantized bytes
    #     (embed_tokens.weight + DeltaNet A_log/dt_bias/conv1d/norm + RMSNorms)
    #   vae (FLUX.2 VAE small decoder): 249,521,372 bytes + 19,998,204 bytes tokenizer
    tr_elems = 5_081_923_584
    tr_unquant_bytes = 770_048
    te_elems = 6_918_504_448
    te_unquant_bytes = 2_036_360_192
    vae_and_tok_bytes = 249_521_372 + 19_998_204

    bpe = (bits + 0.5) / 8.0
    tr_bytes = int(round(tr_elems * bpe)) + tr_unquant_bytes
    te_bytes = int(round(te_elems * bpe)) + te_unquant_bytes
    total_bytes = tr_bytes + te_bytes + vae_and_tok_bytes

    # Text encoder is released before denoising, so peak active weights = max(text_encoder, transformer + vae).
    overhead_gb = md_row["footprint_after_gb"] - md_row["mlx_peak_after_gb"]
    active_weights_gb = max(te_bytes, tr_bytes + vae_and_tok_bytes) / 1e9
    est_peak_gb = round(active_weights_gb + overhead_gb, 2)
    return total_bytes, est_peak_gb


def main() -> None:
    q1 = json.loads(Q1_RESULTS.read_text())
    convs = q1.get("conversions", {})
    runs = q1.get("runs", {})
    md = parse_footprints_md(FOOTPRINTS_MD)

    models_out: dict[str, dict] = {}

    for family, model_id in FAMILY_TO_MODEL_ID.items():
        res = DEFAULT_RES[family]
        precisions: dict[str, dict] = {}

        for bits in ALLOWED_BITS[family]:
            conv_key = f"{family}/q{bits}"
            conv = convs.get(conv_key)
            peak = max_measured_footprint(runs, family, bits, res)

            # Measured runs win for every family; Anima's constants are only the fallback
            # for a precision the bench has not run yet.
            if family == "anima" and not (conv is not None and peak is not None):
                if bits == 8:
                    precisions["8"] = {
                        "convertedBytes": ANIMA_Q8_BYTES,
                        "peakMemoryGB": ANIMA_Q8_PEAK_GB,
                        "measured": True,
                    }
                else:
                    est_bytes, est_peak = estimate_anima(bits)
                    precisions[str(bits)] = {
                        "convertedBytes": est_bytes,
                        "peakMemoryGB": est_peak,
                        "measured": False,
                    }
            elif conv is not None and peak is not None:
                precisions[str(bits)] = {
                    "convertedBytes": int(conv["bytes"]),
                    "peakMemoryGB": round(float(peak), 2),
                    "measured": True,
                }
            else:
                if family == "ideogram4":
                    q8_bytes = int(convs["ideogram4/q8"]["bytes"])
                    q8_peak = max_measured_footprint(runs, "ideogram4", 8, res)
                    assert q8_peak is not None
                    est_bytes, est_peak = estimate_ideogram4(bits, q8_bytes, q8_peak)
                elif family == "qwen21":
                    est_bytes, est_peak = estimate_qwen21(bits, md[("qwen21", res)])
                elif family == "h3image":
                    q4_bytes = int(convs["h3image/q4"]["bytes"])
                    q4_peak = max_measured_footprint(runs, "h3image", 4, res)
                    assert q4_peak is not None
                    est_bytes, est_peak = estimate_h3image(bits, q4_bytes, q4_peak)
                elif family == "fibo2":
                    est_bytes, est_peak = estimate_fibo2(bits, md[("qwen21", res)])
                elif family == "moss":
                    est_bytes, est_peak = estimate_moss(bits, md[("qwen21", res)])
                else:
                    raise RuntimeError(f"Unexpected missing entry: {family} q{bits}")

                precisions[str(bits)] = {
                    "convertedBytes": est_bytes,
                    "peakMemoryGB": est_peak,
                    "measured": False,
                }

        models_out[model_id] = {
            "family": family,
            "defaultWidth": res,
            "defaultHeight": res,
            "precisions": precisions,
        }

    payload = {
        "schemaVersion": 1,
        "headroomGB": 8.0,
        "formula": "Estimated entries compute convertedBytes by scaling quantized weights by (bits+0.5)/(ref_bits+0.5) plus constant unquantized components, and peakMemoryGB = active_weights_gb + family_measured_non_weight_overhead_gb.",
        "models": models_out,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT_JSON}")
    for mid, m in sorted(models_out.items()):
        row = "  ".join(
            f"q{b}: {m['precisions'][str(b)]['convertedBytes']/1e9:.2f}GB disk / {'' if m['precisions'][str(b)]['measured'] else '~'}{m['precisions'][str(b)]['peakMemoryGB']:.2f}GB peak"
            for b in (8, 6, 4) if str(b) in m["precisions"]
        )
        print(f"  {mid:20s} ({m['defaultWidth']}x{m['defaultHeight']}): {row}")


if __name__ == "__main__":
    main()
