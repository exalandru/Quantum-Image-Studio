#!/usr/bin/env python3
"""
Quantization benchmark runner:
- Converts each family x bits (8, 6, 4) to $QIS_CONVERTED (default $QUANTUM_DEV_DATA/QIS/converted)/<family>/q<bits>
- Checks free disk space on the volume of the converted root before every conversion (never < 20 GB free)
- Runs 4 fixed prompts at default resolution (+ 1 run at 2048x2048 for footprint)
- Records conversion time/peak, disk size, wall time, /usr/bin/time -l peak footprint,
  MLX peak, image relL2 / PSNR / mean_abs_u8 vs reference, and final denoising latent relL2
- Builds a 4x4 contact sheet PNG per family in build/bench/quantization-sheets/<family>.png
- Deletes converted dirs after each precision (keeping only krea2/q8 and qwen21/q8)
- Checkpoints every result to JSON so runs are resumable.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from safetensors.numpy import load_file as load_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_BIN = REPO_ROOT / "src/engine/.build/release/qis-bench"
def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


CONVERTED_ROOT = Path(os.environ.get("QIS_CONVERTED") or _dev_data("QIS/converted"))
SHEETS_DIR = REPO_ROOT / "build/bench/quantization-sheets"
WORK_DIR = REPO_ROOT / "build/bench/quantization-work"
RESULTS_JSON = REPO_ROOT / "build/bench/quantization-results.json"

MIN_FREE_GB = 30.0

PROMPTS = [
    ("p0", 42, "a red ceramic mug on a wooden table, studio lighting"),
    ("p1", 101, "a weathered brass compass resting on an antique nautical map, warm afternoon sunlight, shallow depth of field"),
    ("p2", 202, "minimalist Scandinavian living room with oak floors, linen sofa, potted monstera plant, soft morning light through tall windows"),
    ("p3", 303, "a neon sign reading QUANTUM STUDIO glowing in a rainy Tokyo alleyway at night, reflections on wet asphalt, cinematic photography"),
]

# Estimated converted sizes in GB for pre-flight disk check (conservative upper bounds).
EST_CONVERTED_GB = {
    ("flux3", 8): 12.0, ("flux3", 6): 9.5, ("flux3", 4): 7.0,
    ("krea2", 8): 19.0, ("krea2", 6): 15.0, ("krea2", 4): 11.0,
    ("qwen21", 8): 18.0, ("qwen21", 6): 14.0, ("qwen21", 4): 10.0,
    ("h3image", 8): 63.0, ("h3image", 6): 48.0, ("h3image", 4): 35.0,
    ("anima", 8): 6.5, ("anima", 6): 5.5,
}

FAMILY_CFG = {
    "flux3": {"default_res": 1024, "steps": 16, "ref": "original", "keep_q8": False},
    # The app keeps its own Krea 2 / Qwen-Image 2.1 q8 in the model store: nothing to keep here.
    "krea2": {"default_res": 1024, "steps": 8, "ref": "original", "keep_q8": False},
    "qwen21": {"default_res": 1024, "steps": 40, "ref": "original", "keep_q8": False},
    "h3image": {"default_res": 2048, "steps": 6, "ref": "q8", "keep_q8": False},
    # Aesthetic is the heavier variant (30 steps, real CFG); 4 bits is refused for Anima.
    # Anima is capped at 1536 px per side: its "large" footprint run is 1536².
    "anima": {"default_res": 1024, "max_res": 1536, "steps": 30, "ref": "original", "keep_q8": False},
}


def free_gb(path: Path) -> float:
    st = os.statvfs(str(path))
    return (st.f_bavail * st.f_frsize) / 1e9


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used = ([0-9.]+)M", out)
    return float(m.group(1)) if m else -1.0


def load_results() -> dict:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {"conversions": {}, "runs": {}, "skips": []}


def save_results(data: dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(data, indent=2, sort_keys=True))


def run_timed(cmd: list[str]) -> tuple[int, str, str, float, float]:
    """Runs command under /usr/bin/time -l; returns (rc, stdout, stderr, wall_s, footprint_gb)."""
    full_cmd = ["/usr/bin/time", "-l"] + cmd
    env = os.environ.copy()
    env["MLX_CONV_WINOGRAD"] = "0"
    proc = subprocess.run(full_cmd, capture_output=True, text=True, env=env)
    wall_s = -1.0
    footprint_gb = -1.0
    m_real = re.search(r"([0-9.]+)\s+real", proc.stderr)
    if m_real:
        wall_s = float(m_real.group(1))
    m_fp = re.search(r"(\d+)\s+peak memory footprint", proc.stderr)
    if m_fp:
        footprint_gb = int(m_fp.group(1)) / 1e9
    return proc.returncode, proc.stdout, proc.stderr, wall_s, footprint_gb


def parse_mlx_peak_gb(stdout: str) -> float:
    m = re.search(r"peakMemory:\s+([0-9.]+)\s+GB", stdout)
    return float(m.group(1)) if m else -1.0


def parse_convert_bytes(stdout: str) -> int:
    m = re.search(r"bytes:\s+[0-9.]+\s+GB\s+\((\d+)\s+bytes\)", stdout)
    return int(m.group(1)) if m else -1


def parse_convert_seconds(stdout: str) -> float:
    m = re.search(r"seconds:\s+([0-9.]+)\s+s", stdout)
    return float(m.group(1)) if m else -1.0


def image_metrics(cand_path: Path, ref_path: Path) -> dict:
    a = np.asarray(Image.open(cand_path).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32)
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    diff = a - b
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(b), 1e-12))
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    mean_abs_u8 = float(np.mean(np.abs(diff)))
    return {"relL2": rel_l2, "psnr": psnr, "mean_abs_u8": mean_abs_u8}


def latent_rel_l2(cand_path: Path, ref_path: Path) -> float:
    a = load_safetensors(str(cand_path))["latent"].astype(np.float32)
    b = load_safetensors(str(ref_path))["latent"].astype(np.float32)
    assert a.shape == b.shape, f"latent shape mismatch {a.shape} vs {b.shape}"
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def bench_cmd(family: str, prompt: str, seed: int, res: int, out_png: Path, out_lat: Path | None, converted_dir: Path | None) -> list[str]:
    cmd = [str(BENCH_BIN), family, "--prompt", prompt, "--width", str(res), "--height", str(res), "--seed", str(seed), "--out", str(out_png)]
    if out_lat is not None:
        cmd += ["--save-latent", str(out_lat)]
    if converted_dir is not None:
        cmd += ["--converted", str(converted_dir)]
    else:
        cmd += ["--original"]
    if family == "krea2":
        cmd += ["--steps", "8", "--scheduler", "er_sde"]
    elif family == "flux3":
        cmd += ["--steps", "16"]
    elif family == "qwen21":
        cmd += ["--steps", "40", "--guidance", "1.0"]
    elif family == "h3image":
        cmd += ["--min-area", "1024"]
    elif family == "anima":
        cmd += ["--variant", "aesthetic"]
    return cmd


def build_contact_sheet(family: str, columns: list[str]) -> None:
    """Builds a contact sheet PNG: rows = 4 prompts, cols = columns (e.g. ['original','q8','q6','q4'])."""
    tile = 384
    pad = 12
    header_h = 36
    label_w = 52
    cols = len(columns)
    rows = len(PROMPTS)
    w = label_w + cols * tile + (cols + 1) * pad
    h = header_h + rows * tile + (rows + 1) * pad
    sheet = Image.new("RGB", (w, h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for c_idx, col_name in enumerate(columns):
        x = label_w + pad + c_idx * (tile + pad)
        label = "bf16" if col_name == "original" else col_name
        draw.text((x + 8, 10), f"{family} · {label}", fill=(230, 236, 244))

    for r_idx, (pid, seed, _) in enumerate(PROMPTS):
        y = header_h + pad + r_idx * (tile + pad)
        draw.text((8, y + tile // 2 - 8), f"{pid}\ns={seed}", fill=(160, 172, 188))
        for c_idx, col_name in enumerate(columns):
            x = label_w + pad + c_idx * (tile + pad)
            img_path = WORK_DIR / family / col_name / f"{pid}.png"
            if img_path.exists():
                im = Image.open(img_path).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(im, (x, y))
            else:
                draw.rectangle([x, y, x + tile, y + tile], outline=(80, 90, 105))
                draw.text((x + 20, y + tile // 2), "skipped", fill=(200, 120, 120))

    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHEETS_DIR / f"{family}.png"
    sheet.save(out_path)
    print(f"[sheet] wrote {out_path}", flush=True)


def run_family(family: str, bits_list: list[int], skip_original: bool = False) -> None:
    results = load_results()
    cfg = FAMILY_CFG[family]
    default_res = cfg["default_res"]

    # 1. Original reference (for all families except h3image whose bf16 does not fit 96 GB).
    if family != "h3image" and not skip_original:
        prec = "original"
        out_dir = WORK_DIR / family / prec
        out_dir.mkdir(parents=True, exist_ok=True)
        for pid, seed, prompt in PROMPTS:
            key = f"{family}/{prec}/{default_res}/{pid}"
            png_path = out_dir / f"{pid}.png"
            lat_path = out_dir / f"{pid}.safetensors"
            if key in results["runs"] and png_path.exists() and lat_path.exists():
                print(f"[skip-cached] {key}", flush=True)
                continue
            print(f"[run] {key} (swap={swap_used_mb():.0f}MB)", flush=True)
            rc, out, err, wall_s, fp_gb = run_timed(bench_cmd(family, prompt, seed, default_res, png_path, lat_path, None))
            if rc != 0:
                print(f"[ERROR] {key} rc={rc}\n{err}", file=sys.stderr, flush=True)
                sys.exit(1)
            results["runs"][key] = {
                "wall_s": wall_s,
                "footprint_gb": fp_gb,
                "mlx_peak_gb": parse_mlx_peak_gb(out),
            }
            save_results(results)

    # 2. Each quantized precision: convert -> measure 4 prompts @ default_res + 1 @ 2048^2 -> delete (unless kept).
    for bits in bits_list:
        prec = f"q{bits}"
        conv_key = f"{family}/{prec}"
        conv_dir = CONVERTED_ROOT / family / prec

        # Check if all runs for this precision are already recorded.
        needed_keys = [f"{family}/{prec}/{default_res}/{pid}" for pid, _, _ in PROMPTS]
        big = cfg.get("max_res", 2048)
        if default_res != big:
            needed_keys.append(f"{family}/{prec}/{big}/p0")
        all_done = conv_key in results["conversions"] and all(k in results["runs"] for k in needed_keys)
        if all_done and (not (cfg["keep_q8"] and bits == 8) or (conv_dir / "qis-model.json").exists()):
            print(f"[skip-cached] {conv_key} completely measured", flush=True)
            continue

        # Convert if not already on disk.
        if not (conv_dir / "qis-model.json").exists():
            avail = free_gb(CONVERTED_ROOT if CONVERTED_ROOT.exists() else CONVERTED_ROOT.parent)
            est = EST_CONVERTED_GB[(family, bits)]
            if avail - est < MIN_FREE_GB:
                msg = f"SKIP {conv_key}: free={avail:.2f} GB, est={est:.1f} GB -> would drop below {MIN_FREE_GB:.0f} GB floor"
                print(f"[DISK-SKIP] {msg}", flush=True)
                if msg not in results["skips"]:
                    results["skips"].append(msg)
                    save_results(results)
                continue

            print(f"[convert] {conv_key} -> {conv_dir} (free={avail:.2f} GB, swap={swap_used_mb():.0f}MB)", flush=True)
            rc, out, err, wall_s, fp_gb = run_timed([
                str(BENCH_BIN), "convert", family, "--bits", str(bits), "--out", str(conv_dir)
            ])
            if rc != 0:
                print(f"[ERROR] convert {conv_key} rc={rc}\n{err}", file=sys.stderr, flush=True)
                sys.exit(1)
            results["conversions"][conv_key] = {
                "bytes": parse_convert_bytes(out),
                "seconds": parse_convert_seconds(out),
                "wall_s": wall_s,
                "mlx_peak_gb": parse_mlx_peak_gb(out),
                "footprint_gb": fp_gb,
            }
            save_results(results)

        out_dir = WORK_DIR / family / prec
        out_dir.mkdir(parents=True, exist_ok=True)

        # 4 prompts at default_res
        for pid, seed, prompt in PROMPTS:
            key = f"{family}/{prec}/{default_res}/{pid}"
            png_path = out_dir / f"{pid}.png"
            lat_path = out_dir / f"{pid}.safetensors"
            if key in results["runs"] and png_path.exists() and lat_path.exists():
                print(f"[skip-cached] {key}", flush=True)
                continue
            print(f"[run] {key} (swap={swap_used_mb():.0f}MB)", flush=True)
            rc, out, err, wall_s, fp_gb = run_timed(bench_cmd(family, prompt, seed, default_res, png_path, lat_path, conv_dir))
            if rc != 0:
                print(f"[ERROR] {key} rc={rc}\n{err}", file=sys.stderr, flush=True)
                sys.exit(1)
            entry = {
                "wall_s": wall_s,
                "footprint_gb": fp_gb,
                "mlx_peak_gb": parse_mlx_peak_gb(out),
            }
            ref_prec = cfg["ref"]
            if prec != ref_prec:
                ref_png = WORK_DIR / family / ref_prec / f"{pid}.png"
                ref_lat = WORK_DIR / family / ref_prec / f"{pid}.safetensors"
                if ref_png.exists():
                    entry["image_vs_ref"] = image_metrics(png_path, ref_png)
                if ref_lat.exists():
                    entry["latent_relL2_vs_ref"] = latent_rel_l2(lat_path, ref_lat)
            results["runs"][key] = entry
            save_results(results)

        # 2048x2048 footprint run (for families whose default is 1024^2)
        if default_res != big:
            pid, seed, prompt = PROMPTS[0]
            key = f"{family}/{prec}/{big}/{pid}"
            if key not in results["runs"]:
                png_2048 = out_dir / f"{pid}_2048.png"
                print(f"[run] {key} (swap={swap_used_mb():.0f}MB)", flush=True)
                rc, out, err, wall_s, fp_gb = run_timed(bench_cmd(family, prompt, seed, big, png_2048, None, conv_dir))
                if rc != 0:
                    print(f"[ERROR] {key} rc={rc}\n{err}", file=sys.stderr, flush=True)
                    sys.exit(1)
                results["runs"][key] = {
                    "wall_s": wall_s,
                    "footprint_gb": fp_gb,
                    "mlx_peak_gb": parse_mlx_peak_gb(out),
                }
                if png_2048.exists():
                    png_2048.unlink()
                save_results(results)

        # Delete converted weights unless this is Krea 2 q8 or Qwen 2.1 q8.
        if not (cfg["keep_q8"] and bits == 8):
            if conv_dir.exists():
                print(f"[cleanup] deleting {conv_dir}", flush=True)
                shutil.rmtree(conv_dir)
                print(f"[cleanup] free space now {free_gb(CONVERTED_ROOT if CONVERTED_ROOT.exists() else CONVERTED_ROOT.parent):.2f} GB", flush=True)

    # Build contact sheet for this family.
    cols = ["q8", "q6", "q4"] if family == "h3image" else ["original", "q8", "q6", "q4"]
    build_contact_sheet(family, cols)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", default=["h3image", "flux3", "krea2", "qwen21"])
    parser.add_argument("--bits", nargs="+", type=int, default=[8, 6, 4])
    parser.add_argument("--skip-original", action="store_true")
    args = parser.parse_args()
    for fam in args.families:
        run_family(fam, args.bits, skip_original=args.skip_original)


if __name__ == "__main__":
    main()
