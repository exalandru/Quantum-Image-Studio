#!/usr/bin/env python3
"""
Fit per-family linear latent-to-RGB projection matrices (rgb = W @ latent + b, rgb in [0, 1])
by least squares between final unpacked latents and decoded RGB images average-pooled to
latent resolution, using the reference goldens in $QUANTUM_DEV_DATA/QIS/goldens/.

Run with:
    build/goldens-venv/bin/python tools/goldens/fit_latent_rgb.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


GOLDENS_ROOT_REL = "QIS/goldens"   # below $QUANTUM_DEV_DATA

# Exact constants from IdeogramLatentNorm.swift
IDEOGRAM_LATENT_SHIFT = np.array([
    0.01984364, 0.10149707, 0.29689495, 0.27188619,
    -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626,
    0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897,
    -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589,
    -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152,
    -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494,
    0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286,
    -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594,
    -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057,
    -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547,
    0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415,
    -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162,
    -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408,
    -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717,
    0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691,
    -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178,
    -0.18065738, -0.19401479, -0.34495114, -0.01760592,
], dtype=np.float32)

IDEOGRAM_LATENT_SCALE = np.array([
    1.63933691, 1.70204478, 1.73642566, 1.90004803,
    1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993,
    1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492,
    1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657,
    1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663,
    1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869,
    1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949,
    1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755,
    1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786,
    1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053,
    1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671,
    1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281,
    1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348,
    1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394,
    1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572,
    1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185,
    1.80029087, 1.67591476, 1.65655173, 1.68533454,
], dtype=np.float32)

# Exact constants from H3ImageConfig.swift (H3ImageVAEConfig.default)
H3_LATENTS_MEAN = np.array([
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
], dtype=np.float32)

H3_LATENTS_STD = np.array([
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
], dtype=np.float32)


def load_tensor(path: Path, key: str) -> np.ndarray:
    with safe_open(str(path), framework="numpy") as f:
        return f.get_tensor(key).astype(np.float32)


def avg_pool_rgb(rgb_hwc: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Average-pool [H, W, 3] RGB in [0, 1] to [target_h, target_w, 3]."""
    h, w, c = rgb_hwc.shape
    assert c == 3, f"expected 3 channels, got {rgb_hwc.shape}"
    assert h % target_h == 0 and w % target_w == 0, f"cannot pool {h}x{w} to {target_h}x{target_w}"
    fh = h // target_h
    fw = w // target_w
    return rgb_hwc.reshape(target_h, fh, target_w, fw, 3).mean(axis=(1, 3))


def decoded_m1_1_to_rgb01(decoded: np.ndarray) -> np.ndarray:
    """Convert [1, C>=3, (1,) H, W] in [-1, 1] to [H, W, 3] in [0, 1]."""
    if decoded.ndim == 5:
        chw = decoded[0, :3, 0, :, :]
    elif decoded.ndim == 4:
        chw = decoded[0, :3, :, :]
    else:
        raise ValueError(f"unexpected decoded shape {decoded.shape}")
    hwc = np.transpose(chw, (1, 2, 0))
    return np.clip((hwc + 1.0) * 0.5, 0.0, 1.0)


def collect_pairs(goldens_root: Path) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Return {family: [(latent [C, H_l, W_l], rgb_pooled [H_l, W_l, 3]), ...]}."""
    pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    # 1. krea2 (C=16, QwenImageVAE)
    krea_pairs = []
    for fname, lkey in [
        ("e2e_er_sde_512x512.safetensors", "latents_7"),
        ("e2e_euler_512x512.safetensors", "latents_7"),
        ("vae_unit.safetensors", "z"),
    ]:
        p = goldens_root / "krea2" / fname
        lat = load_tensor(p, lkey)[0]  # [16, Hl, Wl]
        rgb = decoded_m1_1_to_rgb01(load_tensor(p, "decoded"))
        krea_pairs.append((lat, avg_pool_rgb(rgb, lat.shape[1], lat.shape[2])))
    pairs["krea2"] = krea_pairs

    # 2. anima (C=16, QwenImageVAE)
    anima_pairs = []
    for fname, lkey in [
        ("e2e_aesthetic_512x512.safetensors", "latents_29"),
        ("e2e_turbo_512x512.safetensors", "latents_9"),
    ]:
        p = goldens_root / "anima" / fname
        lat = load_tensor(p, lkey)[0]  # [16, 64, 64]
        rgb = decoded_m1_1_to_rgb01(load_tensor(p, "decoded"))
        anima_pairs.append((lat, avg_pool_rgb(rgb, lat.shape[1], lat.shape[2])))
    pairs["anima"] = anima_pairs

    # 3. qwen21 (C=64, QwenImage21VAE)
    qwen_pairs = []
    for fname in ["e2e_g1_512x512.safetensors", "e2e_g4_cfg_512x512.safetensors"]:
        p = goldens_root / "qwen21" / fname
        seq = load_tensor(p, "latents_7")  # [1, 1024, 64]
        lat = np.transpose(seq, (0, 2, 1)).reshape(1, 64, 32, 32)[0]
        rgb = decoded_m1_1_to_rgb01(load_tensor(p, "decoded"))
        qwen_pairs.append((lat, avg_pool_rgb(rgb, lat.shape[1], lat.shape[2])))
    p_vae = goldens_root / "qwen21" / "vae_unit.safetensors"
    lat_vae = load_tensor(p_vae, "z")[0]  # [64, 16, 20]
    rgb_vae = decoded_m1_1_to_rgb01(load_tensor(p_vae, "decoded"))
    qwen_pairs.append((lat_vae, avg_pool_rgb(rgb_vae, lat_vae.shape[1], lat_vae.shape[2])))
    pairs["qwen21"] = qwen_pairs

    # 4. flux3 (C=32 after unpack + unpatchify, Flux2VAE)
    flux_pairs = []
    for fname, lkey, h_tok, w_tok in [
        ("e2e_512x512.safetensors", "latents_15", 32, 32),
        ("vae_unit.safetensors", "tokens", 16, 20),
    ]:
        p = goldens_root / "flux3" / fname
        tok = load_tensor(p, lkey)  # [1, h_tok*w_tok, 128]
        # Match Flux3LatentCreator.unpackLatents + unpatchifyLatents
        unpacked = np.transpose(tok.reshape(1, h_tok, w_tok, 128), (0, 3, 1, 2))  # [1, 128, h_tok, w_tok]
        unpatch = unpacked.reshape(1, 32, 2, 2, h_tok, w_tok)
        unpatch = np.transpose(unpatch, (0, 1, 4, 2, 5, 3)).reshape(1, 32, h_tok * 2, w_tok * 2)[0]
        rgb = decoded_m1_1_to_rgb01(load_tensor(p, "decoded"))
        flux_pairs.append((unpatch, avg_pool_rgb(rgb, unpatch.shape[1], unpatch.shape[2])))
    pairs["flux3"] = flux_pairs

    # 5. ideogram46 (C=32 after IdeogramLatentNorm.unpack, Flux2VAE; the 512 px VAE decode golden)
    p_vae = goldens_root / "ideogram46" / "vae_decode_512.safetensors"
    z = load_tensor(p_vae, "latent_packed")  # [1, 1024, 128]
    x = z * IDEOGRAM_LATENT_SCALE.reshape(1, 1, 128) + IDEOGRAM_LATENT_SHIFT.reshape(1, 1, 128)
    x = x.reshape(1, 32, 32, 2, 2, 32)
    x = np.transpose(x, (0, 5, 1, 3, 2, 4)).reshape(1, 32, 64, 64)[0]
    rgb_ideo = decoded_m1_1_to_rgb01(load_tensor(p_vae, "decoded"))
    pairs["ideogram46"] = [(x, avg_pool_rgb(rgb_ideo, x.shape[1], x.shape[2]))]

    # 6. h3image (C=24 in unpacked diffusion space before VAE denormalize, H3ImageVAE)
    p_h3 = goldens_root / "h3image" / "h3image_vae.safetensors"
    denorm = load_tensor(p_h3, "latents")[0]  # [24, 64, 64]
    unpacked_h3 = (denorm - H3_LATENTS_MEAN.reshape(24, 1, 1)) / H3_LATENTS_STD.reshape(24, 1, 1)
    rgb_h3 = np.clip(load_tensor(p_h3, "image_u8") / 255.0, 0.0, 1.0)
    pairs["h3image"] = [(unpacked_h3, avg_pool_rgb(rgb_h3, unpacked_h3.shape[1], unpacked_h3.shape[2]))]

    return pairs


def fit_linear_rgb(pair_list: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    xs = []
    ys = []
    for lat, rgb in pair_list:
        c, h, w = lat.shape
        x = np.transpose(lat, (1, 2, 0)).reshape(-1, c)
        y = rgb.reshape(-1, 3)
        xs.append(x)
        ys.append(y)
    X = np.concatenate(xs, axis=0)  # [N, C]
    Y = np.concatenate(ys, axis=0)  # [N, 3]
    N, C = X.shape

    A = np.concatenate([X, np.ones((N, 1), dtype=np.float32)], axis=1)  # [N, C+1]
    sol, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)  # [C+1, 3]
    W = sol[:C, :].T  # [3, C]
    b = sol[C, :]     # [3]

    pred = np.clip(X @ W.T + b[None, :], 0.0, 1.0)
    err = pred - Y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum((Y - pred) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "channels": C,
        "samples": N,
        "W": W.tolist(),
        "b": b.tolist(),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def format_swift(results: dict[str, dict]) -> str:
    lines: list[str] = [
        "import CoreGraphics",
        "import Foundation",
        "import ImageIO",
        "import MLX",
        "import UniformTypeIdentifiers",
        "",
        "/// Linear latent-to-RGB projection (`rgb = W * latent + b`, `W: 3xC`, `b: 3`, output in `[0, 1]`).",
        "///",
        "/// Fitted by least squares against decoded reference goldens average-pooled to latent resolution",
        "/// via `tools/goldens/fit_latent_rgb.py`.",
        "public struct LatentRGBMap: Sendable {",
        "    public let channels: Int",
        "    /// Row-major `3 x C` weights (`[r_0..r_{C-1}, g_0..g_{C-1}, b_0..b_{C-1}]`).",
        "    public let weights: [Float]",
        "    /// RGB bias `[r, g, b]`.",
        "    public let bias: [Float]",
        "    /// Least-squares fit RMSE on the reference goldens (in `[0, 1]` RGB).",
        "    public let fitRMSE: Float",
        "    /// Least-squares fit MAE on the reference goldens (in `[0, 1]` RGB).",
        "    public let fitMAE: Float",
        "    /// Coefficient of determination R^2 on the reference goldens.",
        "    public let fitR2: Float",
        "",
        "    public init(channels: Int, weights: [Float], bias: [Float], fitRMSE: Float, fitMAE: Float, fitR2: Float) {",
        "        precondition(weights.count == 3 * channels)",
        "        precondition(bias.count == 3)",
        "        self.channels = channels",
        "        self.weights = weights",
        "        self.bias = bias",
        "        self.fitRMSE = fitRMSE",
        "        self.fitMAE = fitMAE",
        "        self.fitR2 = fitR2",
        "    }",
        "}",
        "",
        "public enum LatentPreviewError: Error, CustomStringConvertible {",
        "    case invalidLatentShape([Int], expectedChannels: Int)",
        "    case cgImageCreationFailed",
        "    case jpegDestinationFailed(URL)",
        "    case jpegFinalizeFailed(URL)",
        "",
        "    public var description: String {",
        "        switch self {",
        "        case .invalidLatentShape(let shape, let expected):",
        "            return \"expected unpacked latent [1, \\(expected), H, W] (or 5D), got \\(shape)\"",
        "        case .cgImageCreationFailed:",
        "            return \"failed to construct CGImage for latent preview\"",
        "        case .jpegDestinationFailed(let url):",
        "            return \"failed to open JPEG destination at \\(url.path)\"",
        "        case .jpegFinalizeFailed(let url):",
        "            return \"failed to finalize JPEG write at \\(url.path)\"",
        "        }",
        "    }",
        "}",
        "",
        "/// Fast VAE-free latent-to-JPEG preview renderer for live denoising progress.",
        "public enum LatentPreview {",
        "    public static let defaultJPEGQuality: Double = 0.80",
        "",
        "    public static func rgbMap(for family: QISModelFamily) -> LatentRGBMap {",
        "        switch family {",
        "        case .krea2: return krea2",
        "        case .ideogram46: return ideogram46",
        "        case .h3image: return h3image",
        "        case .qwen21: return qwen21",
        "        case .flux3: return flux3",
        "        case .anima: return anima",
        "        }",
        "    }",
        "",
        "    /// Projects an unpacked clean-latent prediction `[1, C, H, W]` (or `[1, C, 1, H, W]`) to",
        "    /// `[H, W, 3]` float32 RGB in `[0, 1]` using the family's fitted linear map.",
        "    public static func projectToRGBFloat(_ unpackedLatents: MLXArray, family: QISModelFamily) throws -> MLXArray {",
        "        let map = rgbMap(for: family)",
        "        let chw: MLXArray",
        "        if unpackedLatents.ndim == 5, unpackedLatents.dim(0) == 1, unpackedLatents.dim(1) == map.channels, unpackedLatents.dim(2) == 1 {",
        "            chw = unpackedLatents[0, 0..., 0, 0..., 0...]",
        "        } else if unpackedLatents.ndim == 4, unpackedLatents.dim(0) == 1, unpackedLatents.dim(1) == map.channels {",
        "            chw = unpackedLatents[0]",
        "        } else {",
        "            throw LatentPreviewError.invalidLatentShape(unpackedLatents.shape, expectedChannels: map.channels)",
        "        }",
        "        let h = chw.dim(1)",
        "        let w = chw.dim(2)",
        "        let hwc = chw.asType(.float32).transposed(1, 2, 0).reshaped(h * w, map.channels)",
        "        let wT = MLXArray(map.weights, [3, map.channels]).transposed(1, 0)",
        "        let bias = MLXArray(map.bias, [1, 3])",
        "        let rgb = clip(matmul(hwc, wT) + bias, min: Float(0.0), max: Float(1.0))",
        "        return rgb.reshaped(h, w, 3)",
        "    }",
        "",
        "    /// Projects an unpacked latent to latent-resolution RGB and writes a small JPEG.",
        "    public static func writeJPEG(",
        "        _ unpackedLatents: MLXArray,",
        "        family: QISModelFamily,",
        "        to url: URL,",
        "        quality: Double = defaultJPEGQuality",
        "    ) throws {",
        "        let rgb = try projectToRGBFloat(unpackedLatents, family: family)",
        "        let height = rgb.dim(0)",
        "        let width = rgb.dim(1)",
        "        let u8 = MLX.round(rgb * Float(255.0)).asType(.uint8)",
        "        eval(u8)",
        "",
        "        let bytes = u8.asArray(UInt8.self)",
        "        let data = Data(bytes)",
        "        guard let provider = CGDataProvider(data: data as CFData) else {",
        "            throw LatentPreviewError.cgImageCreationFailed",
        "        }",
        "        let colorSpace = CGColorSpaceCreateDeviceRGB()",
        "        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)",
        "        guard let cgImage = CGImage(",
        "            width: width,",
        "            height: height,",
        "            bitsPerComponent: 8,",
        "            bitsPerPixel: 24,",
        "            bytesPerRow: width * 3,",
        "            space: colorSpace,",
        "            bitmapInfo: bitmapInfo,",
        "            provider: provider,",
        "            decode: nil,",
        "            shouldInterpolate: false,",
        "            intent: .defaultIntent",
        "        ) else {",
        "            throw LatentPreviewError.cgImageCreationFailed",
        "        }",
        "",
        "        let parent = url.deletingLastPathComponent()",
        "        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)",
        "        guard let dest = CGImageDestinationCreateWithURL(",
        "            url as CFURL,",
        "            UTType.jpeg.identifier as CFString,",
        "            1,",
        "            nil",
        "        ) else {",
        "            throw LatentPreviewError.jpegDestinationFailed(url)",
        "        }",
        "        let options: [CFString: Any] = [",
        "            kCGImageDestinationLossyCompressionQuality: quality,",
        "        ]",
        "        CGImageDestinationAddImage(dest, cgImage, options as CFDictionary)",
        "        guard CGImageDestinationFinalize(dest) else {",
        "            throw LatentPreviewError.jpegFinalizeFailed(url)",
        "        }",
        "    }",
        "",
    ]

    for fam in ["krea2", "ideogram46", "h3image", "qwen21", "flux3", "anima"]:
        r = results[fam]
        c = r["channels"]
        n = r["samples"]
        rmse = r["rmse"]
        mae = r["mae"]
        r2 = r["r2"]
        lines.append(
            f"    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/{fam} (N={n}, C={c}): "
            f"RMSE={rmse:.4f} ({rmse*255:.1f}/255), MAE={mae:.4f} ({mae*255:.1f}/255), R^2={r2:.4f}"
        )
        lines.append(f"    public static let {fam} = LatentRGBMap(")
        lines.append(f"        channels: {c},")
        lines.append("        weights: [")
        for row_idx, row in enumerate(r["W"]):
            ch_name = ["R", "G", "B"][row_idx]
            lines.append(f"            // {ch_name}")
            for i in range(0, len(row), 8):
                chunk = ", ".join(f"{v:.6f}" for v in row[i : i + 8])
                lines.append(f"            {chunk},")
        lines.append("        ],")
        b_str = ", ".join(f"{v:.6f}" for v in r["b"])
        lines.append(f"        bias: [{b_str}],")
        lines.append(f"        fitRMSE: {rmse:.6f},")
        lines.append(f"        fitMAE: {mae:.6f},")
        lines.append(f"        fitR2: {r2:.6f}")
        lines.append("    )")
        lines.append("")

    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goldens", type=Path, default=None, help="default: $QUANTUM_DEV_DATA/" + GOLDENS_ROOT_REL)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON dump path")
    parser.add_argument("--write-swift", type=Path, default=None, help="Optional LatentPreview.swift output path")
    args = parser.parse_args()
    if args.goldens is None:
        args.goldens = Path(_dev_data(GOLDENS_ROOT_REL))

    pairs = collect_pairs(args.goldens)
    results = {}
    for fam in ["krea2", "ideogram46", "h3image", "qwen21", "flux3", "anima"]:
        res = fit_linear_rgb(pairs[fam])
        results[fam] = res
        print(
            f"{fam:10s}  C={res['channels']:2d}  N={res['samples']:5d}  "
            f"RMSE={res['rmse']:.4f} ({res['rmse']*255:.1f}/255)  "
            f"MAE={res['mae']:.4f} ({res['mae']*255:.1f}/255)  "
            f"R2={res['r2']:.4f}"
        )

    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote {args.json}")

    if args.write_swift:
        args.write_swift.write_text(format_swift(results))
        print(f"Wrote {args.write_swift}")


if __name__ == "__main__":
    main()
