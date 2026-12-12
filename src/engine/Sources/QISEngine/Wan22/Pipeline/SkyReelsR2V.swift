import Foundation
import MLX
import MLXRandom

// SkyReels V3 R2V (reference images -> video), `SkyworkAI/SkyReels-V3` @28c771e8 `reference_to_video_pipeline.py`.
// The denoiser is the Wan 2.1 14B T2V network (`WanDiT`, config `t2vA14B`, one expert). What is new is only the input: the VAE latents of 1...4 reference
// images (one latent frame each, normalised, zero-padded to 4 slots) are appended to the noisy video latents on the FRAME axis, the DiT runs on T + 4
// latent frames (rotary frame index continues past T), and its output is cropped to the first T frames. Sampler: diffusers UniPC flow, shift 5 (= `FlowUniPC`).

public enum SkyReelsR2V {
    /// `resize_ref_images`: the image is fitted inside `width x height` keeping its aspect (Pillow LANCZOS), centred on a white canvas.
    /// Returns `(3, 1, H, W)` float32 in [-1, 1] (`to_tensor().sub(0.5).div(0.5)`).
    public static func referenceCanvas(_ image: StillImage, width W: Int, height H: Int) -> MLXArray {
        let imgRatio = Double(image.width) / Double(image.height), target = Double(W) / Double(H)
        var nw: Int, nh: Int
        if imgRatio > target { nw = W; nh = Int(Double(nw) / imgRatio) } else { nh = H; nw = Int(Double(nh) * imgRatio) }
        nw = max(1, min(nw, W)); nh = max(1, min(nh, H))
        let resized = (nw == image.width && nh == image.height) ? image.pixels
            : lanczosResizeRGB(image.pixels, srcWidth: image.width, srcHeight: image.height, dstWidth: nw, dstHeight: nh)
        let dw = W - nw, dh = H - nh
        let left = dw / 2, top = dh / 2
        var canvas = [UInt8](repeating: 255, count: W * H * 3)
        for y in 0..<nh {
            let src = y * nw * 3, dst = ((y + top) * W + left) * 3
            for x in 0..<(nw * 3) { canvas[dst + x] = resized[src + x] }
        }
        let a = MLXArray(canvas, [H, W, 3]).asType(.float32)
        return (((a / 255) - 0.5) / 0.5).transposed(2, 0, 1).reshaped(3, 1, H, W)
    }

    /// The reference conditioning `(16, 4, h, w)`: each canvas through the VAE encoder (posterior mean, normalised by the model's latent statistics), then zero
    /// frames for the unused slots (`prepare_latents`).
    public static func referenceLatents(_ images: [StillImage], width: Int, height: Int, vae: WanVAE) -> MLXArray {
        var frames: [MLXArray] = []
        for img in images {
            let z = vae.encode(referenceCanvas(img, width: width, height: height))      // (16, 1, h, w)
            eval(z)
            frames.append(z.asType(.float32))
        }
        let lh = height / 8, lw = width / 8
        while frames.count < WanVariant.maxReferences { frames.append(MLXArray.zeros([16, 1, lh, lw])) }
        return concatenated(frames, axis: 1)
    }

    /// The `(height, width)` of the official size table (`ASPECT_RATIO_CONFIG` / `get_height_width_from_image`) for the first image and a tier
    /// ("480P", "540P", "720P"): the closest height/width ratio, then each side rounded down to a multiple of 16.
    public static func tierSize(imageWidth: Int, imageHeight: Int, tier: String) -> (width: Int, height: Int)? {
        guard let table = tables[tier] else { return nil }
        let ratio = Double(imageHeight) / Double(imageWidth)
        var best = table[0]
        for e in table where abs(e.ratio - ratio) < abs(best.ratio - ratio) { best = e }
        return (best.w / 8 / 2 * 2 * 8, best.h / 8 / 2 * 2 * 8)
    }

    typealias Row = (ratio: Double, h: Int, w: Int)
    // `skyreels_v3/config.py`; the table keys are the ratios as strings, the first of equal distances wins (dict order = this order).
    static let tables: [String: [Row]] = [
        "480P": [(0.38, 392, 1046), (0.43, 420, 980), (0.48, 444, 925), (0.50, 452, 904), (0.53, 466, 880), (0.54, 470, 870), (0.56, 480, 854), (0.62, 506, 810),
                 (0.67, 522, 784), (0.75, 554, 738), (1.00, 640, 640), (1.33, 740, 555), (1.50, 784, 522), (1.78, 854, 480), (1.89, 880, 466), (2.00, 906, 454),
                 (2.08, 924, 444)],
        "540P": [(0.34, 416, 1216), (0.38, 464, 1216), (0.40, 464, 1152), (0.43, 496, 1152), (0.48, 496, 1024), (0.50, 512, 1024), (0.53, 512, 960), (0.57, 544, 960),
                 (0.60, 544, 912), (0.63, 576, 912), (0.67, 576, 864), (0.72, 624, 864), (0.75, 624, 832), (0.79, 656, 832), (0.84, 656, 784), (0.92, 720, 784),
                 (1.00, 720, 720), (1.09, 784, 720), (1.26, 784, 624), (1.33, 832, 624), (1.40, 832, 592), (1.49, 880, 592), (1.62, 880, 544), (1.78, 960, 544),
                 (1.88, 960, 512), (2.00, 1024, 512), (2.13, 1024, 480)],
        "720P": [(0.38, 588, 1568), (0.43, 628, 1466), (0.48, 666, 1388), (0.50, 678, 1356), (0.53, 698, 1318), (0.54, 706, 1306), (0.56, 720, 1280), (0.62, 758, 1212),
                 (0.67, 784, 1176), (0.75, 832, 1110), (1.00, 960, 960), (1.33, 1108, 832), (1.50, 1176, 784), (1.78, 1280, 720), (1.89, 1320, 698), (2.00, 1358, 680),
                 (2.08, 1386, 666)],
    ]
}

extension WanSampling {
    /// Denoising loop of `WanSkyReelsA2WanT2VPipeline.__call__`: one forward per step (`guide <= 1`, the script default), or the dual guidance
    /// `u_ti + gi (u_t - u_ti) + g (c - u_t)` with the reference slots zeroed for `u_ti` (`guide > 1`; `uncond` = the negative prompt's umT5 output).
    /// `noise` `(16, T, h, w)`, `refs` `(16, 4, h, w)`. `onStep(index, next, forwardOutput)`; returns the final video latent `(16, T, h, w)`.
    public static func r2v(
        dit: WanDiT, cond: MLXArray, uncond: MLXArray?, noise: MLXArray, refs: MLXArray, steps: Int, shift: Double, guide: Float, guideImage: Float,
        isCancelled: () -> Bool = { false }, onStep: ((Int, MLXArray) -> Void)? = nil, onForward: ((MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let sched = FlowUniPC(steps: steps, shift: shift)
        let frames = noise.dim(1)
        let tokens = (frames + refs.dim(1)) * (noise.dim(2) / dit.config.patchH) * (noise.dim(3) / dit.config.patchW)
        var latent = noise
        let zeros = MLXArray.zeros(refs.shape)
        for (i, t) in sched.timesteps.enumerated() {
            if isCancelled() { throw QISCancelled() }
            let segs = [WanTimeSegment(tokenStart: 0, tokenEnd: tokens, t: Float(t))]
            func run(_ r: MLXArray, _ ctx: MLXArray) -> MLXArray {
                let out = dit.forward(latent: concatenated([latent, r], axis: 1), segments: segs, context: ctx)[0..., 0..<frames]
                eval(out); onForward?(out)
                return out
            }
            var pred = run(refs, cond)
            if guide > 1, let uncond {
                let ut = run(refs, uncond)
                let uti = guideImage == 1 ? ut : run(zeros, uncond)       // gi == 1: u_ti + (u_t - u_ti) is u_t
                pred = uti + guideImage * (ut - uti) + guide * (pred - ut)
            }
            latent = sched.step(modelOutput: pred, sample: latent)
            eval(latent)
            onStep?(i, latent)
        }
        return latent
    }
}

extension WanPipeline {
    /// SkyReels V3 R2V: text -> reference images through the VAE encoder -> denoise (one resident 14 GB q8 denoiser) -> decode. Each component is released
    /// before the next loads.
    func generateR2V(_ req: WanGenerationRequest, hooks: WanPipelineHooks, noise noiseOverride: MLXArray?, log: (String) -> Void) throws -> WanGenerationResult {
        let variant = source.variant
        var stages: [(String, Double)] = []
        var peak = 0
        func stage<T>(_ name: String, _ body: () throws -> T) rethrows -> T {
            hooks.stage(name)
            Memory.peakMemory = 0
            let t0 = Date()
            let r = try body()
            let dt = Date().timeIntervalSince(t0)
            stages.append((name, dt)); peak = max(peak, Memory.peakMemory)
            let line = "[stage] \(name): \(String(format: "%.1f", dt)) s, MLX peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB"
            log(line)
            return r
        }
        let guide = req.guidance ?? variant.guidance.low
        let guideImage = req.guidanceImage ?? 1
        let useCFG = guide > 1
        let (cond, uncond) = try stage("text") { try encodePrompts(req, hooks: hooks, needNegative: useCFG, defaultNegative: "") }
        Memory.clearCache()
        if hooks.isCancelled() { throw QISCancelled() }

        let latF = (req.frames - 1) / 4 + 1, latH = req.height / 8, latW = req.width / 8
        let noise = noiseOverride ?? MLXRandom.normal([16, latF, latH, latW], key: MLXRandom.key(req.seed))

        hooks.loading("vae encoder")
        let refs: MLXArray
        do {
            let vae = try WanVAE(url: source.vaeFile, kind: variant.vaeKind, dtype: req.vaeDType ?? req.computeDType)
            refs = stage("vae encode") { let r = SkyReelsR2V.referenceLatents(req.references, width: req.width, height: req.height, vae: vae); eval(r); return r }
        }
        Memory.clearCache()
        if hooks.isCancelled() { throw QISCancelled() }

        hooks.loading("transformer")
        let tLoad = Date()
        var dit: WanDiT? = try WanDiT(weights: try LTXWeights.load(files: source.transformerFiles), config: variant.config, dtype: req.computeDType)
        hooks.loaded("transformer", Date().timeIntervalSince(tLoad))
        let steps = req.steps ?? variant.defaultSteps
        var lastStep = Date()
        let latent = try stage("denoise") {
            try WanSampling.r2v(
                dit: dit!, cond: cond, uncond: useCFG ? uncond : nil, noise: noise, refs: refs, steps: steps, shift: req.shift ?? variant.shift, guide: guide,
                guideImage: guideImage, isCancelled: hooks.isCancelled,
                onStep: { i, _ in let now = Date(); hooks.step(i + 1, steps, now.timeIntervalSince(lastStep)); lastStep = now })
        }
        dit = nil
        Memory.clearCache()

        hooks.loading("vae decoder")
        let vae = try WanVAE(url: source.vaeFile, kind: variant.vaeKind, dtype: req.vaeDType ?? req.computeDType)
        let rgb: [UInt8] = stage("vae decode") {
            let v = vae.decode(latent)
            let u8 = clip(round((v + 1) * 127.5), min: 0, max: 255).asType(.uint8).transposed(1, 2, 3, 0)
            eval(u8)
            return u8.asArray(UInt8.self)
        }
        return WanGenerationResult(rgb: rgb, frames: req.frames, width: req.width, height: req.height, fps: variant.fps, stageSeconds: stages, peakBytes: peak)
    }
}

/// Goldens of the SkyReels R2V cases (`$QUANTUM_DEV_DATA/QIS/goldens/skyreels/<case>/*.npy`, producer `tools/goldens/skyreels_capture.py`).
public enum SkyReelsGoldens {
    public static var directory: URL { Goldens.directory.appendingPathComponent("skyreels", isDirectory: true) }
    public static func url(_ case_: String, _ name: String) -> URL {
        directory.appendingPathComponent(case_).appendingPathComponent(name.contains(".") ? name : name + ".npy")
    }
    public static func exists(_ case_: String, _ name: String) -> Bool { FileManager.default.fileExists(atPath: url(case_, name).path) }
    public static func load(_ case_: String, _ name: String) throws -> MLXArray {
        let u = url(case_, name)
        guard FileManager.default.fileExists(atPath: u.path) else { throw GoldensError.missing(u) }
        return try loadArray(url: u)
    }
}
