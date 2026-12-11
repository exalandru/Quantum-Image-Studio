import Foundation
import MLX
import MLXNN
import MLXRandom

/// LTX-2.5 diffusion video decoder (`NADiffusionDecoder` of the `CausalDiffusionVAE` file), whole clip, untiled: the official
/// COMBINED path (full-volume stage 5), not the chunked one (which differs from it at the W borders).
///
/// latent `(1, 128, T, H, W)` (normalised, as the encoder / DiT produce it) -> frames `(F, H*32, W*32, 3)` float32 in [0, 1],
/// `F = 1 + 8 (T - 1)`.
///
/// Pipeline: size floor (edge pad) -> un-normalise -> ghost last-frame pad (NATTEN border workaround) -> `conv_in` Linear ->
/// four deterministic stages (NA blocks + Linear/pixel-shuffle upsample) -> ghost crop = context -> stage 5: eight diffusion
/// blocks on `patchify(noise)` with the context injected, one step at t = 1 returning x0 (or the Euler loop of the header's
/// `default_num_inference_steps` / `model_output_type`) -> `norm_out`, `conv_out`, unpatchify -> `(x + 1) / 2` clamp -> crop.
///
/// The decode noise is an input. When it is nil it comes from the engine's seeded RNG (`MLXRandom`); that is NOT the torch
/// generator stream, so a decode is reproducible with a fixed noise, not bit-identical to the official pipeline from a seed.
public final class DiffusionVideoDecoder {
    let config: DiffVAEConfig
    let computeDtype: DType
    let stats: VideoLatentStats
    let convIn: LTXLinear, convInXT: LTXLinear, convOut: LTXLinear
    let stages: [[DiffVAEBlock]]
    let upsamples: [DiffVAEUpsample]
    let time: DiffVAETimeConditioning
    let diffBlocks: [DiffVAEDiffusionBlock]
    let normOut: LTXRMS

    /// Byte budget of the hidden volume (gate, up and their product) of one SwiGLU chunk. Stage 5 at 768x512x121 has 2.97 M
    /// tokens x 1024 hidden = 6 GB per tensor unchunked.
    var mlpBudgetBytes = 1 << 30
    /// Test hook: receives (name, tensor) at the checkpoints the parity goldens name. nil in production.
    var probe: DiffVAETap?
    /// Per-phase memory/time trace of the tiled decode (bench, tests). nil in production.
    public var trace: ((String) -> Void)?
    /// Overrides the header's step count (test of the multi-step loop only).
    var stepsOverride: Int?

    /// `url`: a `CausalDiffusionVAE` safetensors file (header config + `decoder.*` + `per_channel_statistics.*`).
    /// `computeDtype`: dtype of the activations (bf16 shipping; fp32 for parity). Throws when the header config is not a
    /// DiffVAE config or when an expected tensor is missing / has the wrong shape (the error names the key).
    public init(url: URL, computeDtype: DType = .bfloat16) throws {
        var cfg = try DiffVAEConfig(metadata: try SafetensorsReader(url: url).metadata)
        let root = try LTXWeights.load(url: url, keep: { $0.hasPrefix("decoder.") || $0.hasPrefix("per_channel_statistics.") })
        try cfg.resolveAndValidate(shapes: root.tensors.mapValues { $0.shape })
        config = cfg
        self.computeDtype = computeDtype
        stats = try VideoLatentStats(vaeStore: root)
        let d = root.sub("decoder.")
        convIn = try LTXLinear(d, "conv_in"); convInXT = try LTXLinear(d, "conv_in_x_t"); convOut = try LTXLinear(d, "conv_out")
        stages = try (0 ..< cfg.detStageCount).map { s in
            try (0 ..< cfg.stageDepths[s]).map {
                try DiffVAEBlock(d, "det_stages.\(s).\($0)", dim: cfg.stageChannels[s], config: cfg, kernel: cfg.stageKernels[s])
            }
        }
        upsamples = try (0 ..< cfg.detStageCount).map { try DiffVAEUpsample(d, "upsamples.\($0)", stride: cfg.upsamples[$0].stride) }
        time = try DiffVAETimeConditioning(d)
        diffBlocks = try (0 ..< cfg.stageDepths[cfg.stageDepths.count - 1]).map {
            try DiffVAEDiffusionBlock(d, "diff_blocks.\($0)", dim: cfg.stage5Channels, config: cfg)
        }
        normOut = try LTXRMS(d, "norm_out")
    }

    // MARK: geometry

    struct Geometry {
        var pad: [(before: Int, after: Int)]  // T (repeat_last: after only), H, W (symmetric) latent padding to the size floor
        var contextThw: [Int]  // stage-5 canvas in tokens
        var content: (frames: Int, height: Int, width: Int)
        var noiseShape: [Int]  // (1, 3, F, H, W) channels-first, the official noise layout
    }

    func geometry(t: Int, h: Int, w: Int) -> Geometry {
        let floor = config.minLatentShape
        func pad(_ n: Int, _ f: Int, symmetric: Bool) -> (Int, Int) {
            guard n < f else { return (0, 0) }
            let need = f - n
            return symmetric ? (need / 2, need - need / 2) : (0, need)
        }
        let pt = pad(t, floor[0], symmetric: false), ph = pad(h, floor[1], symmetric: true), pw = pad(w, floor[2], symmetric: true)
        var (T, H, W) = (t + pt.0 + pt.1 + config.ghostLatentFrames, h + ph.0 + ph.1, w + pw.0 + pw.1)
        for u in config.upsamples {
            T *= u.stride[0]; H *= u.stride[1]; W *= u.stride[2]
            if u.stride[0] == 2 { T -= 1 }
        }
        let ghostPixels = config.ghostLatentFrames * config.timeScale
        let ctxT = min(T, max(max(T - ghostPixels, 1), config.stage5Kernel[0]))
        let p = config.patchSize
        let s = config.spaceScale
        return Geometry(
            pad: [pt, ph, pw], contextThw: [ctxT, H, W],
            content: (1 + (t - 1) * config.timeScale, h * s.h, w * s.w),
            noiseShape: [1, config.outChannels, ctxT, H * p, W * p])
    }

    /// Shape `(1, 3, F, H, W)` of the noise a decode of `latent` consumes (the stage-5 pixel canvas, which is larger than the
    /// output when the latent is padded to the size floor or the output is cropped).
    public func noiseShape(forLatentShape shape: [Int]) -> [Int] { geometry(t: shape[2], h: shape[3], w: shape[4]).noiseShape }

    // MARK: pad / crop helpers (channels-last (1, T, H, W, C): axes 1...3)

    static func narrow(_ x: MLXArray, axis: Int, start: Int, length: Int) -> MLXArray {
        let r = start ..< (start + length)
        switch axis {
        case 1: return x[0..., r]
        case 2: return x[0..., 0..., r]
        default: return x[0..., 0..., 0..., r]
        }
    }

    /// Edge-replicates `before` slices in front and `after` behind along `axis`.
    static func edgePad(_ x: MLXArray, axis: Int, before: Int, after: Int) -> MLXArray {
        if before == 0 && after == 0 { return x }
        let n = x.dim(axis)
        var parts: [MLXArray] = []
        func rep(_ i: Int, _ count: Int) -> MLXArray {
            var s = x.shape
            s[axis] = count
            return broadcast(narrow(x, axis: axis, start: i, length: 1), to: s)
        }
        if before > 0 { parts.append(rep(0, before)) }
        parts.append(x)
        if after > 0 { parts.append(rep(n - 1, after)) }
        return concatenated(parts, axis: axis)
    }

    // MARK: decode

    /// `latent`: `(1, 128, T, H, W)` normalised. `noise`: `(1, 3, F', H', W')` channels-first with the shape
    /// `noiseShape(forLatentShape:)` (the stage-5 canvas), or nil to draw it from the engine's seeded RNG. Returns frames
    /// `(F, H*32, W*32, 3)` float32 in [0, 1].
    public func decode(_ latent: MLXArray, noise: MLXArray? = nil) -> MLXArray {
        precondition(latent.ndim == 5 && latent.dim(0) == 1 && latent.dim(1) == config.inChannels, "DiffusionVideoDecoder: latent must be (1, \(config.inChannels), T, H, W)")
        let (t0, h0, w0) = (latent.dim(2), latent.dim(3), latent.dim(4))
        let geo = geometry(t: t0, h: h0, w: w0)
        let dtype = computeDtype
        let zn = stats.unNormalize(latent.asType(dtype))
        probe?("z_unnorm", zn)
        var x = zn.transposed(0, 2, 3, 4, 1)
        x = Self.edgePad(x, axis: 1, before: geo.pad[0].before, after: geo.pad[0].after)
        x = Self.edgePad(x, axis: 2, before: geo.pad[1].before, after: geo.pad[1].after)
        x = Self.edgePad(x, axis: 3, before: geo.pad[2].before, after: geo.pad[2].after)
        x = Self.edgePad(x, axis: 1, before: 0, after: config.ghostLatentFrames)
        probe?("conv_in_in", x)
        x = convIn(x)
        probe?("conv_in_out", x)

        for s in 0 ..< config.detStageCount {
            for (b, block) in stages[s].enumerated() {
                let prefix = "s\(s)_b\(b)_"
                x = block(x, mlpBudget: mlpBudgetBytes, tap: probe.map { p in { p(prefix + $0, $1) } })
            }
            probe?("up\(s)_in", x)
            x = upsamples[s](x)
            eval(x)
            probe?("up\(s)_out", x)
            if s == 2 { probe?("stage4_in", x) }
        }
        // crop the ghost appendix off the context (keep at least the stage-5 kernel's frames)
        x = Self.narrow(x, axis: 1, start: 0, length: geo.contextThw[0])
        probe?("context", x)
        let context = x

        let x0 = stage5(context: context, noise: noise, noiseShape: geo.noiseShape)
        // content crop, (x + 1) / 2 clamp, float32 (official `to_rgb`)
        let s = config.spaceScale
        var out = Self.narrow(x0, axis: 1, start: 0, length: geo.content.frames)
        out = Self.narrow(out, axis: 2, start: geo.pad[1].before * s.h, length: geo.content.height)
        out = Self.narrow(out, axis: 3, start: geo.pad[2].before * s.w, length: geo.content.width)
        return clip((out[0].asType(.float32) + 1) * 0.5, min: 0, max: 1)
    }

    /// Stage 5: returns the x0 prediction `(1, F', H', W', 3)` channels-last in [-1, 1] (before cropping).
    func stage5(context: MLXArray, noise: MLXArray?, noiseShape: [Int]) -> MLXArray {
        let dtype = computeDtype
        var noiseCL: MLXArray
        if let noise {
            precondition(noise.shape == noiseShape, "DiffusionVideoDecoder: noise must be \(noiseShape), got \(noise.shape)")
            noiseCL = noise.asType(dtype)
        } else {
            noiseCL = MLXRandom.normal(noiseShape).asType(dtype)
        }
        noiseCL = noiseCL.transposed(0, 2, 3, 4, 1)  // (1, F', H', W', 3)
        let steps = stepsOverride ?? config.steps
        let times: [Float] = (0 ..< steps).map { steps == 1 ? 1 : Float(1.0 - Double($0) * (1.0 - 1.0 / Double(steps)) / Double(steps - 1)) }
        var xt = noiseCL
        var first = true
        func step(_ x: MLXArray, t: Float) -> MLXArray {
            let (sinusoid, tEmb, chunks) = time(scaledT: config.timestepScale * t, dtype: dtype)
            if first {
                probe?("t_sinusoid", sinusoid); probe?("t_in", MLXArray([config.timestepScale * t])); probe?("t_emb", tEmb); probe?("adaln_t_emb_in", tEmb)
                for (i, c) in chunks.enumerated() { probe?("adaln_chunk\(i)", c) }
            }
            let patched = DiffVAEPatch.patchify(x, patch: config.patchSize)
            if first { probe?("conv_in_x_t_in", patched) }
            var h = convInXT(patched)
            if first { probe?("conv_in_x_t_out", h) }
            for (i, block) in diffBlocks.enumerated() {
                let prefix = "diff_b\(i)_"
                h = block(h, context: context, chunks: chunks, mlpBudget: mlpBudgetBytes, tap: first ? probe.map { p in { p(prefix + $0, $1) } } : nil)
                eval(h)
            }
            if first { probe?("stage5_final_x", h) }
            let n = normOut(h)
            if first { probe?("norm_out", n) }
            let y = convOut(n)
            if first { probe?("conv_out", y) }
            let px = DiffVAEPatch.unpatchify(y, patch: config.patchSize, channels: config.outChannels)
            if first { probe?("x0_unpatchified", px) }
            first = false
            return px
        }
        func euler(_ x: MLXArray, _ out: MLXArray, now: Float, next: Float) -> MLXArray {
            let x32 = x.asType(.float32)
            let o32 = out.asType(.float32)
            let v = config.outputType == .v ? o32 : (x32 - o32) / now
            return (x32 - (now - next) * v).asType(x.dtype)
        }
        for i in 0 ..< steps - 1 {
            let out = step(xt, t: times[i])
            xt = euler(xt, out, now: times[i], next: times[i + 1])
            eval(xt)
        }
        let last = times[steps - 1]
        let out = step(xt, t: last)
        return config.outputType == .x0 ? out : euler(xt, out, now: last, next: 0)
    }
}
