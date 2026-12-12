import Foundation
import MLX
import MLXRandom

/// The Wan models the engine runs: the three Wan 2.2 ones with the official defaults of `wan/configs/*.py`, and SkyReels V3 R2V (a Wan 2.1 14B
/// denoiser, one expert, with reference images appended on the frame axis; defaults of `SkyReels-V3/generate_video.py`).
public enum WanVariant: String, Sendable, CaseIterable {
    case ti2v5B = "ti2v-5b", t2vA14B = "t2v-a14b", i2vA14B = "i2v-a14b", skyreelsR2V = "skyreels-v3-r2v"

    public var config: WanDiTConfig {
        switch self { case .ti2v5B: return .ti2v5B; case .t2vA14B, .skyreelsR2V: return .t2vA14B; case .i2vA14B: return .i2vA14B }
    }
    public var vaeKind: WanVAEKind { self == .ti2v5B ? .v22 : .v21 }
    public var fps: Int { switch self { case .ti2v5B, .skyreelsR2V: return 24; default: return 16 } }
    public var defaultSteps: Int { switch self { case .ti2v5B: return 50; case .skyreelsR2V: return 8; default: return 40 } }
    public var shift: Double { self == .t2vA14B ? 12 : 5 }
    /// Guidance scales `(low noise expert, high noise expert)`; TI2V-5B and SkyReels have one (SkyReels: 1 = no CFG, the script default).
    public var guidance: (low: Float, high: Float) {
        switch self { case .ti2v5B: return (5, 5); case .t2vA14B: return (3, 4); case .i2vA14B: return (3.5, 3.5); case .skyreelsR2V: return (1, 1) }
    }
    /// Boundary of the expert switch on the 0...1000 timestep scale (A14B only).
    public var boundary: Float? { switch self { case .t2vA14B: return 0.875 * 1000; case .i2vA14B: return 0.9 * 1000; default: return nil } }
    public var hasTwoExperts: Bool { self == .t2vA14B || self == .i2vA14B }
    /// Pixel divisor of the output size: VAE stride x patch (TI2V-5B 16 x 2, the 16-channel VAE models 8 x 2).
    public var sizeDivisor: Int { self == .ti2v5B ? 32 : 16 }
    /// `generate.py` runs T2V (A14B) / I2V (A14B) / both (5B: image optional).
    public var acceptsImage: Bool { self == .ti2v5B || self == .i2vA14B }
    public var requiresImage: Bool { self == .i2vA14B }
    /// SkyReels R2V: 1...4 reference images (the subject to keep, not a first frame), required.
    public var acceptsReferences: Bool { self == .skyreelsR2V }
    public static let maxReferences = 4
}

public enum WanDefaults {
    /// `wan_shared_cfg.sample_neg_prompt` (`wan/configs/shared_config.py`), used when the request names none.
    public static let negativePrompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
}

/// Where the weights of one Wan model come from, as the job names them: a logical-path file map (`ModelFiles`): `text_encoder/` (umT5 q8),
/// `vae/` (one file), `tokenizer/`, and either `transformer/` (TI2V-5B) or `transformer_high_noise/` + `transformer_low_noise/` (A14B, optionally
/// with `lora_high_noise/` + `lora_low_noise/`). The variant is read from the denoiser's `patch_embedding` shape (header only): 48 input channels =
/// TI2V-5B, 16 = T2V-A14B, 36 = I2V-A14B.
public final class WanSource {
    public let model: QISStoreModel
    public let variant: WanVariant
    public let textEncoderFiles: [URL], vaeFile: URL
    public let transformerFiles: [URL]            // TI2V-5B
    public let highNoiseFiles: [URL], lowNoiseFiles: [URL]
    public let loraHighNoise: URL?, loraLowNoise: URL?
    public var files: ModelFiles { model.files }

    public init(job: JobWeights) throws {
        let m = try QISStoreModel(family: .wan22, weights: job)
        model = m
        let f = m.files
        textEncoderFiles = try f.requiredURLs(under: "text_encoder/", suffix: ".safetensors")
        let vaes = try f.requiredURLs(under: "vae/", suffix: ".safetensors")
        guard vaes.count == 1 else { throw QISWeightsError("weights files missing from the job: expected exactly one vae/*.safetensors, found \(vaes.count)") }
        vaeFile = vaes[0]
        for n in ["tokenizer.json", "tokenizer_config.json"] { _ = try f.url("tokenizer/" + n) }
        let single = (try? f.requiredURLs(under: "transformer/", suffix: ".safetensors")) ?? []
        let high = (try? f.requiredURLs(under: "transformer_high_noise/", suffix: ".safetensors")) ?? []
        let low = (try? f.requiredURLs(under: "transformer_low_noise/", suffix: ".safetensors")) ?? []
        transformerFiles = single; highNoiseFiles = high; lowNoiseFiles = low
        let probe: URL
        if !single.isEmpty { probe = single[0] } else if !high.isEmpty && !low.isEmpty { probe = high[0] } else {
            throw QISWeightsError("weights files missing from the job: need transformer/ (TI2V-5B) or transformer_high_noise/ + transformer_low_noise/ (A14B)")
        }
        guard single.isEmpty || (high.isEmpty && low.isEmpty) else { throw QISWeightsError("the job has both transformer/ and the A14B expert folders") }
        // the patch embedding may be in any shard of the component: read headers until it is found
        let shards = single.isEmpty ? high : single
        var inDim: Int?
        for u in shards {
            if let e = try SafetensorsReader(url: u).tensors["patch_embedding.weight"] { inDim = e.shape[1]; break }
        }
        _ = probe
        switch inDim {
        case 48?: variant = .ti2v5B
        case 16? where single.isEmpty: variant = .t2vA14B
        case 16?: variant = .skyreelsR2V
        case 36?: variant = .i2vA14B
        default: throw QISWeightsError("cannot tell the Wan variant: patch_embedding.weight input channels \(inDim.map(String.init) ?? "not found") (expected 48, 16 or 36; 16 with one transformer/ folder = SkyReels R2V)")
        }
        if variant.hasTwoExperts != single.isEmpty { throw QISWeightsError("the \(variant.rawValue) files are laid out for a different variant") }
        loraHighNoise = (try? f.requiredURLs(under: "lora_high_noise/", suffix: ".safetensors"))?.first
        loraLowNoise = (try? f.requiredURLs(under: "lora_low_noise/", suffix: ".safetensors"))?.first
    }

    /// Dev helper: one converted model directory (as `qis-bench convert wan` assembles it).
    public convenience init(directory: URL) throws {
        let files = try ModelFiles(directory: directory)
        try self.init(job: JobWeights(models: [JobModel(modelId: directory.lastPathComponent, variant: "q8", bits: 8, groupSize: 64, files: files)]))
    }
}

public struct WanGenerationRequest {
    public var prompt: String
    public var negativePrompt: String?
    public var width: Int, height: Int
    public var frames: Int
    public var steps: Int?
    public var guidance: Float?
    public var shift: Double?
    public var seed: UInt64 = 42
    /// First frame (image-to-video): TI2V-5B: optional; I2V-A14B: required; T2V-A14B: refused.
    public var image: StillImage?
    /// SkyReels R2V: 1...4 reference images, required for it and refused for the other variants.
    public var references: [StillImage] = []
    /// SkyReels R2V: guidance of the image condition (`guidance_scale_img`); `guidance` is the text scale. Both 1 = no CFG (one forward per step).
    public var guidanceImage: Float?
    /// Lightning 4-step LoRAs (A14B): steps = 4, CFG 1 (set by phase 3).
    public var lightning = false
    /// Compute dtype of every module (bf16 in production; float32 for parity / bisection runs).
    public var computeDType: DType = .bfloat16
    /// Compute dtype of the VAE alone (nil = `computeDType`).
    public var vaeDType: DType?
    public init(prompt: String, width: Int, height: Int, frames: Int) { self.prompt = prompt; self.width = width; self.height = height; self.frames = frames }
}

public struct WanGenerationResult {
    public var rgb: [UInt8]            // (F, H, W, 3)
    public var frames: Int, width: Int, height: Int
    public var fps: Int
    public var stageSeconds: [(String, Double)] = []
    public var peakBytes: Int = 0
}

public struct WanPipelineHooks {
    public var loading: (String) -> Void = { _ in }
    public var loaded: (String, Double) -> Void = { _, _ in }
    /// (step, steps, seconds of the step)
    public var step: (Int, Int, Double) -> Void = { _, _, _ in }
    public var isCancelled: () -> Bool = { false }
    /// A stage starts: `text`, `vae encode`, `denoise`, `vae decode`.
    public var stage: (String) -> Void = { _ in }
    public init() {}
}

/// Wan 2.2 text/image-to-video. Memory plan: the text encoder (6 GB q8) is released before the denoiser loads, the denoiser before the VAE decode.
public final class WanPipeline {
    public let source: WanSource
    public init(source: WanSource) { self.source = source }

    public static func validate(_ req: WanGenerationRequest, variant: WanVariant) throws {
        try validate(width: req.width, height: req.height, frames: req.frames, hasImage: req.image != nil, lightning: req.lightning, variant: variant,
                     references: req.references.count)
    }

    /// The refusals of a request for `variant` (also used by the engine's protocol validation, before any weights are read).
    public static func validate(width: Int, height: Int, frames: Int, hasImage: Bool, lightning: Bool, variant: WanVariant, references: Int = 0) throws {
        let d = variant.sizeDivisor
        guard width > 0, height > 0, width % d == 0, height % d == 0 else {
            throw WanError.message("width and height must be positive multiples of \(d) for \(variant.rawValue), got \(width)x\(height)")
        }
        guard frames >= 5, (frames - 1) % 4 == 0 else { throw WanError.message("frames must be 4k+1 (>= 5), got \(frames)") }
        if variant.requiresImage && !hasImage { throw WanError.message("\(variant.rawValue) is image-to-video: it needs a first-frame image") }
        if !variant.acceptsImage && hasImage { throw WanError.message("\(variant.rawValue) is text-to-video: it takes no first-frame image") }
        if variant.acceptsReferences {
            guard (1...WanVariant.maxReferences).contains(references) else {
                throw WanError.message("\(variant.rawValue) needs 1 to \(WanVariant.maxReferences) reference images, got \(references)")
            }
        } else if references > 0 { throw WanError.message("\(variant.rawValue) takes no reference images (they are for SkyReels R2V)") }
        if lightning && !variant.hasTwoExperts { throw WanError.message("Lightning (4-step LoRA) exists for the A14B models only, not \(variant.rawValue)") }
    }

    func encodePrompts(_ req: WanGenerationRequest, hooks: WanPipelineHooks, needNegative: Bool = true, defaultNegative: String = WanDefaults.negativePrompt) throws -> (cond: MLXArray, uncond: MLXArray) {
        hooks.loading("text encoder")
        let t0 = Date()
        let tok = try WanTokenizer(files: source.files, prefix: "tokenizer/")
        let enc = try UMT5Encoder(weights: try LTXWeights.load(files: source.textEncoderFiles), dtype: req.computeDType)
        hooks.loaded("text encoder", Date().timeIntervalSince(t0))
        let cond = enc.encode(tok.encode(req.prompt)).output
        let uncond = needNegative ? enc.encode(tok.encode(req.negativePrompt?.isEmpty == false ? req.negativePrompt! : defaultNegative)).output : cond
        eval(cond, uncond)
        return (cond, uncond)
    }

    /// Runs one clip. `noise` overrides the seeded noise (parity tests feed the official draw).
    public func generate(_ req: WanGenerationRequest, hooks: WanPipelineHooks = WanPipelineHooks(), noise noiseOverride: MLXArray? = nil,
                         log: (String) -> Void = { _ in }) throws -> WanGenerationResult {
        let variant = source.variant
        try Self.validate(req, variant: variant)
        if variant.hasTwoExperts { return try generateA14B(req, hooks: hooks, noise: noiseOverride, log: log) }
        if variant == .skyreelsR2V { return try generateR2V(req, hooks: hooks, noise: noiseOverride, log: log) }
        var stages: [(String, Double)] = []
        var peak = 0
        func stage<T>(_ name: String, _ body: () throws -> T) rethrows -> T {
            hooks.stage(name)
            Memory.peakMemory = 0
            let t0 = Date()
            let r = try body()
            let dt = Date().timeIntervalSince(t0)
            stages.append((name, dt)); peak = max(peak, Memory.peakMemory)
            log("[stage] \(name): \(String(format: "%.1f", dt)) s, MLX peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB")
            return r
        }
        let (cond, uncond) = try stage("text") { try encodePrompts(req, hooks: hooks) }
        Memory.clearCache()
        if hooks.isCancelled() { throw QISCancelled() }

        // latent geometry
        let cfg = variant.config
        let stride = variant.vaeKind.spatialStride
        let latF = (req.frames - 1) / 4 + 1, latH = req.height / stride, latW = req.width / stride
        let zc = variant.vaeKind.latentChannels
        let noise = noiseOverride ?? MLXRandom.normal([zc, latF, latH, latW], key: MLXRandom.key(req.seed))

        // first frame
        var first: WanFirstFrame?
        if let img = req.image {
            hooks.loading("vae encoder")
            let vae = try WanVAE(url: source.vaeFile, kind: variant.vaeKind, dtype: .float32)
            let (frame, _, _) = WanImagePrep.firstFrame(img, width: req.width, height: req.height)
            first = WanFirstFrame(latent: stage("vae encode") { let z = vae.encode(frame); eval(z); return z })
        }

        // denoise
        hooks.loading("transformer")
        let tLoad = Date()
        var dit: WanDiT? = try WanDiT(weights: try LTXWeights.load(files: source.transformerFiles), config: cfg, dtype: req.computeDType)
        hooks.loaded("transformer", Date().timeIntervalSince(tLoad))
        let steps = req.steps ?? variant.defaultSteps
        var lastStep = Date()
        let latent = try stage("denoise") {
            try WanSampling.ti2v(
                dit: dit!, cond: cond, uncond: uncond, noise: noise, firstFrame: first, steps: steps, shift: req.shift ?? variant.shift,
                guide: req.guidance ?? variant.guidance.low, isCancelled: hooks.isCancelled,
                onStep: { i, _, _ in let now = Date(); hooks.step(i + 1, steps, now.timeIntervalSince(lastStep)); lastStep = now })
        }
        dit = nil                      // the denoiser is released before the decode
        Memory.clearCache()

        // decode
        hooks.loading("vae decoder")
        let vae = try WanVAE(url: source.vaeFile, kind: variant.vaeKind, dtype: req.vaeDType ?? req.computeDType)
        let rgb: [UInt8] = stage("vae decode") {
            let v = vae.decode(latent)                              // (3, T, H, W) in [-1, 1]
            let u8 = clip(round((v + 1) * 127.5), min: 0, max: 255).asType(.uint8).transposed(1, 2, 3, 0)   // (T, H, W, 3)
            eval(u8)
            return u8.asArray(UInt8.self)
        }
        return WanGenerationResult(rgb: rgb, frames: req.frames, width: req.width, height: req.height, fps: variant.fps, stageSeconds: stages, peakBytes: peak)
    }

    /// A14B (T2V / I2V): text -> (I2V: first-frame conditioning) -> denoise with the expert switch, one expert resident at a time -> decode.
    /// Lightning (`req.lightning`): the 4-step Euler schedule of lightx2v at shift 5, no CFG (one forward per step), the LoRA pairs of each expert on top
    /// of its q8 weights; the official UniPC schedule otherwise (guidance per expert).
    func generateA14B(_ req: WanGenerationRequest, hooks: WanPipelineHooks, noise noiseOverride: MLXArray?, log: (String) -> Void) throws -> WanGenerationResult {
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
            log("[stage] \(name): \(String(format: "%.1f", dt)) s, MLX peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB")
            return r
        }
        if req.lightning && (source.loraHighNoise == nil || source.loraLowNoise == nil) {
            throw WanError.message("Lightning was requested but the model has no lora_high_noise/ + lora_low_noise/ files")
        }
        let cfgScale = req.lightning ? 1 : nil as Float?
        let guide = req.guidance.map { (low: $0, high: $0) } ?? (cfgScale.map { (low: $0, high: $0) } ?? variant.guidance)
        let useCFG = !(req.lightning || guide.low == 1 && guide.high == 1)
        let (cond, uncond) = try stage("text") { try encodePrompts(req, hooks: hooks, needNegative: useCFG) }
        Memory.clearCache()
        if hooks.isCancelled() { throw QISCancelled() }

        let stride = variant.vaeKind.spatialStride
        let latF = (req.frames - 1) / 4 + 1, latH = req.height / stride, latW = req.width / stride
        let noise = noiseOverride ?? MLXRandom.normal([variant.vaeKind.latentChannels, latF, latH, latW], key: MLXRandom.key(req.seed))

        var y: MLXArray?
        if let img = req.image {
            hooks.loading("vae encoder")
            let vae = try WanVAE(url: source.vaeFile, kind: variant.vaeKind, dtype: req.vaeDType ?? req.computeDType)
            y = stage("vae encode") { let r = WanImagePrep.i2vConditioning(image: WanImagePrep.croppedToAspect(img, width: req.width, height: req.height), width: req.width, height: req.height, frames: req.frames, vae: vae); eval(r); return r }
        }

        let stepper: WanStepper
        let steps: Int
        if req.lightning {
            let d = WanDistillEuler(shift: req.shift ?? 5)
            stepper = d; steps = d.sigmas.count
        } else {
            steps = req.steps ?? variant.defaultSteps
            stepper = FlowUniPC(steps: steps, shift: req.shift ?? variant.shift)
        }
        let dtype = req.computeDType
        func loader(_ files: [URL], _ lora: URL?) -> () throws -> WanDiT {
            return {
                var w = try LTXWeights.load(files: files)
                if let lora, req.lightning { w = try WanLoRA.merged(base: w, lora: try LTXWeights.load(url: lora)) }
                return try WanDiT(weights: w, config: variant.config, dtype: dtype)
            }
        }
        let experts = WanExperts(high: loader(source.highNoiseFiles, source.loraHighNoise), low: loader(source.lowNoiseFiles, source.loraLowNoise))
        experts.onLoad = { hooks.loading($0) }
        var lastStep = Date()
        let latent = try stage("denoise") {
            try WanSampling.a14b(
                experts: experts, stepper: stepper, cond: cond, uncond: useCFG ? uncond : nil, noise: noise, y: y, boundary: variant.boundary!, guide: guide,
                isCancelled: hooks.isCancelled,
                onStep: { i, _, _ in let now = Date(); hooks.step(i + 1, steps, now.timeIntervalSince(lastStep)); lastStep = now })
        }
        experts.release()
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
