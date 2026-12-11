import Foundation
import MLX
import MLXRandom

public struct LTXGenerationRequest {
    public var prompt: String
    public var width = 768, height = 512, frames = 121
    public var fps: Double = 24
    public var seed: UInt64 = 42
    /// One clip per seed (the prompt is encoded once). `seed` is used when empty.
    public var seeds: [UInt64] = []
    public var firstFrame: URL?
    public var lastFrame: URL?
    /// Decode and return the soundtrack (the joint audio latent is denoised either way).
    public var audio = true
    /// Video decoder; nil = `diffusion` when the model has the DiffVAE file, else `conv` (`LTXSource.resolveVideoDecoder`).
    public var videoDecoder: LTXVideoDecoderKind?
    public init(prompt: String) { self.prompt = prompt }
    var clipSeeds: [UInt64] { seeds.isEmpty ? [seed] : seeds }
}

public struct LTXGenerationResult {
    public var frames: [UInt8]  // (F, H, W, 3) RGB
    public var frameCount: Int, width: Int, height: Int
    public var audio: MLXArray?  // (2, N) float32, 48 kHz
    public var audioRate: Int
    /// What decoded this clip: the decoder, its file, the wall time and the MLX peak of the decode stage.
    public var decoder: LTXVideoDecoderKind = .conv
    public var decoderFile: URL?
    public var decodeSeconds: Double = 0
    public var decodePeakBytes: Int = 0
}

/// Progress / cancellation hooks of one generation (all optional). Called on the generating thread.
public struct LTXPipelineHooks {
    public var loading: (String) -> Void = { _ in }
    public var loaded: (String, Double) -> Void = { _, _ in }
    public var stage: (Int, String) -> Void = { _, _ in }
    public var step: (Int, String, Int, Int, Double) -> Void = { _, _, _, _, _ in }
    /// (clip, overall step, overall steps, RGB bytes (h x w x 3), width, height) — only called when `wantsPreview`.
    public var preview: (Int, Int, Int, [UInt8], Int, Int) -> Void = { _, _, _, _, _, _ in }
    public var wantsPreview = false
    public var isCancelled: () -> Bool = { false }
    public init() {}
}

/// LTX-2.5 distilled, text/image-to-video with joint audio: Gemma 4 -> connectors -> 8 half-res steps -> x2 latent
/// upscale -> 3 full-res steps (euler-ancestral, no CFG) -> conv video VAE (temporal chunks) + audio VAE + vocoder.
/// Optional first/last frame conditioning (official `ImageConditioningInput.at(path, 0 | frames-1)`, crf 0).
/// Memory plan without residency (bf16): text encoder released before the DiT is loaded; the DiT is released before the last
/// clip's decode. With residency (converted q8 / q6): every component stays loaded after the request (`LTXResidency`).
public final class LTXDistilledPipeline {
    public let source: LTXSource
    /// The official bf16 snapshot (parity tests, bench).
    public convenience init(paths: LTXModelPaths) { self.init(source: LTXSource(paths: paths)) }
    /// Components kept between requests (`nil`: load and free per request, the bf16 rule). Only used for converted q8 / q6 sources.
    public let residency: LTXResidency?
    public init(source: LTXSource, residency: LTXResidency? = nil) { self.source = source; self.residency = residency }

    public typealias Log = (String) -> Void

    static func stats(_ a: MLXArray) -> String {
        let f = a.asType(.float32)
        let bad = (.!isFinite(f)).sum().item(Int.self)
        return String(format: "mean %.4f std %.4f absmax %.3f nonfinite %d", f.mean().item(Float.self), f.variance().sqrt().item(Float.self), abs(f).max().item(Float.self), bad)
    }

    static func gb(_ b: Int) -> String { String(format: "%.1f GB", Double(b) / 1e9) }

    /// Runs `body`, logging wall time and the MLX peak (reset before).
    func stage<T>(_ name: String, _ log: Log, _ body: () throws -> T) rethrows -> T {
        Memory.peakMemory = 0
        let t0 = Date()
        let r = try body()
        log("[stage] \(name): \(String(format: "%.1f", Date().timeIntervalSince(t0))) s, MLX peak \(Self.gb(Memory.peakMemory)), active \(Self.gb(Memory.activeMemory))")
        return r
    }

    /// Latent frames per decode window. The window is `chunk + 2 x context(3)` latent frames, so a small chunk repeats most of the
    /// work (chunk 2 decodes ~3.5x the clip). The budget keeps the window's activations bounded: 8 latent frames at 1344x768
    /// (1008 latent positions per frame), the whole clip at 768x512 (measured, `build/agents/p4`: 25 GB MLX peak at 1344x768).
    /// Added to the clip seed (x 1_000_003) for the DiffVAE decode noise; the DiT noise tags are small ints.
    static let decoderNoiseTag: UInt64 = 0xD1FF

    /// MLX memory the DiffVAE decode may use (`DiffusionVideoDecoder.decodeTiled`, weights excluded). The conv path sizes its
    /// temporal window from a constant (`decodeChunk`); the DiffVAE cannot, because its cost is dominated by what else is resident.
    /// Rule: 80 % of the machine's RAM, minus the MLX memory already live (the resident DiT / text encoder / VAEs of a q8 model; the
    /// bf16 official snapshot has released the DiT by now, so only the decoder weights count), minus 10 GB for the OS, the app, the
    /// 2 GB MLX cache and the uint8 clip; at least 6 GB (below that the smallest tile still decodes, slowly) and at most 36 GB (more
    /// only lowers the overlap waste of a clip that already fits in two or three tiles).
    static func diffusionDecodeBudget(physicalMemory: UInt64, activeBytes: Int) -> Int {
        let gib = 1 << 30
        let usable = Int(Double(physicalMemory) * 0.8) - activeBytes - 10 * gib
        return max(6 * gib, min(36 * gib, usable))
    }
    static func decodeChunk(latentFrames: Int, tokensPerFrame: Int) -> Int {
        max(2, min(latentFrames, 8100 / max(1, tokensPerFrame)))
    }

    /// Validates a request the way the official pipeline does (`assert_resolution`, `snap_frames_to_grid`).
    public static func validate(_ req: LTXGenerationRequest) throws {
        guard req.width > 0, req.height > 0, req.width % 64 == 0, req.height % 64 == 0 else {
            throw LTXError.message("width and height must be positive multiples of 64 (two-stage pipeline), got \(req.width)x\(req.height)")
        }
        guard req.frames >= 9, (req.frames - 1) % 8 == 0 else { throw LTXError.message("frames must be 8k+1 (>= 9), got \(req.frames)") }
        guard req.fps >= 1 else { throw LTXError.message("fps must be >= 1") }
        if req.lastFrame != nil && req.firstFrame == nil { throw LTXError.message("lastFrame requires firstFrame") }
    }

    /// Single-seed convenience (bench, tests): the clip of `req.seed`.
    public func generate(_ req: LTXGenerationRequest, log: @escaping Log) async throws -> LTXGenerationResult {
        var r = req
        r.seeds = [req.seed]
        var out: LTXGenerationResult?
        var hooks = LTXPipelineHooks()
        hooks.loading = { log("[load] \($0)") }
        try generate(r, hooks: hooks, log: log) { _, _, res in out = res }
        return out!
    }

    /// Generates one clip per seed; `onClip(index, seed, result)` runs after each clip is decoded (the host writes the
    /// MP4 there). Throws `QISCancelled` when `hooks.isCancelled()` turns true at a boundary.
    public func generate(
        _ req: LTXGenerationRequest, hooks: LTXPipelineHooks, log: @escaping Log, tokenizer: LTXTokenizer? = nil,
        onClip: (_ index: Int, _ seed: UInt64, _ result: LTXGenerationResult) throws -> Void
    ) throws {
        try Self.validate(req)
        func check() throws { if hooks.isCancelled() { throw QISCancelled() } }
        func timed<T>(_ component: String, _ body: () throws -> T) rethrows -> T {
            hooks.loading(component)
            let t0 = Date()
            let r = try body()
            hooks.loaded(component, Date().timeIntervalSince(t0))
            return r
        }
        Memory.cacheLimit = 2 << 30
        try check()
        let keep: LTXResidency? = LTXResidency.isEligible(source) ? residency : nil
        keep?.activate(for: source)
        /// Runs `make` under `loading` / `loaded` events and stores the result in the resident slot; a resident component is returned silently.
        func resident<T>(_ component: String, _ slot: ReferenceWritableKeyPath<LTXResidency, T?>, events: Bool = true, _ make: () throws -> T) throws -> T {
            if let k = keep, let v = k[keyPath: slot] { return v }
            let v = events ? try timed(component, make) : try make()
            keep?[keyPath: slot] = v
            return v
        }
        let tokenizer = try tokenizer ?? source.tokenizer()
        let (ids, maskArr) = tokenizer.encode(req.prompt)
        let tokenIds = MLXArray(ids).reshaped(1, -1), mask = MLXArray(maskArr).reshaped(1, -1)
        let seeds = req.clipSeeds
        // fail before any work when the requested decoder's file is not there
        let (decoderKind, decoderFile) = try source.resolveVideoDecoder(req.videoDecoder)
        log("video decoder: \(decoderKind.rawValue) (\(decoderFile.path))")

        // ---- 1. text: Gemma (bf16 / quantized) -> connectors (fp32 compute) -> bf16 contexts; encoder released afterwards
        hooks.stage(0, "encode")
        let (ctxV, ctxA): (MLXArray, MLXArray) = try stage("text encoder (Gemma 4 12B + connectors)", log) {
            // `loading`/`loaded` only around an actual load (encoder + connectors together); the encoder lives only inside this
            // closure unless it is resident (bf16: freed before the DiT is loaded)
            let textLoadT0 = Date()
            let textMissing = keep == nil || keep!.gemma == nil || keep!.conditioner == nil
            if textMissing { hooks.loading("text_encoder") }
            var textLoadSeconds = 0.0
            let states: [MLXArray] = try {
                let enc = try resident("text_encoder", \.gemma, events: false) { try GemmaEncoder(files: source.textEncoderFiles, dtype: .bfloat16, facts: (source.bits, source.groupSize)) }
                if textMissing { textLoadSeconds = Date().timeIntervalSince(textLoadT0) }
                return enc.allHiddenStates(tokenIds: tokenIds, attentionMask: mask)
            }()
            let condT0 = Date()
            let cond = try resident("text_encoder", \.conditioner, events: false) {
                let textStore = try source.textProjectionStore()
                let ditConn = try source.transformerStore(keep: { $0.contains("_embeddings_connector.") })
                return try TextConditioner(textStore: textStore, ditStore: ditConn, computeDtype: .float32)
            }
            if textMissing { hooks.loaded("text_encoder", textLoadSeconds + Date().timeIntervalSince(condT0)) }
            let (v, a) = cond.contexts(states, mask: mask)
            let out = (v.asType(.bfloat16), a.asType(.bfloat16))
            eval(out.0, out.1)
            Memory.clearCache()
            return out
        }
        try check()

        // ---- 2. conditioning stills (video VAE encoder, both resolutions), encoder released afterwards
        let (h1, w1) = (req.height / 2 / 32, req.width / 2 / 32)
        let (h2, w2) = (req.height / 32, req.width / 32)
        let fl = (req.frames - 1) / 8 + 1
        var bindings: [ImageBinding] = []
        if let f = req.firstFrame { bindings.append(ImageBinding(url: f, frameIdx: 0)) }
        if let l = req.lastFrame { bindings.append(ImageBinding(url: l, frameIdx: req.frames - 1)) }
        var images1: [EncodedImage] = [], images2: [EncodedImage] = []
        if !bindings.isEmpty {
            try stage("image conditioning (video VAE encoder, bf16)", log) {
                do {
                    let enc = try resident("vae", \.videoEncoder) {
                        try VideoEncoder(vaeStore: try LTXWeights.load(url: source.videoVAE, keep: { $0.hasPrefix("encoder.") || $0.hasPrefix("per_channel_statistics.") }))
                    }
                    for b in bindings {
                        let still = try StillImage.load(url: b.url)
                        for (h, w, isStage1) in [(req.height / 2, req.width / 2, true), (req.height, req.width, false)] {
                            let z = enc(still.tensor(height: h, width: w).asType(.bfloat16))
                            eval(z)
                            let e = EncodedImage(latent: z, frameIdx: b.frameIdx, strength: b.strength)
                            if isStage1 { images1.append(e) } else { images2.append(e) }
                        }
                    }
                    Memory.clearCache()
                }
            }
            try check()
        }

        // ---- 3. DiT load
        var ditHolder: LTXDiT? = try stage("load DiT (\(source.bits > 0 ? "q\(source.bits)" : "bf16"), resident)", log) {
            try resident("transformer", \.dit) {
                let store = try source.transformerStore(keep: { !$0.contains("_embeddings_connector.") })
                let d = try LTXDiT(store: store, computeDtype: .bfloat16)
                var all: [MLXArray] = []
                for (_, v) in store.tensors { all.append(v) }
                eval(all)
                return d
            }
        }
        try check()
        log("  ctxV \(Self.stats(ctxV)) | ctxA \(Self.stats(ctxA))")
        func dit() -> LTXDiT { ditHolder! }
        let na = LTXLatents.audioFrames(videoFrames: req.frames, fps: req.fps)
        let audioMids = LTXRoPE.audioMids(tokens: na)
        let totalSteps = DistilledSchedule.stage1.count - 1 + DistilledSchedule.stage2.count - 1

        for (clip, seed) in seeds.enumerated() {
            func noise(_ shape: [Int], _ tag: UInt64) -> MLXArray {
                MLXRandom.normal(shape, dtype: .bfloat16, key: MLXRandom.key(seed &* 1_000_003 &+ tag))
            }
            let clipT0 = Date()

            /// One denoising stage over (video, audio) states with the given schedule.
            func denoise(_ name: String, stageName: String, stepOffset: Int, sigmas: [Float], video cv: ConditionedVideo, audio a0: LatentState,
                         grid: (Int, Int, Int), noiseBase: UInt64) throws -> (MLXArray, LatentState) {
                var v = cv.state, a = a0
                let tpf = grid.1 * grid.2
                for i in 0 ..< sigmas.count - 1 {
                    try check()
                    let t0 = Date()
                    let sigma = sigmas[i], next = sigmas[i + 1]
                    let vm = LTXModality(latent: v.latent, sigma: sigma, timesteps: cv.timesteps(sigma: sigma), context: ctxV,
                                      mids: cv.mids, keyframeTokens: tpf, ropeKey: cv.cacheKey)
                    let am = LTXModality(latent: a.latent, sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ctxA,
                                      mids: audioMids, ropeKey: "a-\(na)")
                    let (dv, da) = dit().denoised(video: vm, audio: am)
                    let nv = next == 0 ? MLXArray(0) : noise(v.latent.shape, noiseBase &+ UInt64(i) &* 2)
                    let na_ = next == 0 ? MLXArray(0) : noise(a.latent.shape, noiseBase &+ UInt64(i) &* 2 &+ 1)
                    v.latent = LTXSampler.eulerAncestralStep(sample: v.latent, denoised: dv, sigma: sigma, sigmaNext: next, noise: nv, conditioning: v)
                    a.latent = LTXSampler.eulerAncestralStep(sample: a.latent, denoised: da, sigma: sigma, sigmaNext: next, noise: na_)
                    eval(v.latent, a.latent)
                    if hooks.wantsPreview, let rgb = PreviewMap.rgb(x0: dv, baseTokens: cv.baseTokens, grid: grid) {
                        hooks.preview(clip, stepOffset + i + 1, totalSteps, rgb.bytes, rgb.width, rgb.height)
                    }
                    let dt = Date().timeIntervalSince(t0)
                    hooks.step(clip, stageName, i + 1, sigmas.count - 1, dt)
                    log("  \(name) step \(i + 1)/\(sigmas.count - 1) sigma \(sigma): \(String(format: "%.1f", dt)) s")
                }
                // `clear_conditioning`: appended keyframe tokens are dropped
                return (v.latent[0..., 0 ..< cv.baseTokens], a)
            }

            // ---- stage 1 (half resolution, 8 steps)
            hooks.stage(clip, "denoise")
            let (s1v, s1a): (MLXArray, LatentState) = try stage("clip \(clip) stage 1: 8 steps at \(req.width / 2)x\(req.height / 2) (\(fl * h1 * w1) video tokens)", log) {
                let cv = ImageConditioning.build(
                    grid: (fl, h1, w1), fps: Float(req.fps), images: images1, initial: nil, dtype: .bfloat16, noiseScale: 1.0,
                    noise: { noise($0, 1) })
                let a = LatentState(latent: noise([1, na, 128], 2))
                return try denoise("stage1", stageName: "denoise", stepOffset: 0, sigmas: DistilledSchedule.stage1, video: cv, audio: a,
                                   grid: (fl, h1, w1), noiseBase: UInt64(DistilledSchedule.stage1NoiseSeedOffset))
            }

            // ---- x2 latent upscale
            hooks.stage(clip, "upscale")
            let upscaled: MLXArray = try stage("latent spatial upscaler x2", log) {
                do {
                    let m = try resident("upscaler", \.upsampler) {
                        let up = try LTXWeights.load(url: source.spatialUpscaler)
                        let vae = try LTXWeights.load(url: source.videoVAE, keep: { $0.hasPrefix("per_channel_statistics.") })
                        return try LatentUpsampler(upsamplerStore: up, vaeStore: vae)
                    }
                    let lat = LTXLatents.unpatchifyVideo(s1v, frames: fl, height: h1, width: w1)
                    let out = m(lat)
                    eval(out)
                    return LTXLatents.patchifyVideo(out)
                }
            }
            try check()

            // ---- stage 2 (full resolution, 3 steps)
            hooks.stage(clip, "refine")
            let (s2v, s2a): (MLXArray, LatentState) = try stage("clip \(clip) stage 2: 3 steps at \(req.width)x\(req.height) (\(fl * h2 * w2) video tokens)", log) {
                let sc = DistilledSchedule.stage2[0]
                let cv = ImageConditioning.build(
                    grid: (fl, h2, w2), fps: Float(req.fps), images: images2, initial: upscaled.asType(.bfloat16), dtype: .bfloat16, noiseScale: sc,
                    noise: { noise($0, 3) })
                let a = LTXSampler.addNoise(s1a, noise: noise([1, na, 128], 4), scale: sc)
                eval(cv.state.latent, a.latent)
                return try denoise("stage2", stageName: "refine", stepOffset: DistilledSchedule.stage1.count - 1, sigmas: DistilledSchedule.stage2,
                                   video: cv, audio: a, grid: (fl, h2, w2), noiseBase: UInt64(DistilledSchedule.stage2NoiseSeedOffset))
            }
            if clip == seeds.count - 1 {
                ditHolder = nil  // (a no-op while resident: the slot still holds it)  // DiT weights released before the last clip's VAE decode
                Memory.clearCache()
            }
            try check()

            // ---- decode
            let finalVideo = LTXLatents.unpatchifyVideo(s2v, frames: fl, height: h2, width: w2)
            let finalAudio = LTXLatents.unpatchifyAudio(s2a.latent)
            eval(finalVideo, finalAudio)
            log("  final video latent \(Self.stats(finalVideo)) | audio latent \(Self.stats(finalAudio))")
            Memory.clearCache()
            var audio: MLXArray?
            if req.audio {
                hooks.stage(clip, "audio")
                audio = try stage("audio decode (VAE + vocoder, fp32)", log) {
                    do {
                        let dec = try resident("audio_vae", \.audioDecoder) { try AudioVAEDecoder(store: try LTXWeights.load(url: source.audioVAE, prefix: "audio_vae.")) }
                        let voc = try resident("audio_vae", \.vocoder, events: false) { try Vocoder(store: try LTXWeights.load(url: source.audioVAE, prefix: "vocoder.")) }
                        let mel = dec(finalAudio.asType(.float32))
                        let w = voc(mel)
                        eval(w)
                        return w
                    }
                }
            }
            try check()
            hooks.stage(clip, "decode")
            var rgb = [UInt8]()
            rgb.reserveCapacity(req.frames * req.height * req.width * 3)
            var count = 0
            var decodePeak = 0
            let decodeT0 = Date()
            try stage("video decode (\(decoderKind.rawValue) VAE, bf16\(decoderKind == .conv ? ", temporal chunks" : ", tiled under a memory budget"))", log) {
                var cancelled = false
                func append(_ part: MLXArray) {
                    let u8 = round(part * 255).asType(.uint8)
                    eval(u8)
                    u8.asArray(UInt8.self).withUnsafeBufferPointer { rgb.append(contentsOf: $0) }
                    count += part.dim(0)
                }
                keep?.prepareVideoDecoder(decoderKind)
                switch decoderKind {
                case .conv:
                    let dec = try resident("vae", \.videoDecoder) { try VideoDecoder(vaeStore: try LTXWeights.load(url: decoderFile)) }
                    dec.decodeChunked(finalVideo.asType(.bfloat16), chunk: Self.decodeChunk(latentFrames: fl, tokensPerFrame: h2 * w2), context: 3) { part in
                        if cancelled || hooks.isCancelled() { cancelled = true; return }
                        append(part)
                    }
                case .diffusion:
                    let dec = try resident("vae", \.diffusionDecoder) { try DiffusionVideoDecoder(url: decoderFile, computeDtype: .bfloat16) }
                    let latent = finalVideo.asType(.bfloat16)
                    let budget = Self.diffusionDecodeBudget(physicalMemory: ProcessInfo.processInfo.physicalMemory, activeBytes: Memory.activeMemory)
                    log("[decode] DiffVAE budget \(Self.gb(budget)) (machine \(Self.gb(Int(ProcessInfo.processInfo.physicalMemory))), MLX resident \(Self.gb(Memory.activeMemory))): \(dec.planTiling(latentShape: latent.shape, budgetBytes: budget))")
                    // One whole-clip pixel noise volume (bf16) from the job seed through the engine RNG, NOT torch-identical (a different
                    // generator); each tile takes its slice, so the seed gives the same noise whatever the tiling.
                    let noise = MLXRandom.normal(dec.noiseShape(forLatentShape: latent.shape), dtype: .bfloat16, key: MLXRandom.key(seed &* 1_000_003 &+ Self.decoderNoiseTag))
                    let finished = dec.decodeTiled(latent, noise: noise, budgetBytes: budget, isCancelled: { cancelled || hooks.isCancelled() }) { part in
                        if cancelled { return }
                        append(part)
                    }
                    if !finished || hooks.isCancelled() { cancelled = true }
                }
                if cancelled { throw QISCancelled() }
                decodePeak = Memory.peakMemory
            }
            let decodeSeconds = Date().timeIntervalSince(decodeT0)
            log("[clip \(clip)] seed \(seed): \(String(format: "%.1f", Date().timeIntervalSince(clipT0))) s")
            try onClip(clip, seed, LTXGenerationResult(frames: rgb, frameCount: count, width: req.width, height: req.height, audio: audio, audioRate: 48000,
                                                                  decoder: decoderKind, decoderFile: decoderFile, decodeSeconds: decodeSeconds, decodePeakBytes: decodePeak))
        }
    }
}
