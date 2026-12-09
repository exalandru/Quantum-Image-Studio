import Foundation
import MLX

/// Timing and peak-memory telemetry from an Ideogram 4.6 generation run.
public struct Ideogram46GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// End-to-end Ideogram 4.6 dev pipeline: text-to-image and reference-image editing, CFG-free, from prequantized store files.
///
/// Memory lifecycle (same as the other families): the text encoder is loaded for the encode and released before denoising; the
/// transformer and the VAE stay resident across requests.
// ref: pipeline_ideogram4_6.py:846-958 (`Ideogram4_6Pipeline.__call__`)
public final class Ideogram46Pipeline {
    private let model: QISStoreModel
    private var transformer: Ideogram46Transformer?
    private var vae: Flux2VAE?
    public let limits: Ideogram46Limits

    public init(
        converted: QISStoreModel,
        transformer: Ideogram46Transformer? = nil,
        vae: Flux2VAE? = nil,
        limits: Ideogram46Limits = .default
    ) {
        self.model = converted
        self.transformer = transformer
        self.vae = vae
        self.limits = limits
    }

    /// Encodes `prompt` (and the references) once and runs denoise + decode for each seed in `seeds`, invoking `onImage` with the final
    /// 8-bit image as soon as it is ready (after the optional resize to the first reference's size and snapback).
    ///
    /// `width` / `height` may both be nil when `references` is not empty: the output is then generated at the first reference's size
    /// snapped to the 32-pixel grid and resized back to the reference's exact size.
    @discardableResult
    public func generate(
        prompt: String,
        width: Int? = nil,
        height: Int? = nil,
        preset: String? = nil,
        references: [URL] = [],
        snapback: Bool = true,
        seeds: [UInt64],
        initialNoise: ((_ imageIndex: Int, _ seed: UInt64) -> MLXArray?)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ image: RGBImageU8, _ seconds: Double) throws -> Void
    ) throws -> Ideogram46GenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        // 0. Validate everything cheap before any weight is read: sizes first (the most common mistake), then the caption.
        let sampler = try Ideogram46SamplerPreset.named(preset)
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw Ideogram46Error.emptyPrompt }
        let refImages = try references.map { try Ideogram46ReferenceImages.load(from: $0) }
        let refSizes = refImages.map { (width: $0.width, height: $0.height) }
        let outSize = try Ideogram46Sizes.checkSizes(references: refSizes, width: width, height: height, limits: limits)
        let outputSize: (width: Int, height: Int)? = (width == nil && height == nil && !refImages.isEmpty) ? refSizes[0] : nil
        try Ideogram46Caption.validate(prompt)  // ref: :889 (`_verify_prompts`)
        let snappedRefs = try Ideogram46Sizes.checkReferenceSizes(refSizes, limits: limits).snapped
        let per = limits.referencePixelsPerToken
        let refGrids = snappedRefs.map { (h: $0.height / per, w: $0.width / per) }

        let promptEncoder = Ideogram46PromptEncoder(tokenizer: try model.tokenizer(), limits: limits)
        let tokenIds = try promptEncoder.tokenize(prompt, addGenerationPrompt: refImages.isEmpty)  // ref: :627
        let outPer = limits.outputPixelsPerToken
        let layout = Ideogram46Layout.make(
            numText: tokenIds.count,
            referenceGrids: refGrids,
            outputGridH: outSize.height / outPer,
            outputGridW: outSize.width / outPer
        )

        guard !seeds.isEmpty else {
            return Ideogram46GenerationMetrics(loadSeconds: 0, encodeSeconds: 0, stepSeconds: [], decodeSeconds: 0, totalSeconds: 0, peakMemoryBytes: Memory.peakMemory)
        }

        // 1. VAE (needed for the references now and for every decode later), then encode the references once.
        if shouldCancel?() == true { throw QISCancelled() }
        let activeVAE = try acquireVAE(onEvent: onEvent, loadSeconds: &loadSeconds)
        var refTokens: MLXArray? = nil
        if !refImages.isEmpty {
            onEvent?(.stage(.encode))
            var encoded: [Ideogram46Reference] = []
            for image in refImages {
                if shouldCancel?() == true { throw QISCancelled() }
                encoded.append(Ideogram46ReferenceImages.encode(image, vae: activeVAE, limits: limits))
            }
            precondition(zip(encoded, refGrids).allSatisfy { $0.grid == $1 }, "reference grid mismatch")
            refTokens = concatenated(encoded.map(\.tokens), axis: 0).expandedDimensions(axis: 0)  // (1, Nr, 512)
            eval(refTokens!)
            Memory.clearCache()
        }

        // 2. Text encoder: load, encode the text positions once, release before denoising.
        if shouldCancel?() == true { throw QISCancelled() }
        let llmFeatures: MLXArray
        let encodeSeconds: Double
        do {
            defer { Memory.clearCache() }
            onEvent?(.loading(component: .textEncoder))
            let teStart = CFAbsoluteTimeGetCurrent()
            let loaded = try Ideogram46PromptEncoder(
                tokenizer: try model.tokenizer(),
                prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
                bits: try model.bits(for: .textEncoder),
                groupSize: try model.groupSize(for: .textEncoder)
            )
            let dt = CFAbsoluteTimeGetCurrent() - teStart
            loadSeconds += dt
            onEvent?(.loaded(component: .textEncoder, seconds: dt))

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.encode))
            let encStart = CFAbsoluteTimeGetCurrent()
            let features = loaded.encodeText(tokenIds: tokenIds)
            eval(features)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
            llmFeatures = features
        }

        // 3. Transformer.
        if shouldCancel?() == true { throw QISCancelled() }
        let tr: Ideogram46Transformer
        if let existing = transformer {
            tr = existing
        } else {
            onEvent?(.loading(component: .transformer))
            let t0 = CFAbsoluteTimeGetCurrent()
            let loaded = try Ideogram46Transformer(
                prequantizedShards: try model.safetensorsURLs(for: .transformer),
                bits: try model.bits(for: .transformer),
                groupSize: try model.groupSize(for: .transformer)
            )
            transformer = loaded
            tr = loaded
            let dt = CFAbsoluteTimeGetCurrent() - t0
            loadSeconds += dt
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        let positionIds = MLXArray(layout.positionIds).reshaped(1, layout.seqLen, 3)
        let segmentIds = MLXArray(layout.segmentIds).reshaped(1, layout.seqLen)
        let indicator = MLXArray(layout.indicator).reshaped(1, layout.seqLen)
        let numSteps = sampler.numSteps
        // ref: :891-894, :930-931
        let (tValues, sValues) = try Ideogram46Scheduler.makeTimesteps(
            numSteps: numSteps, height: outSize.height, width: outSize.width,
            mu: sampler.mu, std: sampler.std, alpha: sampler.alpha
        )
        stepSeconds.reserveCapacity(numSteps * seeds.count)

        // 4. Denoise + decode per seed.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let denoiseStart = CFAbsoluteTimeGetCurrent()
            onEvent?(.stage(.denoise))
            // `initialNoise` lets a parity test feed the reference's `z0` (torch and MLX random streams differ).
            var z = initialNoise?(imageIndex, seed)
                ?? IdeogramLatentNorm.createNoise(seed: seed, height: outSize.height, width: outSize.width, latentDim: tr.config.inChannels)
            eval(z)

            for stepIndex in 0 ..< numSteps {  // ref: :929 (`for i in range(num_steps - 1, -1, -1)`)
                if shouldCancel?() == true { throw QISCancelled() }
                let stepStart = CFAbsoluteTimeGetCurrent()
                let scheduleIndex = numSteps - 1 - stepIndex
                let tVal = tValues[scheduleIndex]
                let sVal = sValues[scheduleIndex]
                let prevZ = z
                let t = MLXArray([tVal], [1])
                // The packed sequence has a single segment, so the block-diagonal mask of the reference is all "attend".
                let out = tr(
                    llmFeatures: llmFeatures,
                    x: prevZ,
                    refLatents: refTokens,
                    t: t,
                    positionIds: positionIds,
                    segmentIds: segmentIds,
                    indicator: indicator,
                    useSegmentMask: false
                )
                let v = out[0..., layout.imageStart..., 0...]  // ref: :944 (`out[:, cond_len:]`)
                let delta = Float(Double(sVal) - Double(tVal))  // ref: :945 (`delta = s_val - t_val`, Python floats)
                z = prevZ + v * delta  // ref: :946
                eval(z)
                let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                stepSeconds.append(stepDt)
                onEvent?(.step(image: imageIndex, step: stepIndex + 1, steps: numSteps, seconds: stepDt))
                if let onPreview {
                    let x0 = prevZ - v * tVal
                    onPreview(imageIndex, stepIndex + 1, numSteps, IdeogramLatentNorm.unpack(x0, gridH: layout.gridH, gridW: layout.gridW))
                }
            }
            let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart

            if shouldCancel?() == true { throw QISCancelled() }
            Memory.clearCache()
            onEvent?(.stage(.decode))
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let unpacked = IdeogramLatentNorm.unpack(z, gridH: layout.gridH, gridW: layout.gridW)
            let decoded = activeVAE.decode(unpacked)
            var image = Self.toUInt8Image(decoded)
            // ref: :947-957 (resize to the first reference's exact size, then snapback)
            if let outputSize, outputSize.width != outSize.width || outputSize.height != outSize.height {
                image = Ideogram46ReferenceImages.resizeBicubic(image, width: outputSize.width, height: outputSize.height)
            }
            if snapback, let first = refImages.first, image.width == first.width, image.height == first.height {
                image = Ideogram46Snapback.apply(output: image, reference: first)
            }
            let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
            totalDecodeSeconds += decodeSeconds

            try onImage(imageIndex, seed, image, denoiseSeconds + decodeSeconds)
        }

        return Ideogram46GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart,
            peakMemoryBytes: Memory.peakMemory
        )
    }

    private func acquireVAE(onEvent: ((QISPipelineEvent) -> Void)?, loadSeconds: inout Double) throws -> Flux2VAE {
        if let vae { return vae }
        onEvent?(.loading(component: .vae))
        let t0 = CFAbsoluteTimeGetCurrent()
        let loaded = try Flux2VAE(safetensors: try model.safetensorsURLs(for: .vae)[0])
        let dt = CFAbsoluteTimeGetCurrent() - t0
        loadSeconds += dt
        vae = loaded
        onEvent?(.loaded(component: .vae, seconds: dt))
        return loaded
    }

    /// `decoded.float().clamp(-1, 1)`, `((decoded + 1) * 127.5).round().to(uint8)`, `(N, 3, H, W) -> (H, W, 3)`.
    // ref: pipeline_ideogram4_6.py:975-978 (`_decode`)
    public static func toUInt8Image(_ decoded: MLXArray) -> RGBImageU8 {
        let chw = decoded[0].asType(.float32)
        let clamped = clip(chw, min: Float(-1.0), max: Float(1.0))
        let u8 = round((clamped + Float(1.0)) * Float(127.5)).asType(.uint8).transposed(1, 2, 0)
        eval(u8)
        return RGBImageU8(width: u8.dim(1), height: u8.dim(0), rgb: u8.asArray(UInt8.self))
    }
}
