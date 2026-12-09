import Foundation
import MLX

/// Timing and peak-memory telemetry from an Anima generation run.
public struct AnimaGenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// End-to-end Anima (Aesthetic v1.1 + Turbo v1.0) text-to-image pipeline.
///
/// Shares the Qwen3-0.6B text encoder, `llm_adapter` text conditioner, and `QwenImageVAE` across both
/// variants; only the 2B Cosmos DiT swaps when `variant` changes. Releases the text conditioner
/// (`Memory.clearCache()`) immediately after prompt encoding, before denoising, and clears transient
/// denoise buffers before VAE decode.
public final class AnimaPipeline {
    private enum Source {
        case original(AnimaModelPaths, quantizeBits: Int?)
        case converted(QISStoreModel)
    }

    private let source: Source
    private var conditioner: AnimaConditioner?
    private var transformer: AnimaTransformer?
    private var loadedVariant: AnimaVariant?
    private var vae: QwenImageVAE?

    public init(
        paths: AnimaModelPaths,
        quantizeBits: Int? = nil,
        conditioner: AnimaConditioner? = nil,
        transformer: AnimaTransformer? = nil,
        loadedVariant: AnimaVariant? = nil,
        vae: QwenImageVAE? = nil
    ) {
        self.source = .original(paths, quantizeBits: quantizeBits)
        self.conditioner = conditioner
        self.transformer = transformer
        self.loadedVariant = loadedVariant
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        conditioner: AnimaConditioner? = nil,
        transformer: AnimaTransformer? = nil,
        loadedVariant: AnimaVariant? = nil,
        vae: QwenImageVAE? = nil
    ) {
        self.source = .converted(converted)
        self.conditioner = conditioner
        self.transformer = transformer
        self.loadedVariant = loadedVariant
        self.vae = vae
    }

    /// Encodes `prompt` (and `negativePrompt` when `guidance > 1.0`) once and runs denoise + decode
    /// for each seed in `seeds`, invoking `onImage` with decoded RGB `(1, 3, 1, H, W)` in `[-1, 1]`.
    @discardableResult
    public func generate(
        variant: AnimaVariant,
        prompt: String,
        negativePrompt: String? = nil,
        width: Int = AnimaConstants.defaultWidth,
        height: Int = AnimaConstants.defaultHeight,
        steps: Int? = nil,
        guidance: Float? = nil,
        seeds: [UInt64],
        initImage: QISInitImage? = nil,
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> AnimaGenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        let resolvedSteps = steps ?? variant.defaultSteps
        let resolvedGuidance = guidance ?? variant.defaultGuidance
        try AnimaLatentCreator.validateDimensions(width: width, height: height)

        guard !seeds.isEmpty else {
            return AnimaGenerationMetrics(
                loadSeconds: 0,
                encodeSeconds: 0,
                stepSeconds: [],
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory
            )
        }

        // 1. Load text conditioner (Qwen3-0.6B + llm_adapter), encode prompt(s) once, then release.
        if shouldCancel?() == true { throw QISCancelled() }
        let embeds: MLXArray
        let negativeEmbeds: MLXArray?
        let encodeSeconds: Double
        do {
            defer {
                conditioner = nil
                Memory.clearCache()
            }
            let activeConditioner: AnimaConditioner
            if let existing = conditioner {
                activeConditioner = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let teStart = CFAbsoluteTimeGetCurrent()
                let loaded: AnimaConditioner
                switch source {
                case .original(let paths, _):
                    loaded = try AnimaConditioner(paths: paths, variant: variant)
                case .converted(let model):
                    loaded = try AnimaConditioner(converted: model)
                }
                let dt = CFAbsoluteTimeGetCurrent() - teStart
                loadSeconds += dt
                activeConditioner = loaded
                onEvent?(.loaded(component: .textEncoder, seconds: dt))
            }

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.encode))
            let encStart = CFAbsoluteTimeGetCurrent()
            let encoded = activeConditioner.encodePrompts(
                prompt: prompt,
                negativePrompt: negativePrompt,
                guidance: resolvedGuidance
            )
            eval(encoded.embeds)
            if let neg = encoded.negativeEmbeds {
                eval(neg)
            }
            embeds = encoded.embeds
            negativeEmbeds = encoded.negativeEmbeds
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
        }

        // 2. Ensure the requested variant's DiT is loaded (swap if switching Aesthetic <-> Turbo).
        if shouldCancel?() == true { throw QISCancelled() }
        let activeTransformer: AnimaTransformer
        if let existing = transformer, loadedVariant == variant {
            activeTransformer = existing
        } else {
            if transformer != nil {
                transformer = nil
                loadedVariant = nil
                Memory.clearCache()
            }
            onEvent?(.loading(component: .transformer))
            let trStart = CFAbsoluteTimeGetCurrent()
            let loaded: AnimaTransformer
            switch source {
            case .original(let paths, let quantizeBits):
                loaded = try AnimaTransformer(
                    checkpointSafetensors: paths.transformerURL(for: variant),
                    quantizeBits: quantizeBits
                )
            case .converted(let model):
                loaded = try AnimaTransformer(
                    prequantizedShards: try model.safetensorsURLs(for: variant.convertedComponent),
                    bits: try model.bits(for: variant.convertedComponent),
                    groupSize: try model.groupSize(for: variant.convertedComponent)
                )
            }
            let dt = CFAbsoluteTimeGetCurrent() - trStart
            loadSeconds += dt
            transformer = loaded
            loadedVariant = variant
            activeTransformer = loaded
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        func ensureVAE() throws -> QwenImageVAE {
            if let existing = vae {
                return existing
            }
            onEvent?(.loading(component: .vae))
            let vaeStart = CFAbsoluteTimeGetCurrent()
            let vaeURL: URL
            switch source {
            case .original(let paths, _):
                vaeURL = paths.vaeURL
            case .converted(let model):
                vaeURL = try model.safetensorsURLs(for: .vae)[0]
            }
            let loaded = try QwenImageVAE(safetensors: vaeURL)
            let dt = CFAbsoluteTimeGetCurrent() - vaeStart
            loadSeconds += dt
            vae = loaded
            onEvent?(.loaded(component: .vae, seconds: dt))
            return loaded
        }

        let startStep = initImage.map { QISImg2Img.startStepIndex(steps: resolvedSteps, strength: $0.strength) } ?? 0
        let actualSteps = max(0, resolvedSteps - startStep)

        // Encode init image once across all seeds when img2img is active (strength > 0).
        let cleanLatents: MLXArray?
        if let initImage, startStep > 0 {
            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE()
            let encoded = try QISImg2Img.encodeCleanLatents(
                vae: activeVAE,
                imageURL: initImage.imageURL,
                width: width,
                height: height
            )
            eval(encoded)
            Memory.clearCache()
            cleanLatents = encoded
        } else {
            cleanLatents = nil
        }

        let scheduler = AnimaFlowMatchScheduler(numInferenceSteps: resolvedSteps)
        stepSeconds.reserveCapacity(actualSteps * seeds.count)

        // 3. Denoise + decode per seed.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let denoiseStart = CFAbsoluteTimeGetCurrent()
            onEvent?(.stage(.denoise))

            var latents = AnimaLatentCreator.createNoise(seed: seed, height: height, width: width)
            if let cleanLatents {
                latents = QISImg2Img.addNoiseByInterpolation(
                    clean: cleanLatents,
                    noise: latents,
                    sigma: scheduler.sigmas[startStep]
                )
            }
            eval(latents)

            for i in startStep ..< resolvedSteps {
                if shouldCancel?() == true { throw QISCancelled() }
                let stepStart = CFAbsoluteTimeGetCurrent()
                let sigma = scheduler.sigmas[i]

                var noise = activeTransformer.predict(
                    latents: latents,
                    sigma: sigma,
                    encoderHiddenStates: embeds
                )
                if let negativeEmbeds {
                    let uncond = activeTransformer.predict(
                        latents: latents,
                        sigma: sigma,
                        encoderHiddenStates: negativeEmbeds
                    )
                    noise = uncond + resolvedGuidance * (noise - uncond)
                }

                let prevLatents = latents
                latents = scheduler.step(noise: noise, timestepIndex: i, latents: prevLatents)
                eval(latents)

                let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                stepSeconds.append(stepDt)
                let stepNumber = i - startStep + 1
                onEvent?(.step(image: imageIndex, step: stepNumber, steps: actualSteps, seconds: stepDt))
                if let onPreview {
                    let x0 = prevLatents - sigma * noise
                    onPreview(imageIndex, stepNumber, actualSteps, x0)
                }
                progress?(imageIndex, i, latents)
            }

            let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart
            Memory.clearCache()

            // 4. Ensure QwenImageVAE is loaded and decode.
            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE()

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.decode))
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let decoded = activeVAE.decode(latents)
            eval(decoded)
            let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
            totalDecodeSeconds += decodeSeconds

            try onImage(imageIndex, seed, decoded, denoiseSeconds + decodeSeconds)
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return AnimaGenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }
}
