import Foundation
import MLX

/// Timing and peak-memory telemetry from a Fibo 2.0 generation run.
public struct Fibo2GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// End-to-end Bria Fibo 2.0 (Dev + Edit Turbo) text-to-image and reference-editing pipeline.
///
/// Shares Qwen3-VL-4B text encoder, tokenizer, and `Flux2VAE` across both variants; only the 8B
/// transformer swaps when `variant` changes. Releases the text encoder (`Memory.clearCache()`)
/// immediately after prompt encoding, before denoising, and clears transient denoise buffers
/// before VAE decode.
public final class Fibo2Pipeline {
    private enum Source {
        case original(Fibo2ModelPaths, quantizeBits: Int?)
        case converted(QISStoreModel)
    }

    private let source: Source
    private var conditioner: Fibo2Conditioner?
    private var transformer: Fibo2Transformer?
    private var loadedVariant: Fibo2Variant?
    private var vae: Flux2VAE?

    public init(
        paths: Fibo2ModelPaths,
        quantizeBits: Int? = nil,
        conditioner: Fibo2Conditioner? = nil,
        transformer: Fibo2Transformer? = nil,
        loadedVariant: Fibo2Variant? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .original(paths, quantizeBits: quantizeBits)
        self.conditioner = conditioner
        self.transformer = transformer
        self.loadedVariant = loadedVariant
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        conditioner: Fibo2Conditioner? = nil,
        transformer: Fibo2Transformer? = nil,
        loadedVariant: Fibo2Variant? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .converted(converted)
        self.conditioner = conditioner
        self.transformer = transformer
        self.loadedVariant = loadedVariant
        self.vae = vae
    }

    @discardableResult
    public func generate(
        variant: Fibo2Variant,
        prompt: String,
        negativePrompt: String? = nil,
        width: Int = Fibo2Constants.defaultWidth,
        height: Int = Fibo2Constants.defaultHeight,
        steps: Int? = nil,
        guidance: Float? = nil,
        seeds: [UInt64],
        references: [URL] = [],
        useStripDecode: Bool = true,
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> Fibo2GenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        let resolvedSteps = steps ?? variant.defaultSteps
        let resolvedGuidance = variant.supportsGuidance ? (guidance ?? variant.defaultGuidance) : 1.0
        try Fibo2LatentCreator.validateDimensions(width: width, height: height)

        guard !seeds.isEmpty else {
            return Fibo2GenerationMetrics(
                loadSeconds: 0,
                encodeSeconds: 0,
                stepSeconds: [],
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory
            )
        }

        // Prepare reference images (if any) once across all seeds.
        let preparedRefs: Fibo2PreparedReferences?
        if !references.isEmpty {
            preparedRefs = try Fibo2ReferenceImages.prepare(urls: references, width: width, height: height)
        } else {
            preparedRefs = nil
        }

        // 1. Load text conditioner, encode prompt (+ negative when CFG > 1.0), then release text encoder.
        if shouldCancel?() == true { throw QISCancelled() }
        let promptEmbeds: MLXArray
        let negativeEmbeds: MLXArray?
        let encodeSeconds: Double
        do {
            defer {
                conditioner = nil
                Memory.clearCache()
            }
            let activeConditioner: Fibo2Conditioner
            if let existing = conditioner {
                activeConditioner = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let teStart = CFAbsoluteTimeGetCurrent()
                let loaded: Fibo2Conditioner
                switch source {
                case .original(let paths, _):
                    loaded = try Fibo2Conditioner(paths: paths)
                case .converted(let model):
                    loaded = try Fibo2Conditioner(converted: model)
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
                guidance: resolvedGuidance,
                referenceVisionImages: preparedRefs?.visionImages
            )
            eval(encoded.promptEmbeds)
            if let neg = encoded.negativeEmbeds {
                eval(neg)
            }
            promptEmbeds = encoded.promptEmbeds
            negativeEmbeds = encoded.negativeEmbeds
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
        }

        // 2. Ensure VAE is loaded (needed before denoise when encoding reference context latents, and for decode).
        if shouldCancel?() == true { throw QISCancelled() }
        let activeVAE: Flux2VAE
        if let existing = vae {
            activeVAE = existing
        } else {
            onEvent?(.loading(component: .vae))
            let vaeStart = CFAbsoluteTimeGetCurrent()
            let loaded: Flux2VAE
            switch source {
            case .original(let paths, _):
                loaded = try Flux2VAE(safetensors: paths.vaeFile)
            case .converted(let model):
                loaded = try Flux2VAE(safetensors: try model.safetensorsURLs(for: .vae)[0])
            }
            let dt = CFAbsoluteTimeGetCurrent() - vaeStart
            loadSeconds += dt
            vae = loaded
            activeVAE = loaded
            onEvent?(.loaded(component: .vae, seconds: dt))
        }
        activeVAE.useStripDecode = useStripDecode

        var contextLatents: [MLXArray] = []
        if let refs = preparedRefs {
            contextLatents.reserveCapacity(refs.vaeImages.count)
            for img in refs.vaeImages {
                let ctx = Fibo2LatentCreator.encodeImage(vae: activeVAE, image: img)
                eval(ctx)
                contextLatents.append(ctx)
            }
        }

        // 3. Ensure requested variant's transformer is loaded (swap if switching Dev <-> Turbo).
        if shouldCancel?() == true { throw QISCancelled() }
        let activeTransformer: Fibo2Transformer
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
            let loaded: Fibo2Transformer
            switch source {
            case .original(let paths, let bits):
                let dir = paths.transformerDir(for: variant)
                if let bits {
                    loaded = try Fibo2Transformer(directory: dir, quantizeBits: bits)
                } else {
                    loaded = try Fibo2Transformer(directory: dir)
                }
            case .converted(let model):
                // Store layout (D11): one `transformer/` component per model (`fibo-2-dev`, `fibo-2-edit-turbo`); the job's
                // variant only selects the sampler settings, not the component.
                let shards = try model.safetensorsURLs(for: .transformer)
                loaded = try Fibo2Transformer(
                    prequantizedShards: shards,
                    bits: try model.bits(for: .transformer),
                    groupSize: try model.groupSize(for: .transformer)
                )
            }
            let dt = CFAbsoluteTimeGetCurrent() - trStart
            loadSeconds += dt
            transformer = loaded
            loadedVariant = variant
            activeTransformer = loaded
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        let sigmas = Fibo2Scheduler.sigmas(steps: resolvedSteps, width: width, height: height)
        eval(sigmas)

        // 4. Denoise + decode for each seed.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let imageStart = CFAbsoluteTimeGetCurrent()

            var latents = Fibo2LatentCreator.createNoise(seed: seed, width: width, height: height)
            eval(latents)

            onEvent?(.stage(.denoise))
            for t in 0 ..< resolvedSteps {
                if shouldCancel?() == true { throw QISCancelled() }
                let stepStart = CFAbsoluteTimeGetCurrent()
                let sigma = sigmas[t ..< (t + 1)]

                let vCond = activeTransformer(
                    latents: latents,
                    sigma: sigma,
                    encoderHiddenStates: promptEmbeds,
                    contextLatents: contextLatents
                ).asType(.float32)

                let velocity: MLXArray
                if let negEmbeds = negativeEmbeds {
                    let vUncond = activeTransformer(
                        latents: latents,
                        sigma: sigma,
                        encoderHiddenStates: negEmbeds,
                        contextLatents: contextLatents
                    ).asType(.float32)
                    velocity = vUncond + resolvedGuidance * (vCond - vUncond)
                } else {
                    velocity = vCond
                }

                let nextLatents = Fibo2Scheduler.step(
                    velocity: velocity,
                    timestep: t,
                    latents: latents,
                    sigmas: sigmas
                )
                if let onPreview {
                    let x0 = Fibo2Scheduler.predictedCleanLatent(latents: latents, velocity: velocity, sigma: sigma)
                    eval(nextLatents, x0)
                    onPreview(imageIndex, t + 1, resolvedSteps, x0)
                } else {
                    eval(nextLatents)
                }
                latents = nextLatents

                let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                stepSeconds.append(stepDt)
                progress?(t + 1, resolvedSteps, latents)
                onEvent?(.step(image: imageIndex, step: t + 1, steps: resolvedSteps, seconds: stepDt))
            }

            if shouldCancel?() == true { throw QISCancelled() }
            Memory.clearCache()

            onEvent?(.stage(.decode))
            let decStart = CFAbsoluteTimeGetCurrent()
            let decoded = Fibo2LatentCreator.decode(vae: activeVAE, latents: latents)
            eval(decoded)
            let decDt = CFAbsoluteTimeGetCurrent() - decStart
            totalDecodeSeconds += decDt

            let imageDt = CFAbsoluteTimeGetCurrent() - imageStart
            try onImage(imageIndex, seed, decoded, imageDt)
        }

        let totalDt = CFAbsoluteTimeGetCurrent() - totalStart
        return Fibo2GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalDt,
            peakMemoryBytes: Memory.peakMemory
        )
    }

    public func unloadAll() {
        conditioner = nil
        transformer = nil
        loadedVariant = nil
        vae = nil
        Memory.clearCache()
    }
}
