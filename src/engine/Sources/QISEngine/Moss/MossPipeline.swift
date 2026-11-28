import Foundation
import MLX

/// Timing and peak-memory telemetry from a MOSS-Image generation run.
public struct MossGenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// End-to-end MOSS-Image-SFT text-to-image pipeline.
///
/// - 4.9B single-stream DiT (`MossTransformer`, 42 layers, negative CFG branch skips layer 22 by default)
/// - Qwen3.5-9B hybrid text encoder (`MossConditioner` / `Qwen35TextEncoder`, released before denoising)
/// - FLUX.2 VAE with the small decoder (`[96, 192, 384, 384]`)
/// - Trained 1000-step snapped flow-matching schedule (`steps` in `1...218`, default 50, guidance 3.0)
public final class MossPipeline {
    private enum Source {
        case original(MossModelPaths, quantizeBits: Int?)
        case converted(QISConvertedModel)
    }

    private let source: Source
    private var conditioner: MossConditioner?
    private var transformer: MossTransformer?
    private var vae: Flux2VAE?

    public init(
        paths: MossModelPaths,
        quantizeBits: Int? = nil,
        conditioner: MossConditioner? = nil,
        transformer: MossTransformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .original(paths, quantizeBits: quantizeBits)
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    public init(
        converted: QISConvertedModel,
        conditioner: MossConditioner? = nil,
        transformer: MossTransformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .converted(converted)
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    /// Generates one image per seed, encoding positive (and negative when `guidance != 1.0`) prompts once,
    /// releasing the text encoder before denoising, and keeping transformer + VAE resident.
    @discardableResult
    public func generate(
        prompt: String,
        negativePrompt: String = "",
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = MossConstants.defaultSteps,
        guidance: Float = MossConstants.defaultGuidance,
        uncondSkipLayers: Set<Int> = MossConstants.defaultUncondSkipLayers,
        seeds: [UInt64],
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (
            _ index: Int,
            _ seed: UInt64,
            _ decoded: MLXArray,
            _ imageSeconds: Double
        ) throws -> Void
    ) throws -> MossGenerationMetrics {
        try MossLatentCreator.validateDimensions(width: width, height: height)
        let scheduler = try MossScheduler(numInferenceSteps: steps)
        let doCFG = guidance != 1.0

        Memory.peakMemory = 0
        let totalStart = Date()
        var loadSeconds = 0.0

        let checkCancel: () throws -> Void = {
            if shouldCancel?() == true {
                throw QISCancelled()
            }
        }

        // 1. Load text encoder, encode positive (and negative if CFG), then release text encoder.
        try checkCancel()
        let cond: MossConditioner
        if let existing = self.conditioner {
            cond = existing
        } else {
            onEvent?(.loading(component: .textEncoder))
            let t0 = Date()
            switch source {
            case .original(let paths, let quantizeBits):
                cond = try MossConditioner(
                    textEncoderDirectory: paths.textEncoderDirectory,
                    tokenizerDirectory: paths.tokenizerDirectory,
                    quantizeBits: quantizeBits
                )
            case .converted(let converted):
                let shards = try converted.safetensorsURLs(for: .textEncoder)
                cond = try MossConditioner(
                    tokenizerDirectory: converted.tokenizerDirectory,
                    prequantizedShards: shards,
                    bits: converted.bits,
                    groupSize: converted.groupSize
                )
            }
            let elapsed = Date().timeIntervalSince(t0)
            loadSeconds += elapsed
            onEvent?(.loaded(component: .textEncoder, seconds: elapsed))
        }

        try checkCancel()
        onEvent?(.stage(.encode))
        let encodeStart = Date()
        let posEmbeds = cond.encode(prompt: prompt)
        let negEmbeds: MLXArray? = doCFG ? cond.encode(prompt: negativePrompt) : nil
        eval(posEmbeds)
        if let negEmbeds { eval(negEmbeds) }
        let encodeSeconds = Date().timeIntervalSince(encodeStart)

        // Release text encoder before loading / running the transformer.
        self.conditioner = nil
        _ = cond
        Memory.clearCache()

        // 2. Load transformer (resident across requests).
        try checkCancel()
        let tr: MossTransformer
        if let existing = self.transformer {
            tr = existing
        } else {
            onEvent?(.loading(component: .transformer))
            let t0 = Date()
            switch source {
            case .original(let paths, let quantizeBits):
                tr = try MossTransformer(directory: paths.transformerDirectory, quantizeBits: quantizeBits)
            case .converted(let converted):
                let shards = try converted.safetensorsURLs(for: .transformer)
                tr = try MossTransformer(
                    prequantizedShards: shards,
                    bits: converted.bits,
                    groupSize: converted.groupSize
                )
            }
            let elapsed = Date().timeIntervalSince(t0)
            loadSeconds += elapsed
            self.transformer = tr
            onEvent?(.loaded(component: .transformer, seconds: elapsed))
        }

        // 3. Load FLUX.2 small-decoder VAE (resident across requests).
        try checkCancel()
        let vaeModel: Flux2VAE
        if let existing = self.vae {
            vaeModel = existing
        } else {
            onEvent?(.loading(component: .vae))
            let t0 = Date()
            let vaeURL: URL
            switch source {
            case .original(let paths, _):
                vaeURL = paths.vaeFile
            case .converted(let converted):
                let urls = try converted.safetensorsURLs(for: .vae)
                guard let first = urls.first else {
                    throw QISModelFormatError.missingComponent(QISComponentName.vae.rawValue, converted.directory)
                }
                vaeURL = first
            }
            vaeModel = try Flux2VAE(
                safetensors: vaeURL,
                decoderBlockOutChannels: MossConstants.vaeDecoderBlockOutChannels
            )
            let elapsed = Date().timeIntervalSince(t0)
            loadSeconds += elapsed
            self.vae = vaeModel
            onEvent?(.loaded(component: .vae, seconds: elapsed))
        }

        // 4. Denoise & decode each seed.
        var allStepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        for (imageIndex, seed) in seeds.enumerated() {
            try checkCancel()
            let imageStart = Date()
            onEvent?(.stage(.denoise))

            var latents = try MossLatentCreator.createNoise(seed: seed, width: width, height: height)
            eval(latents)

            for stepIndex in 0 ..< steps {
                try checkCancel()
                let stepStart = Date()
                let timestep = scheduler.timesteps[stepIndex]

                let condPred = tr(
                    hiddenStates: latents,
                    timestep: timestep,
                    encoderHiddenStates: posEmbeds
                ).asType(.float32)

                let noise: MLXArray
                if let negEmbeds {
                    let uncondPred = tr(
                        hiddenStates: latents,
                        timestep: timestep,
                        encoderHiddenStates: negEmbeds,
                        skipLayers: uncondSkipLayers
                    ).asType(.float32)
                    noise = uncondPred + guidance * (condPred - uncondPred)
                } else {
                    noise = condPred
                }

                let nextLatents = scheduler.step(noise: noise, stepIndex: stepIndex, latents: latents)
                eval(nextLatents)
                latents = nextLatents

                let stepElapsed = Date().timeIntervalSince(stepStart)
                allStepSeconds.append(stepElapsed)
                progress?(stepIndex, steps, latents)
                onEvent?(.step(image: imageIndex, step: stepIndex + 1, steps: steps, seconds: stepElapsed))

                if let onPreview {
                    let sigmaNext = scheduler.sigmas[stepIndex + 1]
                    let x0Packed = latents - sigmaNext * noise
                    let x0Unpacked = vaeModel.unpackPackedLatents(x0Packed.asType(.bfloat16))
                    eval(x0Unpacked)
                    onPreview(imageIndex, stepIndex + 1, steps, x0Unpacked)
                }
            }

            try checkCancel()
            Memory.clearCache()
            onEvent?(.stage(.decode))
            let decodeStart = Date()
            let decoded = vaeModel.decodePackedLatents(latents)
            eval(decoded)
            let decodeElapsed = Date().timeIntervalSince(decodeStart)
            totalDecodeSeconds += decodeElapsed

            let imageElapsed = Date().timeIntervalSince(imageStart)
            try onImage(imageIndex, seed, decoded, imageElapsed)
        }

        let totalSeconds = Date().timeIntervalSince(totalStart)
        return MossGenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: allStepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }
}
