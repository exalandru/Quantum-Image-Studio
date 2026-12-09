import Foundation
import MLX

/// Filesystem locations for a local Ideogram 4 FP8 HuggingFace snapshot.
public struct Ideogram4ModelPaths: Sendable {
    public let conditionalTransformerURL: URL
    public let unconditionalTransformerURL: URL
    public let textEncoderURL: URL
    public let tokenizerDirectory: URL
    public let vaeURL: URL

    public init(snapshotRoot: URL) {
        self.conditionalTransformerURL = snapshotRoot.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        self.unconditionalTransformerURL = snapshotRoot.appendingPathComponent("unconditional_transformer/diffusion_pytorch_model.safetensors")
        self.textEncoderURL = snapshotRoot.appendingPathComponent("text_encoder/model.safetensors")
        self.tokenizerDirectory = snapshotRoot.appendingPathComponent("tokenizer", isDirectory: true)
        self.vaeURL = snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}

/// Timing and peak-memory telemetry from an Ideogram 4 generation run.
public struct Ideogram4GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// End-to-end Ideogram 4 (FP8) text-to-image pipeline matching
/// `mflux/models/ideogram4/variants/txt2img/ideogram4.py`.
///
/// Memory lifecycle: loads the FP8 Qwen3 prompt encoder, conditional/unconditional transformers,
/// and FLUX.2 VAE lazily on first use and keeps them resident across requests.
public final class Ideogram4Pipeline {
    private enum Source {
        case original(Ideogram4ModelPaths)
        case converted(QISStoreModel)
    }

    private let source: Source
    private var promptEncoder: Ideogram4PromptEncoder?
    private var conditionalTransformer: Ideogram4Transformer?
    private var unconditionalTransformer: Ideogram4Transformer?
    private var vae: Flux2VAE?

    public init(
        paths: Ideogram4ModelPaths,
        promptEncoder: Ideogram4PromptEncoder? = nil,
        conditionalTransformer: Ideogram4Transformer? = nil,
        unconditionalTransformer: Ideogram4Transformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .original(paths)
        self.promptEncoder = promptEncoder
        self.conditionalTransformer = conditionalTransformer
        self.unconditionalTransformer = unconditionalTransformer
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        promptEncoder: Ideogram4PromptEncoder? = nil,
        conditionalTransformer: Ideogram4Transformer? = nil,
        unconditionalTransformer: Ideogram4Transformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .converted(converted)
        self.promptEncoder = promptEncoder
        self.conditionalTransformer = conditionalTransformer
        self.unconditionalTransformer = unconditionalTransformer
        self.vae = vae
    }

    /// Encodes `prompt` once and runs denoise + decode for each seed in `seeds`, invoking `onImage`
    /// as soon as each decoded image `(1, 3, H, W)` in `[-1, 1]` is ready.
    /// `progress` is invoked after each denoise step with `(imageIndex, stepIndex, currentLatents)`.
    @discardableResult
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        preset: String? = nil,
        numInferenceSteps: Int? = nil,
        guidance: Float? = nil,
        seeds: [UInt64],
        strictCaptionValidation: Bool = false,
        warnOnCaptionIssues: Bool = true,
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> Ideogram4GenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        let resolvedPrompt = try Ideogram4Caption.resolvePrompt(
            prompt,
            strictCaptionValidation: strictCaptionValidation,
            warnOnCaptionIssues: warnOnCaptionIssues
        )
        try Ideogram4LatentCreator.validateDimensions(width: width, height: height)

        let sampler = try Ideogram4SamplerPreset.named(preset)
        let numSteps: Int
        let guidanceValues: [Float]
        if let explicitSteps = numInferenceSteps {
            guard explicitSteps >= 1 else {
                throw Ideogram4SchedulerError.invalidNumSteps(explicitSteps)
            }
            numSteps = explicitSteps
            guidanceValues = Array(repeating: guidance ?? 7.0, count: numSteps)
        } else {
            numSteps = sampler.numSteps
            guidanceValues = sampler.guidanceSchedule
        }

        guard !seeds.isEmpty else {
            return Ideogram4GenerationMetrics(
                loadSeconds: 0,
                encodeSeconds: 0,
                stepSeconds: [],
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory
            )
        }

        // 1. Load FP8 Qwen3 prompt encoder, tokenize and encode once, then release and clear cache before denoising.
        if shouldCancel?() == true { throw QISCancelled() }
        let inputs: Ideogram4PromptInputs
        let llmFeatures: MLXArray
        let encodeSeconds: Double
        do {
            defer {
                promptEncoder = nil
                Memory.clearCache()
            }
            let activePromptEncoder: Ideogram4PromptEncoder
            if let existing = promptEncoder {
                activePromptEncoder = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let teLoadStart = CFAbsoluteTimeGetCurrent()
                let loaded: Ideogram4PromptEncoder
                switch source {
                case .original(let paths):
                    loaded = try Ideogram4PromptEncoder(
                        tokenizerDirectory: paths.tokenizerDirectory,
                        textEncoderSafetensors: paths.textEncoderURL
                    )
                case .converted(let model):
                    loaded = try Ideogram4PromptEncoder(
                        tokenizer: try model.tokenizer(),
                        prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
                        bits: try model.bits(for: .textEncoder),
                        groupSize: try model.groupSize(for: .textEncoder)
                    )
                }
                let dt = CFAbsoluteTimeGetCurrent() - teLoadStart
                loadSeconds += dt
                activePromptEncoder = loaded
                onEvent?(.loaded(component: .textEncoder, seconds: dt))
            }

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.encode))
            let encStart = CFAbsoluteTimeGetCurrent()
            let builtInputs = try activePromptEncoder.buildInputs(prompts: [resolvedPrompt], height: height, width: width)
            let features = activePromptEncoder.encodePrompt(inputs: builtInputs)
            eval(features)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
            inputs = builtInputs
            llmFeatures = features
        }

        // 2. Ensure conditional and unconditional transformers are loaded.
        if shouldCancel?() == true { throw QISCancelled() }
        let needsTransformerLoad = conditionalTransformer == nil || unconditionalTransformer == nil
        let trLoadStart = CFAbsoluteTimeGetCurrent()
        if needsTransformerLoad {
            onEvent?(.loading(component: .transformer))
        }

        let condTr: Ideogram4Transformer
        if let existing = conditionalTransformer {
            condTr = existing
        } else {
            let loaded: Ideogram4Transformer
            switch source {
            case .original(let paths):
                loaded = try Ideogram4Transformer(safetensors: paths.conditionalTransformerURL)
            case .converted(let model):
                loaded = try Ideogram4Transformer(
                    prequantizedShards: try model.safetensorsURLs(for: .transformer),
                    bits: try model.bits(for: .transformer),
                    groupSize: try model.groupSize(for: .transformer)
                )
            }
            conditionalTransformer = loaded
            condTr = loaded
        }

        if shouldCancel?() == true { throw QISCancelled() }
        let uncondTr: Ideogram4Transformer
        if let existing = unconditionalTransformer {
            uncondTr = existing
        } else {
            let loaded: Ideogram4Transformer
            switch source {
            case .original(let paths):
                loaded = try Ideogram4Transformer(safetensors: paths.unconditionalTransformerURL)
            case .converted(let model):
                loaded = try Ideogram4Transformer(
                    prequantizedShards: try model.safetensorsURLs(for: .unconditionalTransformer),
                    bits: try model.bits(for: .unconditionalTransformer),
                    groupSize: try model.groupSize(for: .unconditionalTransformer)
                )
            }
            unconditionalTransformer = loaded
            uncondTr = loaded
        }

        if needsTransformerLoad {
            let dt = CFAbsoluteTimeGetCurrent() - trLoadStart
            loadSeconds += dt
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        let textZPadding = MLXArray.zeros([1, inputs.maxTextTokens, condTr.config.inChannels], dtype: .float32)
        let negativeInputs = Ideogram4PromptEncoder.negativeInputs(inputs: inputs, llmFeatures: llmFeatures)
        let (tValues, sValues) = try Ideogram4Scheduler.makeTimesteps(
            numSteps: numSteps,
            height: height,
            width: width,
            mu: sampler.mu,
            std: sampler.std
        )
        stepSeconds.reserveCapacity(numSteps * seeds.count)

        // 3. Denoise + decode per seed, invoking `onImage` as soon as each image is decoded.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let denoiseStart = CFAbsoluteTimeGetCurrent()
            onEvent?(.stage(.denoise))
            var z = Ideogram4LatentCreator.createNoise(
                seed: seed,
                height: height,
                width: width,
                latentDim: condTr.config.inChannels
            )
            eval(z)

            for stepIndex in 0 ..< numSteps {
                if shouldCancel?() == true { throw QISCancelled() }
                let stepStart = CFAbsoluteTimeGetCurrent()
                let scheduleIndex = numSteps - 1 - stepIndex
                let tVal = tValues[scheduleIndex]
                let sVal = sValues[scheduleIndex]
                let gVal = guidanceValues[scheduleIndex]

                let prevZ = z
                let (nextZ, velocity) = Self.denoiseStepWithVelocity(
                    z: prevZ,
                    tValue: tVal,
                    sValue: sVal,
                    guidanceValue: gVal,
                    textZPadding: textZPadding,
                    llmFeatures: llmFeatures,
                    inputs: inputs,
                    negativeInputs: negativeInputs,
                    conditionalTransformer: condTr,
                    unconditionalTransformer: uncondTr
                )
                z = nextZ
                eval(z)
                let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                stepSeconds.append(stepDt)
                onEvent?(.step(image: imageIndex, step: stepIndex + 1, steps: numSteps, seconds: stepDt))
                if let onPreview {
                    let x0 = prevZ - velocity * tVal
                    let unpackedX0 = Ideogram4LatentCreator.unpackLatents(x0, height: height, width: width)
                    onPreview(imageIndex, stepIndex + 1, numSteps, unpackedX0)
                }
                progress?(imageIndex, stepIndex, z)
            }
            let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart

            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE: Flux2VAE
            if let existing = vae {
                activeVAE = existing
            } else {
                onEvent?(.loading(component: .vae))
                let t0 = CFAbsoluteTimeGetCurrent()
                let vaeURL: URL
                switch source {
                case .original(let paths):
                    vaeURL = paths.vaeURL
                case .converted(let model):
                    vaeURL = try model.safetensorsURLs(for: .vae)[0]
                }
                let loaded = try Flux2VAE(safetensors: vaeURL)
                let dt = CFAbsoluteTimeGetCurrent() - t0
                loadSeconds += dt
                vae = loaded
                activeVAE = loaded
                onEvent?(.loaded(component: .vae, seconds: dt))
            }

            if shouldCancel?() == true { throw QISCancelled() }
            Memory.clearCache()
            onEvent?(.stage(.decode))
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let unpacked = Ideogram4LatentCreator.unpackLatents(z, height: height, width: width)
            let decoded = activeVAE.decode(unpacked)
            eval(decoded)
            let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
            totalDecodeSeconds += decodeSeconds

            try onImage(imageIndex, seed, decoded, denoiseSeconds + decodeSeconds)
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return Ideogram4GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }

    /// Single denoise step matching `Ideogram4._denoise_step` in mflux.
    public static func denoiseStep(
        z: MLXArray,
        tValue: Float,
        sValue: Float,
        guidanceValue: Float,
        textZPadding: MLXArray,
        llmFeatures: MLXArray,
        inputs: Ideogram4PromptInputs,
        negativeInputs: Ideogram4NegativeInputs,
        conditionalTransformer: Ideogram4Transformer,
        unconditionalTransformer: Ideogram4Transformer
    ) -> MLXArray {
        denoiseStepWithVelocity(
            z: z,
            tValue: tValue,
            sValue: sValue,
            guidanceValue: guidanceValue,
            textZPadding: textZPadding,
            llmFeatures: llmFeatures,
            inputs: inputs,
            negativeInputs: negativeInputs,
            conditionalTransformer: conditionalTransformer,
            unconditionalTransformer: unconditionalTransformer
        ).nextZ
    }

    private static func denoiseStepWithVelocity(
        z: MLXArray,
        tValue: Float,
        sValue: Float,
        guidanceValue: Float,
        textZPadding: MLXArray,
        llmFeatures: MLXArray,
        inputs: Ideogram4PromptInputs,
        negativeInputs: Ideogram4NegativeInputs,
        conditionalTransformer: Ideogram4Transformer,
        unconditionalTransformer: Ideogram4Transformer
    ) -> (nextZ: MLXArray, velocity: MLXArray) {
        let t = MLXArray([tValue], [1])
        let posZ = concatenated([textZPadding, z], axis: 1)
        let posOut = conditionalTransformer(
            llmFeatures: llmFeatures,
            x: posZ,
            t: t,
            positionIds: inputs.positionIds,
            segmentIds: inputs.segmentIds,
            indicator: inputs.indicator
        )
        let posV = posOut[0..., inputs.maxTextTokens..., 0...]

        if abs(guidanceValue - 1.0) < 1e-6 {
            return (z + posV * (sValue - tValue), posV)
        }
        let negV = unconditionalTransformer(
            llmFeatures: negativeInputs.llmFeatures,
            x: z,
            t: t,
            positionIds: negativeInputs.positionIds,
            segmentIds: negativeInputs.segmentIds,
            indicator: negativeInputs.indicator
        )
        let v = guidanceValue * posV + (Float(1.0) - guidanceValue) * negV
        return (z + v * (sValue - tValue), v)
    }
}
