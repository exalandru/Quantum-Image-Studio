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
/// Memory lifecycle: encodes the prompt with the FP8 Qwen3 text encoder, evaluates `llm_features`,
/// and releases the text encoder + clears the Metal cache before loading/running the transformers.
public final class Ideogram4Pipeline {
    private let paths: Ideogram4ModelPaths
    private var conditionalTransformer: Ideogram4Transformer?
    private var unconditionalTransformer: Ideogram4Transformer?
    private var vae: Flux2VAE?

    public init(
        paths: Ideogram4ModelPaths,
        conditionalTransformer: Ideogram4Transformer? = nil,
        unconditionalTransformer: Ideogram4Transformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.paths = paths
        self.conditionalTransformer = conditionalTransformer
        self.unconditionalTransformer = unconditionalTransformer
        self.vae = vae
    }

    /// Generates a decoded image `(1, 3, H, W)` in `[-1, 1]`.
    /// `progress` is invoked after each denoise step with `(stepIndex, currentLatents)`.
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        preset: String? = nil,
        numInferenceSteps: Int? = nil,
        guidance: Float? = nil,
        seed: UInt64 = 42,
        strictCaptionValidation: Bool = false,
        warnOnCaptionIssues: Bool = true,
        progress: ((Int, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        try generateWithMetrics(
            prompt: prompt,
            width: width,
            height: height,
            preset: preset,
            numInferenceSteps: numInferenceSteps,
            guidance: guidance,
            seed: seed,
            strictCaptionValidation: strictCaptionValidation,
            warnOnCaptionIssues: warnOnCaptionIssues,
            progress: progress
        ).decoded
    }

    /// Same as `generate(...)`, also returning timing and `Memory.peakMemory` metrics.
    public func generateWithMetrics(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        preset: String? = nil,
        numInferenceSteps: Int? = nil,
        guidance: Float? = nil,
        seed: UInt64 = 42,
        strictCaptionValidation: Bool = false,
        warnOnCaptionIssues: Bool = true,
        progress: ((Int, MLXArray) -> Void)? = nil
    ) throws -> (decoded: MLXArray, metrics: Ideogram4GenerationMetrics) {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0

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

        // 1. Tokenize and encode prompt, then release the FP8 Qwen3 text encoder before loading transformers.
        let inputs: Ideogram4PromptInputs
        let llmFeatures: MLXArray
        let encodeSeconds: Double
        do {
            let teLoadStart = CFAbsoluteTimeGetCurrent()
            let promptEncoder = try Ideogram4PromptEncoder(
                tokenizerDirectory: paths.tokenizerDirectory,
                textEncoderSafetensors: paths.textEncoderURL
            )
            loadSeconds += CFAbsoluteTimeGetCurrent() - teLoadStart

            let encStart = CFAbsoluteTimeGetCurrent()
            inputs = try promptEncoder.buildInputs(prompts: [resolvedPrompt], height: height, width: width)
            llmFeatures = promptEncoder.encodePrompt(inputs: inputs)
            eval(llmFeatures)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
        }
        Memory.clearCache()

        // 2. Ensure conditional and unconditional transformers are loaded.
        let condTr: Ideogram4Transformer
        if let existing = conditionalTransformer {
            condTr = existing
        } else {
            let t0 = CFAbsoluteTimeGetCurrent()
            let loaded = try Ideogram4Transformer(safetensors: paths.conditionalTransformerURL)
            loadSeconds += CFAbsoluteTimeGetCurrent() - t0
            conditionalTransformer = loaded
            condTr = loaded
        }

        let uncondTr: Ideogram4Transformer
        if let existing = unconditionalTransformer {
            uncondTr = existing
        } else {
            let t0 = CFAbsoluteTimeGetCurrent()
            let loaded = try Ideogram4Transformer(safetensors: paths.unconditionalTransformerURL)
            loadSeconds += CFAbsoluteTimeGetCurrent() - t0
            unconditionalTransformer = loaded
            uncondTr = loaded
        }

        // 3. Denoise loop.
        var z = Ideogram4LatentCreator.createNoise(
            seed: seed,
            height: height,
            width: width,
            latentDim: condTr.config.inChannels
        )
        let textZPadding = MLXArray.zeros([1, inputs.maxTextTokens, condTr.config.inChannels], dtype: .float32)
        let negativeInputs = Ideogram4PromptEncoder.negativeInputs(inputs: inputs, llmFeatures: llmFeatures)
        let (tValues, sValues) = try Ideogram4Scheduler.makeTimesteps(
            numSteps: numSteps,
            height: height,
            width: width,
            mu: sampler.mu,
            std: sampler.std
        )
        eval(z)

        var stepSeconds: [Double] = []
        stepSeconds.reserveCapacity(numSteps)

        for stepIndex in 0 ..< numSteps {
            let stepStart = CFAbsoluteTimeGetCurrent()
            let scheduleIndex = numSteps - 1 - stepIndex
            let tVal = tValues[scheduleIndex]
            let sVal = sValues[scheduleIndex]
            let gVal = guidanceValues[scheduleIndex]

            z = Self.denoiseStep(
                z: z,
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
            eval(z)
            stepSeconds.append(CFAbsoluteTimeGetCurrent() - stepStart)
            progress?(stepIndex, z)
        }

        // 4. Decode latents with FLUX.2 VAE.
        let activeVAE: Flux2VAE
        if let existing = vae {
            activeVAE = existing
        } else {
            let t0 = CFAbsoluteTimeGetCurrent()
            let loaded = try Flux2VAE(safetensors: paths.vaeURL)
            loadSeconds += CFAbsoluteTimeGetCurrent() - t0
            vae = loaded
            activeVAE = loaded
        }

        let decodeStart = CFAbsoluteTimeGetCurrent()
        let unpacked = Ideogram4LatentCreator.unpackLatents(z, height: height, width: width)
        let decoded = activeVAE.decode(unpacked)
        eval(decoded)
        let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        let metrics = Ideogram4GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: decodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
        return (decoded, metrics)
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
            return z + posV * (sValue - tValue)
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
        return z + v * (sValue - tValue)
    }
}
