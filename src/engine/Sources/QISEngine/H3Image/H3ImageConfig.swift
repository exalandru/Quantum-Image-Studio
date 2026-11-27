import Foundation

/// Constants shared across the MiniMax-H3-Image pipeline (matching diffusers `MiniMaxH3ImageModularPipeline`).
public enum H3ImageConstants {
    /// Fixed 6-step PDD sampling sigmas from `modular_model_index.json`.
    public static let defaultSampleSigmas: [Double] = [
        1.0,
        0.9675236940383911,
        0.8875485062599182,
        0.75,
        0.5327739119529724,
        0.23200887441635132,
        0.0,
    ]

    /// Per-row modality tags indexing the transformer's 3-way AdaLN table.
    public static let imageTag: Int32 = 0
    public static let textTag: Int32 = 1
    public static let modalityNum: Int = 3

    /// ImageNet pixel normalization used by `AutoencoderKLMiniMaxH3Image`.
    public static let pixelMean: (Float, Float, Float) = (0.485, 0.456, 0.406)
    public static let pixelStd: (Float, Float, Float) = (0.229, 0.224, 0.225)

    /// Default minimum generation area (in pixels) used by diffusers (`2048 * 2048`).
    public static let defaultMinGenerationArea: Int = 2048 * 2048

    /// Maximum text prompt length in tokens.
    public static let maxSequenceLength: Int = 4096

    /// Qwen3-VL hidden state index read by H3 (output of 50th decoder layer = 0-based layer 49, pre final norm).
    public static let textEncoderLayer: Int = 50
}

/// Configuration for `MiniMaxH3ImageTransformer2DModel`, matching `transformer_diffusers/config.json`.
public struct H3ImageTransformerConfig: Sendable, Equatable {
    public let numAttentionHeads: Int
    public let attentionHeadDim: Int
    public let hiddenSize: Int
    public let numLayers: Int
    public let numRefinerLayers: Int
    public let ffnDim: Int
    public let inChannels: Int
    public let patchSize: (Int, Int, Int)
    public let textDim: Int
    public let freqDim: Int
    public let timeEmbedHiddenDim: Int
    public let timeEmbedDim: Int
    public let ropeFreqDim: Int
    public let ropeTheta: Float
    public let normEps: Float
    public let qkNormEps: Float
    public let finalNormEps: Float
    public let numPDDHeads: Int

    public var patchDim: Int {
        inChannels * patchSize.0 * patchSize.1 * patchSize.2
    }

    public init(
        numAttentionHeads: Int = 56,
        attentionHeadDim: Int = 128,
        hiddenSize: Int = 5376,
        numLayers: Int = 50,
        numRefinerLayers: Int = 2,
        ffnDim: Int = 14336,
        inChannels: Int = 24,
        patchSize: (Int, Int, Int) = (1, 2, 2),
        textDim: Int = 5120,
        freqDim: Int = 256,
        timeEmbedHiddenDim: Int = 5376,
        timeEmbedDim: Int = 2688,
        ropeFreqDim: Int = 16,
        ropeTheta: Float = 10_000.0,
        normEps: Float = 1e-5,
        qkNormEps: Float = 1e-5,
        finalNormEps: Float = 1e-5,
        numPDDHeads: Int = 6
    ) {
        self.numAttentionHeads = numAttentionHeads
        self.attentionHeadDim = attentionHeadDim
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.numRefinerLayers = numRefinerLayers
        self.ffnDim = ffnDim
        self.inChannels = inChannels
        self.patchSize = patchSize
        self.textDim = textDim
        self.freqDim = freqDim
        self.timeEmbedHiddenDim = timeEmbedHiddenDim
        self.timeEmbedDim = timeEmbedDim
        self.ropeFreqDim = ropeFreqDim
        self.ropeTheta = ropeTheta
        self.normEps = normEps
        self.qkNormEps = qkNormEps
        self.finalNormEps = finalNormEps
        self.numPDDHeads = numPDDHeads
    }

    public static let `default` = H3ImageTransformerConfig()

    public static func == (lhs: H3ImageTransformerConfig, rhs: H3ImageTransformerConfig) -> Bool {
        lhs.numAttentionHeads == rhs.numAttentionHeads
            && lhs.attentionHeadDim == rhs.attentionHeadDim
            && lhs.hiddenSize == rhs.hiddenSize
            && lhs.numLayers == rhs.numLayers
            && lhs.numRefinerLayers == rhs.numRefinerLayers
            && lhs.ffnDim == rhs.ffnDim
            && lhs.inChannels == rhs.inChannels
            && lhs.patchSize == rhs.patchSize
            && lhs.textDim == rhs.textDim
            && lhs.freqDim == rhs.freqDim
            && lhs.timeEmbedHiddenDim == rhs.timeEmbedHiddenDim
            && lhs.timeEmbedDim == rhs.timeEmbedDim
            && lhs.ropeFreqDim == rhs.ropeFreqDim
            && lhs.ropeTheta == rhs.ropeTheta
            && lhs.normEps == rhs.normEps
            && lhs.qkNormEps == rhs.qkNormEps
            && lhs.finalNormEps == rhs.finalNormEps
            && lhs.numPDDHeads == rhs.numPDDHeads
    }
}

/// Configuration for `AutoencoderKLMiniMaxH3Image`, matching `vae_diffusers/config.json`.
public struct H3ImageVAEConfig: Sendable, Equatable {
    public let inChannels: Int
    public let outChannels: Int
    public let latentChannels: Int
    public let blockOutChannels: [Int]
    public let layersPerBlock: Int
    public let spatialDownsampleFactors: [Int]
    public let temporalDownsampleFactors: [Int]
    public let normNumGroups: Int
    public let normEps: Float
    public let decoderNumLayers: Int
    public let decoderNumAttentionHeads: Int
    public let decoderAttentionHeadDim: Int
    public let decoderNumRegisterTokens: Int
    public let decoderFFNMult: Int
    public let decoderRopeTheta: Float
    public let decoderRopeDimRatio: Float
    public let decoderNormEps: Float
    public let latentsMean: [Float]
    public let latentsStd: [Float]

    public var spatialCompressionRatio: Int {
        spatialDownsampleFactors.reduce(1, *)
    }

    public init(
        inChannels: Int = 3,
        outChannels: Int = 3,
        latentChannels: Int = 24,
        blockOutChannels: [Int] = [128, 256, 256, 512, 512, 1024],
        layersPerBlock: Int = 2,
        spatialDownsampleFactors: [Int] = [2, 2, 2, 2, 1, 1],
        temporalDownsampleFactors: [Int] = [1, 2, 2, 1, 1, 1],
        normNumGroups: Int = 32,
        normEps: Float = 1e-6,
        decoderNumLayers: Int = 24,
        decoderNumAttentionHeads: Int = 16,
        decoderAttentionHeadDim: Int = 64,
        decoderNumRegisterTokens: Int = 4,
        decoderFFNMult: Int = 4,
        decoderRopeTheta: Float = 100.0,
        decoderRopeDimRatio: Float = 0.5,
        decoderNormEps: Float = 1e-5,
        latentsMean: [Float] = [
            0.858090341091156,
            -0.9606591463088989,
            1.0661640167236328,
            -0.5090325474739075,
            -0.2727581858634949,
            -1.3675414323806763,
            -0.2553254961967468,
            -0.26907554268836975,
            -0.5376840829849243,
            -0.0464097298681736,
            0.6657370328903198,
            0.19690127670764923,
            -0.5460608005523682,
            -0.4035342037677765,
            -0.23683024942874908,
            0.25928452610969543,
            -0.30133944749832153,
            0.211341992020607,
            -1.1206848621368408,
            0.3581933379173279,
            -0.04225143790245056,
            0.2604829967021942,
            0.22864092886447906,
            0.7056031823158264,
        ],
        latentsStd: [Float] = [
            1.2223774194717407,
            1.2767263650894165,
            1.6831774711608887,
            1.7549455165863037,
            1.5636216402053833,
            2.194143533706665,
            0.9653137922286987,
            1.0569885969161987,
            0.841948926448822,
            0.7729952931404114,
            1.8955937623977661,
            0.946841835975647,
            0.7996809482574463,
            0.44988900423049927,
            0.7197399735450745,
            0.6936293244361877,
            2.961095094680786,
            2.7694199085235596,
            3.0496184825897217,
            2.1088054180145264,
            3.276226282119751,
            3.1627357006073,
            2.2816812992095947,
            2.6127843856811523,
        ]
    ) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.latentChannels = latentChannels
        self.blockOutChannels = blockOutChannels
        self.layersPerBlock = layersPerBlock
        self.spatialDownsampleFactors = spatialDownsampleFactors
        self.temporalDownsampleFactors = temporalDownsampleFactors
        self.normNumGroups = normNumGroups
        self.normEps = normEps
        self.decoderNumLayers = decoderNumLayers
        self.decoderNumAttentionHeads = decoderNumAttentionHeads
        self.decoderAttentionHeadDim = decoderAttentionHeadDim
        self.decoderNumRegisterTokens = decoderNumRegisterTokens
        self.decoderFFNMult = decoderFFNMult
        self.decoderRopeTheta = decoderRopeTheta
        self.decoderRopeDimRatio = decoderRopeDimRatio
        self.decoderNormEps = decoderNormEps
        self.latentsMean = latentsMean
        self.latentsStd = latentsStd
    }

    public static let `default` = H3ImageVAEConfig()
}

/// Filesystem locations for a local MiniMax-H3-Image snapshot (diffusers layout).
public struct H3ImageModelPaths: Sendable {
    public let snapshotRoot: URL
    public let transformerDirectory: URL
    public let vaeURL: URL
    public let tokenizerDirectory: URL
    public let textEncoderDirectory: URL

    public init(
        snapshotRoot: URL,
        textEncoderDirectory: URL? = nil
    ) {
        self.snapshotRoot = snapshotRoot
        self.transformerDirectory = snapshotRoot.appendingPathComponent("transformer_diffusers", isDirectory: true)
        self.vaeURL = snapshotRoot.appendingPathComponent("vae_diffusers/diffusion_pytorch_model.safetensors")
        self.tokenizerDirectory = snapshotRoot.appendingPathComponent("tokenizer", isDirectory: true)
        if let textEncoderDirectory {
            self.textEncoderDirectory = textEncoderDirectory
        } else {
            let localTE = snapshotRoot.appendingPathComponent("text_encoder", isDirectory: true)
            let localFirstShard = localTE.appendingPathComponent("model-00001-of-00014.safetensors")
            let localSingle = localTE.appendingPathComponent("model.safetensors")
            if FileManager.default.fileExists(atPath: localFirstShard.path)
                || FileManager.default.fileExists(atPath: localSingle.path)
            {
                self.textEncoderDirectory = localTE
            } else {
                self.textEncoderDirectory = URL(
                    fileURLWithPath: "$QUANTUM_DEV_DATA/Projects/QuantumFilmMaker/.models/h3/release/FL2VA/text_encoder",
                    isDirectory: true
                )
            }
        }
    }
}
