import Foundation

/// Configuration for the Qwen3 text decoder stack shared by Krea 2 (bf16), Ideogram 4 (FP8),
/// and MiniMax-H3-Image (Qwen3-VL 32B truncated to 51 decoder layers, bf16).
public struct Qwen3TextConfig: Sendable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let intermediateSize: Int
    public let ropeTheta: Float
    public let rmsNormEps: Float
    public let headDim: Int
    public let useFP8Linear: Bool
    public let loadFinalNorm: Bool
    public let ropeOutputFloat32: Bool
    public let loadVisionTower: Bool
    public let visionConfig: Qwen3VLVisionConfig?
    public let mropeSection: [Int]
    public let roundNormBeforeWeight: Bool

    public init(
        vocabSize: Int = 151_936,
        hiddenSize: Int = 2560,
        numHiddenLayers: Int = 36,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int = 8,
        intermediateSize: Int = 9728,
        ropeTheta: Float = 5_000_000.0,
        rmsNormEps: Float = 1e-6,
        headDim: Int = 128,
        useFP8Linear: Bool = false,
        loadFinalNorm: Bool = true,
        ropeOutputFloat32: Bool = false,
        loadVisionTower: Bool = false,
        visionConfig: Qwen3VLVisionConfig? = nil,
        mropeSection: [Int] = [24, 20, 20],
        roundNormBeforeWeight: Bool = false
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.intermediateSize = intermediateSize
        self.ropeTheta = ropeTheta
        self.rmsNormEps = rmsNormEps
        self.headDim = headDim
        self.useFP8Linear = useFP8Linear
        self.loadFinalNorm = loadFinalNorm
        self.ropeOutputFloat32 = ropeOutputFloat32
        self.loadVisionTower = loadVisionTower
        self.visionConfig = visionConfig
        self.mropeSection = mropeSection
        self.roundNormBeforeWeight = roundNormBeforeWeight
    }

    public static let krea2 = Qwen3TextConfig()

    public static let ideogram4 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 4096,
        numHiddenLayers: 36,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 12288,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: true,
        loadFinalNorm: true
    )

    /// MiniMax-H3-Image conditioner: Qwen3-VL 32B truncated to decoder layers 0..50 (51 layers).
    /// H3 reads `hidden_states[50]` (output of decoder layer 49, pre final norm), so layers 51..63,
    /// `norm`, `lm_head`, and `model.visual` are never loaded.
    public static let h3Image = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 5120,
        numHiddenLayers: 51,
        numAttentionHeads: 64,
        numKeyValueHeads: 8,
        intermediateSize: 25600,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: false
    )

    /// Qwen-Image 2.1 conditioner: Qwen3-VL 8B (36 × 4096, bf16) + 27-layer vision tower,
    /// tapped at the final decoder layer before the final RMSNorm (`hidden_states[36]`).
    /// Uses float32 RoPE cos/sin matching `qds/qwen21/conditioner.py`'s `_TextRotaryEmbedding`.
    public static let qwen21 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 4096,
        numHiddenLayers: 36,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 12288,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: false,
        ropeOutputFloat32: true,
        loadVisionTower: true,
        visionConfig: .qwen21,
        mropeSection: [24, 20, 20]
    )

    /// FLUX 3 Image Klein conditioner: Qwen3-VL-4B language tower truncated to decoder layers 0..31
    /// (32 layers, hidden_size 2560, intermediate_size 9728, bf16, bf16 RoPE matching mflux
    /// `Qwen3TextRotaryEmbedding`). Layers 32..35, `norm`, `lm_head`, and `model.visual` are unused.
    public static let flux3 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 2560,
        numHiddenLayers: 32,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 9728,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: false,
        ropeOutputFloat32: false
    )

    /// Anima conditioner: Qwen3-0.6B base (28 layers, hidden_size 1024, intermediate_size 3072,
    /// 16 Q heads, 8 KV heads, head_dim 128, rope_theta 1_000_000, final RMSNorm applied).
    public static let anima = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 1024,
        numHiddenLayers: 28,
        numAttentionHeads: 16,
        numKeyValueHeads: 8,
        intermediateSize: 3072,
        ropeTheta: 1_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: true,
        ropeOutputFloat32: false
    )

    /// Bria Fibo 2.0 conditioner: Qwen3-VL-4B truncated to 35 decoder layers (0..34, since
    /// OUTPUT_LAYERS max index is 35 = output of layer 34) + 24-layer vision tower, bf16,
    /// rounding RMSNorm output before multiplying weight (`Qwen3VLTextRMSNorm`).
    public static let fibo2 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 2560,
        numHiddenLayers: 35,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 9728,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: false,
        ropeOutputFloat32: false,
        loadVisionTower: true,
        visionConfig: .fibo2,
        mropeSection: [24, 20, 20],
        roundNormBeforeWeight: true
    )

    /// Ideogram 4.6 dev conditioner: the Qwen3-VL-8B language tower only (`text_encoder/config.json`: 36 x 4096, 32 heads, 8 KV heads,
    /// head_dim 128, intermediate 12288, rope theta 5e6, interleaved mRoPE [24, 20, 20], rms eps 1e-6, vocab 151 936). The reference runs
    /// HF `Qwen3VLTextModel` layers directly and taps 13 layer outputs, so the final norm, `lm_head` and the vision tower (27 blocks, never
    /// run for generation, plan I-D3) are not loaded. Differs from `qwen21` in the two HF numerics: `Qwen3VLTextRMSNorm` rounds to the input
    /// dtype before the weight multiply (`modeling_qwen3_vl.py`), and `Qwen3VLTextRotaryEmbedding` returns `cos/sin.to(x.dtype)`.
    public static let ideogram46 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 4096,
        numHiddenLayers: 36,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 12288,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: false,
        loadFinalNorm: false,
        ropeOutputFloat32: false,
        loadVisionTower: false,
        visionConfig: nil,
        mropeSection: [24, 20, 20],
        roundNormBeforeWeight: true
    )
}
