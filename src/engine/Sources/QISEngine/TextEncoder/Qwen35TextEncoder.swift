import Foundation
import MLX
import MLXNN

// MARK: - Config

/// Configuration for the hybrid Qwen3.5 text encoder (Gated DeltaNet + gated full attention).
///
/// Defaults match Qwen3.5-9B (`OpenMOSS-Team/MOSS-Image-SFT` `text_encoder/config.json "text_config"`).
public struct Qwen35TextConfig: Sendable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let fullAttentionInterval: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let partialRotaryFactor: Float
    public let ropeTheta: Float
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernelDim: Int
    public let rmsNormEps: Float

    public init(
        vocabSize: Int = 248_320,
        hiddenSize: Int = 4096,
        intermediateSize: Int = 12288,
        numHiddenLayers: Int = 32,
        fullAttentionInterval: Int = 4,
        numAttentionHeads: Int = 16,
        numKeyValueHeads: Int = 4,
        headDim: Int = 256,
        partialRotaryFactor: Float = 0.25,
        ropeTheta: Float = 10_000_000.0,
        linearNumKeyHeads: Int = 16,
        linearNumValueHeads: Int = 32,
        linearKeyHeadDim: Int = 128,
        linearValueHeadDim: Int = 128,
        linearConvKernelDim: Int = 4,
        rmsNormEps: Float = 1e-6
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers
        self.fullAttentionInterval = fullAttentionInterval
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = headDim
        self.partialRotaryFactor = partialRotaryFactor
        self.ropeTheta = ropeTheta
        self.linearNumKeyHeads = linearNumKeyHeads
        self.linearNumValueHeads = linearNumValueHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernelDim = linearConvKernelDim
        self.rmsNormEps = rmsNormEps
    }

    public static let qwen35_9B = Qwen35TextConfig()

    public var rotaryDim: Int {
        Int(Float(headDim) * partialRotaryFactor)
    }

    public func isFullAttentionLayer(_ index: Int) -> Bool {
        (index + 1) % fullAttentionInterval == 0
    }
}

// MARK: - Norms

/// Qwen3.5 RMSNorm where the checkpoint weight is stored as an offset from 1 (`scale = 1 + weight`).
private final class Qwen35RMSNorm {
    let weight: MLXArray
    let eps: Float

    init(store: QuantizedWeightStore, key: String, dims: Int, eps: Float) throws {
        self.weight = try store.takeDense(key, shape: [dims])
        self.eps = eps
    }

    static func normalize(_ x: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        return xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normed = Self.normalize(x, eps: eps)
        return (normed * (Float(1.0) + weight.asType(.float32))).asType(x.dtype)
    }
}

/// Qwen3.5 Gated RMSNorm used at the output of Gated DeltaNet (`weight * norm(x) * silu(gate)`).
private final class Qwen35GatedRMSNorm {
    let weight: MLXArray
    let eps: Float

    init(store: QuantizedWeightStore, key: String, dims: Int, eps: Float) throws {
        self.weight = try store.takeDense(key, shape: [dims])
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let normed = Qwen35RMSNorm.normalize(x, eps: eps).asType(x.dtype)
        let gated = (weight * normed) * silu(gate.asType(.float32))
        return gated.asType(x.dtype)
    }
}

// MARK: - Causal Conv1d

/// Depthwise causal 1D convolution keeping the checkpoint weight layout `[channels, 1, kernelSize]`.
private final class Qwen35CausalConv1d {
    let weight: MLXArray  // [C, 1, K]
    let kernelSize: Int

    init(store: QuantizedWeightStore, key: String, channels: Int, kernelSize: Int) throws {
        self.weight = try store.takeDense(key, shape: [channels, 1, kernelSize])
        self.kernelSize = kernelSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let seqLen = x.dim(1)
        let pad = padded(
            x,
            widths: [IntOrPair(0), IntOrPair((kernelSize - 1, 0)), IntOrPair(0)]
        )
        let w = weight[0..., 0, 0...].asType(.float32)  // [C, K]
        var out = MLXArray.zeros(x.shape, dtype: .float32)
        for tap in 0 ..< kernelSize {
            out = out + pad[0..., tap ..< (tap + seqLen), 0...].asType(.float32) * w[0..., tap]
        }
        return out.asType(x.dtype)
    }
}

// MARK: - Gated DeltaNet

private final class Qwen35GatedDeltaNet {
    static let chunkSize = 64

    let numKeyHeads: Int
    let numValueHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int

    let conv1d: Qwen35CausalConv1d
    let dtBias: MLXArray
    let aLog: MLXArray
    let norm: Qwen35GatedRMSNorm
    let inProjQKV: QuantizedLinear
    let inProjZ: QuantizedLinear
    let inProjA: QuantizedLinear
    let inProjB: QuantizedLinear
    let outProj: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, config: Qwen35TextConfig) throws {
        self.numKeyHeads = config.linearNumKeyHeads
        self.numValueHeads = config.linearNumValueHeads
        self.keyHeadDim = config.linearKeyHeadDim
        self.valueHeadDim = config.linearValueHeadDim
        self.keyDim = keyHeadDim * numKeyHeads
        self.valueDim = valueHeadDim * numValueHeads
        let convDim = keyDim * 2 + valueDim

        self.conv1d = try Qwen35CausalConv1d(
            store: store,
            key: "\(prefix).conv1d.weight",
            channels: convDim,
            kernelSize: config.linearConvKernelDim
        )
        self.dtBias = try store.takeDense("\(prefix).dt_bias", shape: [numValueHeads])
        self.aLog = try store.takeDense("\(prefix).A_log", shape: [numValueHeads])
        self.norm = try Qwen35GatedRMSNorm(
            store: store,
            key: "\(prefix).norm.weight",
            dims: valueHeadDim,
            eps: config.rmsNormEps
        )
        self.inProjQKV = try store.takeLinear(
            "\(prefix).in_proj_qkv",
            inFeatures: config.hiddenSize,
            outFeatures: convDim
        )
        self.inProjZ = try store.takeLinear(
            "\(prefix).in_proj_z",
            inFeatures: config.hiddenSize,
            outFeatures: valueDim
        )
        self.inProjA = try store.takeLinear(
            "\(prefix).in_proj_a",
            inFeatures: config.hiddenSize,
            outFeatures: numValueHeads
        )
        self.inProjB = try store.takeLinear(
            "\(prefix).in_proj_b",
            inFeatures: config.hiddenSize,
            outFeatures: numValueHeads
        )
        self.outProj = try store.takeLinear(
            "\(prefix).out_proj",
            inFeatures: valueDim,
            outFeatures: config.hiddenSize
        )
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)

        let mixedQKV = silu(conv1d(inProjQKV(hiddenStates)))
        let parts = split(mixedQKV, indices: [keyDim, 2 * keyDim], axis: -1)
        var query = parts[0].reshaped(batch, seqLen, numKeyHeads, keyHeadDim)
        var key = parts[1].reshaped(batch, seqLen, numKeyHeads, keyHeadDim)
        let value = parts[2].reshaped(batch, seqLen, numValueHeads, valueHeadDim)

        let z = inProjZ(hiddenStates).reshaped(batch, seqLen, numValueHeads, valueHeadDim)
        let beta = sigmoid(inProjB(hiddenStates).asType(.float32))
        let a = inProjA(hiddenStates).asType(.float32)
        let g = -exp(aLog.asType(.float32)) * softplus(a + dtBias.asType(.float32))

        let repeats = numValueHeads / numKeyHeads
        if repeats > 1 {
            query = repeated(query, count: repeats, axis: 2)
            key = repeated(key, count: repeats, axis: 2)
        }

        let core = Self.gatedDeltaRule(query: query, key: key, value: value, g: g, beta: beta)
            .asType(hiddenStates.dtype)
        let gated = norm(core, gate: z).reshaped(batch, seqLen, valueDim)
        return outProj(gated)
    }

    private static func l2Normalize(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        x * rsqrt(sum(x * x, axis: -1, keepDims: true) + eps)
    }

    /// Chunked gated delta rule in float32, matching `mflux` `Qwen35GatedDeltaNet._gated_delta_rule`.
    private static func gatedDeltaRule(
        query: MLXArray,
        key: MLXArray,
        value: MLXArray,
        g: MLXArray,
        beta: MLXArray
    ) -> MLXArray {
        let chunk = Self.chunkSize
        var q = l2Normalize(query.asType(.float32)).transposed(0, 2, 1, 3)
        var k = l2Normalize(key.asType(.float32)).transposed(0, 2, 1, 3)
        var v = value.asType(.float32).transposed(0, 2, 1, 3)
        var gT = g.asType(.float32).transposed(0, 2, 1)
        var betaT = beta.asType(.float32).transposed(0, 2, 1)

        let batch = k.dim(0)
        let heads = k.dim(1)
        let seqLen = k.dim(2)
        let keyDim = k.dim(3)
        let valueDim = v.dim(3)

        let pad = (chunk - seqLen % chunk) % chunk
        let widths4 = [IntOrPair(0), IntOrPair(0), IntOrPair((0, pad)), IntOrPair(0)]
        let widths3 = [IntOrPair(0), IntOrPair(0), IntOrPair((0, pad))]
        q = padded(q, widths: widths4)
        k = padded(k, widths: widths4)
        v = padded(v, widths: widths4)
        gT = padded(gT, widths: widths3)
        betaT = padded(betaT, widths: widths3)
        let chunks = (seqLen + pad) / chunk

        q = q * Float(Foundation.pow(Double(keyDim), -0.5))
        let vBeta = (v * betaT.expandedDimensions(axis: -1)).reshaped(batch, heads, chunks, chunk, valueDim)
        let kBeta = (k * betaT.expandedDimensions(axis: -1)).reshaped(batch, heads, chunks, chunk, keyDim)
        q = q.reshaped(batch, heads, chunks, chunk, keyDim)
        k = k.reshaped(batch, heads, chunks, chunk, keyDim)
        gT = cumsum(gT.reshaped(batch, heads, chunks, chunk), axis: -1)

        let lower = tril(MLXArray.ones([chunk, chunk], dtype: .bool))
        let strictlyLower = tril(MLXArray.ones([chunk, chunk], dtype: .bool), k: -1)
        let gDiff = gT.expandedDimensions(axis: -1) - gT.expandedDimensions(axis: -2)
        let decay = which(lower, exp(which(lower, gDiff, MLXArray(Float(0.0)))), MLXArray(Float(0.0)))

        let aMat = which(
            strictlyLower,
            -(matmul(kBeta, k.swappedAxes(-1, -2)) * decay),
            MLXArray(Float(0.0))
        )
        let identity = MLXArray.eye(chunk, dtype: .float32)
        var inverse = identity + aMat
        var power = aMat
        // chunk == 64 -> bitLength 7 -> 5 squarings (powers 2, 4, 8, 16, 32)
        for _ in 0 ..< 5 {
            power = matmul(power, power)
            inverse = matmul(inverse, identity + power)
        }

        let valueChunks = matmul(inverse, vBeta)
        let keyCumDecay = matmul(inverse, kBeta * exp(gT).expandedDimensions(axis: -1))

        var state = MLXArray.zeros([batch, heads, keyDim, valueDim], dtype: .float32)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(chunks)
        for i in 0 ..< chunks {
            let qi = q[0..., 0..., i, 0..., 0...]
            let ki = k[0..., 0..., i, 0..., 0...]
            let gi = gT[0..., 0..., i, 0...]
            let decI = decay[0..., 0..., i, 0..., 0...]
            let vcI = valueChunks[0..., 0..., i, 0..., 0...]
            let kcdI = keyCumDecay[0..., 0..., i, 0..., 0...]

            let attn = matmul(qi, ki.swappedAxes(-1, -2)) * decI
            let vNew = vcI - matmul(kcdI, state)
            let outI = matmul(qi * exp(gi).expandedDimensions(axis: -1), state) + matmul(attn, vNew)
            outputs.append(outI)

            let gLast = gi[0..., 0..., (chunk - 1)...]  // [B, H, 1]
            let decayedState = state * exp(gLast).expandedDimensions(axis: -1)
            let kScaled = (ki * exp(gLast - gi).expandedDimensions(axis: -1)).swappedAxes(-1, -2)
            state = decayedState + matmul(kScaled, vNew)
        }
        let stackedOut = stacked(outputs, axis: 2).reshaped(batch, heads, chunks * chunk, valueDim)
        let trimmed = stackedOut[0..., 0..., 0 ..< seqLen, 0...]
        return trimmed.transposed(0, 2, 1, 3)
    }
}

// MARK: - Gated Full Attention

private final class Qwen35Attention {
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rotaryDim: Int
    let ropeTheta: Float
    let scale: Float

    let qProj: QuantizedLinear
    let kProj: QuantizedLinear
    let vProj: QuantizedLinear
    let oProj: QuantizedLinear
    let qNorm: Qwen35RMSNorm
    let kNorm: Qwen35RMSNorm

    init(store: QuantizedWeightStore, prefix: String, config: Qwen35TextConfig) throws {
        self.numAttentionHeads = config.numAttentionHeads
        self.numKeyValueHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.rotaryDim = config.rotaryDim
        self.ropeTheta = config.ropeTheta
        self.scale = Float(Foundation.pow(Double(config.headDim), -0.5))

        self.qProj = try store.takeLinear(
            "\(prefix).q_proj",
            inFeatures: config.hiddenSize,
            outFeatures: numAttentionHeads * headDim * 2
        )
        self.kProj = try store.takeLinear(
            "\(prefix).k_proj",
            inFeatures: config.hiddenSize,
            outFeatures: numKeyValueHeads * headDim
        )
        self.vProj = try store.takeLinear(
            "\(prefix).v_proj",
            inFeatures: config.hiddenSize,
            outFeatures: numKeyValueHeads * headDim
        )
        self.oProj = try store.takeLinear(
            "\(prefix).o_proj",
            inFeatures: numAttentionHeads * headDim,
            outFeatures: config.hiddenSize
        )
        self.qNorm = try Qwen35RMSNorm(
            store: store,
            key: "\(prefix).q_norm.weight",
            dims: headDim,
            eps: config.rmsNormEps
        )
        self.kNorm = try Qwen35RMSNorm(
            store: store,
            key: "\(prefix).k_norm.weight",
            dims: headDim,
            eps: config.rmsNormEps
        )
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)

        let queryAndGate = qProj(hiddenStates).reshaped(batch, seqLen, numAttentionHeads, 2 * headDim)
        let qParts = split(queryAndGate, parts: 2, axis: -1)
        var query = qNorm(qParts[0]).transposed(0, 2, 1, 3)
        let gate = qParts[1].reshaped(batch, seqLen, numAttentionHeads * headDim)

        var key = kNorm(kProj(hiddenStates).reshaped(batch, seqLen, numKeyValueHeads, headDim))
            .transposed(0, 2, 1, 3)
        let value = vProj(hiddenStates).reshaped(batch, seqLen, numKeyValueHeads, headDim)
            .transposed(0, 2, 1, 3)

        query = MLXFast.RoPE(
            query,
            dimensions: rotaryDim,
            traditional: false,
            base: ropeTheta,
            scale: 1.0,
            offset: 0
        )
        key = MLXFast.RoPE(
            key,
            dimensions: rotaryDim,
            traditional: false,
            base: ropeTheta,
            scale: 1.0,
            offset: 0
        )

        let attn = MLXFast.scaledDotProductAttention(
            queries: query,
            keys: key,
            values: value,
            scale: scale,
            mask: .causal
        )
        let merged = attn.transposed(0, 2, 1, 3).reshaped(batch, seqLen, numAttentionHeads * headDim)
        return oProj(merged * sigmoid(gate))
    }
}

// MARK: - MLP & Decoder Layer

private final class Qwen35MLP {
    let gateProj: QuantizedLinear
    let upProj: QuantizedLinear
    let downProj: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, config: Qwen35TextConfig) throws {
        self.gateProj = try store.takeLinear(
            "\(prefix).gate_proj",
            inFeatures: config.hiddenSize,
            outFeatures: config.intermediateSize
        )
        self.upProj = try store.takeLinear(
            "\(prefix).up_proj",
            inFeatures: config.hiddenSize,
            outFeatures: config.intermediateSize
        )
        self.downProj = try store.takeLinear(
            "\(prefix).down_proj",
            inFeatures: config.intermediateSize,
            outFeatures: config.hiddenSize
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

private final class Qwen35DecoderLayer {
    private enum Mixer {
        case linear(Qwen35GatedDeltaNet)
        case full(Qwen35Attention)
    }

    private let mixer: Mixer
    let mlp: Qwen35MLP
    let inputLayernorm: Qwen35RMSNorm
    let postAttentionLayernorm: Qwen35RMSNorm

    init(store: QuantizedWeightStore, prefix: String, isFullAttention: Bool, config: Qwen35TextConfig) throws {
        if isFullAttention {
            self.mixer = .full(try Qwen35Attention(store: store, prefix: "\(prefix).self_attn", config: config))
        } else {
            self.mixer = .linear(try Qwen35GatedDeltaNet(store: store, prefix: "\(prefix).linear_attn", config: config))
        }
        self.mlp = try Qwen35MLP(store: store, prefix: "\(prefix).mlp", config: config)
        self.inputLayernorm = try Qwen35RMSNorm(
            store: store,
            key: "\(prefix).input_layernorm.weight",
            dims: config.hiddenSize,
            eps: config.rmsNormEps
        )
        self.postAttentionLayernorm = try Qwen35RMSNorm(
            store: store,
            key: "\(prefix).post_attention_layernorm.weight",
            dims: config.hiddenSize,
            eps: config.rmsNormEps
        )
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let normed = inputLayernorm(hiddenStates)
        let mixed: MLXArray
        switch mixer {
        case .linear(let deltaNet): mixed = deltaNet(normed)
        case .full(let attn): mixed = attn(normed)
        }
        let h = hiddenStates + mixed
        return h + mlp(postAttentionLayernorm(h))
    }
}

// MARK: - Qwen35TextEncoder

/// Hybrid Qwen3.5 text encoder (3 Gated DeltaNet layers + 1 gated full-attention layer, repeated)
/// matching `mflux/models/common_models/qwen3_5/qwen3_5_text_model.py`.
///
/// Supports both unquantized bf16 snapshots and MLX affine prequantized (8/6/4-bit) QIS directories.
public final class Qwen35TextEncoder {
    public let config: Qwen35TextConfig
    private let embedTokens: MLXArray  // [vocabSize, hiddenSize], bf16
    private let layers: [Qwen35DecoderLayer]
    private let norm: Qwen35RMSNorm
    public let consumedWeightCount: Int

    public init(store: QuantizedWeightStore, config: Qwen35TextConfig = .qwen35_9B) throws {
        self.config = config
        let prefix = Self.detectPrefix(in: store)

        self.embedTokens = try store.takeDense(
            "\(prefix)embed_tokens.weight",
            shape: [config.vocabSize, config.hiddenSize]
        )

        var builtLayers: [Qwen35DecoderLayer] = []
        builtLayers.reserveCapacity(config.numHiddenLayers)
        for i in 0 ..< config.numHiddenLayers {
            builtLayers.append(
                try Qwen35DecoderLayer(
                    store: store,
                    prefix: "\(prefix)layers.\(i)",
                    isFullAttention: config.isFullAttentionLayer(i),
                    config: config
                )
            )
        }
        self.layers = builtLayers
        self.norm = try Qwen35RMSNorm(
            store: store,
            key: "\(prefix)norm.weight",
            dims: config.hiddenSize,
            eps: config.rmsNormEps
        )

        // Skip unused vision tower and lm_head keys when loading from a raw multimodal snapshot.
        store.skip(prefix: "visual.")
        store.skip(prefix: "model.visual.")
        store.skip(prefix: "lm_head.")
        self.consumedWeightCount = try store.finish()
    }

    public convenience init(
        directory: URL,
        quantizeBits: Int? = nil,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen35TextConfig = .qwen35_9B
    ) throws {
        let shardURLs = try QuantizedWeightStore.resolveShardURLs(
            directory: directory,
            indexFilename: "model.safetensors.index.json",
            singleFilename: "model.safetensors"
        )
        let store = try QuantizedWeightStore.loadShards(
            shardURLs: shardURLs,
            quantize8Bit: quantizeBits != nil,
            groupSize: groupSize,
            bits: quantizeBits ?? QuantizedWeightStore.defaultBits,
            isKeyNeeded: { key in
                !key.hasPrefix("visual.") && !key.hasPrefix("model.visual.") && !key.hasPrefix("lm_head.")
            },
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(
                    family: .moss,
                    component: .textEncoder,
                    key: key,
                    shape: shape,
                    groupSize: groupSize
                )
            },
            denseDType: { _ in .bfloat16 }
        )
        try self.init(store: store, config: config)
    }

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen35TextConfig = .qwen35_9B
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 }
        )
        try self.init(store: store, config: config)
    }

    private static func detectPrefix(in store: QuantizedWeightStore) -> String {
        let keys = store.allKeys
        if keys.contains("language_model.embed_tokens.weight") {
            return "language_model."
        }
        if keys.contains("model.language_model.embed_tokens.weight") {
            return "model.language_model."
        }
        if keys.contains("model.embed_tokens.weight") {
            return "model."
        }
        return ""
    }

    /// Runs the encoder on unpadded `inputIds: [B, L]` (`int32`) and returns final normalized
    /// hidden states `[B, L, hiddenSize]` in `bfloat16`.
    public func callAsFunction(_ inputIds: MLXArray) -> MLXArray {
        var h = embedTokens[inputIds]
        for layer in layers {
            h = layer(h)
        }
        return norm(h)
    }

    /// Forward pass returning intermediate hidden states for parity testing.
    public func forwardWithStages(
        _ inputIds: MLXArray,
        tapLayers: Set<Int>
    ) -> (embed: MLXArray, tapped: [Int: MLXArray], embeds: MLXArray) {
        let emb = embedTokens[inputIds]
        var h = emb
        var tapped: [Int: MLXArray] = [:]
        for (i, layer) in layers.enumerated() {
            h = layer(h)
            if tapLayers.contains(i) {
                tapped[i] = h
            }
        }
        return (emb, tapped, norm(h))
    }
}
