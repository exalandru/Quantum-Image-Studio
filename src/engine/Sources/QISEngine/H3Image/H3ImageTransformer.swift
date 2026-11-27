import Foundation
import MLX

/// Intermediate tensor captures for unit-level parity testing of `H3ImageTransformer`.
public struct H3ImageTransformerCaptures {
    /// nil when the pass resumed from `blockInput`.
    public let tokenRefiner: MLXArray?
    public let blocks: [Int: MLXArray]
    public let normOut: MLXArray?
    public let output: MLXArray?
}

/// Direct port of diffusers `MiniMaxH3ImageTransformer2DModel` (`transformer_minimax_h3_image.py`).
///
/// Supports two loading modes:
/// - **Production q8 (`quantize8Bit: true`)**: loads the 12 diffusers shards one by one, quantizing
///   every block & refiner linear weight whose input dimension is a multiple of 64 to MLX affine
///   8-bit (group 64) as each shard arrives so peak memory stays ~35 GB instead of 66 GB.
///   `proj_in`, `time_embedder`, `pdd_proj_out` remain unquantized float32 (`_keep_in_fp32_modules`);
///   `context_embedder`, `norm_out.linear`, and all norms remain unquantized bfloat16.
/// - **Partial/Full bf16 (`quantize8Bit: false`, optional `blockRange`)**: loads only the requested
///   range of transformer blocks (e.g. `0 ..< 2` for unit parity) in bf16/fp32 without touching
///   unneeded shards.
public final class H3ImageTransformer {
    public let config: H3ImageTransformerConfig
    public let quantize8Bit: Bool
    public let loadedBlockRange: Range<Int>
    public let consumedKeyCount: Int
    public let totalCheckpointKeyCount: Int

    private let projIn: H3Linear
    private let contextEmbedder: H3Linear
    private let timeEmbedder: H3TimestepEmbedder
    private let rope: H3ImageRotaryPosEmbed
    private let tokenRefiner: H3TokenRefiner
    private let blocks: [H3TransformerBlock]
    private let normOut: H3AdaLNOut
    private let pddProjOut: [H3Linear]

    private static let fp32Prefixes = ["proj_in.", "time_embedder.", "pdd_proj_out."]
    private static let quantGroupSize = 64
    private static let quantBits = 8

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: H3ImageTransformerConfig = .default
    ) throws {
        let weightStore = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { Self.isFP32Key($0) ? .float32 : .bfloat16 }
        )
        try self.init(
            weightStore: weightStore,
            config: config,
            quantize8Bit: true,
            loadedBlockRange: 0 ..< config.numLayers,
            totalCheckpointKeyCount: weightStore.totalLoadedKeys
        )
    }

    public convenience init(
        directory: URL,
        config: H3ImageTransformerConfig = .default,
        quantize8Bit: Bool = false,
        blockRange: Range<Int>? = nil
    ) throws {
        let effectiveRange = blockRange ?? (0 ..< config.numLayers)
        let indexURL = directory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json")
        let weightMap = try Self.readWeightMap(indexURL: indexURL)

        let isPartial = effectiveRange != (0 ..< config.numLayers)
        var neededShards = Set<String>()
        for (key, shard) in weightMap {
            if !isPartial || Self.isKeyNeeded(key, blockRange: effectiveRange) {
                neededShards.insert(shard)
            }
        }

        let shardURLs = neededShards.sorted().map { directory.appendingPathComponent($0) }
        let weightStore = try QuantizedWeightStore.loadShards(
            shardURLs: shardURLs,
            quantize8Bit: quantize8Bit,
            groupSize: Self.quantGroupSize,
            bits: Self.quantBits,
            isKeyNeeded: isPartial ? { Self.isKeyNeeded($0, blockRange: effectiveRange) } : nil,
            shouldQuantize: Self.shouldQuantizeWeight,
            denseDType: { Self.isFP32Key($0) ? .float32 : .bfloat16 }
        )
        try self.init(
            weightStore: weightStore,
            config: config,
            quantize8Bit: quantize8Bit,
            loadedBlockRange: effectiveRange,
            totalCheckpointKeyCount: weightMap.count
        )
    }

    public init(
        weightStore: QuantizedWeightStore,
        config: H3ImageTransformerConfig = .default,
        quantize8Bit: Bool,
        loadedBlockRange: Range<Int>,
        totalCheckpointKeyCount: Int
    ) throws {
        self.config = config
        self.quantize8Bit = quantize8Bit
        self.loadedBlockRange = loadedBlockRange
        self.totalCheckpointKeyCount = totalCheckpointKeyCount
        let effectiveRange = loadedBlockRange

        func takeDense(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
            try weightStore.takeDense(key, shape: shape)
        }

        func takeLinear(_ prefix: String, inFeatures: Int, outFeatures: Int, hasBias: Bool) throws -> H3Linear {
            try weightStore.takeLinear(prefix, inFeatures: inFeatures, outFeatures: outFeatures, hasBias: hasBias)
        }

        func takeAttention(_ prefix: String) throws -> H3ImageAttention {
            let innerDim = config.numAttentionHeads * config.attentionHeadDim
            return H3ImageAttention(
                numHeads: config.numAttentionHeads,
                headDim: config.attentionHeadDim,
                toQ: try takeLinear("\(prefix).to_q", inFeatures: config.hiddenSize, outFeatures: innerDim, hasBias: false),
                toK: try takeLinear("\(prefix).to_k", inFeatures: config.hiddenSize, outFeatures: innerDim, hasBias: false),
                toV: try takeLinear("\(prefix).to_v", inFeatures: config.hiddenSize, outFeatures: innerDim, hasBias: false),
                normQ: H3RMSNorm(weight: try takeDense("\(prefix).norm_q.weight", shape: [config.attentionHeadDim]), eps: config.qkNormEps),
                normK: H3RMSNorm(weight: try takeDense("\(prefix).norm_k.weight", shape: [config.attentionHeadDim]), eps: config.qkNormEps),
                toOut: try takeLinear("\(prefix).to_out.0", inFeatures: innerDim, outFeatures: config.hiddenSize, hasBias: false)
            )
        }

        func takeFF(_ prefix: String) throws -> H3SwiGLUFeedForward {
            H3SwiGLUFeedForward(
                fc1: try takeLinear("\(prefix).net.0.proj", inFeatures: config.hiddenSize, outFeatures: 2 * config.ffnDim, hasBias: false),
                fc2: try takeLinear("\(prefix).net.2", inFeatures: config.ffnDim, outFeatures: config.hiddenSize, hasBias: false)
            )
        }

        self.projIn = try takeLinear("proj_in", inFeatures: config.patchDim, outFeatures: config.hiddenSize, hasBias: true)
        self.contextEmbedder = try takeLinear("context_embedder", inFeatures: config.textDim, outFeatures: config.hiddenSize, hasBias: true)
        self.timeEmbedder = H3TimestepEmbedder(
            freqDim: config.freqDim,
            linear1: try takeLinear("time_embedder.linear_1", inFeatures: config.freqDim, outFeatures: config.timeEmbedHiddenDim, hasBias: true),
            linear2: try takeLinear("time_embedder.linear_2", inFeatures: config.timeEmbedHiddenDim, outFeatures: config.timeEmbedDim, hasBias: true)
        )
        self.rope = H3ImageRotaryPosEmbed(ropeFreqDim: config.ropeFreqDim, ropeTheta: config.ropeTheta)

        var refinerBlocks: [H3TokenRefinerBlock] = []
        refinerBlocks.reserveCapacity(config.numRefinerLayers)
        for i in 0 ..< config.numRefinerLayers {
            let p = "token_refiner.refiner_blocks.\(i)"
            refinerBlocks.append(
                H3TokenRefinerBlock(
                    norm1: H3RMSNorm(weight: try takeDense("\(p).norm1.weight", shape: [config.hiddenSize]), eps: config.normEps),
                    attn: try takeAttention("\(p).attn"),
                    norm2: H3RMSNorm(weight: try takeDense("\(p).norm2.weight", shape: [config.hiddenSize]), eps: config.normEps),
                    ff: try takeFF("\(p).ff")
                )
            )
        }
        self.tokenRefiner = H3TokenRefiner(
            blocks: refinerBlocks,
            finalNorm: H3RMSNorm(weight: try takeDense("token_refiner.final_norm.weight", shape: [config.hiddenSize]), eps: config.finalNormEps)
        )

        var loadedBlocks: [H3TransformerBlock] = []
        loadedBlocks.reserveCapacity(effectiveRange.count)
        for i in effectiveRange {
            let p = "transformer_blocks.\(i)"
            loadedBlocks.append(
                H3TransformerBlock(
                    norm1: H3RMSNorm(weight: try takeDense("\(p).norm1.weight", shape: [config.hiddenSize]), eps: config.normEps),
                    attn: try takeAttention("\(p).attn"),
                    norm2: H3RMSNorm(weight: try takeDense("\(p).norm2.weight", shape: [config.hiddenSize]), eps: config.normEps),
                    ff: try takeFF("\(p).ff"),
                    adalnProj: H3AdaLNModulation(
                        hiddenSize: config.hiddenSize,
                        linear: try takeLinear(
                            "\(p).adaln_proj.linear",
                            inFeatures: config.timeEmbedDim,
                            outFeatures: 6 * config.hiddenSize * H3ImageConstants.modalityNum,
                            hasBias: true
                        )
                    )
                )
            )
        }
        self.blocks = loadedBlocks

        self.normOut = H3AdaLNOut(
            norm: H3RMSNorm(weight: try takeDense("norm_out.norm.weight", shape: [config.hiddenSize]), eps: config.finalNormEps),
            linear: try takeLinear("norm_out.linear", inFeatures: config.timeEmbedDim, outFeatures: 2 * config.hiddenSize, hasBias: true)
        )

        var heads: [H3Linear] = []
        heads.reserveCapacity(config.numPDDHeads)
        for i in 0 ..< config.numPDDHeads {
            heads.append(
                try takeLinear("pdd_proj_out.\(i)", inFeatures: config.hiddenSize, outFeatures: config.patchDim, hasBias: true)
            )
        }
        self.pddProjOut = heads

        self.consumedKeyCount = try weightStore.finish()
        precondition(self.consumedKeyCount == weightStore.totalLoadedKeys)
    }

    /// Standard forward pass matching `MiniMaxH3ImageTransformer2DModel.forward`.
    /// Returns predicted velocity `(B, numImageTokens, 96)` in float32.
    public func callAsFunction(
        hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        timestep: MLXArray,
        timestepIndices: MLXArray,
        tokenTags: MLXArray,
        positionIds: MLXArray,
        imageIndices: MLXArray,
        textIndices: MLXArray,
        pddStepIndex: Int
    ) -> MLXArray {
        let result = forwardWithCaptures(
            hiddenStates: hiddenStates,
            encoderHiddenStates: encoderHiddenStates,
            timestep: timestep,
            timestepIndices: timestepIndices,
            tokenTags: tokenTags,
            positionIds: positionIds,
            imageIndices: imageIndices,
            textIndices: textIndices,
            pddStepIndex: pddStepIndex,
            captureBlocks: [],
            runOutputHead: true
        )
        return result.output!
    }

    /// Forward pass with optional intermediate captures (`token_refiner`, selected block indices, `norm_out`, `out`).
    ///
    /// `blockInput`, when given, is the packed residual stream entering the first loaded block (e.g. a golden
    /// `block_{n-1}` output with `blockRange: n ..< n + 1`); the projections and the token refiner are skipped.
    public func forwardWithCaptures(
        hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        timestep: MLXArray,
        timestepIndices: MLXArray,
        tokenTags: MLXArray,
        positionIds: MLXArray,
        imageIndices: MLXArray,
        textIndices: MLXArray,
        pddStepIndex: Int,
        captureBlocks: Set<Int> = [],
        runOutputHead: Bool = true,
        blockInput: MLXArray? = nil
    ) -> H3ImageTransformerCaptures {
        let rotaryEmb = rope(positionIds)

        // 1. Project each modality and scatter the rows into the packed sequence (any row order).
        var packed: MLXArray
        var textEmbeds: MLXArray? = nil
        if let blockInput {
            packed = blockInput
        } else {
            let imageEmbeds = projIn(hiddenStates.asType(projIn.dtype))
            let refined = tokenRefiner(contextEmbedder(encoderHiddenStates.asType(contextEmbedder.dtype)))
            let seqLen = positionIds.dim(0)
            packed = MLXArray.zeros([refined.dim(0), seqLen, refined.dim(2)], dtype: refined.dtype)
            packed[0..., textIndices, 0...] = refined
            packed[0..., imageIndices, 0...] = imageEmbeds.asType(refined.dtype)
            textEmbeds = refined
        }

        // 2. Timestep embedding (float32).
        let temb = timeEmbedder(timestep)

        // 3. Row -> AdaLN table row.
        let adalnIndices = timestepIndices * Int32(H3ImageConstants.modalityNum) + tokenTags

        var capturedBlocks: [Int: MLXArray] = [:]
        for (offset, block) in blocks.enumerated() {
            let blockIdx = loadedBlockRange.lowerBound + offset
            packed = block(packed, temb: temb, adalnIndices: adalnIndices, rotaryEmb: rotaryEmb)
            if captureBlocks.contains(blockIdx) {
                capturedBlocks[blockIdx] = packed
            }
        }

        var capturedNormOut: MLXArray? = nil
        var output: MLXArray? = nil
        if runOutputHead {
            let normed = normOut(packed, temb: temb, timestepIndices: timestepIndices)
            capturedNormOut = normed
            let head = pddProjOut[pddStepIndex]
            let projected = head(normed.asType(head.dtype))
            output = projected[0..., imageIndices, 0...]
        }

        return H3ImageTransformerCaptures(
            tokenRefiner: textEmbeds,
            blocks: capturedBlocks,
            normOut: capturedNormOut,
            output: output
        )
    }

    // MARK: - Helpers

    private static func readWeightMap(indexURL: URL) throws -> [String: String] {
        struct ShardIndex: Decodable {
            let weight_map: [String: String]
        }
        let data = try Data(contentsOf: indexURL)
        return try JSONDecoder().decode(ShardIndex.self, from: data).weight_map
    }

    private static func isFP32Key(_ key: String) -> Bool {
        fp32Prefixes.contains { key.hasPrefix($0) }
    }

    private static func isKeyNeeded(_ key: String, blockRange: Range<Int>) -> Bool {
        let prefix = "transformer_blocks."
        guard key.hasPrefix(prefix) else { return true }
        let rest = key.dropFirst(prefix.count)
        if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) {
            return blockRange.contains(idx)
        }
        return true
    }

    /// Quantizes every block & refiner linear weight whose input dimension is divisible by 64.
    /// Keeps `proj_in`, `context_embedder`, `time_embedder`, `norm_out`, `pdd_proj_out`,
    /// and all norms unquantized.
    private static func shouldQuantizeWeight(key: String, shape: [Int]) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2, shape[1] % quantGroupSize == 0 else {
            return false
        }
        if isFP32Key(key) { return false }
        return key.hasPrefix("transformer_blocks.") || key.hasPrefix("token_refiner.refiner_blocks.")
    }
}
