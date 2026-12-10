import Foundation
import MLX

/// Anima's 2B Cosmos-Predict2 DiT (`src/server/qds/anima/transformer.py`).
///
/// Supports both:
/// - Official ComfyUI combined checkpoints (`model.diffusion_model.*`, translating all 567 DiT keys
///   and ignoring `llm_adapter.*`), in bf16 or quantized at load.
/// - Converted prequantized shards (`transformer_aesthetic/` or `transformer_turbo/`), whose keys
///   are already in the canonical diffusers/reference naming.
public final class AnimaTransformer {
    public let config: AnimaTransformerConfig
    public let loadedTensorCount: Int

    private let patchEmbed: CosmosPatchEmbed
    private let rope: CosmosRotaryPosEmbed
    private let timeEmbed: CosmosEmbedding
    private let transformerBlocks: [CosmosTransformerBlock]
    private let normOut: CosmosAdaLayerNorm
    private let projOut: QuantizedLinear

    // MARK: - ComfyUI -> Reference key translation (exact match to `qds/anima/weights.py`)

    private static let topLevelKeyMap: [String: String] = [
        "x_embedder.proj.1.weight": "patch_embed.proj.weight",
        "t_embedder.1.linear_1.weight": "time_embed.t_embedder.linear_1.weight",
        "t_embedder.1.linear_2.weight": "time_embed.t_embedder.linear_2.weight",
        "t_embedding_norm.weight": "time_embed.norm.weight",
        "final_layer.adaln_modulation.1.weight": "norm_out.linear_1.weight",
        "final_layer.adaln_modulation.2.weight": "norm_out.linear_2.weight",
        "final_layer.linear.weight": "proj_out.weight",
    ]

    private static let perBlockKeyMap: [String: String] = [
        "self_attn.q_proj": "attn1.to_q",
        "self_attn.k_proj": "attn1.to_k",
        "self_attn.v_proj": "attn1.to_v",
        "self_attn.output_proj": "attn1.to_out.0",
        "self_attn.q_norm": "attn1.norm_q",
        "self_attn.k_norm": "attn1.norm_k",
        "cross_attn.q_proj": "attn2.to_q",
        "cross_attn.k_proj": "attn2.to_k",
        "cross_attn.v_proj": "attn2.to_v",
        "cross_attn.output_proj": "attn2.to_out.0",
        "cross_attn.q_norm": "attn2.norm_q",
        "cross_attn.k_norm": "attn2.norm_k",
        "mlp.layer1": "ff.net.0.proj",
        "mlp.layer2": "ff.net.2",
        "adaln_modulation_self_attn.1": "norm1.linear_1",
        "adaln_modulation_self_attn.2": "norm1.linear_2",
        "adaln_modulation_cross_attn.1": "norm2.linear_1",
        "adaln_modulation_cross_attn.2": "norm2.linear_2",
        "adaln_modulation_mlp.1": "norm3.linear_1",
        "adaln_modulation_mlp.2": "norm3.linear_2",
    ]

    /// Translates a ComfyUI checkpoint key (`model.diffusion_model.*`) into its canonical reference name,
    /// returning `nil` for `llm_adapter.*` or unrecognised keys.
    public static func translateComfyUIKey(_ key: String) -> String? {
        if key.hasPrefix(AnimaConstants.adapterPrefix) {
            return nil
        }
        guard key.hasPrefix(AnimaConstants.checkpointPrefix) else {
            return nil
        }
        let stripped = String(key.dropFirst(AnimaConstants.checkpointPrefix.count))
        if let mapped = topLevelKeyMap[stripped] {
            return mapped
        }
        guard stripped.hasPrefix("blocks.") else {
            return nil
        }
        let rest = stripped.dropFirst("blocks.".count)
        guard let dot = rest.firstIndex(of: "."),
              let index = Int(rest[..<dot])
        else {
            return nil
        }
        let afterIndex = rest[rest.index(after: dot)...]
        let suffix: String
        let stem: Substring
        if afterIndex.hasSuffix(".weight") {
            suffix = "weight"
            stem = afterIndex.dropLast(".weight".count)
        } else if afterIndex.hasSuffix(".bias") {
            suffix = "bias"
            stem = afterIndex.dropLast(".bias".count)
        } else {
            return nil
        }
        guard let target = perBlockKeyMap[String(stem)] else {
            return nil
        }
        return "transformer_blocks.\(index).\(target).\(suffix)"
    }

    // MARK: - Initializers

    public init(store: QuantizedWeightStore, config: AnimaTransformerConfig = .default) throws {
        self.config = config
        let hiddenSize = config.hiddenSize
        let patchIn = config.concatPaddingMask ? (config.inChannels + 1) : config.inChannels

        self.patchEmbed = try CosmosPatchEmbed(
            store: store,
            prefix: "patch_embed",
            inChannels: patchIn,
            outChannels: hiddenSize,
            patchSize: config.patchSize
        )
        self.rope = CosmosRotaryPosEmbed(
            headDim: config.attentionHeadDim,
            maxSize: config.maxSize,
            patchSize: config.patchSize,
            ropeScale: config.ropeScale
        )
        self.timeEmbed = try CosmosEmbedding(
            store: store,
            prefix: "time_embed",
            embeddingDim: hiddenSize,
            conditionDim: hiddenSize
        )

        var blocks: [CosmosTransformerBlock] = []
        blocks.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            blocks.append(
                try CosmosTransformerBlock(
                    store: store,
                    prefix: "transformer_blocks.\(i)",
                    numAttentionHeads: config.numAttentionHeads,
                    attentionHeadDim: config.attentionHeadDim,
                    crossAttentionDim: config.textEmbedDim,
                    mlpRatio: config.mlpRatio,
                    adalnLoraDim: config.adalnLoraDim
                )
            )
        }
        self.transformerBlocks = blocks

        self.normOut = try CosmosAdaLayerNorm(
            store: store,
            prefix: "norm_out",
            inFeatures: hiddenSize,
            hiddenFeatures: config.adalnLoraDim
        )
        let outDim = config.patchSize.t * config.patchSize.h * config.patchSize.w * config.outChannels
        self.projOut = try store.takeLinear("proj_out", inFeatures: hiddenSize, outFeatures: outDim)

        self.loadedTensorCount = try store.finish()
    }

    /// Loads from an official combined ComfyUI Anima checkpoint (`anima-aesthetic-v1.1.safetensors`
    /// or `anima-turbo-v1.0.safetensors`), translating keys and ignoring `llm_adapter.*`.
    public convenience init(
        checkpointSafetensors url: URL,
        quantizeBits: Int? = nil,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: AnimaTransformerConfig = .default
    ) throws {
        let raw = try loadSafetensors(url)
        var dense: [String: MLXArray] = [:]
        var quant: [String: QuantizedWeightStore.QuantizedWeight] = [:]

        for (rawKey, tensor) in raw {
            guard let key = Self.translateComfyUIKey(rawKey) else { continue }
            if let bits = quantizeBits,
               QISQuantizationPredicate.shouldQuantize(
                   family: .anima,
                   component: .transformerAesthetic,
                   key: key,
                   shape: tensor.shape,
                   groupSize: groupSize
               )
            {
                let ownBits = QISQuantizationPredicate.storedBits(
                    family: .anima, component: .transformerAesthetic, key: key, requested: bits
                )
                let (wq, scales, biases) = QISQuantizationPredicate.quantizeWeight(
                    tensor,
                    bits: ownBits,
                    groupSize: groupSize
                )
                quant[key] = QuantizedWeightStore.QuantizedWeight(
                    wq: wq,
                    scales: scales,
                    biases: biases,
                    originalShape: tensor.shape,
                    bits: ownBits == bits ? nil : ownBits
                )
            } else {
                dense[key] = tensor.asType(.bfloat16)
            }
        }

        let store = QuantizedWeightStore(
            dense: dense,
            quant: quant,
            groupSize: groupSize,
            bits: quantizeBits ?? 8
        )
        try self.init(store: store, config: config)
    }

    /// Loads from converted prequantized shard(s) (`transformer_aesthetic/` or `transformer_turbo/`).
    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: AnimaTransformerConfig = .default
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 },
            mixedWidth8: true  // a q4 model keeps its protected Linears at 8 bits (`AnimaQuantPolicy`)
        )
        try self.init(store: store, config: config)
    }

    // MARK: - Forward

    /// Forward pass on 5D latents `[B, 16, T, H, W]` (`T = 1` for images) and sigma `timestep` `[B]`.
    public func callAsFunction(
        hiddenStates: MLXArray,
        timestep: MLXArray,
        encoderHiddenStates: MLXArray,
        paddingMask: MLXArray? = nil,
        tap: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let b = hiddenStates.dim(0)
        let numFrames = hiddenStates.dim(2)
        let height = hiddenStates.dim(3)
        let width = hiddenStates.dim(4)

        var hs = hiddenStates
        if config.concatPaddingMask {
            let mask = paddingMask ?? MLXArray.zeros([b, 1, numFrames, height, width], dtype: hs.dtype)
            hs = concatenated([hs, mask], axis: 1)
        }

        let rawRope = rope(numFrames: numFrames, height: height, width: width)
        let cos = rawRope.cos.expandedDimensions(axes: [0, 1]).asType(hs.dtype)
        let sin = rawRope.sin.expandedDimensions(axes: [0, 1]).asType(hs.dtype)
        tap?("cos", cos)
        tap?("sin", sin)

        let (pt, ph, pw) = config.patchSize
        let postT = numFrames / pt
        let postH = height / ph
        let postW = width / pw

        var x = patchEmbed(hs).reshaped(b, postT * postH * postW, config.hiddenSize)
        tap?("patch_embed", x)

        let (temb, embeddedTimestep) = timeEmbed(timestep, dtype: x.dtype)
        tap?("temb", temb)
        tap?("embedded_timestep", embeddedTimestep)

        for (idx, block) in transformerBlocks.enumerated() {
            x = block(
                x,
                encoderHiddenStates: encoderHiddenStates,
                embeddedTimestep: embeddedTimestep,
                temb: temb,
                rotaryEmb: (cos, sin)
            )
            tap?(String(format: "block_%02d", idx), x)
        }

        let normed = normOut(x, embeddedTimestep: embeddedTimestep, temb: temb)
        tap?("norm_out", normed)

        x = projOut(normed)
        x = x.reshaped(b, postT, postH, postW, ph, pw, pt, config.outChannels)
        x = x.transposed(0, 7, 1, 6, 2, 4, 3, 5)
        return x.reshaped(b, config.outChannels, postT * pt, postH * ph, postW * pw)
    }

    /// Convenience 4D wrapper matching `Anima._predict`: `[B, 16, H, W]` -> `[B, 16, H, W]`.
    public func predict(
        latents: MLXArray,
        sigma: Float,
        encoderHiddenStates: MLXArray,
        tap: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let hidden = latents.expandedDimensions(axis: 2)
        let ts = MLXArray([sigma])
        let out5D = callAsFunction(
            hiddenStates: hidden,
            timestep: ts,
            encoderHiddenStates: encoderHiddenStates,
            tap: tap
        )
        let out = out5D.squeezed(axis: 2)
        tap?("out", out)
        return out
    }
}
