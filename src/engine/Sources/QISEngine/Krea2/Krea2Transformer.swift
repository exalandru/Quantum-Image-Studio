import Foundation
import MLX

/// Architecture parameters for `Krea2Transformer`.
public struct Krea2TransformerConfig: Sendable {
    public let features: Int
    public let tdim: Int
    public let txtdim: Int
    public let heads: Int
    public let kvheads: Int
    public let multiplier: Int
    public let layers: Int
    public let patch: Int
    public let channels: Int
    public let theta: Float
    public let txtlayers: Int
    public let txtheads: Int
    public let txtkvheads: Int

    public static let krea2 = Krea2TransformerConfig(
        features: 6144,
        tdim: 256,
        txtdim: 2560,
        heads: 48,
        kvheads: 12,
        multiplier: 4,
        layers: 28,
        patch: 2,
        channels: 16,
        theta: 1000,
        txtlayers: 12,
        txtheads: 20,
        txtkvheads: 20
    )
}

/// Intermediate tensors recorded during `Krea2Transformer.forwardWithTrace(...)` for parity checks.
public struct Krea2TransformerTrace {
    public let imgFirst: MLXArray
    public let tEmbedding: MLXArray
    public let tMLP: MLXArray
    public let tVec: MLXArray
    public let txtFusion: MLXArray
    public let txtMLP: MLXArray
    public let freqs: MLXArray
    public let blocks: [Int: MLXArray]
    public let v: MLXArray
}

/// Direct MLX Swift port of `Krea2Transformer` (`mflux/models/krea2/model/krea2_transformer/transformer.py`).
/// Runs uncompiled in bfloat16 (matching `turbo.safetensors` loaded with `ModelConfig.precision = mx.bfloat16`).
public final class Krea2Transformer {
    public let config: Krea2TransformerConfig

    let peEmbedder: Krea2RopeEmbedder
    let first: Krea2Linear
    let blocks: [SingleStreamBlock]
    let tmlp: Krea2TimestepMLP
    let tproj: Krea2TimestepProj
    let txtfusion: TextFusionTransformer
    let txtmlp: Krea2TextMLP
    let last: Krea2LastLayer

    public init(store: WeightStore, config: Krea2TransformerConfig = .krea2) throws {
        self.config = config
        let headDim = config.features / config.heads
        let axes = [
            headDim - 12 * (headDim / 16),
            6 * (headDim / 16),
            6 * (headDim / 16),
        ]
        self.peEmbedder = Krea2RopeEmbedder(headDim: headDim, theta: config.theta, axesDim: axes)
        self.first = Krea2Linear(
            weight: try store.take("first.weight", shape: [config.features, config.channels * config.patch * config.patch]).asType(.bfloat16),
            bias: try store.take("first.bias", shape: [config.features]).asType(.bfloat16)
        )
        var loadedBlocks: [SingleStreamBlock] = []
        loadedBlocks.reserveCapacity(config.layers)
        for i in 0 ..< config.layers {
            try loadedBlocks.append(
                SingleStreamBlock(
                    store: store,
                    prefix: "blocks.\(i)",
                    features: config.features,
                    heads: config.heads,
                    multiplier: config.multiplier,
                    kvheads: config.kvheads
                )
            )
        }
        self.blocks = loadedBlocks
        self.tmlp = try Krea2TimestepMLP(store: store, tdim: config.tdim, features: config.features)
        self.tproj = try Krea2TimestepProj(store: store, features: config.features)
        self.txtfusion = try TextFusionTransformer(
            store: store,
            prefix: "txtfusion",
            numTxtLayers: config.txtlayers,
            txtDim: config.txtdim,
            heads: config.txtheads,
            multiplier: config.multiplier,
            kvheads: config.txtkvheads
        )
        self.txtmlp = try Krea2TextMLP(store: store, txtDim: config.txtdim, features: config.features)
        self.last = try Krea2LastLayer(
            store: store,
            features: config.features,
            patch: config.patch,
            channels: config.channels
        )
    }

    public convenience init(safetensors url: URL, config: Krea2TransformerConfig = .krea2) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
        try store.finish()
    }

    public init(quantizedStore: QuantizedWeightStore, config: Krea2TransformerConfig = .krea2) throws {
        self.config = config
        let headDim = config.features / config.heads
        let axes = [
            headDim - 12 * (headDim / 16),
            6 * (headDim / 16),
            6 * (headDim / 16),
        ]
        self.peEmbedder = Krea2RopeEmbedder(headDim: headDim, theta: config.theta, axesDim: axes)
        self.first = try Krea2Linear(
            quantizedStore: quantizedStore,
            prefix: "first",
            inFeatures: config.channels * config.patch * config.patch,
            outFeatures: config.features,
            hasBias: true
        )
        var loadedBlocks: [SingleStreamBlock] = []
        loadedBlocks.reserveCapacity(config.layers)
        for i in 0 ..< config.layers {
            try loadedBlocks.append(
                SingleStreamBlock(
                    quantizedStore: quantizedStore,
                    prefix: "blocks.\(i)",
                    features: config.features,
                    heads: config.heads,
                    multiplier: config.multiplier,
                    kvheads: config.kvheads
                )
            )
        }
        self.blocks = loadedBlocks
        self.tmlp = try Krea2TimestepMLP(quantizedStore: quantizedStore, tdim: config.tdim, features: config.features)
        self.tproj = try Krea2TimestepProj(quantizedStore: quantizedStore, features: config.features)
        self.txtfusion = try TextFusionTransformer(
            quantizedStore: quantizedStore,
            prefix: "txtfusion",
            numTxtLayers: config.txtlayers,
            txtDim: config.txtdim,
            heads: config.txtheads,
            multiplier: config.multiplier,
            kvheads: config.txtkvheads
        )
        self.txtmlp = try Krea2TextMLP(quantizedStore: quantizedStore, txtDim: config.txtdim, features: config.features)
        self.last = try Krea2LastLayer(
            quantizedStore: quantizedStore,
            features: config.features,
            patch: config.patch,
            channels: config.channels
        )
    }

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Krea2TransformerConfig = .krea2
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 }
        )
        try self.init(quantizedStore: store, config: config)
        try store.finish()
    }

    // MARK: LoRA

    /// Every Linear a LoRA can target, by engine module name (the names of `Krea2LoRAModules.table`).
    func loraModules() -> [String: Krea2Linear] {
        var m: [String: Krea2Linear] = [
            "first": first,
            "last.linear": last.linear,
            "tmlp.0": tmlp.linearIn,
            "tmlp.2": tmlp.linearOut,
            "tproj.1": tproj.linear,
            "txtmlp.1": txtmlp.linearIn,
            "txtmlp.3": txtmlp.linearOut,
            "txtfusion.projector": txtfusion.projector,
        ]
        func block(_ prefix: String, _ attn: Krea2Attention, _ mlp: Krea2SwiGLU) {
            m["\(prefix).attn.wq"] = attn.wq
            m["\(prefix).attn.wk"] = attn.wk
            m["\(prefix).attn.wv"] = attn.wv
            m["\(prefix).attn.gate"] = attn.gate
            m["\(prefix).attn.wo"] = attn.wo
            m["\(prefix).mlp.gate"] = mlp.gate
            m["\(prefix).mlp.up"] = mlp.up
            m["\(prefix).mlp.down"] = mlp.down
        }
        for (i, b) in blocks.enumerated() { block("blocks.\(i)", b.attn, b.mlp) }
        for (i, b) in txtfusion.layerwiseBlocks.enumerated() { block("txtfusion.layerwise_blocks.\(i)", b.attn, b.mlp) }
        for (i, b) in txtfusion.refinerBlocks.enumerated() { block("txtfusion.refiner_blocks.\(i)", b.attn, b.mlp) }
        return m
    }

    /// Replaces the LoRA set of the transformer (previous adapters are dropped; the base weights are untouched). A LoRA with
    /// weight 0 is not attached at all, so its output is bit-identical to running without it. An adapter module this transformer
    /// does not have, or whose factors do not fit the module, is a `QISWeightsError` naming it.
    public func setLoRAs(_ loras: [(adapter: Krea2LoRAAdapter, weight: Float)]) throws {
        let targets = loraModules()
        var bindings: [String: [Krea2LoRABinding]] = [:]
        for (adapter, weight) in loras {
            for (module, factors) in adapter.modules.sorted(by: { $0.key < $1.key }) {
                guard let linear = targets[module] else {
                    throw QISWeightsError("lora \(adapter.modelId): unknown module \(module) (not a Linear of this transformer)")
                }
                if let dims = linear.dims {
                    guard factors.a.dim(1) == dims.in, factors.b.dim(0) == dims.out, factors.a.dim(0) == factors.b.dim(1) else {
                        throw QISWeightsError(
                            "lora \(adapter.modelId): shape mismatch for \(module): expected A [r, \(dims.in)] and B [\(dims.out), r], got \(factors.a.shape) and \(factors.b.shape)"
                        )
                    }
                }
                if weight != 0 { bindings[module, default: []].append(Krea2LoRABinding(factors: factors, scale: weight)) }
            }
        }
        for (name, linear) in targets { linear.setAdapters(bindings[name] ?? []) }
    }

    public func callAsFunction(
        hiddenStates: MLXArray,
        timestep: MLXArray,
        context: MLXArray,
        attentionMask: MLXArray? = nil
    ) -> MLXArray {
        forwardWithTrace(
            hiddenStates: hiddenStates,
            timestep: timestep,
            context: context,
            attentionMask: attentionMask,
            recordBlocks: []
        ).v
    }

    public func forwardWithTrace(
        hiddenStates: MLXArray,
        timestep: MLXArray,
        context: MLXArray,
        attentionMask: MLXArray? = nil,
        recordBlocks: Set<Int>
    ) -> Krea2TransformerTrace {
        let bs = hiddenStates.dim(0)
        let c = hiddenStates.dim(1)
        let hOrig = hiddenStates.dim(2)
        let wOrig = hiddenStates.dim(3)
        let patch = config.patch

        let x = Self.padToMultiple(hiddenStates, patch: patch)
        let h = x.dim(2)
        let w = x.dim(3)
        let hPatch = h / patch
        let wPatch = w / patch

        let unpackedCtx = unpackContext(context)

        // Patchify: (b, c, h*ph, w*pw) -> (b, h*w, c*ph*pw)
        let imgPatched = x
            .reshaped(bs, c, hPatch, patch, wPatch, patch)
            .transposed(0, 2, 4, 1, 3, 5)
            .reshaped(bs, hPatch * wPatch, c * patch * patch)
        let imgFirst = first(imgPatched)

        let tEmbedding = Krea2TimestepMLP.timestepEmbedding(timestep, dim: config.tdim)
            .expandedDimensions(axis: 1)
            .asType(imgFirst.dtype)
        let tMLP = tmlp(tEmbedding)
        let tVec = tproj(tMLP)

        let txtFusion = txtfusion(unpackedCtx, mask: nil)
        let txtMLP = txtmlp(txtFusion)

        let txtlen = txtMLP.dim(1)
        let imglen = imgFirst.dim(1)
        var combined = concatenated([txtMLP, imgFirst], axis: 1)

        // Position ids: text at (0,0,0); image at (0, h_idx, w_idx).
        let txtpos = MLXArray.zeros([bs, txtlen, 3], dtype: .float32)
        let hRange = MLXArray(Array(0 ..< hPatch).map { Float($0) })
        let wRange = MLXArray(Array(0 ..< wPatch).map { Float($0) })
        let grid = meshGrid([hRange, wRange], indexing: .ij)
        let gh = grid[0]
        let gw = grid[1]
        let imgids = stacked([MLXArray.zeros(like: gh), gh, gw], axis: -1).reshaped(1, hPatch * wPatch, 3)
        let imgpos = broadcast(imgids, to: [bs, hPatch * wPatch, 3])
        let pos = concatenated([txtpos, imgpos], axis: 1)
        let freqs = peEmbedder(pos)

        var recordedBlocks: [Int: MLXArray] = [:]
        for (i, block) in blocks.enumerated() {
            combined = block(combined, vec: tVec, freqs: freqs, mask: attentionMask)
            if recordBlocks.contains(i) {
                eval(combined)
                recordedBlocks[i] = combined
            }
        }

        let finalOut = last(combined, tvec: tMLP)
        var out = finalOut[0..., txtlen ..< (txtlen + imglen), 0...]
        // Unpatchify: (b, h*w, c*ph*pw) -> (b, c, h*ph, w*pw)
        out = out
            .reshaped(bs, hPatch, wPatch, config.channels, patch, patch)
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped(bs, config.channels, h, w)
        let v = out[0..., 0..., 0 ..< hOrig, 0 ..< wOrig]

        return Krea2TransformerTrace(
            imgFirst: imgFirst,
            tEmbedding: tEmbedding,
            tMLP: tMLP,
            tVec: tVec,
            txtFusion: txtFusion,
            txtMLP: txtMLP,
            freqs: freqs,
            blocks: recordedBlocks,
            v: v
        )
    }

    private func unpackContext(_ context: MLXArray) -> MLXArray {
        let b = context.dim(0)
        let seq = context.dim(1)
        let fused = context.dim(2)
        precondition(
            fused == config.txtlayers * config.txtdim,
            "Krea2 expects conditioning with \(config.txtlayers)x\(config.txtdim)=\(config.txtlayers * config.txtdim) features, got \(fused)"
        )
        return context.reshaped(b, seq, config.txtlayers, config.txtdim)
    }

    private static func padToMultiple(_ x: MLXArray, patch: Int) -> MLXArray {
        let h = x.dim(2)
        let w = x.dim(3)
        let padH = (patch - h % patch) % patch
        let padW = (patch - w % patch) % patch
        if padH == 0 && padW == 0 {
            return x
        }
        return padded(x, widths: [.init((0, 0)), .init((0, 0)), .init((0, padH)), .init((0, padW))])
    }
}
