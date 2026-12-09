import Foundation
import MLX

/// Native MLX-Swift port of `Fibo2Transformer` (`mflux/models/fibo2/model/fibo2_transformer/fibo2_transformer.py`):
/// 2-layer noise refiner + 2-layer Perceiver resampler (256..512 gist tokens) + 44 single-stream
/// Z-Image blocks with gated cross-attention text injection at layers `[6, 14, 22, 30, 38]`.
public final class Fibo2Transformer {
    public let config: Fibo2TransformerConfig
    let xEmbedder: Fibo2Linear
    let tEmbedder: Fibo2TimestepEmbedder
    let ropeEmbedder: Fibo2RopeEmbedder
    let noiseRefiner: [Fibo2TransformerBlock]
    let perceiver: Fibo2Perceiver
    let layers: [Fibo2TransformerBlock]
    let finalLayer: Fibo2FinalLayer
    private let injectionBundleIndex: [Int: Int]

    public init(store: WeightStore, config: Fibo2TransformerConfig = .default) throws {
        self.config = config
        self.xEmbedder = try Fibo2Linear(
            store: store,
            prefix: "x_embedder",
            inFeatures: config.patchFeatureDim,
            outFeatures: config.dim,
            bias: true
        )
        self.tEmbedder = try Fibo2TimestepEmbedder(
            store: store,
            prefix: "t_embedder",
            outSize: config.timeEmbDim,
            midSize: 1024
        )
        self.ropeEmbedder = Fibo2RopeEmbedder(
            theta: config.ropeTheta,
            axesDims: config.axesDims,
            axesLens: config.axesLens
        )

        var refiner: [Fibo2TransformerBlock] = []
        refiner.reserveCapacity(config.nRefinerLayers)
        for i in 0 ..< config.nRefinerLayers {
            refiner.append(try Fibo2TransformerBlock(store: store, prefix: "noise_refiner.\(i)", config: config, hasCrossAttention: false))
        }
        self.noiseRefiner = refiner

        self.perceiver = try Fibo2Perceiver(store: store, prefix: "perceiver", config: config)

        let injectionSet = Set(config.injectionLayerIds)
        var blocks: [Fibo2TransformerBlock] = []
        blocks.reserveCapacity(config.nLayers)
        for i in 0 ..< config.nLayers {
            blocks.append(try Fibo2TransformerBlock(
                store: store,
                prefix: "layers.\(i)",
                config: config,
                hasCrossAttention: injectionSet.contains(i)
            ))
        }
        self.layers = blocks
        self.finalLayer = try Fibo2FinalLayer(
            store: store,
            prefix: "final_layer",
            hiddenSize: config.dim,
            outChannels: config.patchFeatureDim,
            timeEmbDim: config.timeEmbDim
        )

        var bundleMap: [Int: Int] = [:]
        for (idx, layerId) in config.injectionLayerIds.enumerated() {
            bundleMap[layerId] = idx + 1
        }
        self.injectionBundleIndex = bundleMap
    }

    public init(quantizedStore: QuantizedWeightStore, config: Fibo2TransformerConfig = .default) throws {
        self.config = config
        self.xEmbedder = try Fibo2Linear(
            quantizedStore: quantizedStore,
            prefix: "x_embedder",
            inFeatures: config.patchFeatureDim,
            outFeatures: config.dim,
            bias: true
        )
        self.tEmbedder = try Fibo2TimestepEmbedder(
            quantizedStore: quantizedStore,
            prefix: "t_embedder",
            outSize: config.timeEmbDim,
            midSize: 1024
        )
        self.ropeEmbedder = Fibo2RopeEmbedder(
            theta: config.ropeTheta,
            axesDims: config.axesDims,
            axesLens: config.axesLens
        )

        var refiner: [Fibo2TransformerBlock] = []
        refiner.reserveCapacity(config.nRefinerLayers)
        for i in 0 ..< config.nRefinerLayers {
            refiner.append(try Fibo2TransformerBlock(quantizedStore: quantizedStore, prefix: "noise_refiner.\(i)", config: config, hasCrossAttention: false))
        }
        self.noiseRefiner = refiner

        self.perceiver = try Fibo2Perceiver(quantizedStore: quantizedStore, prefix: "perceiver", config: config)

        let injectionSet = Set(config.injectionLayerIds)
        var blocks: [Fibo2TransformerBlock] = []
        blocks.reserveCapacity(config.nLayers)
        for i in 0 ..< config.nLayers {
            blocks.append(try Fibo2TransformerBlock(
                quantizedStore: quantizedStore,
                prefix: "layers.\(i)",
                config: config,
                hasCrossAttention: injectionSet.contains(i)
            ))
        }
        self.layers = blocks
        self.finalLayer = try Fibo2FinalLayer(
            quantizedStore: quantizedStore,
            prefix: "final_layer",
            hiddenSize: config.dim,
            outChannels: config.patchFeatureDim,
            timeEmbDim: config.timeEmbDim
        )

        var bundleMap: [Int: Int] = [:]
        for (idx, layerId) in config.injectionLayerIds.enumerated() {
            bundleMap[layerId] = idx + 1
        }
        self.injectionBundleIndex = bundleMap
    }

    /// Loads unquantized bf16 weights from a diffusers `transformer/` directory.
    public convenience init(directory: URL, config: Fibo2TransformerConfig = .default) throws {
        let shards = try Self.discoverShards(in: directory)
        let store = try WeightStore(safetensors: shards)
        try self.init(store: store, config: config)
        try store.finish()
    }

    /// Loads and quantizes on the fly (used by converter round-trip parity tests).
    public convenience init(
        directory: URL,
        quantizeBits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Fibo2TransformerConfig = .default
    ) throws {
        let shards = try Self.discoverShards(in: directory)
        let store = try QuantizedWeightStore.loadShards(
            shardURLs: shards,
            quantize8Bit: true,
            groupSize: groupSize,
            bits: quantizeBits,
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(
                    family: .fibo2,
                    component: .transformerDev,
                    key: key,
                    shape: shape,
                    groupSize: groupSize
                )
            }
        )
        try self.init(quantizedStore: store, config: config)
        try store.finish()
    }

    /// Loads prequantized shards from a converted QIS model directory.
    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Fibo2TransformerConfig = .default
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

    public static func discoverShards(in directory: URL) throws -> [URL] {
        let fm = FileManager.default
        let items = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !items.isEmpty else {
            throw QISWeightsError("no .safetensors file in \(directory.path)")
        }
        return items
    }

    public func callAsFunction(
        latents: MLXArray,
        sigma: MLXArray,
        encoderHiddenStates: MLXArray,
        contextLatents: [MLXArray] = []
    ) -> MLXArray {
        forwardInternal(
            latents: latents,
            sigma: sigma,
            encoderHiddenStates: encoderHiddenStates,
            contextLatents: contextLatents,
            trace: nil
        )
    }

    /// Forward pass returning intermediate stage tensors for parity verification.
    public func forwardTraced(
        latents: MLXArray,
        sigma: MLXArray,
        encoderHiddenStates: MLXArray,
        contextLatents: [MLXArray] = []
    ) -> (output: MLXArray, stages: [String: MLXArray]) {
        var stages: [String: MLXArray] = [:]
        let out = forwardInternal(
            latents: latents,
            sigma: sigma,
            encoderHiddenStates: encoderHiddenStates,
            contextLatents: contextLatents,
            trace: { name, value in stages[name] = value }
        )
        return (out, stages)
    }

    private func forwardInternal(
        latents: MLXArray,
        sigma: MLXArray,
        encoderHiddenStates: MLXArray,
        contextLatents: [MLXArray],
        trace: ((String, MLXArray) -> Void)?
    ) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        let p = config.patchSize
        let hTokens = h / p
        let wTokens = w / p
        let numImageTokens = hTokens * wTokens

        let tNoisy = tEmbedder(sigma * config.tScale).asType(.bfloat16)
        let tClean = tEmbedder(MLXArray.zeros(like: sigma)).asType(.bfloat16)

        var tokenList = [patchify(latents)]
        for ctx in contextLatents {
            tokenList.append(patchify(ctx))
        }
        let allTokens = tokenList.count == 1 ? tokenList[0] : concatenated(tokenList, axis: 1)
        var hiddenStates = xEmbedder(allTokens.asType(.bfloat16))

        let imagePosIds = imagePositionIds(latents: latents, contextLatents: contextLatents)
        let imageFreqs = ropeEmbedder(imagePosIds)

        trace?("t_noisy", tNoisy)
        trace?("t_clean", tClean)
        trace?("x_embed", hiddenStates)
        trace?("image_pos_ids", imagePosIds)
        trace?("image_freqs", imageFreqs)

        let refinerNoiseMask: MLXArray? = contextLatents.isEmpty
            ? nil
            : Self.noiseMask(batchSize: b, seqLen: hiddenStates.dim(1), start: 0, length: numImageTokens)
        for (idx, block) in noiseRefiner.enumerated() {
            hiddenStates = block(
                hiddenStates,
                freqsCis: imageFreqs,
                tNoisy: tNoisy,
                tClean: tClean,
                noiseMask: refinerNoiseMask
            )
            trace?("refiner_\(idx)", hiddenStates)
        }

        let numGistTokens = perceiver.gistCount(textLength: encoderHiddenStates.dim(2))
        let gist = perceiver(encoderHiddenStates[0..., 0, 0..., 0...], numGistTokens: numGistTokens)
        let gistFreqs = ropeEmbedder(Self.coordinateGrid(size: (numGistTokens, 1, 1), start: (1, 0, 0)))
        trace?("gist", gist)
        trace?("gist_freqs", gistFreqs)

        hiddenStates = concatenated([gist, hiddenStates], axis: 1)
        let freqsCis = concatenated([gistFreqs, imageFreqs], axis: 0)
        let mask = Self.noiseMask(
            batchSize: b,
            seqLen: hiddenStates.dim(1),
            start: numGistTokens,
            length: numImageTokens
        )

        let tapLayers: Set<Int> = [0, 6, 14, 22, 30, 38, 43]
        for (layerId, block) in layers.enumerated() {
            let textBundle: MLXArray? = injectionBundleIndex[layerId].map { encoderHiddenStates[0..., $0, 0..., 0...] }
            hiddenStates = block(
                hiddenStates,
                freqsCis: freqsCis,
                tNoisy: tNoisy,
                tClean: tClean,
                noiseMask: mask,
                encoderHiddenStates: textBundle
            )
            if trace != nil, tapLayers.contains(layerId) {
                trace?(String(format: "layer_%02d", layerId), hiddenStates)
            }
        }

        let imageSlice = hiddenStates[0..., numGistTokens ..< (numGistTokens + numImageTokens), 0...]
        let finalOut = finalLayer(imageSlice, c: tNoisy)
        trace?("final_out", finalOut)

        let out = finalOut
            .reshaped(b, hTokens, wTokens, c, p, p)
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped(b, c, h, w)
        trace?("out", out)
        return out
    }

    func imagePositionIds(latents: MLXArray, contextLatents: [MLXArray]) -> MLXArray {
        let imagePlane = config.maxNumGistTokens + 1
        let p = config.patchSize
        var grids: [MLXArray] = [
            Self.coordinateGrid(size: (1, latents.dim(2) / p, latents.dim(3) / p), start: (imagePlane, 0, 0)),
        ]
        for (k, ctx) in contextLatents.enumerated() {
            grids.append(
                Self.coordinateGrid(size: (1, ctx.dim(2) / p, ctx.dim(3) / p), start: (imagePlane + 1 + k, 0, 0))
            )
        }
        return grids.count == 1 ? grids[0] : concatenated(grids, axis: 0)
    }

    private func patchify(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        let p = config.patchSize
        return latents
            .reshaped(b, c, h / p, p, w / p, p)
            .transposed(0, 2, 4, 1, 3, 5)
            .reshaped(b, (h / p) * (w / p), c * p * p)
    }

    private static func noiseMask(batchSize: Int, seqLen: Int, start: Int, length: Int) -> MLXArray {
        let positions = MLXArray(Int32(0) ..< Int32(seqLen))
        let mask = (positions .>= Int32(start)) .&& (positions .< Int32(start + length))
        return broadcast(mask.expandedDimensions(axis: 0), to: [batchSize, seqLen])
    }

    private static func coordinateGrid(size: (Int, Int, Int), start: (Int, Int, Int)) -> MLXArray {
        let (s0, s1, s2) = size
        let (x0, x1, x2) = start
        let count = s0 * s1 * s2
        var coords = [Int32](repeating: 0, count: count * 3)
        var idx = 0
        for i in 0 ..< s0 {
            for j in 0 ..< s1 {
                for k in 0 ..< s2 {
                    coords[idx + 0] = Int32(x0 + i)
                    coords[idx + 1] = Int32(x1 + j)
                    coords[idx + 2] = Int32(x2 + k)
                    idx += 3
                }
            }
        }
        return MLXArray(coords, [count, 3])
    }
}
