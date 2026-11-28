import Foundation
import MLX
import MLXNN

/// Intermediate stage outputs tapped during `MossTransformer.forwardWithStages` for parity tests.
public struct MossTransformerStages {
    public let modulation: MLXArray
    public let head: MLXArray
    public let videoIn: MLXArray
    public let rope: MLXArray
    public let textIn: MLXArray
    public let tappedLayers: [Int: MLXArray]
    public let finalNorm: MLXArray
    public let out: MLXArray
}

/// 4.9B single-stream MOSS-Image diffusion transformer (42 layers, 24 heads, dim 3072, ffn 8192).
///
/// Matches `mflux/models/moss_image/model/moss_image_transformer/moss_image_transformer.py`.
public final class MossTransformer {
    public let dim: Int
    public let ffnDim: Int
    public let numHeads: Int
    public let numLayers: Int
    public let textDim: Int
    public let freqDim: Int
    public let latentChannels: Int
    public let consumedWeightCount: Int

    private let videoEmbedder: QuantizedLinear
    private let textEmbedder: MossTextProjection
    private let rope: MossRoPE
    private let timeEmb0: QuantizedLinear
    private let timeEmb2: QuantizedLinear
    private let sharedBlockModulation: QuantizedLinear
    private let layers: [MossBlock]
    private let finalNormVideoWeight: MLXArray
    private let finalLinearVideo: QuantizedLinear
    private let videoHeadModulation: QuantizedLinear
    private let modulationDType: DType

    public init(
        store: QuantizedWeightStore,
        dim: Int = MossConstants.dim,
        ffnDim: Int = MossConstants.ffnDim,
        numHeads: Int = MossConstants.numHeads,
        numLayers: Int = MossConstants.numLayers,
        textDim: Int = MossConstants.textDim,
        freqDim: Int = MossConstants.freqDim,
        latentChannels: Int = MossConstants.latentChannels,
        ropeBase: Double = MossConstants.ropeBase
    ) throws {
        self.dim = dim
        self.ffnDim = ffnDim
        self.numHeads = numHeads
        self.numLayers = numLayers
        self.textDim = textDim
        self.freqDim = freqDim
        self.latentChannels = latentChannels

        self.videoEmbedder = try store.takeLinear("video_embedder", inFeatures: latentChannels, outFeatures: dim, hasBias: true)
        self.textEmbedder = try MossTextProjection(
            store: store,
            prefix: "text_embedder",
            textDim: textDim,
            dim: dim,
            ffnDim: ffnDim,
            heads: numHeads
        )
        self.rope = MossRoPE(headDim: dim / numHeads, base: ropeBase)
        self.timeEmb0 = try store.takeLinear("time_embedding.0", inFeatures: freqDim, outFeatures: dim, hasBias: true)
        self.timeEmb2 = try store.takeLinear("time_embedding.2", inFeatures: dim, outFeatures: dim, hasBias: true)
        self.sharedBlockModulation = try store.takeLinear("shared_block_modulation", inFeatures: dim, outFeatures: 6 * dim, hasBias: true)
        self.modulationDType = self.sharedBlockModulation.dtype

        var builtLayers: [MossBlock] = []
        builtLayers.reserveCapacity(numLayers)
        for i in 0 ..< numLayers {
            builtLayers.append(try MossBlock(store: store, prefix: "layers.\(i)", dim: dim, ffnDim: ffnDim, heads: numHeads))
        }
        self.layers = builtLayers

        self.finalNormVideoWeight = try store.takeDense("final_norm_video.weight", shape: [dim])
        self.finalLinearVideo = try store.takeLinear("final_linear_video", inFeatures: dim, outFeatures: latentChannels, hasBias: false)
        self.videoHeadModulation = try store.takeLinear("video_head_modulation", inFeatures: dim, outFeatures: 2 * dim, hasBias: true)

        // Derived RoPE frequency bands are computed on host float64 -> float32.
        store.skip(prefix: "rope.bands")
        self.consumedWeightCount = try store.finish()
    }

    public convenience init(
        directory: URL,
        quantizeBits: Int? = nil,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize
    ) throws {
        let shardURLs = try QuantizedWeightStore.resolveShardURLs(directory: directory)
        let store = try QuantizedWeightStore.loadShards(
            shardURLs: shardURLs,
            quantize8Bit: quantizeBits != nil,
            groupSize: groupSize,
            bits: quantizeBits ?? QuantizedWeightStore.defaultBits,
            isKeyNeeded: { key in key != "rope.bands" },
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(
                    family: .moss,
                    component: .transformer,
                    key: key,
                    shape: shape,
                    groupSize: groupSize
                )
            },
            denseDType: { _ in .bfloat16 }
        )
        try self.init(store: store)
    }

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 }
        )
        try self.init(store: store)
    }

    private func timeEmbedding(timestep: Float) -> MLXArray {
        let half = freqDim / 2
        let t = Double(timestep)
        var values = [Float](repeating: 0, count: freqDim)
        for k in 0 ..< half {
            let phase = t * Foundation.pow(10_000.0, -Double(k) / Double(half))
            values[k] = Float(Foundation.cos(phase))
            values[half + k] = Float(Foundation.sin(phase))
        }
        var time = MLXArray(values, [1, freqDim]).asType(modulationDType)
        time = timeEmb0(time)
        time = silu(time)
        time = timeEmb2(time)
        return time
    }

    private func modulation(timestep: Float, batch: Int) -> (MLXArray, MLXArray) {
        let time = timeEmbedding(timestep: timestep)
        let mod = sharedBlockModulation(time).reshaped(1, 6, dim)
        let head = videoHeadModulation(time).reshaped(1, 2, dim)
        if batch == 1 {
            return (mod, head)
        }
        return (broadcast(mod, to: [batch, 6, dim]), broadcast(head, to: [batch, 2, dim]))
    }

    /// Forward pass matching `MOSSImageTransformer.__call__`.
    ///
    /// - Parameters:
    ///   - hiddenStates: `[B, 128, H, W]` packed latents.
    ///   - timestep: scalar timestep (`sigma * 1000`).
    ///   - encoderHiddenStates: `[B, S, 4096]` Qwen3.5 text embeddings.
    ///   - skipLayers: 0-based layer indices skipped during the forward pass (default `[22]` for negative CFG).
    public func callAsFunction(
        hiddenStates: MLXArray,
        timestep: Float,
        encoderHiddenStates: MLXArray,
        skipLayers: Set<Int> = []
    ) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let channels = hiddenStates.dim(1)
        let height = hiddenStates.dim(2)
        let width = hiddenStates.dim(3)
        let numVideo = height * width

        let (mod, head) = modulation(timestep: timestep, batch: batch)
        var video = hiddenStates.reshaped(batch, channels, numVideo).transposed(0, 2, 1)
        video = videoEmbedder(video.asType(mod.dtype))
        let ropeEmb = rope(height: height, width: width, textLength: encoderHiddenStates.dim(1), dtype: video.dtype)
        let textRope = ropeEmb[0..., numVideo..., 0...]
        let text = textEmbedder(encoderHiddenStates, rope: textRope)

        var x = concatenated([video, text], axis: 1)
        for (index, layer) in layers.enumerated() {
            if !skipLayers.contains(index) {
                x = layer(x, rope: ropeEmb, modulation: mod)
            }
        }

        let videoOut = x[0..., 0 ..< numVideo, 0...]
        var normed = MLXFast.rmsNorm(videoOut, weight: finalNormVideoWeight, eps: 1e-6)
        normed = normed * (Float(1.0) + head[0..., 1 ..< 2, 0...]) + head[0..., 0 ..< 1, 0...]
        let projected = finalLinearVideo(normed)
        return projected.transposed(0, 2, 1).reshaped(batch, channels, height, width)
    }

    /// Forward pass returning intermediate stages for parity verification.
    public func forwardWithStages(
        hiddenStates: MLXArray,
        timestep: Float,
        encoderHiddenStates: MLXArray,
        skipLayers: Set<Int> = [],
        tapLayers: Set<Int> = [0, 1, 21, 22, 23, 41]
    ) -> MossTransformerStages {
        let batch = hiddenStates.dim(0)
        let channels = hiddenStates.dim(1)
        let height = hiddenStates.dim(2)
        let width = hiddenStates.dim(3)
        let numVideo = height * width

        let (mod, head) = modulation(timestep: timestep, batch: batch)
        var video = hiddenStates.reshaped(batch, channels, numVideo).transposed(0, 2, 1)
        video = videoEmbedder(video.asType(mod.dtype))
        let ropeEmb = rope(height: height, width: width, textLength: encoderHiddenStates.dim(1), dtype: video.dtype)
        let textRope = ropeEmb[0..., numVideo..., 0...]
        let text = textEmbedder(encoderHiddenStates, rope: textRope)

        var x = concatenated([video, text], axis: 1)
        var tapped: [Int: MLXArray] = [:]
        for (index, layer) in layers.enumerated() {
            if !skipLayers.contains(index) {
                x = layer(x, rope: ropeEmb, modulation: mod)
            }
            if tapLayers.contains(index) {
                tapped[index] = x
            }
        }

        let videoOut = x[0..., 0 ..< numVideo, 0...]
        var normed = MLXFast.rmsNorm(videoOut, weight: finalNormVideoWeight, eps: 1e-6)
        normed = normed * (Float(1.0) + head[0..., 1 ..< 2, 0...]) + head[0..., 0 ..< 1, 0...]
        let projected = finalLinearVideo(normed)
        let out = projected.transposed(0, 2, 1).reshaped(batch, channels, height, width)
        return MossTransformerStages(
            modulation: mod,
            head: head,
            videoIn: video,
            rope: ropeEmb,
            textIn: text,
            tappedLayers: tapped,
            finalNorm: normed,
            out: out
        )
    }
}
