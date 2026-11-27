import Foundation
import MLX
import MLXNN

// MARK: - MiniMax-H3-Image VAE (2D ViT Decoder + 3D Causal CNN Encoder)

/// Direct port of diffusers `AutoencoderKLMiniMaxH3Image` (`autoencoder_kl_minimax_h3_image.py`).
///
/// Implements both the 2D ViT decoder (with default spatial tiling) and the 3D causal CNN encoder
/// (+ `quant_conv` and `post_quant_conv`), consuming all 511 keys of `vae_diffusers/diffusion_pytorch_model.safetensors`.
public final class H3ImageVAE {
    public let config: H3ImageVAEConfig
    public var useTiling: Bool = true
    public var tileSampleMinHeight: Int = 256
    public var tileSampleMinWidth: Int = 256
    public var tileSampleMinOverlapHeight: Int = 64
    public var tileSampleMinOverlapWidth: Int = 64

    public let consumedKeyCount: Int

    // Encoder
    private let encoder: H3VAEEncoder3D
    private let quantConvWeight: MLXArray  // [48, 1, 1, 1, 48]
    private let quantConvBias: MLXArray    // [48]

    // Decoder
    private let postQuantConvWeight: MLXArray  // [24, 24]
    private let postQuantConvBias: MLXArray    // [24]
    private let decoder: H3VAEViTDecoder2D

    public init(store: WeightStore, config: H3ImageVAEConfig = .default) throws {
        self.config = config
        let twoZ = 2 * config.latentChannels

        self.encoder = try H3VAEEncoder3D(store: store, prefix: "encoder", config: config)
        let qW = try store.take("quant_conv.weight", shape: [twoZ, twoZ, 1, 1, 1]).asType(.float32)
        self.quantConvWeight = qW.transposed(0, 2, 3, 4, 1)
        self.quantConvBias = try store.take("quant_conv.bias", shape: [twoZ]).asType(.float32)

        let pqW = try store.take("post_quant_conv.weight", shape: [config.latentChannels, config.latentChannels, 1, 1]).asType(.float32)
        self.postQuantConvWeight = pqW.reshaped(config.latentChannels, config.latentChannels)
        self.postQuantConvBias = try store.take("post_quant_conv.bias", shape: [config.latentChannels]).asType(.float32)
        self.decoder = try H3VAEViTDecoder2D(store: store, prefix: "decoder", config: config)

        try store.finish()
        self.consumedKeyCount = store.consumedCount
    }

    public convenience init(safetensors url: URL, config: H3ImageVAEConfig = .default) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
    }

    /// Denormalizes diffusion latents `(B, 24, H, W)` using `latents_mean` / `latents_std`
    /// before passing them to `decode(_:)`.
    public func denormalizeLatents(_ latents: MLXArray) -> MLXArray {
        let mean = MLXArray(config.latentsMean).reshaped(1, config.latentChannels, 1, 1)
        let std = MLXArray(config.latentsStd).reshaped(1, config.latentChannels, 1, 1)
        return latents.asType(.float32) * std + mean
    }

    /// Normalizes VAE-encoded latents `(B, 24, H, W)` into diffusion latent space.
    public func normalizeLatents(_ latents: MLXArray) -> MLXArray {
        let mean = MLXArray(config.latentsMean).reshaped(1, config.latentChannels, 1, 1)
        let std = MLXArray(config.latentsStd).reshaped(1, config.latentChannels, 1, 1)
        return (latents.asType(.float32) - mean) / std
    }

    /// Decodes VAE-space latents `(B, 24, H, W)` to ImageNet-normalized RGB `(B, 3, H*16, W*16)` float32.
    public func decode(_ z: MLXArray) -> MLXArray {
        let zF32 = z.asType(.float32)
        if !useTiling {
            return decodeSingleTile(zF32)
        }

        let ratio = config.spatialCompressionRatio
        let height = zF32.dim(2) * ratio
        let width = zF32.dim(3) * ratio
        let (yIndices, yLengths, yOverlaps) = splitTiles(
            length: height, tileSize: tileSampleMinHeight, minOverlap: tileSampleMinOverlapHeight
        )
        let (xIndices, xLengths, xOverlaps) = splitTiles(
            length: width, tileSize: tileSampleMinWidth, minOverlap: tileSampleMinOverlapWidth
        )

        var rows: [[MLXArray]] = []
        rows.reserveCapacity(yIndices.count)
        for (yPos, yLen) in zip(yIndices, yLengths) {
            let ly0 = yPos / ratio
            let ly1 = ly0 + yLen / ratio
            // All tiles in a row share the same height and width when tiled, so batch them when B == 1.
            let sameWidth = xLengths.allSatisfy { $0 == xLengths[0] }
            if zF32.dim(0) == 1 && sameWidth && xIndices.count > 1 {
                var tileBatch: [MLXArray] = []
                tileBatch.reserveCapacity(xIndices.count)
                for (xPos, xLen) in zip(xIndices, xLengths) {
                    let lx0 = xPos / ratio
                    let lx1 = lx0 + xLen / ratio
                    tileBatch.append(zF32[0..., 0..., ly0 ..< ly1, lx0 ..< lx1])
                }
                let stacked = concatenated(tileBatch, axis: 0)  // [numX, C, th, tw]
                let decodedBatch = decodeSingleTile(stacked)     // [numX, 3, th*16, tw*16]
                eval(decodedBatch)
                var row: [MLXArray] = []
                row.reserveCapacity(xIndices.count)
                for j in 0 ..< xIndices.count {
                    row.append(decodedBatch[j ..< (j + 1)])
                }
                rows.append(row)
            } else {
                var row: [MLXArray] = []
                row.reserveCapacity(xIndices.count)
                for (xPos, xLen) in zip(xIndices, xLengths) {
                    let lx0 = xPos / ratio
                    let lx1 = lx0 + xLen / ratio
                    let tile = zF32[0..., 0..., ly0 ..< ly1, lx0 ..< lx1]
                    let decoded = decodeSingleTile(tile)
                    eval(decoded)
                    row.append(decoded)
                }
                rows.append(row)
            }
        }
        return stitchTiles(rows, heightOverlaps: yOverlaps, widthOverlaps: xOverlaps)
    }

    /// Encodes ImageNet-normalized RGB `(B, 3, H, W)` to posterior moments `(B, 48, H/16, W/16)` float32.
    public func encodeMoments(_ x: MLXArray) -> MLXArray {
        let xF32 = x.asType(.float32)
        if !useTiling {
            return encodeSingleTile(xF32)
        }

        let ratio = config.spatialCompressionRatio
        let height = xF32.dim(2)
        let width = xF32.dim(3)
        let (yIndices, yLengths, yOverlaps) = splitTiles(
            length: height, tileSize: tileSampleMinHeight, minOverlap: tileSampleMinOverlapHeight
        )
        let (xIndices, xLengths, xOverlaps) = splitTiles(
            length: width, tileSize: tileSampleMinWidth, minOverlap: tileSampleMinOverlapWidth
        )

        var rows: [[MLXArray]] = []
        for (yPos, yLen) in zip(yIndices, yLengths) {
            var row: [MLXArray] = []
            for (xPos, xLen) in zip(xIndices, xLengths) {
                let tile = xF32[0..., 0..., yPos ..< (yPos + yLen), xPos ..< (xPos + xLen)]
                let enc = encodeSingleTile(tile)
                eval(enc)
                row.append(enc)
            }
            rows.append(row)
        }
        let latYOverlaps = yOverlaps.map { $0 / ratio }
        let latXOverlaps = xOverlaps.map { $0 / ratio }
        return stitchTiles(rows, heightOverlaps: latYOverlaps, widthOverlaps: latXOverlaps)
    }

    // MARK: - Single-tile encode/decode

    private func decodeSingleTile(_ z: MLXArray) -> MLXArray {
        // post_quant_conv is a 1x1 Conv2d over channels.
        let b = z.dim(0)
        let c = z.dim(1)
        let h = z.dim(2)
        let w = z.dim(3)
        let flat = z.transposed(0, 2, 3, 1).reshaped(b, h * w, c)
        let post = matmul(flat, postQuantConvWeight.transposed()) + postQuantConvBias
        return decoder(post, height: h, width: w)
    }

    private func encodeSingleTile(_ x: MLXArray) -> MLXArray {
        // x: [B, 3, H, W] -> [B, 3, 1, H, W] -> encoder -> quant_conv -> [:, :, -1]
        let x5D = x.expandedDimensions(axis: 2)
        let h = encoder(x5D)  // [B, 48, 1, H/16, W/16]
        // quant_conv is 1x1x1 Conv3d: MLX conv3d uses NDHWC
        let hNDHWC = h.transposed(0, 2, 3, 4, 1)
        let qNDHWC = conv3d(hNDHWC, quantConvWeight) + quantConvBias
        let q = qNDHWC.transposed(0, 4, 1, 2, 3)  // [B, 48, 1, H/16, W/16]
        return q[0..., 0..., q.dim(2) - 1, 0..., 0...]
    }

    // MARK: - Spatial Tiling (1:1 port of AutoencoderKLMiniMaxH3._split_tiles / _blend / _stitch_tiles)

    private func splitTiles(
        length: Int,
        tileSize: Int,
        minOverlap: Int
    ) -> (starts: [Int], lengths: [Int], overlaps: [Int]) {
        if tileSize >= length {
            return ([0], [length], [])
        }
        var numTiles = (length + tileSize - 1) / tileSize
        while tileSize * numTiles - minOverlap * (numTiles - 1) - length < 0 {
            numTiles += 1
        }
        var overlaps = [Int](repeating: minOverlap, count: numTiles - 1)
        let remaining = tileSize * numTiles - overlaps.reduce(0, +) - length
        let ratio = config.spatialCompressionRatio
        for i in 0 ..< (remaining / ratio) {
            overlaps[i % (numTiles - 1)] += ratio
        }
        var starts = [0]
        for i in 0 ..< (numTiles - 1) {
            starts.append(starts.last! + tileSize - overlaps[i])
        }
        return (starts, [Int](repeating: tileSize, count: numTiles), overlaps)
    }

    private func blend(_ a: MLXArray, _ b: MLXArray, blendExtent: Int, axis: Int) -> MLXArray {
        let dim = axis < 0 ? a.ndim + axis : axis
        let extent = min(a.dim(dim), b.dim(dim), blendExtent)
        let positions = MLXArray((0 ..< extent).map { Float($0) })
        var wShape = [Int](repeating: 1, count: a.ndim)
        wShape[dim] = extent
        let weightA = (Float(1.0) - positions / Float(extent)).reshaped(wShape)
        let weightB = (positions / Float(extent)).reshaped(wShape)

        let aSlice: MLXArray
        let bSlice: MLXArray
        let bRest: MLXArray?
        if dim == a.ndim - 2 {
            aSlice = a[.ellipsis, (a.dim(dim) - extent)..., 0...]
            bSlice = b[.ellipsis, 0 ..< extent, 0...]
            bRest = extent < b.dim(dim) ? b[.ellipsis, extent..., 0...] : nil
        } else {
            aSlice = a[.ellipsis, (a.dim(dim) - extent)...]
            bSlice = b[.ellipsis, 0 ..< extent]
            bRest = extent < b.dim(dim) ? b[.ellipsis, extent...] : nil
        }
        let blended = aSlice * weightA + bSlice * weightB
        if let rest = bRest {
            return concatenated([blended, rest], axis: dim)
        }
        return blended
    }

    private func stitchTiles(
        _ tiles: [[MLXArray]],
        heightOverlaps: [Int],
        widthOverlaps: [Int]
    ) -> MLXArray {
        var resultRows: [MLXArray] = []
        resultRows.reserveCapacity(tiles.count)
        for (i, row) in tiles.enumerated() {
            var resultRow: [MLXArray] = []
            resultRow.reserveCapacity(row.count)
            for (j, rawTile) in row.enumerated() {
                var tile = rawTile
                if i > 0 {
                    tile = blend(tiles[i - 1][j], tile, blendExtent: heightOverlaps[i - 1], axis: -2)
                }
                if j > 0 {
                    tile = blend(row[j - 1], tile, blendExtent: widthOverlaps[j - 1], axis: -1)
                }
                if i < tiles.count - 1 {
                    let keepH = tile.dim(-2) - heightOverlaps[i]
                    tile = tile[.ellipsis, 0 ..< keepH, 0...]
                }
                if j < row.count - 1 {
                    let keepW = tile.dim(-1) - widthOverlaps[j]
                    tile = tile[.ellipsis, 0 ..< keepW]
                }
                resultRow.append(tile)
            }
            resultRows.append(concatenated(resultRow, axis: -1))
        }
        return concatenated(resultRows, axis: -2)
    }
}

// MARK: - 2D ViT Decoder

private final class H3VAEDenseLinear {
    let weight: MLXArray
    let bias: MLXArray

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        self.weight = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(.float32)
        self.bias = try store.take("\(prefix).bias", shape: [outFeatures]).asType(.float32)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        matmul(x, weight.transposed()) + bias
    }
}

private final class H3VAERotaryPosEmbed2D {
    let invFreq: MLXArray  // [dim / 4]

    init(dim: Int, theta: Float = 100.0) {
        let numAxes = 2
        let count = dim / (2 * numAxes)
        let inv = (0 ..< count).map { k in
            Float(1.0) / powf(theta, Float(k) * Float(2 * numAxes) / Float(dim))
        }
        self.invFreq = MLXArray(inv)
    }

    /// `positionIds`: `[L, 2]` -> `(cos, sin)` each `[1, 1, L, dim]`, float32.
    func callAsFunction(_ positionIds: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let twoPi = Float(2.0 * Double.pi)
        let l = positionIds.dim(0)
        let angles = twoPi * positionIds.expandedDimensions(axis: -1) * invFreq.reshaped(1, 1, -1)  // [L, 2, F]
        let flat = angles.reshaped(l, -1)  // [L, 2*F]
        let tiled = concatenated([flat, flat], axis: -1).reshaped(1, 1, l, -1)  // [1, 1, L, 4*F]
        return (cos(tiled), sin(tiled))
    }
}

private final class H3VAETransformerBlock {
    let heads: Int
    let headDim: Int
    let eps: Float
    let scale: Float

    let norm1Weight: MLXArray
    let toQ: H3VAEDenseLinear
    let toK: H3VAEDenseLinear
    let toV: H3VAEDenseLinear
    let toOut: H3VAEDenseLinear
    let scale1: MLXArray

    let norm2Weight: MLXArray
    let ffFc1: H3VAEDenseLinear
    let ffFc2: H3VAEDenseLinear
    let scale2: MLXArray

    init(
        store: WeightStore,
        prefix: String,
        dim: Int,
        heads: Int,
        headDim: Int,
        ffnMult: Int,
        eps: Float
    ) throws {
        self.heads = heads
        self.headDim = headDim
        self.eps = eps
        self.scale = 1.0 / Float(headDim).squareRoot()
        let innerDim = heads * headDim
        let ffnDim = dim * ffnMult

        self.norm1Weight = try store.take("\(prefix).norm1.weight", shape: [dim]).asType(.float32)
        self.toQ = try H3VAEDenseLinear(store: store, prefix: "\(prefix).attn.to_q", inFeatures: dim, outFeatures: innerDim)
        self.toK = try H3VAEDenseLinear(store: store, prefix: "\(prefix).attn.to_k", inFeatures: dim, outFeatures: innerDim)
        self.toV = try H3VAEDenseLinear(store: store, prefix: "\(prefix).attn.to_v", inFeatures: dim, outFeatures: innerDim)
        self.toOut = try H3VAEDenseLinear(store: store, prefix: "\(prefix).attn.to_out.0", inFeatures: innerDim, outFeatures: dim)
        self.scale1 = try store.take("\(prefix).scale1", shape: [dim]).asType(.float32)

        self.norm2Weight = try store.take("\(prefix).norm2.weight", shape: [dim]).asType(.float32)
        self.ffFc1 = try H3VAEDenseLinear(store: store, prefix: "\(prefix).ff.net.0.proj", inFeatures: dim, outFeatures: 2 * ffnDim)
        self.ffFc2 = try H3VAEDenseLinear(store: store, prefix: "\(prefix).ff.net.2", inFeatures: ffnDim, outFeatures: dim)
        self.scale2 = try store.take("\(prefix).scale2", shape: [dim]).asType(.float32)
    }

    func callAsFunction(_ x: MLXArray, rotaryEmb: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)

        // Attention
        let h1 = MLXFast.rmsNorm(x, weight: norm1Weight, eps: eps)
        var q = toQ(h1).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)  // [B, H, L, D]
        var k = toK(h1).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let v = toV(h1).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)

        // Non-affine RMSNorm on Q and K
        let qkOnes = MLXArray.ones([headDim], dtype: .float32)
        q = MLXFast.rmsNorm(q, weight: qkOnes, eps: eps)
        k = MLXFast.rmsNorm(k, weight: qkOnes, eps: eps)

        // Partial RoPE on first `rotaryDim` channels
        let rotaryDim = rotaryEmb.cos.dim(-1)
        let half = rotaryDim / 2
        let qRot = q[.ellipsis, 0 ..< rotaryDim]
        let qPass = q[.ellipsis, rotaryDim...]
        let kRot = k[.ellipsis, 0 ..< rotaryDim]
        let kPass = k[.ellipsis, rotaryDim...]

        let qRotFlip = concatenated([-qRot[.ellipsis, half...], qRot[.ellipsis, 0 ..< half]], axis: -1)
        let kRotFlip = concatenated([-kRot[.ellipsis, half...], kRot[.ellipsis, 0 ..< half]], axis: -1)
        q = concatenated([qRot * rotaryEmb.cos + qRotFlip * rotaryEmb.sin, qPass], axis: -1)
        k = concatenated([kRot * rotaryEmb.cos + kRotFlip * rotaryEmb.sin, kPass], axis: -1)

        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        let attnOut = toOut(attn.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
        var out = x + attnOut * scale1

        // FeedForward (SwiGLU)
        let h2 = MLXFast.rmsNorm(out, weight: norm2Weight, eps: eps)
        let proj = ffFc1(h2)
        let ffHalf = proj.dim(-1) / 2
        let ffOut = ffFc2(proj[.ellipsis, 0 ..< ffHalf] * silu(proj[.ellipsis, ffHalf...]))
        out = out + ffOut * scale2
        return out
    }
}

private final class H3VAEViTDecoder2D {
    let patchSize: Int
    let outChannels: Int
    let numRegisterTokens: Int
    let normEps: Float

    let rope: H3VAERotaryPosEmbed2D
    let projIn: H3VAEDenseLinear
    let registerTokens: MLXArray  // [1, 4, dim]
    let blocks: [H3VAETransformerBlock]
    let normOutWeight: MLXArray
    let normOutBias: MLXArray
    let projOut: H3VAEDenseLinear

    init(store: WeightStore, prefix: String, config: H3ImageVAEConfig) throws {
        let dim = config.decoderNumAttentionHeads * config.decoderAttentionHeadDim
        self.patchSize = config.spatialCompressionRatio
        self.outChannels = config.outChannels
        self.numRegisterTokens = config.decoderNumRegisterTokens
        self.normEps = config.decoderNormEps

        let ropeDim = Int(Float(config.decoderAttentionHeadDim) * config.decoderRopeDimRatio)
        self.rope = H3VAERotaryPosEmbed2D(dim: ropeDim, theta: config.decoderRopeTheta)
        self.projIn = try H3VAEDenseLinear(store: store, prefix: "\(prefix).proj_in", inFeatures: config.latentChannels, outFeatures: dim)
        self.registerTokens = try store.take("\(prefix).register_tokens", shape: [1, numRegisterTokens, dim]).asType(.float32)

        var loadedBlocks: [H3VAETransformerBlock] = []
        loadedBlocks.reserveCapacity(config.decoderNumLayers)
        for i in 0 ..< config.decoderNumLayers {
            loadedBlocks.append(
                try H3VAETransformerBlock(
                    store: store,
                    prefix: "\(prefix).transformer_blocks.\(i)",
                    dim: dim,
                    heads: config.decoderNumAttentionHeads,
                    headDim: config.decoderAttentionHeadDim,
                    ffnMult: config.decoderFFNMult,
                    eps: config.decoderNormEps
                )
            )
        }
        self.blocks = loadedBlocks

        self.normOutWeight = try store.take("\(prefix).norm_out.weight", shape: [dim]).asType(.float32)
        self.normOutBias = try store.take("\(prefix).norm_out.bias", shape: [dim]).asType(.float32)
        self.projOut = try H3VAEDenseLinear(
            store: store,
            prefix: "\(prefix).proj_out",
            inFeatures: dim,
            outFeatures: outChannels * patchSize * patchSize
        )
    }

    /// `flatLatents`: `[B, H*W, 24]` after `post_quant_conv` -> `[B, 3, H*16, W*16]`.
    func callAsFunction(_ flatLatents: MLXArray, height: Int, width: Int) -> MLXArray {
        let b = flatLatents.dim(0)
        let numPatches = height * width
        var h = projIn(flatLatents)

        let reg = broadcast(registerTokens, to: [b, numRegisterTokens, h.dim(2)])
        let cls = MLXArray.zeros([b, 1, h.dim(2)], dtype: h.dtype)
        h = concatenated([h, reg, cls], axis: 1)

        // Build normalized 2D grid in [-1, 1) + 5 zero suffix positions
        var pos = [Float](repeating: 0, count: (numPatches + numRegisterTokens + 1) * 2)
        for y in 0 ..< height {
            let yCoord = Float(2.0 * (Double(y) + 0.5) / Double(height) - 1.0)
            for x in 0 ..< width {
                let xCoord = Float(2.0 * (Double(x) + 0.5) / Double(width) - 1.0)
                let idx = (y * width + x) * 2
                pos[idx] = yCoord
                pos[idx + 1] = xCoord
            }
        }
        let posIds = MLXArray(pos).reshaped(numPatches + numRegisterTokens + 1, 2)
        let rotaryEmb = rope(posIds)

        for block in blocks {
            h = block(h, rotaryEmb: rotaryEmb)
        }

        h = MLXFast.layerNorm(h, weight: normOutWeight, bias: normOutBias, eps: normEps)
        h = projOut(h)[0..., 0 ..< numPatches, 0...]

        let reshaped = h.reshaped(b, height, width, outChannels, patchSize, patchSize)
        return reshaped.transposed(0, 3, 1, 4, 2, 5).reshaped(b, outChannels, height * patchSize, width * patchSize)
    }
}

// MARK: - 3D Causal CNN Encoder

private final class H3VAECausalConv3D {
    let weight: MLXArray  // [outC, kT, kH, kW, inC]
    let bias: MLXArray    // [outC]
    let stride: (Int, Int, Int)
    let spatialPadding: Int
    let temporalPadding: Int

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: (Int, Int, Int) = (1, 1, 1),
        spatialPadding: Int = 0,
        temporalPadding: Int = 0
    ) throws {
        let w = try store.take("\(prefix).weight", shape: [outChannels, inChannels, kernelSize, kernelSize, kernelSize]).asType(.float32)
        self.weight = w.transposed(0, 2, 3, 4, 1)
        self.bias = try store.take("\(prefix).bias", shape: [outChannels]).asType(.float32)
        self.stride = stride
        self.spatialPadding = spatialPadding
        self.temporalPadding = temporalPadding
    }

    /// Input/output: `[B, C, T, H, W]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        if spatialPadding > 0 {
            h = Self.reflectPadSpatial(h, padTop: spatialPadding, padBottom: spatialPadding, padLeft: spatialPadding, padRight: spatialPadding)
        }
        if temporalPadding > 0 {
            let zeros = MLXArray.zeros([h.dim(0), h.dim(1), temporalPadding, h.dim(3), h.dim(4)], dtype: h.dtype)
            h = concatenated([zeros, h], axis: 2)
        }
        let ndhwc = h.transposed(0, 2, 3, 4, 1)
        let out = conv3d(ndhwc, weight, stride: [stride.0, stride.1, stride.2]) + bias
        return out.transposed(0, 4, 1, 2, 3)
    }

    static func reflectPadSpatial(
        _ x: MLXArray,
        padTop: Int,
        padBottom: Int,
        padLeft: Int,
        padRight: Int
    ) -> MLXArray {
        var h = x
        let height = h.dim(3)
        if padTop > 0 || padBottom > 0 {
            var parts: [MLXArray] = []
            if padTop > 0 {
                let idx = MLXArray((1 ... padTop).reversed().map { Int32(min($0, height - 1)) })
                parts.append(h[0..., 0..., 0..., idx, 0...])
            }
            parts.append(h)
            if padBottom > 0 {
                let idx = MLXArray((1 ... padBottom).map { Int32(max(height - 1 - $0, 0)) })
                parts.append(h[0..., 0..., 0..., idx, 0...])
            }
            h = concatenated(parts, axis: 3)
        }
        let width = h.dim(4)
        if padLeft > 0 || padRight > 0 {
            var parts: [MLXArray] = []
            if padLeft > 0 {
                let idx = MLXArray((1 ... padLeft).reversed().map { Int32(min($0, width - 1)) })
                parts.append(h[0..., 0..., 0..., 0..., idx])
            }
            parts.append(h)
            if padRight > 0 {
                let idx = MLXArray((1 ... padRight).map { Int32(max(width - 1 - $0, 0)) })
                parts.append(h[0..., 0..., 0..., 0..., idx])
            }
            h = concatenated(parts, axis: 4)
        }
        return h
    }
}

private final class H3VAEGroupNorm3D {
    let numGroups: Int
    let eps: Float
    let weight: MLXArray
    let bias: MLXArray

    init(store: WeightStore, prefix: String, channels: Int, numGroups: Int, eps: Float) throws {
        self.numGroups = numGroups
        self.eps = eps
        self.weight = try store.take("\(prefix).weight", shape: [channels]).asType(.float32)
        self.bias = try store.take("\(prefix).bias", shape: [channels]).asType(.float32)
    }

    /// Frame-isolated GroupNorm over `[B, C, T, H, W]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let c = x.dim(1)
        let t = x.dim(2)
        let h = x.dim(3)
        let w = x.dim(4)
        let perFrame = x.transposed(0, 2, 1, 3, 4).reshaped(b * t, numGroups, (c / numGroups) * h * w)
        let m = mean(perFrame, axis: -1, keepDims: true)
        let v = mean(square(perFrame - m), axis: -1, keepDims: true)
        let normed = ((perFrame - m) * rsqrt(v + eps)).reshaped(b, t, c, h, w).transposed(0, 2, 1, 3, 4)
        return normed * weight.reshaped(1, c, 1, 1, 1) + bias.reshaped(1, c, 1, 1, 1)
    }
}

private final class H3VAEResnetBlock3D {
    let norm1: H3VAEGroupNorm3D
    let conv1: H3VAECausalConv3D
    let norm2: H3VAEGroupNorm3D
    let conv2: H3VAECausalConv3D
    let convShortcut: H3VAECausalConv3D?

    init(store: WeightStore, prefix: String, inChannels: Int, outChannels: Int, numGroups: Int, eps: Float) throws {
        self.norm1 = try H3VAEGroupNorm3D(store: store, prefix: "\(prefix).norm1", channels: inChannels, numGroups: numGroups, eps: eps)
        self.conv1 = try H3VAECausalConv3D(store: store, prefix: "\(prefix).conv1", inChannels: inChannels, outChannels: outChannels, kernelSize: 3, spatialPadding: 1, temporalPadding: 2)
        self.norm2 = try H3VAEGroupNorm3D(store: store, prefix: "\(prefix).norm2", channels: outChannels, numGroups: numGroups, eps: eps)
        self.conv2 = try H3VAECausalConv3D(store: store, prefix: "\(prefix).conv2", inChannels: outChannels, outChannels: outChannels, kernelSize: 3, spatialPadding: 1, temporalPadding: 2)
        if inChannels != outChannels {
            self.convShortcut = try H3VAECausalConv3D(store: store, prefix: "\(prefix).conv_shortcut", inChannels: inChannels, outChannels: outChannels, kernelSize: 1)
        } else {
            self.convShortcut = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv1(silu(norm1(x)))
        h = conv2(silu(norm2(h)))
        let res = convShortcut?(x) ?? x
        return res + h
    }
}

private final class H3VAEDownsample3D {
    let spatialStride: Int
    let conv: H3VAECausalConv3D

    init(store: WeightStore, prefix: String, channels: Int, temporalStride: Int, spatialStride: Int) throws {
        self.spatialStride = spatialStride
        self.conv = try H3VAECausalConv3D(
            store: store,
            prefix: "\(prefix).conv",
            inChannels: channels,
            outChannels: channels,
            kernelSize: 3,
            stride: (temporalStride, spatialStride, spatialStride),
            spatialPadding: 0,
            temporalPadding: 2
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        if spatialStride == 2 {
            h = H3VAECausalConv3D.reflectPadSpatial(h, padTop: 0, padBottom: 1, padLeft: 0, padRight: 1)
        }
        return conv(h)
    }
}

private final class H3VAEDownBlock3D {
    let resnets: [H3VAEResnetBlock3D]
    let downsampler: H3VAEDownsample3D?

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        numLayers: Int,
        temporalDown: Int,
        spatialDown: Int,
        numGroups: Int,
        eps: Float
    ) throws {
        var rs: [H3VAEResnetBlock3D] = []
        for i in 0 ..< numLayers {
            rs.append(
                try H3VAEResnetBlock3D(
                    store: store,
                    prefix: "\(prefix).resnets.\(i)",
                    inChannels: i == 0 ? inChannels : outChannels,
                    outChannels: outChannels,
                    numGroups: numGroups,
                    eps: eps
                )
            )
        }
        self.resnets = rs
        if temporalDown * spatialDown > 1 {
            self.downsampler = try H3VAEDownsample3D(
                store: store,
                prefix: "\(prefix).downsamplers.0",
                channels: outChannels,
                temporalStride: temporalDown,
                spatialStride: spatialDown
            )
        } else {
            self.downsampler = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for resnet in resnets {
            h = resnet(h)
        }
        if let downsampler {
            h = downsampler(h)
        }
        return h
    }
}

private final class H3VAEEncoder3D {
    let convIn: H3VAECausalConv3D
    let downBlocks: [H3VAEDownBlock3D]
    let normOut: H3VAEGroupNorm3D
    let convOut: H3VAECausalConv3D

    init(store: WeightStore, prefix: String, config: H3ImageVAEConfig) throws {
        let chs = config.blockOutChannels
        self.convIn = try H3VAECausalConv3D(
            store: store, prefix: "\(prefix).conv_in",
            inChannels: config.inChannels, outChannels: chs[0],
            kernelSize: 3, spatialPadding: 1, temporalPadding: 2
        )
        var blocks: [H3VAEDownBlock3D] = []
        for i in 0 ..< chs.count {
            let inC = i == 0 ? chs[0] : chs[i - 1]
            blocks.append(
                try H3VAEDownBlock3D(
                    store: store,
                    prefix: "\(prefix).down_blocks.\(i)",
                    inChannels: inC,
                    outChannels: chs[i],
                    numLayers: config.layersPerBlock,
                    temporalDown: config.temporalDownsampleFactors[i],
                    spatialDown: config.spatialDownsampleFactors[i],
                    numGroups: config.normNumGroups,
                    eps: config.normEps
                )
            )
        }
        self.downBlocks = blocks
        self.normOut = try H3VAEGroupNorm3D(
            store: store, prefix: "\(prefix).norm_out",
            channels: chs.last!, numGroups: config.normNumGroups, eps: config.normEps
        )
        self.convOut = try H3VAECausalConv3D(
            store: store, prefix: "\(prefix).conv_out",
            inChannels: chs.last!, outChannels: 2 * config.latentChannels,
            kernelSize: 3, spatialPadding: 1, temporalPadding: 2
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        for block in downBlocks {
            h = block(h)
        }
        return convOut(silu(normOut(h)))
    }
}
