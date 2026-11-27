import Foundation
import MLX
import MLXNN

// MARK: - Weight transform helpers (matching mflux WeightTransforms)

private func transposeConv3DWeight(_ w: MLXArray) -> MLXArray {
    precondition(w.ndim == 5, "expected 5D conv3d weight, got \(w.shape)")
    return contiguous(w.transposed(0, 2, 3, 4, 1))
}

private func transposeConv2DWeight(_ w: MLXArray) -> MLXArray {
    precondition(w.ndim == 4, "expected 4D conv2d weight, got \(w.shape)")
    return contiguous(w.transposed(0, 2, 3, 1))
}

private func reshapeGammaTo1D(_ g: MLXArray) -> MLXArray {
    g.ndim > 1 ? g.reshaped(g.dim(0)) : g
}

// MARK: - Building blocks (direct port of mflux qwen_vae/*.py)

private final class QwenImageRMSNorm {
    let weight: MLXArray  // [C]
    let scale: Float
    let eps: Float

    init(channels: Int, gamma: MLXArray, eps: Float = 1e-12) {
        self.weight = reshapeGammaTo1D(gamma)
        self.scale = Float(channels).squareRoot()
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let sumSq = (x * x).sum(axis: 1, keepDims: true)
        let l2Norm = sqrt(sumSq)
        let denom = maximum(l2Norm, MLXArray(eps, dtype: l2Norm.dtype))
        let xNormalized = x / denom
        let w: MLXArray
        if x.ndim == 5 {
            w = weight.reshaped(1, -1, 1, 1, 1)
        } else if x.ndim == 4 {
            w = weight.reshaped(1, -1, 1, 1)
        } else {
            w = weight
        }
        return xNormalized * scale * w
    }

    /// Per-pixel RMSNorm on NHWC `[B, H, W, C]` row strips.
    func callNHWC(_ rows: MLXArray) -> MLXArray {
        let sumSq = (rows * rows).sum(axis: -1, keepDims: true)
        let l2Norm = sqrt(sumSq)
        let denom = maximum(l2Norm, MLXArray(eps, dtype: l2Norm.dtype))
        return (rows / denom) * scale * weight
    }
}

private final class QwenImageCausalConv3D {
    let weight: MLXArray  // [O, kt, kh, kw, I]
    let bias: MLXArray    // [O]
    let stride: (Int, Int, Int)
    let padding: (Int, Int, Int)

    /// For `T = 1` causal 3D convolution with temporal padding `(2*padT, 0)`, only the last temporal
    /// kernel slice (`kt - 1`) multiplies the single input frame; earlier slices multiply zeros.
    var weight2DForSingleFrame: MLXArray {
        weight[0..., weight.dim(1) - 1, 0..., 0..., 0...]
    }

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        kernelSize: (Int, Int, Int),
        stride: (Int, Int, Int) = (1, 1, 1),
        padding: (Int, Int, Int)
    ) throws {
        let rawWeight = try store.take(
            "\(prefix).weight",
            shape: [outChannels, inChannels, kernelSize.0, kernelSize.1, kernelSize.2]
        )
        self.weight = transposeConv3DWeight(rawWeight)
        self.bias = try store.take("\(prefix).bias", shape: [outChannels])
        self.stride = stride
        self.padding = padding
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        let (padT, padH, padW) = padding
        if padT > 0 || padH > 0 || padW > 0 {
            h = padded(h, widths: [
                IntOrPair(0),
                IntOrPair(0),
                IntOrPair((2 * padT, 0)),
                IntOrPair((padH, padH)),
                IntOrPair((padW, padW)),
            ])
        }
        h = h.transposed(0, 2, 3, 4, 1)
        h = conv3d(h, weight, stride: IntOrTriple(stride), padding: IntOrTriple((0, 0, 0))) + bias
        return h.transposed(0, 4, 1, 2, 3)
    }
}

private final class QwenImageResBlock3D {
    let norm1: QwenImageRMSNorm
    let conv1: QwenImageCausalConv3D
    let norm2: QwenImageRMSNorm
    let conv2: QwenImageCausalConv3D
    let skipConv: QwenImageCausalConv3D?

    init(store: WeightStore, prefix: String, inChannels: Int, outChannels: Int) throws {
        let g1 = try store.take("\(prefix).norm1.gamma", shape: [inChannels, 1, 1, 1])
        self.norm1 = QwenImageRMSNorm(channels: inChannels, gamma: g1)
        self.conv1 = try QwenImageCausalConv3D(
            store: store,
            prefix: "\(prefix).conv1",
            inChannels: inChannels,
            outChannels: outChannels,
            kernelSize: (3, 3, 3),
            padding: (1, 1, 1)
        )
        let g2 = try store.take("\(prefix).norm2.gamma", shape: [outChannels, 1, 1, 1])
        self.norm2 = QwenImageRMSNorm(channels: outChannels, gamma: g2)
        self.conv2 = try QwenImageCausalConv3D(
            store: store,
            prefix: "\(prefix).conv2",
            inChannels: outChannels,
            outChannels: outChannels,
            kernelSize: (3, 3, 3),
            padding: (1, 1, 1)
        )
        if inChannels != outChannels {
            self.skipConv = try QwenImageCausalConv3D(
                store: store,
                prefix: "\(prefix).conv_shortcut",
                inChannels: inChannels,
                outChannels: outChannels,
                kernelSize: (1, 1, 1),
                padding: (0, 0, 0)
            )
        } else {
            self.skipConv = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var h = norm1(x)
        h = silu(h)
        h = conv1(h)
        h = norm2(h)
        h = silu(h)
        h = conv2(h)
        let skip = skipConv.map { $0(residual) } ?? residual
        return h + skip
    }
}

private final class QwenImageAttentionBlock3D {
    let dim: Int
    let norm: QwenImageRMSNorm
    let toQKVWeight: MLXArray  // [3*dim, 1, 1, dim]
    let toQKVBias: MLXArray    // [3*dim]
    let projWeight: MLXArray   // [dim, 1, 1, dim]
    let projBias: MLXArray     // [dim]

    init(store: WeightStore, prefix: String, dim: Int) throws {
        self.dim = dim
        let gamma = try store.take("\(prefix).norm.gamma", shape: [dim, 1, 1])
        self.norm = QwenImageRMSNorm(channels: dim, gamma: gamma)
        let rawQKV = try store.take("\(prefix).to_qkv.weight", shape: [dim * 3, dim, 1, 1])
        self.toQKVWeight = transposeConv2DWeight(rawQKV)
        self.toQKVBias = try store.take("\(prefix).to_qkv.bias", shape: [dim * 3])
        let rawProj = try store.take("\(prefix).proj.weight", shape: [dim, dim, 1, 1])
        self.projWeight = transposeConv2DWeight(rawProj)
        self.projBias = try store.take("\(prefix).proj.bias", shape: [dim])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let identity = x
        let b = x.dim(0), c = x.dim(1), t = x.dim(2), h = x.dim(3), w = x.dim(4)
        var y = x.transposed(0, 2, 1, 3, 4).reshaped(b * t, c, h, w)
        let y5d = norm(y.expandedDimensions(axis: 2))
        y = y5d.squeezed(axis: 2)
        y = y.transposed(0, 2, 3, 1)

        var qkv = conv2d(y, toQKVWeight, stride: IntOrPair(1), padding: IntOrPair(0)) + toQKVBias
        qkv = qkv.transposed(0, 3, 1, 2)
            .reshaped(b * t, 1, c * 3, h * w)
            .transposed(0, 1, 3, 2)

        let parts = split(qkv, parts: 3, axis: -1)
        let q = parts[0], k = parts[1], v = parts[2]
        let scale = 1.0 / sqrt(MLXArray(Float(c)))
        let scores = matmul(q, k.transposed(0, 1, 3, 2)) * scale
        let attnWeights = softmax(scores, axis: -1)
        var attnOut = matmul(attnWeights, v)

        attnOut = attnOut.squeezed(axis: 1)
            .transposed(0, 2, 1)
            .reshaped(b * t, c, h, w)
            .transposed(0, 2, 3, 1)
        attnOut = conv2d(attnOut, projWeight, stride: IntOrPair(1), padding: IntOrPair(0)) + projBias
        attnOut = attnOut.transposed(0, 3, 1, 2)
            .reshaped(b, t, c, h, w)
            .transposed(0, 2, 1, 3, 4)
        return attnOut + identity
    }
}

private final class QwenImageMidBlock3D {
    let resnet0: QwenImageResBlock3D
    let attention: QwenImageAttentionBlock3D
    let resnet1: QwenImageResBlock3D

    init(store: WeightStore, prefix: String, dim: Int) throws {
        self.resnet0 = try QwenImageResBlock3D(
            store: store, prefix: "\(prefix).resnets.0", inChannels: dim, outChannels: dim
        )
        self.attention = try QwenImageAttentionBlock3D(
            store: store, prefix: "\(prefix).attentions.0", dim: dim
        )
        self.resnet1 = try QwenImageResBlock3D(
            store: store, prefix: "\(prefix).resnets.1", inChannels: dim, outChannels: dim
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = resnet0(x)
        h = attention(h)
        h = resnet1(h)
        return h
    }
}

private enum ResampleMode {
    case upsample3d
    case upsample2d
    case downsample3d
    case downsample2d
}

private final class QwenImageResample3D {
    let mode: ResampleMode
    let resampleWeight: MLXArray  // [O, 3, 3, I]
    let resampleBias: MLXArray    // [O]
    // Retained for video (T > 1) and to consume all diffusers checkpoint keys.
    // Like mflux's QwenImageResample3D, T = 1 image forward does not invoke timeConv.
    let timeConv: QwenImageCausalConv3D?

    init(store: WeightStore, prefix: String, dim: Int, mode: ResampleMode) throws {
        self.mode = mode
        switch mode {
        case .upsample3d:
            self.timeConv = try QwenImageCausalConv3D(
                store: store,
                prefix: "\(prefix).time_conv",
                inChannels: dim,
                outChannels: dim * 2,
                kernelSize: (3, 1, 1),
                stride: (1, 1, 1),
                padding: (1, 0, 0)
            )
            let raw = try store.take("\(prefix).resample.1.weight", shape: [dim / 2, dim, 3, 3])
            self.resampleWeight = transposeConv2DWeight(raw)
            self.resampleBias = try store.take("\(prefix).resample.1.bias", shape: [dim / 2])
        case .upsample2d:
            self.timeConv = nil
            let raw = try store.take("\(prefix).resample.1.weight", shape: [dim / 2, dim, 3, 3])
            self.resampleWeight = transposeConv2DWeight(raw)
            self.resampleBias = try store.take("\(prefix).resample.1.bias", shape: [dim / 2])
        case .downsample3d:
            self.timeConv = try QwenImageCausalConv3D(
                store: store,
                prefix: "\(prefix).time_conv",
                inChannels: dim,
                outChannels: dim,
                kernelSize: (3, 1, 1),
                stride: (2, 1, 1),
                padding: (0, 0, 0)
            )
            let raw = try store.take("\(prefix).resample.1.weight", shape: [dim, dim, 3, 3])
            self.resampleWeight = transposeConv2DWeight(raw)
            self.resampleBias = try store.take("\(prefix).resample.1.bias", shape: [dim])
        case .downsample2d:
            self.timeConv = nil
            let raw = try store.take("\(prefix).resample.1.weight", shape: [dim, dim, 3, 3])
            self.resampleWeight = transposeConv2DWeight(raw)
            self.resampleBias = try store.take("\(prefix).resample.1.bias", shape: [dim])
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), c = x.dim(1), t = x.dim(2), h = x.dim(3), w = x.dim(4)
        var y = x.transposed(0, 2, 1, 3, 4)
            .reshaped(b * t, c, h, w)
            .transposed(0, 2, 3, 1)

        switch mode {
        case .upsample3d, .upsample2d:
            y = repeated(y, count: 2, axis: 1)
            y = repeated(y, count: 2, axis: 2)
            y = conv2d(y, resampleWeight, stride: IntOrPair(1), padding: IntOrPair(1)) + resampleBias
        case .downsample2d, .downsample3d:
            y = padded(y, widths: [
                IntOrPair(0),
                IntOrPair((0, 1)),
                IntOrPair((0, 1)),
                IntOrPair(0),
            ])
            y = conv2d(y, resampleWeight, stride: IntOrPair(2), padding: IntOrPair(0)) + resampleBias
        }

        y = y.transposed(0, 3, 1, 2)
        let newC = y.dim(1), newH = y.dim(2), newW = y.dim(3)
        return y.reshaped(b, t, newC, newH, newW).transposed(0, 2, 1, 3, 4)
    }
}

private final class QwenImageUpBlock3D {
    let resnets: [QwenImageResBlock3D]
    let upsampler: QwenImageResample3D?

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        numResBlocks: Int = 2,
        upsampleMode: ResampleMode?
    ) throws {
        var blocks: [QwenImageResBlock3D] = []
        var currentDim = inChannels
        for i in 0 ..< (numResBlocks + 1) {
            blocks.append(try QwenImageResBlock3D(
                store: store,
                prefix: "\(prefix).resnets.\(i)",
                inChannels: currentDim,
                outChannels: outChannels
            ))
            currentDim = outChannels
        }
        self.resnets = blocks
        if let mode = upsampleMode {
            self.upsampler = try QwenImageResample3D(
                store: store,
                prefix: "\(prefix).upsamplers.0",
                dim: outChannels,
                mode: mode
            )
        } else {
            self.upsampler = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for resnet in resnets {
            h = resnet(h)
        }
        if let upsampler {
            h = upsampler(h)
        }
        return h
    }
}

private final class QwenImageDownBlock3D {
    let resnets: [QwenImageResBlock3D]
    let downsampler: QwenImageResample3D?

    init(
        store: WeightStore,
        resnetPrefixes: [String],
        downsamplerPrefix: String?,
        inChannels: Int,
        outChannels: Int,
        downsampleMode: ResampleMode?
    ) throws {
        var blocks: [QwenImageResBlock3D] = []
        var currentDim = inChannels
        for prefix in resnetPrefixes {
            blocks.append(try QwenImageResBlock3D(
                store: store,
                prefix: prefix,
                inChannels: currentDim,
                outChannels: outChannels
            ))
            currentDim = outChannels
        }
        self.resnets = blocks
        if let mode = downsampleMode, let dsPrefix = downsamplerPrefix {
            self.downsampler = try QwenImageResample3D(
                store: store,
                prefix: dsPrefix,
                dim: outChannels,
                mode: mode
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

private final class QwenImageDecoder3D {
    let convIn: QwenImageCausalConv3D
    let midBlock: QwenImageMidBlock3D
    let upBlock0: QwenImageUpBlock3D
    let upBlock1: QwenImageUpBlock3D
    let upBlock2: QwenImageUpBlock3D
    let upBlock3: QwenImageUpBlock3D
    let normOut: QwenImageRMSNorm
    let convOut: QwenImageCausalConv3D

    init(store: WeightStore) throws {
        self.convIn = try QwenImageCausalConv3D(
            store: store, prefix: "decoder.conv_in", inChannels: 16, outChannels: 384,
            kernelSize: (3, 3, 3), padding: (1, 1, 1)
        )
        self.midBlock = try QwenImageMidBlock3D(store: store, prefix: "decoder.mid_block", dim: 384)
        self.upBlock0 = try QwenImageUpBlock3D(
            store: store, prefix: "decoder.up_blocks.0", inChannels: 384, outChannels: 384,
            numResBlocks: 2, upsampleMode: .upsample3d
        )
        self.upBlock1 = try QwenImageUpBlock3D(
            store: store, prefix: "decoder.up_blocks.1", inChannels: 192, outChannels: 384,
            numResBlocks: 2, upsampleMode: .upsample3d
        )
        self.upBlock2 = try QwenImageUpBlock3D(
            store: store, prefix: "decoder.up_blocks.2", inChannels: 192, outChannels: 192,
            numResBlocks: 2, upsampleMode: .upsample2d
        )
        self.upBlock3 = try QwenImageUpBlock3D(
            store: store, prefix: "decoder.up_blocks.3", inChannels: 96, outChannels: 96,
            numResBlocks: 2, upsampleMode: nil
        )
        let normOutGamma = try store.take("decoder.norm_out.gamma", shape: [96, 1, 1, 1])
        self.normOut = QwenImageRMSNorm(channels: 96, gamma: normOutGamma)
        self.convOut = try QwenImageCausalConv3D(
            store: store, prefix: "decoder.conv_out", inChannels: 96, outChannels: 3,
            kernelSize: (3, 3, 3), padding: (1, 1, 1)
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        h = midBlock(h)
        h = upBlock0(h)
        h = upBlock1(h)
        h = upBlock2(h)
        h = upBlock3(h)
        h = normOut(h)
        h = silu(h)
        return convOut(h)
    }

    /// Row-strip + chunked-attention decode for `T = 1` images in NHWC `[B, H, W, C]`.
    ///
    /// `QwenImageRMSNorm` is per-pixel (channel-axis only), so each strip is mathematically identical
    /// to full-image evaluation with a 1-row halo for 3×3 convolutions and edge-only zero padding.
    func decodeStripsNHWC(
        _ zNHWC: MLXArray,
        stripRows: Int = QwenImageVAE.defaultStripRows,
        attentionChunk: Int = QwenImageVAE.defaultAttentionChunk
    ) -> MLXArray {
        var x = Self.conv3x3Strips(convIn, x: zNHWC, stripRows: stripRows)
        x = Self.resnetStrips(midBlock.resnet0, x, stripRows: stripRows)
        x = Self.attentionChunkedNHWC(midBlock.attention, x, chunkSize: attentionChunk)
        x = Self.resnetStrips(midBlock.resnet1, x, stripRows: stripRows)

        for upBlock in [upBlock0, upBlock1, upBlock2, upBlock3] {
            for resnet in upBlock.resnets {
                x = Self.resnetStrips(resnet, x, stripRows: stripRows)
            }
            if let upsampler = upBlock.upsampler {
                x = Self.upsampleStrips(upsampler, x, stripRows: stripRows)
            }
        }

        let outNorm = normOut
        let outW = convOut.weight2DForSingleFrame
        let outB = convOut.bias
        x = Self.mapRows(x, stripRows: stripRows) { r0, r1, height in
            Self.conv3x3Rows(weight: outW, bias: outB, r0: r0, r1: r1, height: height) { a, b in
                silu(outNorm.callNHWC(x[0..., a ..< b, 0..., 0...]))
            }
        }
        return x.transposed(0, 3, 1, 2).expandedDimensions(axis: 2)
    }

    private static func conv3x3Strips(_ conv: QwenImageCausalConv3D, x: MLXArray, stripRows: Int) -> MLXArray {
        let w = conv.weight2DForSingleFrame
        let b = conv.bias
        return mapRows(x, stripRows: stripRows) { r0, r1, height in
            conv3x3Rows(weight: w, bias: b, r0: r0, r1: r1, height: height) { a, end in
                x[0..., a ..< end, 0..., 0...]
            }
        }
    }

    private static func resnetStrips(_ block: QwenImageResBlock3D, _ x: MLXArray, stripRows: Int) -> MLXArray {
        let w1 = block.conv1.weight2DForSingleFrame
        let b1 = block.conv1.bias
        let h = mapRows(x, stripRows: stripRows) { r0, r1, height in
            conv3x3Rows(weight: w1, bias: b1, r0: r0, r1: r1, height: height) { a, end in
                silu(block.norm1.callNHWC(x[0..., a ..< end, 0..., 0...]))
            }
        }

        let w2 = block.conv2.weight2DForSingleFrame
        let b2 = block.conv2.bias
        let skipW = block.skipConv?.weight2DForSingleFrame
        let skipB = block.skipConv?.bias
        return mapRows(h, stripRows: stripRows) { r0, r1, height in
            let convOut = conv3x3Rows(weight: w2, bias: b2, r0: r0, r1: r1, height: height) { a, end in
                silu(block.norm2.callNHWC(h[0..., a ..< end, 0..., 0...]))
            }
            var residual = x[0..., r0 ..< r1, 0..., 0...]
            if let skipW, let skipB {
                residual = conv2d(residual, skipW, stride: IntOrPair(1), padding: IntOrPair(0)) + skipB
            }
            return convOut + residual
        }
    }

    private static func upsampleStrips(_ block: QwenImageResample3D, _ x: MLXArray, stripRows: Int) -> MLXArray {
        let lowH = x.dim(1)
        let height = 2 * lowH

        func nearestRows(_ a: Int, _ b: Int) -> MLXArray {
            let ia = a / 2
            let ib = (b + 1) / 2
            let slice = x[0..., ia ..< ib, 0..., 0...]
            var rows = repeated(slice, count: 2, axis: 1)
            rows = repeated(rows, count: 2, axis: 2)
            let localA = a - 2 * ia
            let localB = b - 2 * ia
            return rows[0..., localA ..< localB, 0..., 0...]
        }

        var parts: [MLXArray] = []
        var r0 = 0
        while r0 < height {
            let r1 = min(r0 + stripRows, height)
            let strip = conv3x3Rows(
                weight: block.resampleWeight,
                bias: block.resampleBias,
                r0: r0,
                r1: r1,
                height: height,
                source: nearestRows
            )
            eval(strip)
            parts.append(strip)
            r0 = r1
        }
        return joinStrips(parts)
    }

    private static func attentionChunkedNHWC(
        _ block: QwenImageAttentionBlock3D,
        _ x: MLXArray,
        chunkSize: Int
    ) -> MLXArray {
        let batch = x.dim(0)
        let height = x.dim(1)
        let width = x.dim(2)
        let channels = x.dim(3)
        let tokens = height * width

        let y = block.norm.callNHWC(x)
        let qkv = (conv2d(y, block.toQKVWeight, stride: IntOrPair(1), padding: IntOrPair(0)) + block.toQKVBias)
            .reshaped(batch, 1, tokens, channels * 3)
        let parts = split(qkv, parts: 3, axis: -1)
        let q = parts[0]
        let k = parts[1]
        let v = parts[2]
        eval(q, k, v)

        let scale = 1.0 / Float(channels).squareRoot()
        var outChunks: [MLXArray] = []
        var i = 0
        while i < tokens {
            let end = min(i + chunkSize, tokens)
            let qChunk = q[0..., 0..., i ..< end, 0...]
            let chunk = MLXFast.scaledDotProductAttention(
                queries: qChunk,
                keys: k,
                values: v,
                scale: scale,
                mask: .none
            )
            eval(chunk)
            outChunks.append(chunk)
            i = end
        }
        let attended = (outChunks.count == 1 ? outChunks[0] : concatenated(outChunks, axis: 2))
            .squeezed(axis: 1)
            .reshaped(batch, height, width, channels)
        let proj = conv2d(attended, block.projWeight, stride: IntOrPair(1), padding: IntOrPair(0)) + block.projBias
        let out = x + proj
        eval(out)
        return out
    }

    private static func mapRows(
        _ x: MLXArray,
        stripRows: Int,
        body: (Int, Int, Int) -> MLXArray
    ) -> MLXArray {
        let height = x.dim(1)
        var parts: [MLXArray] = []
        var r0 = 0
        while r0 < height {
            let r1 = min(r0 + stripRows, height)
            let strip = body(r0, r1, height)
            eval(strip)
            parts.append(strip)
            r0 = r1
        }
        return joinStrips(parts)
    }

    private static func conv3x3Rows(
        weight: MLXArray,
        bias: MLXArray,
        r0: Int,
        r1: Int,
        height: Int,
        source: (Int, Int) -> MLXArray
    ) -> MLXArray {
        let a = max(r0 - 1, 0)
        let b = min(r1 + 1, height)
        let padTop = r0 == 0 ? 1 : 0
        let padBottom = r1 == height ? 1 : 0
        let rows = padded(
            source(a, b),
            widths: [
                IntOrPair(0),
                IntOrPair((padTop, padBottom)),
                IntOrPair((1, 1)),
                IntOrPair(0),
            ]
        )
        return conv2d(rows, weight, stride: IntOrPair(1), padding: IntOrPair(0)) + bias
    }

    private static func joinStrips(_ parts: [MLXArray]) -> MLXArray {
        if parts.count == 1 { return parts[0] }
        let joined = concatenated(parts, axis: 1)
        eval(joined)
        return joined
    }
}

private final class QwenImageEncoder3D {
    let convIn: QwenImageCausalConv3D
    let downBlocks: [QwenImageDownBlock3D]
    let midBlock: QwenImageMidBlock3D
    let normOut: QwenImageRMSNorm
    let convOut: QwenImageCausalConv3D

    init(store: WeightStore) throws {
        self.convIn = try QwenImageCausalConv3D(
            store: store, prefix: "encoder.conv_in", inChannels: 3, outChannels: 96,
            kernelSize: (3, 3, 3), padding: (1, 1, 1)
        )
        // Diffusers flattens encoder down_blocks into a single sequential list (0..10):
        // stage 0: resnets 0, 1 + downsample2d 2
        // stage 1: resnets 3, 4 + downsample3d 5 (has time_conv in checkpoint)
        // stage 2: resnets 6, 7 + downsample3d 8 (has time_conv in checkpoint)
        // stage 3: resnets 9, 10 (no downsampler)
        let db0 = try QwenImageDownBlock3D(
            store: store,
            resnetPrefixes: ["encoder.down_blocks.0", "encoder.down_blocks.1"],
            downsamplerPrefix: "encoder.down_blocks.2",
            inChannels: 96,
            outChannels: 96,
            downsampleMode: .downsample2d
        )
        let db1 = try QwenImageDownBlock3D(
            store: store,
            resnetPrefixes: ["encoder.down_blocks.3", "encoder.down_blocks.4"],
            downsamplerPrefix: "encoder.down_blocks.5",
            inChannels: 96,
            outChannels: 192,
            downsampleMode: .downsample3d
        )
        let db2 = try QwenImageDownBlock3D(
            store: store,
            resnetPrefixes: ["encoder.down_blocks.6", "encoder.down_blocks.7"],
            downsamplerPrefix: "encoder.down_blocks.8",
            inChannels: 192,
            outChannels: 384,
            downsampleMode: .downsample3d
        )
        let db3 = try QwenImageDownBlock3D(
            store: store,
            resnetPrefixes: ["encoder.down_blocks.9", "encoder.down_blocks.10"],
            downsamplerPrefix: nil,
            inChannels: 384,
            outChannels: 384,
            downsampleMode: nil
        )
        self.downBlocks = [db0, db1, db2, db3]
        self.midBlock = try QwenImageMidBlock3D(store: store, prefix: "encoder.mid_block", dim: 384)
        let normOutGamma = try store.take("encoder.norm_out.gamma", shape: [384, 1, 1, 1])
        self.normOut = QwenImageRMSNorm(channels: 384, gamma: normOutGamma)
        self.convOut = try QwenImageCausalConv3D(
            store: store, prefix: "encoder.conv_out", inChannels: 384, outChannels: 32,
            kernelSize: (3, 3, 3), padding: (1, 1, 1)
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        for downBlock in downBlocks {
            h = downBlock(h)
        }
        h = midBlock(h)
        h = normOut(h)
        h = silu(h)
        return convOut(h)
    }
}

// MARK: - QwenImageVAE

/// Qwen-Image causal 3D VAE (shared by Krea 2 and Anima).
/// Inputs and outputs use `(B, C, T, H, W)` layout (`T = 1` for images), matching mflux's `QwenVAE`.
public final class QwenImageVAE {
    private static let latentsMeanValues: [Float] = [
        -0.7571, -0.7089, -0.9113, 0.1075,
        -0.1745,  0.9653, -0.1517, 1.5508,
         0.4134, -0.0715,  0.5517, -0.3632,
        -0.1922, -0.9497,  0.2503, -0.2921,
    ]

    private static let latentsStdValues: [Float] = [
        2.8184, 1.4541, 2.3275, 2.6558,
        1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579,
        1.6382, 1.1253, 2.8251, 1.9160,
    ]

    public static let defaultStripRows: Int = 128
    public static let defaultAttentionChunk: Int = 4096

    public let loadedTensorCount: Int
    public var useStripDecode: Bool = true
    public var stripRows: Int = QwenImageVAE.defaultStripRows
    public var attentionChunk: Int = QwenImageVAE.defaultAttentionChunk

    private let decoder: QwenImageDecoder3D
    private let encoder: QwenImageEncoder3D
    private let postQuantConv: QwenImageCausalConv3D
    private let quantConv: QwenImageCausalConv3D
    private let latentsMean: MLXArray
    private let latentsStd: MLXArray

    /// Loads directly from a diffusers `diffusion_pytorch_model.safetensors` file.
    /// Keeps the checkpoint's native dtype (float32), matching mflux 0.19.
    public init(safetensors url: URL) throws {
        let store = try WeightStore(safetensors: url)
        self.decoder = try QwenImageDecoder3D(store: store)
        self.encoder = try QwenImageEncoder3D(store: store)
        self.postQuantConv = try QwenImageCausalConv3D(
            store: store, prefix: "post_quant_conv", inChannels: 16, outChannels: 16,
            kernelSize: (1, 1, 1), padding: (0, 0, 0)
        )
        self.quantConv = try QwenImageCausalConv3D(
            store: store, prefix: "quant_conv", inChannels: 32, outChannels: 32,
            kernelSize: (1, 1, 1), padding: (0, 0, 0)
        )
        try store.finish()
        self.loadedTensorCount = store.consumedCount
        self.latentsMean = MLXArray(Self.latentsMeanValues).reshaped(1, 16, 1, 1, 1)
        self.latentsStd = MLXArray(Self.latentsStdValues).reshaped(1, 16, 1, 1, 1)
    }

    public func decode(_ latents: MLXArray) -> MLXArray {
        var z = latents
        if z.ndim == 4 {
            z = z.reshaped(z.dim(0), z.dim(1), 1, z.dim(2), z.dim(3))
        }
        z = z * latentsStd + latentsMean
        if useStripDecode && z.dim(2) == 1 {
            let zNHWC = z.squeezed(axis: 2).transposed(0, 2, 3, 1)
            let pq = conv2d(
                zNHWC,
                postQuantConv.weight2DForSingleFrame,
                stride: IntOrPair(1),
                padding: IntOrPair(0)
            ) + postQuantConv.bias
            eval(pq)
            return decoder.decodeStripsNHWC(pq, stripRows: stripRows, attentionChunk: attentionChunk)
        }
        z = postQuantConv(z)
        return decoder(z)
    }

    public func encode(_ image: MLXArray) -> MLXArray {
        var x = image
        if x.ndim == 4 {
            x = x.reshaped(x.dim(0), x.dim(1), 1, x.dim(2), x.dim(3))
        }
        x = encoder(x)
        x = quantConv(x)
        x = x[0..., 0 ..< 16, 0..., 0..., 0...]
        return (x - latentsMean) / latentsStd
    }
}
