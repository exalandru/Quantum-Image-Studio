import Foundation
import MLX
import MLXNN

// MARK: - Helper Layers (direct port of src/server/qds/qwen21/vae.py)

private func loadConv2dWeight(_ store: WeightStore, key: String, outC: Int, inC: Int, k: Int) throws -> MLXArray {
    // Checkpoint stores PyTorch [out, in, kh, kw]; MLX conv2d expects [out, kh, kw, in].
    let raw = try store.take(key, shape: [outC, inC, k, k]).asType(.bfloat16)
    return raw.transposed(0, 2, 3, 1)
}

private func loadBias(_ store: WeightStore, key: String, outC: Int) throws -> MLXArray {
    try store.take(key, shape: [outC]).asType(.bfloat16)
}

/// 2D convolution adapted for 5D `(B, C, T, H, W)` tensors with `T = 1`.
private final class Qwen21VAECausalConv {
    let weight: MLXArray  // [out, k, k, in]
    let bias: MLXArray    // [out]
    let stride: Int
    let padding: Int

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0
    ) throws {
        self.weight = try loadConv2dWeight(store, key: "\(prefix).weight", outC: outChannels, inC: inChannels, k: kernelSize)
        self.bias = try loadBias(store, key: "\(prefix).bias", outC: outChannels)
        self.stride = stride
        self.padding = padding
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let c = x.dim(1)
        let t = x.dim(2)
        let h = x.dim(3)
        let w = x.dim(4)
        let x2d = x.reshaped(b * t, c, h, w).transposed(0, 2, 3, 1)
        let y = conv2d(x2d, weight, stride: IntOrPair(stride), padding: IntOrPair(padding)) + bias
        return y.transposed(0, 3, 1, 2).reshaped(b, y.dim(3), t, y.dim(1), y.dim(2))
    }
}

/// Channel-first RMS normalization matching `Qwen21RMSNorm` in `vae.py`.
private final class Qwen21VAERMSNorm {
    let gamma: MLXArray
    let gamma1D: MLXArray
    let scale: Float

    init(store: WeightStore, prefix: String, dim: Int, images: Bool) throws {
        let shape = images ? [dim, 1, 1] : [dim, 1, 1, 1]
        let g = try store.take("\(prefix).gamma", shape: shape).asType(.bfloat16)
        self.gamma = g
        self.gamma1D = g.reshaped(dim)
        self.scale = Float(dim).squareRoot()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDType = x.dtype
        let xF = x.asType(.float32)
        let norm = sqrt(sum(square(xF), axis: 1, keepDims: true) + Float(1e-12))
        let normalized = xF / norm
        return (normalized * scale * gamma).asType(inDType)
    }

    /// Per-pixel RMSNorm on NHWC `[B, H, W, C]` row strips.
    func callNHWC(_ rows: MLXArray) -> MLXArray {
        let inDType = rows.dtype
        let xF = rows.asType(.float32)
        let norm = sqrt(sum(square(xF), axis: -1, keepDims: true) + Float(1e-12))
        let normalized = xF / norm
        return (normalized * scale * gamma1D).asType(inDType)
    }
}

private final class Qwen21VAEResidualBlock {
    let norm1: Qwen21VAERMSNorm
    let conv1: Qwen21VAECausalConv
    let norm2: Qwen21VAERMSNorm
    let conv2: Qwen21VAECausalConv
    let convShortcut: Qwen21VAECausalConv?

    init(store: WeightStore, prefix: String, inDim: Int, outDim: Int) throws {
        self.norm1 = try Qwen21VAERMSNorm(store: store, prefix: "\(prefix).norm1", dim: inDim, images: false)
        self.conv1 = try Qwen21VAECausalConv(store: store, prefix: "\(prefix).conv1", inChannels: inDim, outChannels: outDim, kernelSize: 3, padding: 1)
        self.norm2 = try Qwen21VAERMSNorm(store: store, prefix: "\(prefix).norm2", dim: outDim, images: false)
        self.conv2 = try Qwen21VAECausalConv(store: store, prefix: "\(prefix).conv2", inChannels: outDim, outChannels: outDim, kernelSize: 3, padding: 1)
        if inDim != outDim {
            self.convShortcut = try Qwen21VAECausalConv(store: store, prefix: "\(prefix).conv_shortcut", inChannels: inDim, outChannels: outDim, kernelSize: 1)
        } else {
            self.convShortcut = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = convShortcut?(x) ?? x
        var y = norm1(x)
        y = silu(y)
        y = conv1(y)
        y = norm2(y)
        y = silu(y)
        y = conv2(y)
        return y + h
    }
}

private final class Qwen21VAEAttentionBlock {
    let dim: Int
    let norm: Qwen21VAERMSNorm
    let toQKVWeight: MLXArray
    let toQKVBias: MLXArray
    let projWeight: MLXArray
    let projBias: MLXArray

    init(store: WeightStore, prefix: String, dim: Int) throws {
        self.dim = dim
        self.norm = try Qwen21VAERMSNorm(store: store, prefix: "\(prefix).norm", dim: dim, images: true)
        self.toQKVWeight = try loadConv2dWeight(store, key: "\(prefix).to_qkv.weight", outC: dim * 3, inC: dim, k: 1)
        self.toQKVBias = try loadBias(store, key: "\(prefix).to_qkv.bias", outC: dim * 3)
        self.projWeight = try loadConv2dWeight(store, key: "\(prefix).proj.weight", outC: dim, inC: dim, k: 1)
        self.projBias = try loadBias(store, key: "\(prefix).proj.bias", outC: dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let identity = x
        let b = x.dim(0)
        let c = x.dim(1)
        let t = x.dim(2)
        let h = x.dim(3)
        let w = x.dim(4)

        let x2d = x.transposed(0, 2, 1, 3, 4).reshaped(b * t, c, h, w)
        let xNorm = norm(x2d).transposed(0, 2, 3, 1)
        let qkv = (conv2d(xNorm, toQKVWeight) + toQKVBias).reshaped(b * t, h * w, 3 * c)
        let parts = split(qkv, parts: 3, axis: -1)
        let scale = 1.0 / Float(c).squareRoot()
        let attn = MLXFast.scaledDotProductAttention(
            queries: parts[0].expandedDimensions(axis: 1),
            keys: parts[1].expandedDimensions(axis: 1),
            values: parts[2].expandedDimensions(axis: 1),
            scale: scale,
            mask: .none
        )
        let attn2d = attn.squeezed(axis: 1).reshaped(b * t, h, w, c)
        let out = (conv2d(attn2d, projWeight) + projBias)
            .transposed(0, 3, 1, 2)
            .reshaped(b, c, t, h, w)
        return out + identity
    }
}

private final class Qwen21VAEMidBlock {
    let attentions: [Qwen21VAEAttentionBlock]
    let resnets: [Qwen21VAEResidualBlock]

    init(store: WeightStore, prefix: String, dim: Int, numLayers: Int = 1) throws {
        var attns: [Qwen21VAEAttentionBlock] = []
        for i in 0 ..< numLayers {
            attns.append(try Qwen21VAEAttentionBlock(store: store, prefix: "\(prefix).attentions.\(i)", dim: dim))
        }
        var ress: [Qwen21VAEResidualBlock] = []
        for i in 0 ..< (numLayers + 1) {
            ress.append(try Qwen21VAEResidualBlock(store: store, prefix: "\(prefix).resnets.\(i)", inDim: dim, outDim: dim))
        }
        self.attentions = attns
        self.resnets = ress
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = resnets[0](x)
        for i in 0 ..< attentions.count {
            h = attentions[i](h)
            h = resnets[i + 1](h)
        }
        return h
    }
}

private enum Qwen21VAEResampleMode {
    case upsample2d
    case upsample3d
    case downsample2d
    case downsample3d

    var isUpsample: Bool { self == .upsample2d || self == .upsample3d }
    var isDownsample: Bool { self == .downsample2d || self == .downsample3d }
}

private final class Qwen21VAEResample {
    let mode: Qwen21VAEResampleMode
    let convWeight: MLXArray
    let convBias: MLXArray
    // Retained so checkpoint key consumption is 100% (unused for T=1 images).
    let timeConv: Qwen21VAECausalConv?

    init(store: WeightStore, prefix: String, dim: Int, mode: Qwen21VAEResampleMode, upsampleOutDim: Int? = nil) throws {
        self.mode = mode
        let outDim = mode.isUpsample ? (upsampleOutDim ?? (dim / 2)) : dim
        self.convWeight = try loadConv2dWeight(store, key: "\(prefix).resample.1.weight", outC: outDim, inC: dim, k: 3)
        self.convBias = try loadBias(store, key: "\(prefix).resample.1.bias", outC: outDim)
        switch mode {
        case .upsample3d:
            self.timeConv = try Qwen21VAECausalConv(store: store, prefix: "\(prefix).time_conv", inChannels: dim, outChannels: dim * 2, kernelSize: 1)
        case .downsample3d:
            self.timeConv = try Qwen21VAECausalConv(store: store, prefix: "\(prefix).time_conv", inChannels: dim, outChannels: dim, kernelSize: 1)
        case .upsample2d, .downsample2d:
            self.timeConv = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if mode.isUpsample {
            let xUp = repeated(repeated(x, count: 2, axis: 3), count: 2, axis: 4)
            let x2d = xUp.squeezed(axis: 2).transposed(0, 2, 3, 1)
            let y = conv2d(x2d, convWeight, stride: 1, padding: 1) + convBias
            return y.transposed(0, 3, 1, 2).expandedDimensions(axis: 2)
        } else {
            let xPad = padded(x, widths: [.init(0), .init(0), .init(0), .init((0, 1)), .init((0, 1))])
            let x2d = xPad.squeezed(axis: 2).transposed(0, 2, 3, 1)
            let y = conv2d(x2d, convWeight, stride: 2, padding: 0) + convBias
            return y.transposed(0, 3, 1, 2).expandedDimensions(axis: 2)
        }
    }
}

private func avgDown3D(
    _ x: MLXArray,
    inChannels: Int,
    outChannels: Int,
    factorT: Int,
    factorS: Int
) -> MLXArray {
    let factor = factorT * factorS * factorS
    let groupSize = inChannels * factor / outChannels
    let padT = (factorT - x.dim(2) % factorT) % factorT
    var h = x
    if padT > 0 {
        h = padded(h, widths: [.init(0), .init(0), .init((padT, 0)), .init(0), .init(0)])
    }
    let b = h.dim(0)
    let c = h.dim(1)
    let t = h.dim(2)
    let height = h.dim(3)
    let width = h.dim(4)
    h = h.reshaped(b, c, t / factorT, factorT, height / factorS, factorS, width / factorS, factorS)
    h = h.transposed(0, 1, 3, 5, 7, 2, 4, 6)
    h = h.reshaped(b, outChannels, groupSize, t / factorT, height / factorS, width / factorS)
    return mean(h, axis: 2)
}

private func dupUp3D(
    _ x: MLXArray,
    inChannels: Int,
    outChannels: Int,
    factorT: Int,
    factorS: Int,
    firstChunk: Bool
) -> MLXArray {
    let factor = factorT * factorS * factorS
    let repeats = outChannels * factor / inChannels
    let b = x.dim(0)
    let t = x.dim(2)
    let height = x.dim(3)
    let width = x.dim(4)
    var h = repeated(x, count: repeats, axis: 1)
    h = h.reshaped(b, outChannels, factorT, factorS, factorS, t, height, width)
    h = h.transposed(0, 1, 5, 2, 6, 3, 7, 4)
    h = h.reshaped(b, outChannels, t * factorT, height * factorS, width * factorS)
    if firstChunk {
        h = h[0..., 0..., (factorT - 1)..., 0..., 0...]
    }
    return h
}

private final class Qwen21VAEResidualDownBlock {
    let inDim: Int
    let outDim: Int
    let factorT: Int
    let factorS: Int
    let resnets: [Qwen21VAEResidualBlock]
    let downsampler: Qwen21VAEResample?

    init(
        store: WeightStore,
        prefix: String,
        inDim: Int,
        outDim: Int,
        numResBlocks: Int,
        temporalDownsample: Bool,
        downFlag: Bool
    ) throws {
        self.inDim = inDim
        self.outDim = outDim
        self.factorT = temporalDownsample ? 2 : 1
        self.factorS = downFlag ? 2 : 1

        var ress: [Qwen21VAEResidualBlock] = []
        var curDim = inDim
        for i in 0 ..< numResBlocks {
            ress.append(try Qwen21VAEResidualBlock(store: store, prefix: "\(prefix).resnets.\(i)", inDim: curDim, outDim: outDim))
            curDim = outDim
        }
        self.resnets = ress

        if downFlag {
            let mode: Qwen21VAEResampleMode = temporalDownsample ? .downsample3d : .downsample2d
            self.downsampler = try Qwen21VAEResample(store: store, prefix: "\(prefix).downsampler", dim: outDim, mode: mode)
        } else {
            self.downsampler = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xCopy = x
        var h = x
        for resnet in resnets {
            h = resnet(h)
        }
        if let downsampler {
            h = downsampler(h)
        }
        let shortcut = avgDown3D(xCopy, inChannels: inDim, outChannels: outDim, factorT: factorT, factorS: factorS)
        return h + shortcut
    }
}

private final class Qwen21VAEResidualUpBlock {
    let inDim: Int
    let outDim: Int
    let factorT: Int
    let factorS: Int
    let upFlag: Bool
    let resnets: [Qwen21VAEResidualBlock]
    let upsampler: Qwen21VAEResample?

    init(
        store: WeightStore,
        prefix: String,
        inDim: Int,
        outDim: Int,
        numResBlocks: Int,
        temporalUpsample: Bool,
        upFlag: Bool
    ) throws {
        self.inDim = inDim
        self.outDim = outDim
        self.factorT = temporalUpsample ? 2 : 1
        self.factorS = upFlag ? 2 : 1
        self.upFlag = upFlag

        var ress: [Qwen21VAEResidualBlock] = []
        var curDim = inDim
        for i in 0 ..< (numResBlocks + 1) {
            ress.append(try Qwen21VAEResidualBlock(store: store, prefix: "\(prefix).resnets.\(i)", inDim: curDim, outDim: outDim))
            curDim = outDim
        }
        self.resnets = ress

        if upFlag {
            let mode: Qwen21VAEResampleMode = temporalUpsample ? .upsample3d : .upsample2d
            self.upsampler = try Qwen21VAEResample(store: store, prefix: "\(prefix).upsampler", dim: outDim, mode: mode, upsampleOutDim: outDim)
        } else {
            self.upsampler = nil
        }
    }

    func callAsFunction(_ x: MLXArray, firstChunk: Bool) -> MLXArray {
        let xCopy = x
        var h = x
        for resnet in resnets {
            h = resnet(h)
        }
        if let upsampler {
            h = upsampler(h)
        }
        if upFlag {
            let shortcut = dupUp3D(
                xCopy,
                inChannels: inDim,
                outChannels: outDim,
                factorT: factorT,
                factorS: factorS,
                firstChunk: firstChunk
            )
            h = h + shortcut
        }
        return h
    }
}

// MARK: - Encoder & Decoder & Complete VAE

private final class Qwen21VAEEncoder {
    let convIn: Qwen21VAECausalConv
    let downBlocks: [Qwen21VAEResidualDownBlock]
    let midBlock: Qwen21VAEMidBlock
    let normOut: Qwen21VAERMSNorm
    let convOut: Qwen21VAECausalConv

    init(store: WeightStore, config: Qwen21VAEConfig) throws {
        let dims = ([1] + config.dimMult).map { config.baseDim * $0 }
        self.convIn = try Qwen21VAECausalConv(store: store, prefix: "encoder.conv_in", inChannels: config.inChannels, outChannels: dims[0], kernelSize: 3, padding: 1)

        var blocks: [Qwen21VAEResidualDownBlock] = []
        for i in 0 ..< config.dimMult.count {
            let downFlag = i != (config.dimMult.count - 1)
            let tempDown = downFlag ? config.temporalDownsample[i] : false
            blocks.append(
                try Qwen21VAEResidualDownBlock(
                    store: store,
                    prefix: "encoder.down_blocks.\(i)",
                    inDim: dims[i],
                    outDim: dims[i + 1],
                    numResBlocks: config.numResBlocks,
                    temporalDownsample: tempDown,
                    downFlag: downFlag
                )
            )
        }
        self.downBlocks = blocks
        self.midBlock = try Qwen21VAEMidBlock(store: store, prefix: "encoder.mid_block", dim: dims.last!)
        self.normOut = try Qwen21VAERMSNorm(store: store, prefix: "encoder.norm_out", dim: dims.last!, images: false)
        self.convOut = try Qwen21VAECausalConv(store: store, prefix: "encoder.conv_out", inChannels: dims.last!, outChannels: 2 * config.zDim, kernelSize: 3, padding: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        for block in downBlocks {
            h = block(h)
        }
        h = midBlock(h)
        h = normOut(h)
        h = silu(h)
        return convOut(h)
    }
}

private final class Qwen21VAEDecoder {
    let convIn: Qwen21VAECausalConv
    let midBlock: Qwen21VAEMidBlock
    let upBlocks: [Qwen21VAEResidualUpBlock]
    let normOut: Qwen21VAERMSNorm
    let convOut: Qwen21VAECausalConv

    init(store: WeightStore, config: Qwen21VAEConfig) throws {
        let revMult = Array(config.dimMult.reversed())
        let dims = ([config.dimMult.last!] + revMult).map { config.decoderBaseDim * $0 }
        let temporalUpsample = Array(config.temporalDownsample.reversed())

        self.convIn = try Qwen21VAECausalConv(store: store, prefix: "decoder.conv_in", inChannels: config.zDim, outChannels: dims[0], kernelSize: 3, padding: 1)
        self.midBlock = try Qwen21VAEMidBlock(store: store, prefix: "decoder.mid_block", dim: dims[0])

        var blocks: [Qwen21VAEResidualUpBlock] = []
        for i in 0 ..< config.dimMult.count {
            let upFlag = i != (config.dimMult.count - 1)
            let tempUp = upFlag ? temporalUpsample[i] : false
            blocks.append(
                try Qwen21VAEResidualUpBlock(
                    store: store,
                    prefix: "decoder.up_blocks.\(i)",
                    inDim: dims[i],
                    outDim: dims[i + 1],
                    numResBlocks: config.numResBlocks,
                    temporalUpsample: tempUp,
                    upFlag: upFlag
                )
            )
        }
        self.upBlocks = blocks
        self.normOut = try Qwen21VAERMSNorm(store: store, prefix: "decoder.norm_out", dim: dims.last!, images: false)
        self.convOut = try Qwen21VAECausalConv(store: store, prefix: "decoder.conv_out", inChannels: dims.last!, outChannels: config.outChannels, kernelSize: 3, padding: 1)
    }

    func callAsFunction(_ x: MLXArray, firstChunk: Bool = true) -> MLXArray {
        var h = convIn(x)
        h = midBlock(h)
        for block in upBlocks {
            h = block(h, firstChunk: firstChunk)
        }
        h = normOut(h)
        h = silu(h)
        return convOut(h)
    }

    /// Row-strip + chunked-attention decode for `T = 1` images in NHWC `[B, H, W, C]`.
    ///
    /// `Qwen21VAERMSNorm` is per-pixel (channel-axis only), so each strip is mathematically identical
    /// to full-image evaluation with a 1-row halo for 3×3 convolutions and edge-only zero padding.
    /// `dupUp3D` shortcuts in upsampling blocks are evaluated per output strip so no full-resolution
    /// shortcut buffer is ever allocated.
    func decodeStripsNHWC(
        _ zNHWC: MLXArray,
        firstChunk: Bool = true,
        stripRows: Int = QwenImage21VAE.defaultStripRows,
        attentionChunk: Int = QwenImage21VAE.defaultAttentionChunk
    ) -> MLXArray {
        var x = conv2d(zNHWC, convIn.weight, stride: IntOrPair(1), padding: IntOrPair(1)) + convIn.bias
        eval(x)

        x = Self.resnetStrips(midBlock.resnets[0], x, stripRows: stripRows)
        for i in 0 ..< midBlock.attentions.count {
            x = Self.attentionChunkedNHWC(midBlock.attentions[i], x, chunkSize: attentionChunk)
            x = Self.resnetStrips(midBlock.resnets[i + 1], x, stripRows: stripRows)
        }

        for block in upBlocks {
            let xCopy = x
            for resnet in block.resnets {
                x = Self.resnetStrips(resnet, x, stripRows: stripRows)
            }
            if block.upFlag, let upsampler = block.upsampler {
                x = Self.upsampleWithShortcutStrips(
                    upsampler: upsampler,
                    h: x,
                    xCopy: xCopy,
                    inDim: block.inDim,
                    outDim: block.outDim,
                    factorT: block.factorT,
                    factorS: block.factorS,
                    firstChunk: firstChunk,
                    stripRows: stripRows
                )
            }
        }

        let outNorm = normOut
        let outW = convOut.weight
        let outB = convOut.bias
        x = Self.mapRows(x, stripRows: stripRows) { r0, r1, height in
            let out = Self.conv3x3Rows(weight: outW, bias: outB, r0: r0, r1: r1, height: height) { a, b in
                silu(outNorm.callNHWC(x[0..., a ..< b, 0..., 0...]))
            }
            return clip(out, min: Float(-1.0), max: Float(1.0))
        }
        return x.transposed(0, 3, 1, 2).expandedDimensions(axis: 2)
    }

    private static func resnetStrips(_ block: Qwen21VAEResidualBlock, _ x: MLXArray, stripRows: Int) -> MLXArray {
        let h = mapRows(x, stripRows: stripRows) { r0, r1, height in
            conv3x3Rows(weight: block.conv1.weight, bias: block.conv1.bias, r0: r0, r1: r1, height: height) { a, b in
                silu(block.norm1.callNHWC(x[0..., a ..< b, 0..., 0...]))
            }
        }
        return mapRows(h, stripRows: stripRows) { r0, r1, height in
            let convOut = conv3x3Rows(weight: block.conv2.weight, bias: block.conv2.bias, r0: r0, r1: r1, height: height) { a, b in
                silu(block.norm2.callNHWC(h[0..., a ..< b, 0..., 0...]))
            }
            var residual = x[0..., r0 ..< r1, 0..., 0...]
            if let sc = block.convShortcut {
                residual = conv2d(residual, sc.weight, stride: IntOrPair(1), padding: IntOrPair(0)) + sc.bias
            }
            return convOut + residual
        }
    }

    private static func upsampleWithShortcutStrips(
        upsampler: Qwen21VAEResample,
        h: MLXArray,
        xCopy: MLXArray,
        inDim: Int,
        outDim: Int,
        factorT: Int,
        factorS: Int,
        firstChunk: Bool,
        stripRows: Int
    ) -> MLXArray {
        let lowH = h.dim(1)
        let height = 2 * lowH

        func nearestRows(_ a: Int, _ b: Int) -> MLXArray {
            let ia = a / 2
            let ib = (b + 1) / 2
            let slice = h[0..., ia ..< ib, 0..., 0...]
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
            let upStrip = conv3x3Rows(
                weight: upsampler.convWeight,
                bias: upsampler.convBias,
                r0: r0,
                r1: r1,
                height: height,
                source: nearestRows
            )
            // Compute dupUp3D shortcut only for the source rows covering [r0, r1).
            let ia = r0 / factorS
            let ib = (r1 + factorS - 1) / factorS
            let xSlice5D = xCopy[0..., ia ..< ib, 0..., 0...]
                .transposed(0, 3, 1, 2)
                .expandedDimensions(axis: 2)
            let sc5D = dupUp3D(
                xSlice5D,
                inChannels: inDim,
                outChannels: outDim,
                factorT: factorT,
                factorS: factorS,
                firstChunk: firstChunk
            )
            let scNHWC = sc5D.squeezed(axis: 2).transposed(0, 2, 3, 1)
            let localA = r0 - factorS * ia
            let localB = r1 - factorS * ia
            let strip = upStrip + scNHWC[0..., localA ..< localB, 0..., 0...]
            eval(strip)
            parts.append(strip)
            r0 = r1
        }
        return joinStrips(parts)
    }

    private static func attentionChunkedNHWC(
        _ block: Qwen21VAEAttentionBlock,
        _ x: MLXArray,
        chunkSize: Int
    ) -> MLXArray {
        let batch = x.dim(0)
        let height = x.dim(1)
        let width = x.dim(2)
        let channels = x.dim(3)
        let tokens = height * width

        let xNorm = block.norm.callNHWC(x)
        let qkv = (conv2d(xNorm, block.toQKVWeight) + block.toQKVBias).reshaped(batch, 1, tokens, 3 * channels)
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
        let out = x + (conv2d(attended, block.projWeight) + block.projBias)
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

/// AutoencoderKLQwenImage21: 16× spatial compression, 64 latent channels, 4-channel RGBA.
/// Direct port of `src/server/qds/qwen21/vae.py`.
public final class QwenImage21VAE {
    public static let defaultStripRows: Int = 128
    public static let defaultAttentionChunk: Int = 4096

    public let config: Qwen21VAEConfig
    public let consumedKeyCount: Int
    public let totalCheckpointKeyCount: Int
    public var useStripDecode: Bool = true
    public var stripRows: Int = QwenImage21VAE.defaultStripRows
    public var attentionChunk: Int = QwenImage21VAE.defaultAttentionChunk

    private let encoder: Qwen21VAEEncoder
    private let quantConvWeight: MLXArray
    private let quantConvBias: MLXArray
    private let postQuantConvWeight: MLXArray
    private let postQuantConvBias: MLXArray
    private let decoder: Qwen21VAEDecoder
    private let latentsMean: MLXArray
    private let latentsStd: MLXArray

    public init(store: WeightStore, config: Qwen21VAEConfig = .default) throws {
        self.config = config
        self.encoder = try Qwen21VAEEncoder(store: store, config: config)
        self.quantConvWeight = try loadConv2dWeight(store, key: "quant_conv.weight", outC: 2 * config.zDim, inC: 2 * config.zDim, k: 1)
        self.quantConvBias = try loadBias(store, key: "quant_conv.bias", outC: 2 * config.zDim)
        self.postQuantConvWeight = try loadConv2dWeight(store, key: "post_quant_conv.weight", outC: config.zDim, inC: config.zDim, k: 1)
        self.postQuantConvBias = try loadBias(store, key: "post_quant_conv.bias", outC: config.zDim)
        self.decoder = try Qwen21VAEDecoder(store: store, config: config)
        self.latentsMean = MLXArray(config.latentsMean).reshaped(1, config.zDim, 1, 1, 1)
        self.latentsStd = MLXArray(config.latentsStd).reshaped(1, config.zDim, 1, 1, 1)
        self.consumedKeyCount = store.consumedCount
        self.totalCheckpointKeyCount = store.count
    }

    public convenience init(safetensors url: URL, config: Qwen21VAEConfig = .default) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
        try store.finish()
    }

    /// Encodes `(B, 4, 1, H, W)` or `(B, 4, H, W)` image in `[-1, 1]` to normalized `(B, 64, 1, H/16, W/16)` latents.
    public func encode(_ x: MLXArray) -> MLXArray {
        let x5d = x.ndim == 4 ? x.expandedDimensions(axis: 2) : x
        let h = encoder(x5d)
        let h2d = h.squeezed(axis: 2).transposed(0, 2, 3, 1)
        let enc = (conv2d(h2d, quantConvWeight) + quantConvBias)
            .transposed(0, 3, 1, 2)
            .expandedDimensions(axis: 2)
        let meanVal = split(enc, parts: 2, axis: 1)[0]
        return (meanVal - latentsMean) / latentsStd
    }

    /// Decodes `(B, 64, 1, H, W)` or `(B, 64, H, W)` latents to 4-channel RGBA `(B, 4, 1, 16*H, 16*W)` in `[-1, 1]`.
    public func decode(_ z: MLXArray) -> MLXArray {
        let z5d = z.ndim == 4 ? z.expandedDimensions(axis: 2) : z
        let zDenorm = z5d * latentsStd + latentsMean
        if useStripDecode && zDenorm.dim(2) == 1 {
            let z2d = zDenorm.squeezed(axis: 2).transposed(0, 2, 3, 1)
            let xNHWC = conv2d(z2d, postQuantConvWeight) + postQuantConvBias
            eval(xNHWC)
            return decoder.decodeStripsNHWC(
                xNHWC,
                firstChunk: true,
                stripRows: stripRows,
                attentionChunk: attentionChunk
            )
        }
        let z2d = zDenorm.squeezed(axis: 2).transposed(0, 2, 3, 1)
        let x = (conv2d(z2d, postQuantConvWeight) + postQuantConvBias)
            .transposed(0, 3, 1, 2)
            .expandedDimensions(axis: 2)
        let out = decoder(x, firstChunk: true)
        return clip(out, min: Float(-1.0), max: Float(1.0))
    }
}
