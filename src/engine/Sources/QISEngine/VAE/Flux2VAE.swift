import Foundation
import MLX
import MLXNN

// MARK: - Weight helpers

private func transposeConv2DWeight(_ w: MLXArray) -> MLXArray {
    precondition(w.ndim == 4, "expected 4D conv2d weight, got \(w.shape)")
    return contiguous(w.transposed(0, 2, 3, 1))
}

// MARK: - Building blocks (direct port of mflux/models/flux2/model/flux2_vae/)

private final class Flux2GroupNorm {
    let numGroups: Int
    let eps: Float
    let weight: MLXArray  // [C], computeDType
    let bias: MLXArray    // [C], computeDType
    let computeDType: DType

    init(store: WeightStore, prefix: String, channels: Int, groups: Int = 32, eps: Float = 1e-6) throws {
        self.numGroups = groups
        self.eps = eps
        self.computeDType = store.computeDType
        self.weight = try store.take("\(prefix).weight", shape: [channels]).asType(store.computeDType)
        self.bias = try store.take("\(prefix).bias", shape: [channels]).asType(store.computeDType)
    }

    /// Matches `mlx.nn.GroupNorm(..., pytorch_compatible=True)` called on `x.astype(mx.float32)`
    /// and cast back to the compute dtype. Input `x` is NHWC `[B, H, W, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xF32 = x.asType(.float32)
        let batch = xF32.dim(0)
        let height = xF32.dim(1)
        let width = xF32.dim(2)
        let channels = xF32.dim(3)
        let groupSize = channels / numGroups

        // PyTorch-compatible group norm: reshape [B, H*W, G, C/G] -> transpose to [B, G, H*W*C/G]
        let reshaped = xF32.reshaped(batch, height * width, numGroups, groupSize)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, numGroups, height * width * groupSize)
        let normed = MLXFast.layerNorm(reshaped, weight: nil, bias: nil, eps: eps)
        let restored = normed.reshaped(batch, numGroups, height * width, groupSize)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, height, width, channels)
        let scaled = restored * weight.asType(.float32) + bias.asType(.float32)
        return scaled.asType(computeDType)
    }
}

private final class Flux2Conv2D {
    let weight: MLXArray  // [O, kH, kW, I], computeDType
    let bias: MLXArray    // [O], computeDType
    let stride: IntOrPair
    let padding: IntOrPair

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0
    ) throws {
        let raw = try store.take(
            "\(prefix).weight",
            shape: [outChannels, inChannels, kernelSize, kernelSize]
        ).asType(store.computeDType)
        self.weight = transposeConv2DWeight(raw)
        self.bias = try store.take("\(prefix).bias", shape: [outChannels]).asType(store.computeDType)
        self.stride = IntOrPair(stride)
        self.padding = IntOrPair(padding)
    }

    /// Operates on NHWC `[B, H, W, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv2d(x, weight, stride: stride, padding: padding) + bias
    }
}

private final class Flux2Linear {
    let weight: MLXArray  // [O, I], computeDType
    let bias: MLXArray    // [O], computeDType

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        self.weight = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(store.computeDType)
        self.bias = try store.take("\(prefix).bias", shape: [outFeatures]).asType(store.computeDType)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        addMM(bias, x, weight.transposed())
    }
}

private final class Flux2ResnetBlock2D {
    let norm1: Flux2GroupNorm
    let conv1: Flux2Conv2D
    let norm2: Flux2GroupNorm
    let conv2: Flux2Conv2D
    let convShortcut: Flux2Conv2D?

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        eps: Float = 1e-6,
        groups: Int = 32
    ) throws {
        self.norm1 = try Flux2GroupNorm(store: store, prefix: "\(prefix).norm1", channels: inChannels, groups: groups, eps: eps)
        self.conv1 = try Flux2Conv2D(store: store, prefix: "\(prefix).conv1", inChannels: inChannels, outChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
        self.norm2 = try Flux2GroupNorm(store: store, prefix: "\(prefix).norm2", channels: outChannels, groups: groups, eps: eps)
        self.conv2 = try Flux2Conv2D(store: store, prefix: "\(prefix).conv2", inChannels: outChannels, outChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
        if inChannels != outChannels {
            self.convShortcut = try Flux2Conv2D(store: store, prefix: "\(prefix).conv_shortcut", inChannels: inChannels, outChannels: outChannels, kernelSize: 1, stride: 1, padding: 0)
        } else {
            self.convShortcut = nil
        }
    }

    /// Input/output NCHW `[B, C, H, W]`.
    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let nhwc = hiddenStates.transposed(0, 2, 3, 1)
        var residual = nhwc

        var h = norm1(nhwc)
        h = silu(h)
        h = conv1(h)
        h = norm2(h)
        h = silu(h)
        h = conv2(h)

        if let convShortcut {
            residual = convShortcut(residual)
        }
        return (h + residual).transposed(0, 3, 1, 2)
    }
}

private final class Flux2AttentionBlock {
    let groupNorm: Flux2GroupNorm
    let toQ: Flux2Linear
    let toK: Flux2Linear
    let toV: Flux2Linear
    let toOut: Flux2Linear
    let scale: Float

    init(store: WeightStore, prefix: String, channels: Int, groups: Int = 32, eps: Float = 1e-6) throws {
        self.groupNorm = try Flux2GroupNorm(store: store, prefix: "\(prefix).group_norm", channels: channels, groups: groups, eps: eps)
        self.toQ = try Flux2Linear(store: store, prefix: "\(prefix).to_q", inFeatures: channels, outFeatures: channels)
        self.toK = try Flux2Linear(store: store, prefix: "\(prefix).to_k", inFeatures: channels, outFeatures: channels)
        self.toV = try Flux2Linear(store: store, prefix: "\(prefix).to_v", inFeatures: channels, outFeatures: channels)
        self.toOut = try Flux2Linear(store: store, prefix: "\(prefix).to_out.0", inFeatures: channels, outFeatures: channels)
        self.scale = 1.0 / Float(channels).squareRoot()
    }

    /// Input/output NCHW `[B, C, H, W]`.
    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let nhwc = hiddenStates.transposed(0, 2, 3, 1)
        let batch = nhwc.dim(0)
        let height = nhwc.dim(1)
        let width = nhwc.dim(2)
        let channels = nhwc.dim(3)

        let normed = groupNorm(nhwc)
        let q = toQ(normed).reshaped(batch, height * width, 1, channels).transposed(0, 2, 1, 3)
        let k = toK(normed).reshaped(batch, height * width, 1, channels).transposed(0, 2, 1, 3)
        let v = toV(normed).reshaped(batch, height * width, 1, channels).transposed(0, 2, 1, 3)

        var attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        attended = attended.transposed(0, 2, 1, 3).reshaped(batch, height, width, channels)
        attended = toOut(attended)

        return (nhwc + attended).transposed(0, 3, 1, 2)
    }
}

private final class Flux2UNetMidBlock2D {
    let resnets: [Flux2ResnetBlock2D]
    let attention: Flux2AttentionBlock?

    init(
        store: WeightStore,
        prefix: String,
        channels: Int,
        eps: Float = 1e-6,
        groups: Int = 32,
        addAttention: Bool = true
    ) throws {
        self.resnets = [
            try Flux2ResnetBlock2D(store: store, prefix: "\(prefix).resnets.0", inChannels: channels, outChannels: channels, eps: eps, groups: groups),
            try Flux2ResnetBlock2D(store: store, prefix: "\(prefix).resnets.1", inChannels: channels, outChannels: channels, eps: eps, groups: groups),
        ]
        if addAttention {
            self.attention = try Flux2AttentionBlock(store: store, prefix: "\(prefix).attentions.0", channels: channels, groups: groups, eps: eps)
        } else {
            self.attention = nil
        }
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = resnets[0](hiddenStates)
        if let attention {
            h = attention(h)
        }
        return resnets[1](h)
    }
}

private final class Flux2Upsample2D {
    let conv: Flux2Conv2D

    init(store: WeightStore, prefix: String, channels: Int) throws {
        self.conv = try Flux2Conv2D(store: store, prefix: "\(prefix).conv", inChannels: channels, outChannels: channels, kernelSize: 3, stride: 1, padding: 1)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = repeated(hiddenStates, count: 2, axis: 2)
        h = repeated(h, count: 2, axis: 3)
        h = conv(h.transposed(0, 2, 3, 1))
        return h.transposed(0, 3, 1, 2)
    }
}

private final class Flux2Downsample2D {
    let conv: Flux2Conv2D

    init(store: WeightStore, prefix: String, channels: Int) throws {
        self.conv = try Flux2Conv2D(store: store, prefix: "\(prefix).conv", inChannels: channels, outChannels: channels, kernelSize: 3, stride: 2, padding: 0)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = padded(hiddenStates, widths: [
            IntOrPair(0),
            IntOrPair(0),
            IntOrPair((0, 1)),
            IntOrPair((0, 1)),
        ])
        h = conv(h.transposed(0, 2, 3, 1))
        return h.transposed(0, 3, 1, 2)
    }
}

private final class Flux2UpDecoderBlock2D {
    let resnets: [Flux2ResnetBlock2D]
    let upsampler: Flux2Upsample2D?

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        numLayers: Int = 3,
        eps: Float = 1e-6,
        groups: Int = 32,
        addUpsample: Bool = true
    ) throws {
        var list: [Flux2ResnetBlock2D] = []
        list.reserveCapacity(numLayers)
        for i in 0 ..< numLayers {
            list.append(
                try Flux2ResnetBlock2D(
                    store: store,
                    prefix: "\(prefix).resnets.\(i)",
                    inChannels: i == 0 ? inChannels : outChannels,
                    outChannels: outChannels,
                    eps: eps,
                    groups: groups
                )
            )
        }
        self.resnets = list
        if addUpsample {
            self.upsampler = try Flux2Upsample2D(store: store, prefix: "\(prefix).upsamplers.0", channels: outChannels)
        } else {
            self.upsampler = nil
        }
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates
        for resnet in resnets {
            h = resnet(h)
        }
        if let upsampler {
            h = upsampler(h)
        }
        return h
    }
}

private final class Flux2DownEncoderBlock2D {
    let resnets: [Flux2ResnetBlock2D]
    let downsampler: Flux2Downsample2D?

    init(
        store: WeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        numLayers: Int = 2,
        eps: Float = 1e-6,
        groups: Int = 32,
        addDownsample: Bool = true
    ) throws {
        var list: [Flux2ResnetBlock2D] = []
        list.reserveCapacity(numLayers)
        for i in 0 ..< numLayers {
            list.append(
                try Flux2ResnetBlock2D(
                    store: store,
                    prefix: "\(prefix).resnets.\(i)",
                    inChannels: i == 0 ? inChannels : outChannels,
                    outChannels: outChannels,
                    eps: eps,
                    groups: groups
                )
            )
        }
        self.resnets = list
        if addDownsample {
            self.downsampler = try Flux2Downsample2D(store: store, prefix: "\(prefix).downsamplers.0", channels: outChannels)
        } else {
            self.downsampler = nil
        }
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates
        for resnet in resnets {
            h = resnet(h)
        }
        if let downsampler {
            h = downsampler(h)
        }
        return h
    }
}

private final class Flux2Decoder {
    let convIn: Flux2Conv2D
    let midBlock: Flux2UNetMidBlock2D
    let upBlocks: [Flux2UpDecoderBlock2D]
    let convNormOut: Flux2GroupNorm
    let convOut: Flux2Conv2D

    init(
        store: WeightStore,
        prefix: String = "decoder",
        inChannels: Int = 32,
        outChannels: Int = 3,
        blockOutChannels: [Int] = [128, 256, 512, 512],
        layersPerBlock: Int = 2,
        normNumGroups: Int = 32,
        eps: Float = 1e-6,
        midBlockAddAttention: Bool = true
    ) throws {
        let lastCh = blockOutChannels[blockOutChannels.count - 1]
        self.convIn = try Flux2Conv2D(store: store, prefix: "\(prefix).conv_in", inChannels: inChannels, outChannels: lastCh, kernelSize: 3, stride: 1, padding: 1)
        self.midBlock = try Flux2UNetMidBlock2D(store: store, prefix: "\(prefix).mid_block", channels: lastCh, eps: eps, groups: normNumGroups, addAttention: midBlockAddAttention)

        let reversed = Array(blockOutChannels.reversed())
        var blocks: [Flux2UpDecoderBlock2D] = []
        blocks.reserveCapacity(reversed.count)
        for (i, outCh) in reversed.enumerated() {
            let prevCh = i == 0 ? outCh : reversed[i - 1]
            let isFinal = i == reversed.count - 1
            blocks.append(
                try Flux2UpDecoderBlock2D(
                    store: store,
                    prefix: "\(prefix).up_blocks.\(i)",
                    inChannels: prevCh,
                    outChannels: outCh,
                    numLayers: layersPerBlock + 1,
                    eps: eps,
                    groups: normNumGroups,
                    addUpsample: !isFinal
                )
            )
        }
        self.upBlocks = blocks
        self.convNormOut = try Flux2GroupNorm(store: store, prefix: "\(prefix).conv_norm_out", channels: blockOutChannels[0], groups: normNumGroups, eps: eps)
        self.convOut = try Flux2Conv2D(store: store, prefix: "\(prefix).conv_out", inChannels: blockOutChannels[0], outChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = convIn(hiddenStates.transposed(0, 2, 3, 1)).transposed(0, 3, 1, 2)
        h = midBlock(h)
        for block in upBlocks {
            h = block(h)
        }
        h = convNormOut(h.transposed(0, 2, 3, 1))
        h = silu(h).asType(convNormOut.computeDType)
        h = convOut(h)
        return h.transposed(0, 3, 1, 2)
    }

    /// Row-strip + chunked-attention decode matching mflux 0.24 `VAEBlockDecoder` (`DECODE_LOW_MEMORY`).
    ///
    /// Runs in NHWC `[B, H, W, C]`, evaluating and freeing each strip/block before the next.
    /// GroupNorm statistics are computed over the full image in float32 across strips so there are no
    /// per-tile color shifts; 3×3 convolutions read a 1-row halo above and below each strip with
    /// zero padding only at the image edges.
    func decodeStrips(
        _ zNHWC: MLXArray,
        stripRows: Int = Flux2VAE.defaultStripRows,
        attentionChunk: Int = Flux2VAE.defaultAttentionChunk
    ) -> MLXArray {
        var x = convIn(zNHWC)
        eval(x)
        x = Self.resnetStrips(midBlock.resnets[0], x, stripRows: stripRows)
        if let attention = midBlock.attention {
            x = Self.attentionChunked(attention, x, chunkSize: attentionChunk)
        }
        x = Self.resnetStrips(midBlock.resnets[1], x, stripRows: stripRows)
        for block in upBlocks {
            for resnet in block.resnets {
                x = Self.resnetStrips(resnet, x, stripRows: stripRows)
            }
            if let upsampler = block.upsampler {
                x = Self.upsampleStrips(upsampler, x, stripRows: stripRows)
            }
        }
        let outConv = convOut
        x = Self.mapRows(x, norm: convNormOut, stripRows: stripRows) { source, r0, r1, height in
            Self.conv3x3Rows(outConv, source: source, r0: r0, r1: r1, height: height)
        }
        return x.transposed(0, 3, 1, 2)
    }

    private static func resnetStrips(_ block: Flux2ResnetBlock2D, _ x: MLXArray, stripRows: Int) -> MLXArray {
        let h = mapRows(x, norm: block.norm1, stripRows: stripRows) { source, r0, r1, height in
            conv3x3Rows(block.conv1, source: source, r0: r0, r1: r1, height: height)
        }
        return mapRows(h, norm: block.norm2, stripRows: stripRows) { source, r0, r1, height in
            var residual = x[0..., r0 ..< r1, 0..., 0...]
            if let shortcut = block.convShortcut {
                residual = shortcut(residual)
            }
            return conv3x3Rows(block.conv2, source: source, r0: r0, r1: r1, height: height) + residual
        }
    }

    private static func upsampleStrips(_ block: Flux2Upsample2D, _ x: MLXArray, stripRows: Int) -> MLXArray {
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
            let strip = conv3x3Rows(block.conv, source: nearestRows, r0: r0, r1: r1, height: height)
            eval(strip)
            parts.append(strip)
            r0 = r1
        }
        return joinStrips(parts)
    }

    private static func attentionChunked(_ block: Flux2AttentionBlock, _ x: MLXArray, chunkSize: Int) -> MLXArray {
        let batch = x.dim(0)
        let height = x.dim(1)
        let width = x.dim(2)
        let channels = x.dim(3)
        let tokens = height * width

        let normed = block.groupNorm(x)
        let q = block.toQ(normed).reshaped(batch, tokens, 1, channels).transposed(0, 2, 1, 3)
        let k = block.toK(normed).reshaped(batch, tokens, 1, channels).transposed(0, 2, 1, 3)
        let v = block.toV(normed).reshaped(batch, tokens, 1, channels).transposed(0, 2, 1, 3)
        eval(q, k, v)

        var parts: [MLXArray] = []
        var i = 0
        while i < tokens {
            let end = min(i + chunkSize, tokens)
            let qChunk = q[0..., 0..., i ..< end, 0...]
            let chunk = MLXFast.scaledDotProductAttention(
                queries: qChunk,
                keys: k,
                values: v,
                scale: block.scale,
                mask: .none
            )
            eval(chunk)
            parts.append(chunk)
            i = end
        }
        let combined = parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
        let attended = combined.transposed(0, 2, 1, 3).reshaped(batch, height, width, channels)
        let out = x + block.toOut(attended)
        eval(out)
        return out
    }

    private static func mapRows(
        _ x: MLXArray,
        norm: Flux2GroupNorm,
        stripRows: Int,
        convRows: ((Int, Int) -> MLXArray, Int, Int, Int) -> MLXArray
    ) -> MLXArray {
        let height = x.dim(1)
        let (meanVal, invStd) = groupStats(x, norm: norm, stripRows: stripRows)
        let source: (Int, Int) -> MLXArray = { a, b in
            statsNormSilu(x[0..., a ..< b, 0..., 0...], norm: norm, mean: meanVal, invStd: invStd)
        }
        var parts: [MLXArray] = []
        var r0 = 0
        while r0 < height {
            let r1 = min(r0 + stripRows, height)
            let strip = convRows(source, r0, r1, height)
            eval(strip)
            parts.append(strip)
            r0 = r1
        }
        return joinStrips(parts)
    }

    private static func conv3x3Rows(
        _ conv: Flux2Conv2D,
        source: (Int, Int) -> MLXArray,
        r0: Int,
        r1: Int,
        height: Int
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
        return conv2d(rows, conv.weight, stride: IntOrPair(1), padding: IntOrPair(0)) + conv.bias
    }

    private static func groupStats(
        _ x: MLXArray,
        norm: Flux2GroupNorm,
        stripRows: Int
    ) -> (mean: MLXArray, invStd: MLXArray) {
        let batch = x.dim(0)
        let height = x.dim(1)
        let width = x.dim(2)
        let channels = x.dim(3)
        let groups = norm.numGroups
        let groupSize = channels / groups
        let count = Float(height * width * groupSize)

        var total = MLXArray.zeros([batch, groups], dtype: .float32)
        var r0 = 0
        while r0 < height {
            let r1 = min(r0 + stripRows, height)
            let rows = x[0..., r0 ..< r1, 0..., 0...].asType(.float32)
                .reshaped(batch, (r1 - r0) * width, groups, groupSize)
            total = total + rows.sum(axes: [1, 3])
            eval(total)
            r0 = r1
        }
        let meanVal = total / count
        eval(meanVal)

        var squares = MLXArray.zeros([batch, groups], dtype: .float32)
        let meanBcast = meanVal.reshaped(batch, 1, groups, 1)
        r0 = 0
        while r0 < height {
            let r1 = min(r0 + stripRows, height)
            let rows = x[0..., r0 ..< r1, 0..., 0...].asType(.float32)
                .reshaped(batch, (r1 - r0) * width, groups, groupSize)
            let diff = rows - meanBcast
            squares = squares + (diff * diff).sum(axes: [1, 3])
            eval(squares)
            r0 = r1
        }
        let invStd = rsqrt(squares / count + norm.eps)
        eval(invStd)
        return (meanVal, invStd)
    }

    private static func statsNormSilu(
        _ rows: MLXArray,
        norm: Flux2GroupNorm,
        mean: MLXArray,
        invStd: MLXArray
    ) -> MLXArray {
        let batch = rows.dim(0)
        let h = rows.dim(1)
        let w = rows.dim(2)
        let c = rows.dim(3)
        let groups = norm.numGroups
        let groupSize = c / groups
        var y = rows.asType(.float32).reshaped(batch, h, w, groups, groupSize)
        y = (y - mean.reshaped(batch, 1, 1, groups, 1)) * invStd.reshaped(batch, 1, 1, groups, 1)
        y = y.reshaped(batch, h, w, c) * norm.weight.asType(.float32) + norm.bias.asType(.float32)
        return silu(y.asType(norm.computeDType))
    }

    private static func joinStrips(_ parts: [MLXArray]) -> MLXArray {
        if parts.count == 1 { return parts[0] }
        let joined = concatenated(parts, axis: 1)
        eval(joined)
        return joined
    }
}

private final class Flux2Encoder {
    let convIn: Flux2Conv2D
    let downBlocks: [Flux2DownEncoderBlock2D]
    let midBlock: Flux2UNetMidBlock2D
    let convNormOut: Flux2GroupNorm
    let convOut: Flux2Conv2D

    init(
        store: WeightStore,
        prefix: String = "encoder",
        inChannels: Int = 3,
        outChannels: Int = 32,
        blockOutChannels: [Int] = [128, 256, 512, 512],
        layersPerBlock: Int = 2,
        normNumGroups: Int = 32,
        eps: Float = 1e-6,
        midBlockAddAttention: Bool = true
    ) throws {
        self.convIn = try Flux2Conv2D(store: store, prefix: "\(prefix).conv_in", inChannels: inChannels, outChannels: blockOutChannels[0], kernelSize: 3, stride: 1, padding: 1)
        var blocks: [Flux2DownEncoderBlock2D] = []
        blocks.reserveCapacity(blockOutChannels.count)
        for (i, outCh) in blockOutChannels.enumerated() {
            let inCh = i > 0 ? blockOutChannels[i - 1] : blockOutChannels[0]
            let isFinal = i == blockOutChannels.count - 1
            blocks.append(
                try Flux2DownEncoderBlock2D(
                    store: store,
                    prefix: "\(prefix).down_blocks.\(i)",
                    inChannels: inCh,
                    outChannels: outCh,
                    numLayers: layersPerBlock,
                    eps: eps,
                    groups: normNumGroups,
                    addDownsample: !isFinal
                )
            )
        }
        self.downBlocks = blocks
        let lastCh = blockOutChannels[blockOutChannels.count - 1]
        self.midBlock = try Flux2UNetMidBlock2D(store: store, prefix: "\(prefix).mid_block", channels: lastCh, eps: eps, groups: normNumGroups, addAttention: midBlockAddAttention)
        self.convNormOut = try Flux2GroupNorm(store: store, prefix: "\(prefix).conv_norm_out", channels: lastCh, groups: normNumGroups, eps: eps)
        self.convOut = try Flux2Conv2D(store: store, prefix: "\(prefix).conv_out", inChannels: lastCh, outChannels: 2 * outChannels, kernelSize: 3, stride: 1, padding: 1)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = convIn(hiddenStates.transposed(0, 2, 3, 1)).transposed(0, 3, 1, 2)
        for block in downBlocks {
            h = block(h)
        }
        h = midBlock(h)
        h = convNormOut(h.transposed(0, 2, 3, 1))
        h = silu(h).asType(convNormOut.computeDType)
        h = convOut(h)
        return h.transposed(0, 3, 1, 2)
    }
}

// MARK: - Flux2VAE

/// FLUX.2 AutoencoderKL (both encoder and decoder) matching `mflux/models/flux2/model/flux2_vae/vae.py`.
///
/// Weights are loaded in `bfloat16` (matching `Ideogram4WeightDefinition` with `precision=mx.bfloat16`).
/// GroupNorm layers execute in `float32` and cast back to `bfloat16` exactly as in mflux.
public final class Flux2VAE {
    public static let latentChannels: Int = 32
    public static let scalingFactor: Float = 1.0
    public static let shiftFactor: Float = 0.0
    public static let bnEps: Float = 1e-4
    public static let defaultStripRows: Int = 128
    public static let defaultAttentionChunk: Int = 4096

    /// When `true` (default), `decode(_:)` runs mflux 0.24's row-strip + chunked-attention
    /// `VAEBlockDecoder` (`stripRows = 128`, `attentionChunk = 4096`) instead of a single full-image graph.
    public var useStripDecode: Bool = true
    public var stripRows: Int = Flux2VAE.defaultStripRows
    public var attentionChunk: Int = Flux2VAE.defaultAttentionChunk

    /// Checkpoint buffer skipped by mflux (PyTorch BatchNorm tracking counter).
    public static let skippedKeyPrefixes: [(prefix: String, reason: String)] = [
        ("bn.num_batches_tracked", "PyTorch BatchNorm tracking counter; unused by inference."),
    ]

    private let encoder: Flux2Encoder
    private let decoder: Flux2Decoder
    private let quantConv: Flux2Conv2D
    private let postQuantConv: Flux2Conv2D
    public let bnRunningMean: MLXArray  // [128], computeDType
    public let bnRunningVar: MLXArray   // [128], computeDType
    /// The dtype of the weights and activations (bfloat16 in production; the store's `computeDType`).
    public let computeDType: DType

    public init(
        store: WeightStore,
        decoderBlockOutChannels: [Int] = [128, 256, 512, 512]
    ) throws {
        let lc = Self.latentChannels
        self.computeDType = store.computeDType
        self.encoder = try Flux2Encoder(store: store)
        self.decoder = try Flux2Decoder(store: store, blockOutChannels: decoderBlockOutChannels)
        self.quantConv = try Flux2Conv2D(store: store, prefix: "quant_conv", inChannels: 2 * lc, outChannels: 2 * lc, kernelSize: 1, stride: 1, padding: 0)
        self.postQuantConv = try Flux2Conv2D(store: store, prefix: "post_quant_conv", inChannels: lc, outChannels: lc, kernelSize: 1, stride: 1, padding: 0)
        self.bnRunningMean = try store.take("bn.running_mean", shape: [4 * lc]).asType(store.computeDType)
        self.bnRunningVar = try store.take("bn.running_var", shape: [4 * lc]).asType(store.computeDType)
        for entry in Self.skippedKeyPrefixes {
            store.skip(prefix: entry.prefix)
        }
    }

    public convenience init(
        safetensors url: URL,
        decoderBlockOutChannels: [Int] = [128, 256, 512, 512],
        computeDType: DType = .bfloat16
    ) throws {
        let store = try WeightStore(safetensors: url, computeDType: computeDType)
        try self.init(store: store, decoderBlockOutChannels: decoderBlockOutChannels)
        try store.finish()
    }

    /// De-normalizes and unpatchifies `[B, 128, H/16, W/16]` packed latents into `[B, 32, H/8, W/8]`
    /// VAE latents using `bnRunningMean` / `bnRunningVar` (`eps = 1e-4`), matching `Flux2VAE.unpack_packed_latents`.
    public func unpackPackedLatents(_ packedLatents: MLXArray) -> MLXArray {
        var x = packedLatents
        if x.ndim == 5 {
            x = x[0..., 0..., 0, 0..., 0...]
        }
        let bnMean = bnRunningMean.reshaped(1, -1, 1, 1)
        let bnStd = sqrt(bnRunningVar.reshaped(1, -1, 1, 1) + Self.bnEps)
        let denorm = x * bnStd + bnMean
        let b = denorm.dim(0)
        let c = denorm.dim(1)
        let h = denorm.dim(2)
        let w = denorm.dim(3)
        return denorm
            .reshaped(b, c / 4, 2, 2, h, w)
            .transposed(0, 1, 4, 2, 5, 3)
            .reshaped(b, c / 4, h * 2, w * 2)
    }

    /// Decodes `[B, 128, H/16, W/16]` packed latents (in `bfloat16`) to `[B, 3, H, W]` in `[-1, 1]`.
    public func decodePackedLatents(_ packedLatents: MLXArray) -> MLXArray {
        decode(unpackPackedLatents(packedLatents.asType(computeDType)))
    }

    /// Encodes `[B, 3, H, W]` (or `[B, 3, 1, H, W]`) image in `[-1, 1]` to `[B, 32, H/8, W/8]`.
    public func encode(_ image: MLXArray) -> MLXArray {
        var img = image
        if img.ndim == 5 {
            img = img[0..., 0..., 0, 0..., 0...]
        }
        var enc = encoder(img)
        enc = quantConv(enc.transposed(0, 2, 3, 1)).transposed(0, 3, 1, 2)
        let parts = split(enc, parts: 2, axis: 1)
        let meanLatent = parts[0]
        return (meanLatent - Self.shiftFactor) * Self.scalingFactor
    }

    /// Decodes `[B, 32, H/8, W/8]` (or `[B, 32, 1, H/8, W/8]`) latents to `[B, 3, H, W]` in `[-1, 1]`.
    public func decode(_ latents: MLXArray) -> MLXArray {
        var z = latents
        if z.ndim == 5 {
            z = z[0..., 0..., 0, 0..., 0...]
        }
        if useStripDecode {
            z = (z.asType(computeDType) / Self.scalingFactor) + Self.shiftFactor
            let zNHWC = postQuantConv(z.transposed(0, 2, 3, 1))
            eval(zNHWC)
            return decoder.decodeStrips(zNHWC, stripRows: stripRows, attentionChunk: attentionChunk)
        }
        z = (z / Self.scalingFactor) + Self.shiftFactor
        z = postQuantConv(z.transposed(0, 2, 3, 1)).transposed(0, 3, 1, 2)
        return decoder(z)
    }
}
