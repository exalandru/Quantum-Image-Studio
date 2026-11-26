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
    let weight: MLXArray  // [C], bf16
    let bias: MLXArray    // [C], bf16

    init(store: WeightStore, prefix: String, channels: Int, groups: Int = 32, eps: Float = 1e-6) throws {
        self.numGroups = groups
        self.eps = eps
        self.weight = try store.take("\(prefix).weight", shape: [channels]).asType(.bfloat16)
        self.bias = try store.take("\(prefix).bias", shape: [channels]).asType(.bfloat16)
    }

    /// Matches `mlx.nn.GroupNorm(..., pytorch_compatible=True)` called on `x.astype(mx.float32)`
    /// and cast back to `bfloat16`. Input `x` is NHWC `[B, H, W, C]`.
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
        return scaled.asType(.bfloat16)
    }
}

private final class Flux2Conv2D {
    let weight: MLXArray  // [O, kH, kW, I], bf16
    let bias: MLXArray    // [O], bf16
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
        ).asType(.bfloat16)
        self.weight = transposeConv2DWeight(raw)
        self.bias = try store.take("\(prefix).bias", shape: [outChannels]).asType(.bfloat16)
        self.stride = IntOrPair(stride)
        self.padding = IntOrPair(padding)
    }

    /// Operates on NHWC `[B, H, W, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv2d(x, weight, stride: stride, padding: padding) + bias
    }
}

private final class Flux2Linear {
    let weight: MLXArray  // [O, I], bf16
    let bias: MLXArray    // [O], bf16

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        self.weight = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(.bfloat16)
        self.bias = try store.take("\(prefix).bias", shape: [outFeatures]).asType(.bfloat16)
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
        h = silu(h).asType(.bfloat16)
        h = convOut(h)
        return h.transposed(0, 3, 1, 2)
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
        h = silu(h).asType(.bfloat16)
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

    /// Checkpoint buffer skipped by mflux (PyTorch BatchNorm tracking counter).
    public static let skippedKeyPrefixes: [(prefix: String, reason: String)] = [
        ("bn.num_batches_tracked", "PyTorch BatchNorm tracking counter; unused by inference."),
    ]

    private let encoder: Flux2Encoder
    private let decoder: Flux2Decoder
    private let quantConv: Flux2Conv2D
    private let postQuantConv: Flux2Conv2D
    public let bnRunningMean: MLXArray  // [128], bf16
    public let bnRunningVar: MLXArray   // [128], bf16

    public init(store: WeightStore) throws {
        let lc = Self.latentChannels
        self.encoder = try Flux2Encoder(store: store)
        self.decoder = try Flux2Decoder(store: store)
        self.quantConv = try Flux2Conv2D(store: store, prefix: "quant_conv", inChannels: 2 * lc, outChannels: 2 * lc, kernelSize: 1, stride: 1, padding: 0)
        self.postQuantConv = try Flux2Conv2D(store: store, prefix: "post_quant_conv", inChannels: lc, outChannels: lc, kernelSize: 1, stride: 1, padding: 0)
        self.bnRunningMean = try store.take("bn.running_mean", shape: [4 * lc]).asType(.bfloat16)
        self.bnRunningVar = try store.take("bn.running_var", shape: [4 * lc]).asType(.bfloat16)
        for entry in Self.skippedKeyPrefixes {
            store.skip(prefix: entry.prefix)
        }
    }

    public convenience init(safetensors url: URL) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store)
        try store.finish()
    }

    /// Encodes `[B, 3, H, W]` (or `[B, 3, 1, H, W]`) image in `[-1, 1]` to `[B, 32, H/8, W/8]`.
    public func encode(_ image: MLXArray) -> MLXArray {
        var img = image
        if img.ndim == 5 {
            img = img[0..., 0..., 0, 0..., 0...]
        }
        img = img.asType(.bfloat16)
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
        z = (z / Self.scalingFactor) + Self.shiftFactor
        z = postQuantConv(z.transposed(0, 2, 3, 1)).transposed(0, 3, 1, 2)
        return decoder(z)
    }
}
