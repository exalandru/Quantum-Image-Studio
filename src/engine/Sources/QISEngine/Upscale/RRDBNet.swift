import Foundation
import MLX
import MLXNN

/// Constants for Real-ESRGAN's RRDBNet, matching `src/server/qds/upscale/rrdbnet.py`.
public enum RRDBNetConstants {
    /// Upstream LeakyReLU slope used by every activation in RRDBNet.
    public static let negativeSlope: Float = 0.2
    /// Upstream residual branch scaling in both `ResidualDenseBlock` and `RRDB`.
    public static let residualScale: Float = 0.2
}

/// Double both spatial axes by exact pixel replication in NHWC `[B, H, W, C]`.
/// Matches `qds.upscale.rrdbnet.nearest_upsample_2x`.
public func nearestUpsample2x(_ x: MLXArray) -> MLXArray {
    let b = x.dim(0)
    let h = x.dim(1)
    let w = x.dim(2)
    let c = x.dim(3)
    let expanded = x.reshaped(b, h, 1, w, 1, c)
    let tiled = broadcast(expanded, to: [b, h, 2, w, 2, c])
    return tiled.reshaped(b, h * 2, w * 2, c)
}

/// 3x3 stride-1 padding-1 NHWC convolution with bias.
private final class RRDBConv3x3 {
    let weight: MLXArray  // [outChannels, 3, 3, inChannels]
    let bias: MLXArray    // [outChannels]

    init(
        tensors: [String: MLXArray],
        prefix: String,
        inChannels: Int,
        outChannels: Int
    ) throws {
        let wKey = "\(prefix).weight"
        let bKey = "\(prefix).bias"
        let expectedW = [outChannels, 3, 3, inChannels]
        let expectedB = [outChannels]

        guard let w = tensors[wKey] else {
            throw WeightError.missing(wKey)
        }
        guard w.shape == expectedW else {
            throw UpscaleError.shapeMismatch(key: wKey, expected: expectedW, got: w.shape)
        }
        guard let b = tensors[bKey] else {
            throw WeightError.missing(bKey)
        }
        guard b.shape == expectedB else {
            throw UpscaleError.shapeMismatch(key: bKey, expected: expectedB, got: b.shape)
        }
        self.weight = w
        self.bias = b
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv2d(x, weight, stride: 1, padding: 1) + bias
    }
}

/// Five 3x3 convolutions with dense channel concatenation and 0.2 residual scaling.
private final class ResidualDenseBlock {
    let conv1: RRDBConv3x3
    let conv2: RRDBConv3x3
    let conv3: RRDBConv3x3
    let conv4: RRDBConv3x3
    let conv5: RRDBConv3x3

    init(tensors: [String: MLXArray], prefix: String, numFeat: Int, numGrowCh: Int) throws {
        self.conv1 = try RRDBConv3x3(tensors: tensors, prefix: "\(prefix).conv1", inChannels: numFeat, outChannels: numGrowCh)
        self.conv2 = try RRDBConv3x3(tensors: tensors, prefix: "\(prefix).conv2", inChannels: numFeat + numGrowCh, outChannels: numGrowCh)
        self.conv3 = try RRDBConv3x3(tensors: tensors, prefix: "\(prefix).conv3", inChannels: numFeat + 2 * numGrowCh, outChannels: numGrowCh)
        self.conv4 = try RRDBConv3x3(tensors: tensors, prefix: "\(prefix).conv4", inChannels: numFeat + 3 * numGrowCh, outChannels: numGrowCh)
        self.conv5 = try RRDBConv3x3(tensors: tensors, prefix: "\(prefix).conv5", inChannels: numFeat + 4 * numGrowCh, outChannels: numFeat)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let slope = RRDBNetConstants.negativeSlope
        let x1 = leakyRelu(conv1(x), negativeSlope: slope)
        let x2 = leakyRelu(conv2(concatenated([x, x1], axis: -1)), negativeSlope: slope)
        let x3 = leakyRelu(conv3(concatenated([x, x1, x2], axis: -1)), negativeSlope: slope)
        let x4 = leakyRelu(conv4(concatenated([x, x1, x2, x3], axis: -1)), negativeSlope: slope)
        let x5 = conv5(concatenated([x, x1, x2, x3, x4], axis: -1))
        return x5 * RRDBNetConstants.residualScale + x
    }
}

/// Three `ResidualDenseBlock`s in series with an outer 0.2 residual scaling.
private final class RRDB {
    let rdb1: ResidualDenseBlock
    let rdb2: ResidualDenseBlock
    let rdb3: ResidualDenseBlock

    init(tensors: [String: MLXArray], prefix: String, numFeat: Int, numGrowCh: Int) throws {
        self.rdb1 = try ResidualDenseBlock(tensors: tensors, prefix: "\(prefix).rdb1", numFeat: numFeat, numGrowCh: numGrowCh)
        self.rdb2 = try ResidualDenseBlock(tensors: tensors, prefix: "\(prefix).rdb2", numFeat: numFeat, numGrowCh: numGrowCh)
        self.rdb3 = try ResidualDenseBlock(tensors: tensors, prefix: "\(prefix).rdb3", numFeat: numFeat, numGrowCh: numGrowCh)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let out = rdb3(rdb2(rdb1(x)))
        return out * RRDBNetConstants.residualScale + x
    }
}

/// Intermediate stage outputs from `RRDBNet.forwardWithStages(_:)`, used for parity tests.
public struct RRDBNetStages {
    public let convFirst: MLXArray
    public let block0: MLXArray
    public let blockLast: MLXArray
    public let convBody: MLXArray
    public let up1: MLXArray
    public let up2: MLXArray
    public let hr: MLXArray
    public let last: MLXArray
}

/// Real-ESRGAN's RRDBNet (native x4, NHWC in / NHWC out).
/// Weights are loaded directly from the shipped safetensors without conversion,
/// preserving their native dtype (float16 / bfloat16 / float32).
public final class RRDBNet {
    public let spec: UpscalerSpec
    public let dtype: DType

    private let convFirst: RRDBConv3x3
    private let body: [RRDB]
    private let convBody: RRDBConv3x3
    private let convUp1: RRDBConv3x3
    private let convUp2: RRDBConv3x3
    private let convHR: RRDBConv3x3
    private let convLast: RRDBConv3x3

    private init(spec: UpscalerSpec, tensors: [String: MLXArray]) throws {
        try Self.verifyStateDict(spec: spec, tensors: tensors)

        let nf = spec.numFeat
        let ng = spec.numGrowCh

        self.spec = spec
        self.convFirst = try RRDBConv3x3(tensors: tensors, prefix: "conv_first", inChannels: 3, outChannels: nf)
        var blocks: [RRDB] = []
        blocks.reserveCapacity(spec.numBlock)
        for idx in 0 ..< spec.numBlock {
            blocks.append(try RRDB(tensors: tensors, prefix: "body.\(idx)", numFeat: nf, numGrowCh: ng))
        }
        self.body = blocks
        self.convBody = try RRDBConv3x3(tensors: tensors, prefix: "conv_body", inChannels: nf, outChannels: nf)
        self.convUp1 = try RRDBConv3x3(tensors: tensors, prefix: "conv_up1", inChannels: nf, outChannels: nf)
        self.convUp2 = try RRDBConv3x3(tensors: tensors, prefix: "conv_up2", inChannels: nf, outChannels: nf)
        self.convHR = try RRDBConv3x3(tensors: tensors, prefix: "conv_hr", inChannels: nf, outChannels: nf)
        self.convLast = try RRDBConv3x3(tensors: tensors, prefix: "conv_last", inChannels: nf, outChannels: 3)
        self.dtype = self.convFirst.weight.dtype
    }

    /// Exact tensor-name check matching `qds.upscale.weights.verify_state_dict`.
    public static func verifyStateDict(spec: UpscalerSpec, tensors: [String: MLXArray]) throws {
        let expected = spec.expectedTensorNames()
        let found = Set(tensors.keys)
        if found == expected {
            return
        }
        let missing = expected.subtracting(found).sorted()
        let unexpected = found.subtracting(expected).sorted()
        throw UpscaleError.tensorMismatch(
            specKey: spec.key,
            expectedCount: spec.tensorCount,
            missing: missing,
            unexpected: unexpected
        )
    }

    /// Load from an in-memory tensor dictionary (primarily for unit tests).
    public static func load(spec: UpscalerSpec, tensors: [String: MLXArray]) throws -> RRDBNet {
        try RRDBNet(spec: spec, tensors: tensors)
    }

    /// Load directly from a `.safetensors` file (no conversion, preserves shipped dtype).
    public static func load(spec: UpscalerSpec, fileURL: URL) throws -> RRDBNet {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw UpscaleError.weightsFileMissing(fileURL.path)
        }
        let tensors = try loadSafetensors(fileURL)
        return try RRDBNet(spec: spec, tensors: tensors)
    }

    /// Parity / bench form: a directory containing `model.safetensors` (or a direct `.safetensors` path). Jobs use `load(spec:fileURL:)`.
    public static func load(spec: UpscalerSpec, directoryOrFile: URL) throws -> RRDBNet {
        let fileURL = spec.weightsFileURL(in: directoryOrFile)
        return try load(spec: spec, fileURL: fileURL)
    }

    /// Forward pass `[B, H, W, 3]` -> `[B, H*4, W*4, 3]` in NHWC.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let slope = RRDBNetConstants.negativeSlope
        let feat0 = convFirst(x)
        var b = feat0
        for block in body {
            b = block(b)
        }
        var feat = feat0 + convBody(b)
        feat = leakyRelu(convUp1(nearestUpsample2x(feat)), negativeSlope: slope)
        feat = leakyRelu(convUp2(nearestUpsample2x(feat)), negativeSlope: slope)
        feat = leakyRelu(convHR(feat), negativeSlope: slope)
        return convLast(feat)
    }

    /// Forward pass returning intermediate stage tensors for stage-by-stage parity tests.
    public func forwardWithStages(_ x: MLXArray) -> RRDBNetStages {
        let slope = RRDBNetConstants.negativeSlope
        let feat0 = convFirst(x)
        var b = feat0
        var block0: MLXArray = feat0
        var blockLast: MLXArray = feat0
        for (idx, block) in body.enumerated() {
            b = block(b)
            if idx == 0 { block0 = b }
            if idx == body.count - 1 { blockLast = b }
        }
        let featBody = feat0 + convBody(b)
        let up1 = leakyRelu(convUp1(nearestUpsample2x(featBody)), negativeSlope: slope)
        let up2 = leakyRelu(convUp2(nearestUpsample2x(up1)), negativeSlope: slope)
        let hr = leakyRelu(convHR(up2), negativeSlope: slope)
        let last = convLast(hr)
        return RRDBNetStages(
            convFirst: feat0,
            block0: block0,
            blockLast: blockLast,
            convBody: featBody,
            up1: up1,
            up2: up2,
            hr: hr,
            last: last
        )
    }
}
