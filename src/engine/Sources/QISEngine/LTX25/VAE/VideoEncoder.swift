import Foundation
import MLX
import MLXNN

/// Convolutional video VAE ENCODER of LTX-2.5 (`VideoEncoder`, same file as the conv decoder): 4x4 space-to-depth
/// patchify, causal 3D convs (temporal replicate of the first frame in front, zero spatial padding), PixelNorm,
/// `SpaceToDepthDownsample` blocks with a group-mean skip. Channels-last (B, F, H, W, C) inside; input and output are
/// channels-first like the reference: (1, 3, F, H, W) in [-1, 1] -> normalised latent means (1, 128, F', H', W').
public final class VideoEncoder {
    enum Block {
        case res([(c1: ConvW, c2: ConvW)])
        case down(conv: ConvW, stride: (Int, Int, Int), group: Int)
    }
    let convIn: ConvW, convOut: ConvW
    let blocks: [Block]
    let stats: VideoLatentStats

    /// Encoder block plan of the shipped config: `res_x`, `compress_space_res`, `res_x`, `compress_time_res`, `res_x`,
    /// `compress_all_res`, `res_x`, `compress_all_res`, `res_x`.
    static let plan: [(String, (Int, Int, Int))] = [
        ("res", (0, 0, 0)), ("down", (1, 2, 2)), ("res", (0, 0, 0)), ("down", (2, 1, 1)), ("res", (0, 0, 0)),
        ("down", (2, 2, 2)), ("res", (0, 0, 0)), ("down", (2, 2, 2)), ("res", (0, 0, 0)),
    ]

    public init(vaeStore s: LTXWeights) throws {
        convIn = try ConvW(s, "encoder.conv_in.conv")
        convOut = try ConvW(s, "encoder.conv_out.conv")
        stats = try VideoLatentStats(vaeStore: s)
        var bl: [Block] = []
        for (i, p) in Self.plan.enumerated() {
            let pre = "encoder.down_blocks.\(i)"
            if p.0 == "res" {
                var rs: [(ConvW, ConvW)] = []
                var j = 0
                while s.has("\(pre).res_blocks.\(j).conv1.conv.weight") {
                    rs.append((try ConvW(s, "\(pre).res_blocks.\(j).conv1.conv"), try ConvW(s, "\(pre).res_blocks.\(j).conv2.conv")))
                    j += 1
                }
                bl.append(.res(rs.map { (c1: $0.0, c2: $0.1) }))
            } else {
                let conv = try ConvW(s, "\(pre).conv.conv")
                // group_size = in_channels * prod(stride) / out_channels = in_channels / conv_out_channels
                bl.append(.down(conv: conv, stride: p.1, group: conv.w.dim(4) / conv.w.dim(0)))
            }
        }
        blocks = bl
    }

    /// `CausalConv3d(causal=True)`: replicate the first frame 2x in front, nothing behind, zero spatial padding.
    static func causalConv(_ c: ConvW, _ x: MLXArray) -> MLXArray {
        let first = x[0..., 0 ..< 1]
        let p = concatenated([first, first, x], axis: 1)
        return c.conv3d(p, padding: .init((0, 1, 1)))
    }

    func resBlock(_ x: MLXArray, _ r: (c1: ConvW, c2: ConvW)) -> MLXArray {
        var h = VAEOps.pixelNorm(x, eps: 1e-8)
        h = silu(h)
        h = Self.causalConv(r.c1, h)
        h = VAEOps.pixelNorm(h, eps: 1e-8)
        h = silu(h)
        h = Self.causalConv(r.c2, h)
        return x + h
    }

    /// (B, F, H, W, C) -> (B, F/p1, H/p2, W/p3, C*p1*p2*p3) with the channel order `(c p1 p2 p3)` of the reference.
    static func spaceToDepth(_ x: MLXArray, _ s: (Int, Int, Int)) -> MLXArray {
        let (b, f, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        let z = x.reshaped(b, f / s.0, s.0, h / s.1, s.1, w / s.2, s.2, c).transposed(0, 1, 3, 5, 7, 2, 4, 6)
        return z.reshaped(b, f / s.0, h / s.1, w / s.2, c * s.0 * s.1 * s.2)
    }

    func downBlock(_ x0: MLXArray, conv: ConvW, stride s: (Int, Int, Int), group: Int) -> MLXArray {
        var x = x0
        if s.0 == 2 { x = concatenated([x[0..., 0 ..< 1], x], axis: 1) }  // duplicate the first frame
        let sd = Self.spaceToDepth(x, s)  // (B, D, H', W', C*P)
        let skip = sd.reshaped(sd.dim(0), sd.dim(1), sd.dim(2), sd.dim(3), -1, group).mean(axis: -1)
        let y = Self.spaceToDepth(Self.causalConv(conv, x), s)
        return y + skip.asType(y.dtype)
    }

    /// `video`: (1, 3, F, H, W), F = 1 + 8k, H and W multiples of 32. Returns (1, 128, F', H', W').
    public func callAsFunction(_ video: MLXArray) -> MLXArray {
        var x = video.transposed(0, 2, 3, 4, 1)  // (1, F, H, W, 3), activations keep the input dtype
        let (b, f, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        // patchify "b c (f p) (h q) (w r) -> b (c p r q) f h w": channel = c*16 + r*4 + q (q along H, r along W)
        x = x.reshaped(b, f, h / 4, 4, w / 4, 4, 3).transposed(0, 1, 2, 4, 6, 5, 3).reshaped(b, f, h / 4, w / 4, 48)
        x = Self.causalConv(convIn, x)
        for blk in blocks {
            switch blk {
            case .res(let rs): for r in rs { x = resBlock(x, r) }
            case .down(let conv, let stride, let group): x = downBlock(x, conv: conv, stride: stride, group: group)
            }
            eval(x)
        }
        x = silu(VAEOps.pixelNorm(x, eps: 1e-8))
        x = Self.causalConv(convOut, x)  // (1, F', H', W', 129): 128 means + 1 shared log-variance
        let means = x[0..., 0..., 0..., 0..., 0 ..< 128].transposed(0, 4, 1, 2, 3)  // (1, 128, F', H', W')
        return stats.normalize(means)
    }
}
