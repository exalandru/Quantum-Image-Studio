import Foundation
import MLX
import MLXNN

/// Per-channel latent statistics of the video VAE (`per_channel_statistics`), used around the upsampler.
public struct VideoLatentStats {
    let mean: MLXArray, std: MLXArray
    public init(vaeStore: LTXWeights) throws {
        mean = try vaeStore["per_channel_statistics.mean-of-means"]
        std = try vaeStore["per_channel_statistics.std-of-means"]
    }
    /// x: (1, C, F, H, W)
    func unNormalize(_ x: MLXArray) -> MLXArray {
        x * std.asType(x.dtype).reshaped(1, -1, 1, 1, 1) + mean.asType(x.dtype).reshaped(1, -1, 1, 1, 1)
    }
    func normalize(_ x: MLXArray) -> MLXArray {
        (x - mean.asType(x.dtype).reshaped(1, -1, 1, 1, 1)) / std.asType(x.dtype).reshaped(1, -1, 1, 1, 1)
    }
}

/// `LatentUpsampler` (spatial x2, LTX-2.5: 3D convs + per-frame 2D conv / pixel shuffle, GroupNorm(32)).
public final class LatentUpsampler {
    struct Res {
        let c1: ConvW, c2: ConvW, n1w: MLXArray, n1b: MLXArray, n2w: MLXArray, n2b: MLXArray
        init(_ s: LTXWeights, _ p: String) throws {
            c1 = try ConvW(s, "\(p).conv1"); c2 = try ConvW(s, "\(p).conv2")
            n1w = try s["\(p).norm1.weight"]; n1b = try s["\(p).norm1.bias"]
            n2w = try s["\(p).norm2.weight"]; n2b = try s["\(p).norm2.bias"]
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = c1.conv3d(x)
            h = silu(VAEOps.groupNorm(h, groups: 32, weight: n1w, bias: n1b))
            h = c2.conv3d(h)
            h = VAEOps.groupNorm(h, groups: 32, weight: n2w, bias: n2b)
            return silu(h + x)
        }
    }
    let initial: ConvW, initW: MLXArray, initB: MLXArray
    let res: [Res], post: [Res]
    let up: ConvW, final: ConvW
    let stats: VideoLatentStats

    public init(upsamplerStore s: LTXWeights, vaeStore: LTXWeights, blocks: Int = 4) throws {
        initial = try ConvW(s, "initial_conv"); initW = try s["initial_norm.weight"]; initB = try s["initial_norm.bias"]
        res = try (0 ..< blocks).map { try Res(s, "res_blocks.\($0)") }
        post = try (0 ..< blocks).map { try Res(s, "post_upsample_res_blocks.\($0)") }
        up = try ConvW(s, "upsampler.0"); final = try ConvW(s, "final_conv")
        stats = try VideoLatentStats(vaeStore: vaeStore)
    }

    /// `upsample_video`: un-normalize -> upsampler -> normalize. latent (1, 128, F, H, W) -> (1, 128, F, 2H, 2W).
    public func callAsFunction(_ latent: MLXArray) -> MLXArray {
        let dt = latent.dtype
        let x0 = stats.unNormalize(latent)
        var x = x0.transposed(0, 2, 3, 4, 1)  // (1, F, H, W, C)
        x = initial.conv3d(x)
        x = silu(VAEOps.groupNorm(x, groups: 32, weight: initW, bias: initB))
        for r in res { x = r(x); eval(x) }
        // per-frame 2D conv 1024 -> 4096 + PixelShuffle(2): channels (c p1 p2)
        let (f, h, w, c) = (x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        var y = up.conv2d(x.reshaped(f, h, w, c))  // (F, H, W, 4C)
        y = y.reshaped(f, h, w, c, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(1, f, h * 2, w * 2, c)
        for r in post { y = r(y); eval(y) }
        y = final.conv3d(y)
        let out = stats.normalize(y.transposed(0, 4, 1, 2, 3))
        return out.asType(dt)
    }
}
