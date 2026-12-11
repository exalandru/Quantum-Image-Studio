import Foundation
import MLX
import MLXNN

/// Audio VAE decoder of LTX-2.5 (`AudioDecoder`): causal 2D convs along time (height), PixelNorm, nearest x2
/// upsampling with first-row drop. Latent (1, 8, T, 16) -> mel (1, 2, 4T-3, 64). Channels-last (N, time, mel, C).
public final class AudioVAEDecoder {
    struct Res {
        let c1: ConvW, c2: ConvW, shortcut: ConvW?
        init(_ s: LTXWeights, _ p: String) throws {
            c1 = try ConvW(s, "\(p).conv1.conv"); c2 = try ConvW(s, "\(p).conv2.conv")
            shortcut = s.has("\(p).nin_shortcut.conv.weight") ? try ConvW(s, "\(p).nin_shortcut.conv") : nil
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = silu(VAEOps.pixelNorm(x, eps: 1e-6))
            h = AudioVAEDecoder.causal(c1, h, k: 3)
            h = silu(VAEOps.pixelNorm(h, eps: 1e-6))
            h = AudioVAEDecoder.causal(c2, h, k: 3)
            return (shortcut.map { AudioVAEDecoder.causal($0, x, k: 1) } ?? x) + h
        }
    }
    let convIn: ConvW, convOut: ConvW
    let mid: (Res, Res)
    let levels: [(blocks: [Res], up: ConvW?)]  // index = level (0 ... 2); run from the last to 0
    let mean: MLXArray, std: MLXArray

    /// `store`: audio-VAE checkpoint with prefix `audio_vae.`
    public init(store s: LTXWeights) throws {
        convIn = try ConvW(s, "decoder.conv_in.conv"); convOut = try ConvW(s, "decoder.conv_out.conv")
        mid = (try Res(s, "decoder.mid.block_1"), try Res(s, "decoder.mid.block_2"))
        var lv: [(blocks: [Res], up: ConvW?)] = []
        for l in 0 ..< 3 {
            var bs: [Res] = []
            var j = 0
            while s.has("decoder.up.\(l).block.\(j).conv1.conv.weight") { bs.append(try Res(s, "decoder.up.\(l).block.\(j)")); j += 1 }
            lv.append((bs, s.has("decoder.up.\(l).upsample.conv.conv.weight") ? try ConvW(s, "decoder.up.\(l).upsample.conv.conv") : nil))
        }
        levels = lv
        mean = try s["per_channel_statistics.mean-of-means"]; std = try s["per_channel_statistics.std-of-means"]
    }

    /// `CausalConv2d(causality_axis=HEIGHT)`: pad time by (k-1) in front, mel symmetric (k-1)/2.
    static func causal(_ c: ConvW, _ x: MLXArray, k: Int) -> MLXArray {
        guard k > 1 else { return c.conv2d(x, padding: 0) }
        let pw = k - 1
        var p = x
        p = padded(p, widths: [0, [pw, 0], [pw / 2, pw - pw / 2], 0])
        return c.conv2d(p, padding: 0)
    }

    public func callAsFunction(_ latent: MLXArray) -> MLXArray {
        let dt = latent.dtype
        let (t, melL) = (latent.dim(2), latent.dim(3))
        // patchify (b c t f) -> (b t (c f)), un-normalize per channel, back
        let tok = latent.transposed(0, 2, 1, 3).reshaped(1, t, -1)
        let den = tok * std.asType(dt) + mean.asType(dt)
        var x = den.reshaped(1, t, 8, melL).transposed(0, 1, 3, 2)  // (1, T, 16, 8) channels-last
        x = Self.causal(convIn, x, k: 3)
        x = mid.1(mid.0(x))
        for l in stride(from: 2, through: 0, by: -1) {
            for b in levels[l].blocks { x = b(x) }
            if l != 0, let up = levels[l].up {
                let (tt, ww, cc) = (x.dim(1), x.dim(2), x.dim(3))
                // nearest x2 on both axes
                x = broadcast(x.reshaped(1, tt, 1, ww, 1, cc), to: [1, tt, 2, ww, 2, cc]).reshaped(1, tt * 2, ww * 2, cc)
                x = Self.causal(up, x, k: 3)[0..., 1...]
            }
            eval(x)
        }
        x = silu(VAEOps.pixelNorm(x, eps: 1e-6))
        x = Self.causal(convOut, x, k: 3)  // (1, 4T-3, 64, 2)
        let target = max(t * 4 - 3, 1)
        return x[0..., 0 ..< target].transposed(0, 3, 1, 2).asType(dt)  // (1, 2, T', 64)
    }
}
