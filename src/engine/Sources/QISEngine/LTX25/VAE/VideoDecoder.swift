import Foundation
import MLX
import MLXNN

/// Convolutional video VAE decoder of LTX-2.5 (`ltx-2.5-video-vae-conv`, `ConvVideoDecoder`): non-causal temporal
/// padding (replicate), zero spatial padding, PixelNorm (eps 1e-8), depth-to-space upsampling with first-frame drop.
/// Channels-last (B, F, H, W, C) inside.
public final class VideoDecoder {
    enum Block {
        case res([(c1: ConvW, c2: ConvW)])
        case up(conv: ConvW, stride: (Int, Int, Int), reduction: Int)
    }
    let convIn: ConvW, convOut: ConvW
    let blocks: [Block]
    let stats: VideoLatentStats

    /// Decoder block plan of the shipped config, already reversed: (kind, multiplier/stride).
    static let plan: [(String, Int)] = [
        ("res", 0), ("all", 2), ("res", 0), ("all", 1), ("res", 0), ("time", 2), ("res", 0), ("space", 2), ("res", 0),
    ]

    public init(vaeStore s: LTXWeights) throws {
        convIn = try ConvW(s, "decoder.conv_in.conv")
        convOut = try ConvW(s, "decoder.conv_out.conv")
        stats = try VideoLatentStats(vaeStore: s)
        var bl: [Block] = []
        for (i, p) in Self.plan.enumerated() {
            let pre = "decoder.up_blocks.\(i)"
            switch p.0 {
            case "res":
                var rs: [(ConvW, ConvW)] = []
                var j = 0
                while s.has("\(pre).res_blocks.\(j).conv1.conv.weight") {
                    rs.append((try ConvW(s, "\(pre).res_blocks.\(j).conv1.conv"), try ConvW(s, "\(pre).res_blocks.\(j).conv2.conv")))
                    j += 1
                }
                bl.append(.res(rs.map { (c1: $0.0, c2: $0.1) }))
            case "all": bl.append(.up(conv: try ConvW(s, "\(pre).conv.conv"), stride: (2, 2, 2), reduction: p.1))
            case "time": bl.append(.up(conv: try ConvW(s, "\(pre).conv.conv"), stride: (2, 1, 1), reduction: p.1))
            default: bl.append(.up(conv: try ConvW(s, "\(pre).conv.conv"), stride: (1, 2, 2), reduction: p.1))
            }
        }
        blocks = bl
    }

    /// CausalConv3d with `causal=False`: replicate one frame at each temporal end, zero spatial padding.
    static func causalConv(_ c: ConvW, _ x: MLXArray) -> MLXArray {
        let first = x[0..., 0 ..< 1], last = x[0..., (x.dim(1) - 1)...]
        let p = concatenated([first, x, last], axis: 1)
        return c.conv3d(p, padding: .init((0, 1, 1)))
    }

    /// `silu(pixelNorm(x, eps 1e-8))`. `QIS_LTX_VAE_NOFUSE=1` selects the unfused reference graph (A/B measurement, parity checks).
    public static var fuse = ProcessInfo.processInfo.environment["QIS_LTX_VAE_NOFUSE"] != "1"
    static func normSilu(_ x: MLXArray) -> MLXArray {
        fuse ? VAEOps.pixelNormSiluEps8(x) : silu(VAEOps.pixelNorm(x, eps: 1e-8))
    }

    func resBlock(_ x: MLXArray, _ r: (c1: ConvW, c2: ConvW)) -> MLXArray {
        var h = Self.normSilu(x)
        h = Self.causalConv(r.c1, h)
        h = Self.normSilu(h)
        h = Self.causalConv(r.c2, h)
        return x + h
    }

    func upBlock(_ x: MLXArray, conv: ConvW, stride s: (Int, Int, Int)) -> MLXArray {
        let y = Self.causalConv(conv, x)  // (B, D, H, W, C*p1*p2*p3)
        let (b, d, h, w) = (y.dim(0), y.dim(1), y.dim(2), y.dim(3))
        let c = y.dim(4) / (s.0 * s.1 * s.2)
        var z = y.reshaped(b, d, h, w, c, s.0, s.1, s.2).transposed(0, 1, 5, 2, 6, 3, 7, 4)
        z = z.reshaped(b, d * s.0, h * s.1, w * s.2, c)
        if s.0 == 2 { z = z[0..., 1...] }
        return z
    }

    /// latent (1, 128, F, H, W) -> RGB frames (F', H', W', 3) in [0, 1], float32.
    /// Profiling hook (dev only): called with (layer name, input shape, seconds) after each block, with `eval` barriers around it.
    public var onLayer: ((String, [Int], Double) -> Void)?

    public func callAsFunction(_ latent: MLXArray) -> MLXArray {
        var x = stats.unNormalize(latent).transposed(0, 2, 3, 4, 1)
        var t0 = Date()
        func lap(_ name: String, _ input: [Int]) {
            guard let hook = onLayer else { return }
            eval(x)
            let t = Date()
            hook(name, input, t.timeIntervalSince(t0))
            t0 = t
        }
        if onLayer != nil { eval(x); t0 = Date() }
        var shape = x.shape
        x = Self.causalConv(convIn, x)
        lap("conv_in", shape)
        for (i, b) in blocks.enumerated() {
            shape = x.shape
            switch b {
            case .res(let rs): for r in rs { x = resBlock(x, r) }
            case .up(let conv, let stride, _): x = upBlock(x, conv: conv, stride: stride)
            }
            eval(x)
            lap("block\(i)_" + { if case .res(let rs) = b { return "res x\(rs.count)" } else { return "up" } }(), shape)
        }
        shape = x.shape
        x = Self.normSilu(x)
        x = Self.causalConv(convOut, x)  // (1, F, H, W, 48): channels (c r q), r -> width, q -> height
        lap("norm+conv_out", shape)
        let (f, h, w) = (x.dim(1), x.dim(2), x.dim(3))
        x = x.reshaped(1, f, h, w, 3, 4, 4).transposed(0, 1, 2, 6, 3, 5, 4)  // (1, F, H, q, W, r, c)
        x = x.reshaped(f, h * 4, w * 4, 3)
        return clip((x.asType(.float32) + 1) * 0.5, min: 0, max: 1)
    }

    /// Temporal chunking: decodes `chunk` latent frames at a time with `context` latent frames on each side (dropped
    /// after decoding) so the activation peak stays far below a whole-clip decode. `body(frames)` receives each chunk's
    /// pixel frames (already evaluated) in order. The conv receptive field in latent frames is small (< 4).
    public func decodeChunked(_ latent: MLXArray, chunk: Int = 4, context: Int = 4, body: (MLXArray) -> Void) {
        let f = latent.dim(2)
        var s = 0
        while s < f {
            let e = min(s + chunk, f)  // latent frames [s, e)
            let a = s == 0 ? 0 : max(s - context, 0)
            let z = min(e + context, f)
            let window = latent[0..., 0..., a ..< z]
            let px = self(window)  // frames for window latents
            // window latent w (>= 1) covers pixel frames 8(w-1)+1 ... 8w; window latent 0 covers frame 0
            func start(_ lat: Int) -> Int { lat == 0 ? 0 : 8 * (lat - 1) + 1 }
            func end(_ lat: Int) -> Int { 8 * lat + 1 }  // exclusive
            let from = start(s - a), to = end(e - 1 - a)
            let part = px[from ..< to]
            eval(part)
            body(part)
            s = e
        }
    }
}
