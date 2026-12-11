import Foundation
import MLX
import MLXNN

public enum WanVAEKind: Sendable {
    /// `Wan2.1_VAE`: 16 latent channels, stride 4 x 8 x 8 (T2V-A14B, I2V-A14B).
    case v21
    /// `Wan2.2_VAE`: 48 latent channels, stride 4 x 16 x 16 (2x2 patchify first, residual up/down shortcuts; TI2V-5B).
    case v22
    public var latentChannels: Int { self == .v21 ? 16 : 48 }
    public var spatialStride: Int { self == .v21 ? 8 : 16 }
}

private enum WanVLayer {
    case res(WanVResBlock), attn(WanVAttention), resample(WanVResample)
    func apply(_ x: MLXArray) -> MLXArray {
        switch self {
        case .res(let b): return b(x)
        case .attn(let a): return a(x)
        case .resample(let r): return r(x)
        }
    }
}

/// `Down_ResidualBlock` / `Up_ResidualBlock` (Wan 2.2) or the flat list of Wan 2.1 (no shortcut).
private struct WanVStage {
    var layers: [WanVLayer]
    var down: (factorT: Int, factorS: Int, out: Int)? = nil
    var up: (factorT: Int, factorS: Int, out: Int)? = nil

    func forward(_ x: MLXArray, firstChunk: Bool) -> MLXArray {
        var y = x
        for l in layers { y = l.apply(y) }
        if let d = down { return y + Self.avgDown(x, factorT: d.factorT, factorS: d.factorS, out: d.out) }
        if let u = up { return y + Self.dupUp(x, factorT: u.factorT, factorS: u.factorS, out: u.out, firstChunk: firstChunk) }
        return y
    }

    /// `AvgDown3D` on `(T, H, W, C)`.
    static func avgDown(_ x0: MLXArray, factorT ft: Int, factorS fs: Int, out: Int) -> MLXArray {
        var x = x0
        let padT = (ft - x.dim(0) % ft) % ft
        if padT > 0 { x = concatenated([MLXArray.zeros([padT, x.dim(1), x.dim(2), x.dim(3)], dtype: x.dtype), x], axis: 0) }   // front padding
        let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let factor = ft * fs * fs
        let r = x.reshaped(t / ft, ft, h / fs, fs, w / fs, fs, c).transposed(0, 2, 4, 6, 1, 3, 5).reshaped(t / ft, h / fs, w / fs, c * factor)
        return r.reshaped(t / ft, h / fs, w / fs, out, c * factor / out).mean(axis: -1)
    }

    /// `DupUp3D` on `(T, H, W, C)`; `firstChunk` drops the first `factorT - 1` frames.
    static func dupUp(_ x: MLXArray, factorT ft: Int, factorS fs: Int, out: Int, firstChunk: Bool) -> MLXArray {
        let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let factor = ft * fs * fs
        let repeats = out * factor / c
        let r = repeated(x, count: repeats, axis: -1)                        // repeat_interleave on channels
        var y = r.reshaped(t, h, w, out, ft, fs, fs).transposed(0, 4, 1, 5, 2, 6, 3).reshaped(t * ft, h * fs, w * fs, out)
        if firstChunk { y = y[(ft - 1)...] }
        return y
    }
}

/// Wan 2.1 / 2.2 video VAE (`vae2_1.py`, `vae2_2.py`) with the official frame-by-frame cache: encode in chunks of 1, 4, 4, ... frames, decode one latent
/// frame at a time. Public surface is channel-first like the official wrapper: video `(3, T, H, W)` in [-1, 1], latents `(z, T', h, w)`, normalised
/// with the per-channel `latents_mean` / `latents_std` stored in the weights file.
public final class WanVAE {
    public let kind: WanVAEKind
    let dtype: DType
    private let states = WanVAEStates()
    private let mean: MLXArray, invStd: MLXArray
    private let enc: (conv1: WanCausalConv, stages: [WanVStage], middle: [WanVLayer], headGamma: MLXArray, headConv: WanCausalConv)
    private let dec: (conv1: WanCausalConv, middle: [WanVLayer], stages: [WanVStage], headGamma: MLXArray, headConv: WanCausalConv)
    private let quantConv: WanCausalConv     // `conv1`: 1x1x1 on the 2z encoder output
    private let postQuantConv: WanCausalConv // `conv2`: 1x1x1 on z before the decoder

    /// `dtype`: compute dtype of convolutions / activations (the weights are fp32 on disk and cast once).
    public init(url: URL, kind: WanVAEKind, dtype: DType = .float32) throws {
        self.kind = kind
        self.dtype = dtype
        let s = try LTXWeights.load(url: url)
        let st = states
        mean = try s["latents_mean"].asType(.float32)
        invStd = (1 / (try s["latents_std"].asType(.float32)))
        quantConv = try WanCausalConv(s, "conv1", dtype: dtype, states: st)
        postQuantConv = try WanCausalConv(s, "conv2", dtype: dtype, states: st)

        let temporal: [Bool] = [false, true, true]   // temperal_downsample (Wan2_1_VAE and Wan2_2_VAE); decoder = reversed
        func middle(_ p: String) throws -> [WanVLayer] {
            [.res(try WanVResBlock(s, "\(p).middle.0", dtype: dtype, states: st)), .attn(try WanVAttention(s, "\(p).middle.1", dtype: dtype)),
             .res(try WanVResBlock(s, "\(p).middle.2", dtype: dtype, states: st))]
        }
        // ---- encoder
        var estages: [WanVStage] = []
        var inDim = 0
        if kind == .v21 {
            var layers: [WanVLayer] = []
            var n = 0
            for i in 0..<4 {
                for _ in 0..<2 { layers.append(.res(try WanVResBlock(s, "encoder.downsamples.\(n)", dtype: dtype, states: st))); n += 1 }
                if i != 3 {
                    layers.append(.resample(try WanVResample(s, "encoder.downsamples.\(n)", mode: temporal[i] ? .down3d : .down2d, dtype: dtype, states: st))); n += 1
                }
            }
            estages = [WanVStage(layers: layers)]
        } else {
            let dims = [160, 160, 320, 640, 640]
            for i in 0..<4 {
                let p = "encoder.downsamples.\(i)"
                var layers: [WanVLayer] = []
                for k in 0..<2 { layers.append(.res(try WanVResBlock(s, "\(p).downsamples.\(k)", dtype: dtype, states: st))) }
                let tflag = i < 3 ? temporal[i] : false
                if i != 3 { layers.append(.resample(try WanVResample(s, "\(p).downsamples.2", mode: tflag ? .down3d : .down2d, dtype: dtype, states: st))) }
                var stage = WanVStage(layers: layers)
                stage.down = (tflag ? 2 : 1, i != 3 ? 2 : 1, dims[i + 1])
                estages.append(stage)
                inDim = dims[i + 1]
            }
        }
        _ = inDim
        enc = (try WanCausalConv(s, "encoder.conv1", dtype: dtype, states: st), estages, try middle("encoder"),
               try s["encoder.head.0.gamma"].reshaped(-1), try WanCausalConv(s, "encoder.head.2", dtype: dtype, states: st))

        // ---- decoder
        let tup = Array(temporal.reversed())
        var dstages: [WanVStage] = []
        if kind == .v21 {
            var layers: [WanVLayer] = []
            var n = 0
            for i in 0..<4 {
                for _ in 0..<3 { layers.append(.res(try WanVResBlock(s, "decoder.upsamples.\(n)", dtype: dtype, states: st))); n += 1 }
                if i != 3 {
                    layers.append(.resample(try WanVResample(s, "decoder.upsamples.\(n)", mode: tup[i] ? .up3d : .up2d, dtype: dtype, states: st))); n += 1
                }
            }
            dstages = [WanVStage(layers: layers)]
        } else {
            let dims = [1024, 1024, 1024, 512, 256]
            for i in 0..<4 {
                let p = "decoder.upsamples.\(i)"
                var layers: [WanVLayer] = []
                for k in 0..<3 { layers.append(.res(try WanVResBlock(s, "\(p).upsamples.\(k)", dtype: dtype, states: st))) }
                let tflag = i < 3 ? tup[i] : false
                if i != 3 { layers.append(.resample(try WanVResample(s, "\(p).upsamples.3", mode: tflag ? .up3d : .up2d, dtype: dtype, states: st))) }
                var stage = WanVStage(layers: layers)
                if i != 3 { stage.up = (tflag ? 2 : 1, 2, dims[i + 1]) }
                dstages.append(stage)
            }
        }
        dec = (try WanCausalConv(s, "decoder.conv1", dtype: dtype, states: st), try middle("decoder"), dstages,
               try s["decoder.head.0.gamma"].reshaped(-1), try WanCausalConv(s, "decoder.head.2", dtype: dtype, states: st))
    }

    private func toLast(_ v: MLXArray) -> MLXArray { v.transposed(1, 2, 3, 0) }          // (C,T,H,W) -> (T,H,W,C)
    private func toFirst(_ v: MLXArray) -> MLXArray { v.transposed(3, 0, 1, 2) }

    /// `video`: `(3, T, H, W)` with `T = 1 + 4k`, values in [-1, 1]. Returns the normalised mean `(z, 1 + k, H/stride, W/stride)` float32.
    public func encode(_ video: MLXArray) -> MLXArray {
        states.reset()
        var x = toLast(video.asType(dtype))
        if kind == .v22 { x = WanVAEOps.patchify(x) }
        let t = x.dim(0)
        var outs: [MLXArray] = []
        for i in 0..<(1 + (t - 1) / 4) {
            var h = i == 0 ? x[0..<1] : x[(1 + 4 * (i - 1))..<(1 + 4 * i)]
            h = enc.conv1(h)
            for st in enc.stages { h = st.forward(h, firstChunk: false) }
            for l in enc.middle { h = l.apply(h) }
            h = enc.headConv(silu(WanVAEOps.rms(h, gamma: enc.headGamma)))
            outs.append(h)
            eval(h)
        }
        let moments = quantConv(concatenated(outs, axis: 0))
        let z = moments.dim(-1) / 2
        let mu = moments[0..., 0..., 0..., 0..<z].asType(.float32)
        states.reset()
        return toFirst((mu - mean) * invStd)
    }

    /// `latents`: `(z, T', h, w)` normalised. Returns frames `(3, 1 + 4(T'-1), h*stride, w*stride)` float32 clamped to [-1, 1].
    public func decode(_ latents: MLXArray, clamp: Bool = true) -> MLXArray {
        states.reset()
        let z = toLast(latents.asType(.float32)) / invStd + mean
        let x = postQuantConv(z.asType(dtype))
        var outs: [MLXArray] = []
        for i in 0..<x.dim(0) {
            var h = dec.conv1(x[i..<(i + 1)])
            for l in dec.middle { h = l.apply(h) }
            for st in dec.stages { h = st.forward(h, firstChunk: i == 0) }
            h = dec.headConv(silu(WanVAEOps.rms(h, gamma: dec.headGamma)))
            eval(h)
            outs.append(h)
        }
        var v = concatenated(outs, axis: 0)
        if kind == .v22 { v = WanVAEOps.unpatchify(v) }
        states.reset()
        let f = toFirst(v).asType(.float32)
        return clamp ? minimum(maximum(f, -1), 1) : f
    }
}
