import Foundation
import MLX
import MLXNN

/// BigVGAN-style vocoder (AMP1 blocks, SnakeBeta, anti-aliased Activation1d) + bandwidth-extension generator and mel
/// STFT of LTX-2.5 (`VocoderWithBWE`). Always fp32. Layout (B, L, C). Mel input (1, 2, T, 64) -> stereo 48 kHz.
public final class Vocoder {
    // ---- 1D building blocks -------------------------------------------------------------------------------
    struct Conv1 {
        let w: MLXArray, b: MLXArray?, dilation: Int, pad: Int
        init(_ s: LTXWeights, _ n: String, dilation: Int = 1, padding: Int) throws {
            w = try s["\(n).weight"].transposed(0, 2, 1).asType(.float32)  // (O, K, I)
            b = s.optional("\(n).bias")?.asType(.float32)
            self.dilation = dilation; pad = padding
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let y = conv1d(x, w, stride: 1, padding: pad, dilation: dilation)
            return b.map { y + $0 } ?? y
        }
    }

    /// Depthwise filter pair of `Activation1d` (checkpoint buffers).
    struct Act1d {
        let alpha: MLXArray, beta: MLXArray, up: MLXArray, down: MLXArray  // up/down: (K,)
        init(_ s: LTXWeights, _ n: String) throws {
            alpha = exp(try s["\(n).act.alpha"].asType(.float32)); beta = exp(try s["\(n).act.beta"].asType(.float32))
            up = try s["\(n).upsample.filter"].asType(.float32).reshaped(-1)
            down = try s["\(n).downsample.lowpass.filter"].asType(.float32).reshaped(-1)
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var y = Vocoder.upsample(x, filter: up, ratio: 2, pad: 5, padLeft: 5 * 2 + (12 - 2) / 2, padRight: 5 * 2 + (12 - 2 + 1) / 2)
            y = y + (1.0 / (beta + 1e-9)) * square(sin(y * alpha))
            return Vocoder.lowpass(y, filter: down, stride: 2, padLeft: 5, padRight: 6)
        }
    }

    /// `UpSample1d`: replicate pad, `ratio * conv_transpose1d(depthwise)`, crop. Zero-stuffing + flipped-kernel conv.
    static func upsample(_ x: MLXArray, filter: MLXArray, ratio: Int, pad: Int, padLeft: Int, padRight: Int) -> MLXArray {
        let c = x.dim(2)
        let first = x[0..., 0 ..< 1], last = x[0..., (x.dim(1) - 1)...]
        let p = concatenated([repeated(first, count: pad, axis: 1), x, repeated(last, count: pad, axis: 1)], axis: 1)
        let (b, l) = (p.dim(0), p.dim(1))
        let k = filter.dim(0)
        // stuff ratio-1 zeros after every sample, drop the trailing ones: length (l-1)*ratio + 1
        let stuffed = concatenated([p.reshaped(b, l, 1, c), zeros([b, l, ratio - 1, c], dtype: p.dtype)], axis: 2)
            .reshaped(b, l * ratio, c)[0..., 0 ..< ((l - 1) * ratio + 1)]
        let w = broadcast(filter[.stride(by: -1)].reshaped(1, k, 1), to: [c, k, 1])
        let y = Float(ratio) * conv1d(stuffed, w, stride: 1, padding: k - 1, groups: c)
        return y[0..., padLeft ..< (y.dim(1) - padRight)]
    }

    /// `LowPassFilter1d` (replicate padding, depthwise, stride).
    static func lowpass(_ x: MLXArray, filter: MLXArray, stride: Int, padLeft: Int, padRight: Int) -> MLXArray {
        let c = x.dim(2), k = filter.dim(0)
        let first = x[0..., 0 ..< 1], last = x[0..., (x.dim(1) - 1)...]
        let p = concatenated([repeated(first, count: padLeft, axis: 1), x, repeated(last, count: padRight, axis: 1)], axis: 1)
        let w = broadcast(filter.reshaped(1, k, 1), to: [c, k, 1])
        return conv1d(p, w, stride: stride, padding: 0, groups: c)
    }

    struct AMP {
        let c1: [Conv1], c2: [Conv1], a1: [Act1d], a2: [Act1d]
        init(_ s: LTXWeights, _ n: String, kernel: Int, dilations: [Int]) throws {
            func gp(_ k: Int, _ d: Int) -> Int { (k * d - d) / 2 }
            c1 = try (0 ..< 3).map { try Conv1(s, "\(n).convs1.\($0)", dilation: dilations[$0], padding: gp(kernel, dilations[$0])) }
            c2 = try (0 ..< 3).map { try Conv1(s, "\(n).convs2.\($0)", dilation: 1, padding: gp(kernel, 1)) }
            a1 = try (0 ..< 3).map { try Act1d(s, "\(n).acts1.\($0)") }
            a2 = try (0 ..< 3).map { try Act1d(s, "\(n).acts2.\($0)") }
        }
        func callAsFunction(_ x0: MLXArray) -> MLXArray {
            var x = x0
            for i in 0 ..< 3 { x = x + c2[i](a2[i](c1[i](a1[i](x)))) }
            return x
        }
    }

    final class Generator {
        let pre: Conv1, post: Conv1
        let ups: [(w: MLXArray, b: MLXArray, stride: Int, k: Int)]
        let blocks: [AMP]
        let actPost: Act1d
        let kernels = [3, 7, 11]
        let finalClamp: Bool

        init(_ s: LTXWeights, rates: [Int], kernelsUp: [Int], finalClamp: Bool) throws {
            pre = try Conv1(s, "conv_pre", padding: 3)
            post = try Conv1(s, "conv_post", padding: 3)
            ups = try rates.indices.map {
                (try s["ups.\($0).weight"].transposed(1, 2, 0).asType(.float32), try s["ups.\($0).bias"].asType(.float32), rates[$0], kernelsUp[$0])
            }
            var bl: [AMP] = []
            for i in rates.indices { for (j, k) in [3, 7, 11].enumerated() { bl.append(try AMP(s, "resblocks.\(i * 3 + j)", kernel: k, dilations: [1, 3, 5])) } }
            blocks = bl
            actPost = try Act1d(s, "act_post")
            self.finalClamp = finalClamp
        }

        /// x: (B, 2, T, mel) -> (B, L, 2)
        func callAsFunction(_ mel: MLXArray) -> MLXArray {
            // (b s t c) -> transpose(2,3) -> (b s c t) -> (b (s c) t); channels-last: (b, t, s*c) with s-major
            var x = mel.transposed(0, 2, 1, 3).reshaped(mel.dim(0), mel.dim(2), -1)
            // (b t s c): channel index = s*mel + c — matches rearrange "b s c t -> b (s c) t"
            x = pre(x)
            for (i, u) in ups.enumerated() {
                x = convTransposed1d(x, u.w, stride: u.stride, padding: (u.k - u.stride) / 2) + u.b
                var acc = blocks[i * 3](x)
                acc = acc + blocks[i * 3 + 1](x)
                acc = acc + blocks[i * 3 + 2](x)
                x = acc / 3.0
                eval(x)
            }
            x = post(actPost(x))
            return finalClamp ? clip(x, min: -1, max: 1) : x
        }
    }

    // ---- model -------------------------------------------------------------------------------------------------
    let main: Generator, bwe: Generator
    let basis: MLXArray  // (512, 514): forward STFT basis as matmul weights
    let melBasis: MLXArray  // (64, 257)
    let resampler: MLXArray  // (43,)
    public let outputRate = 48000

    /// `store`: audio-VAE checkpoint with prefix `vocoder.`
    public init(store s: LTXWeights) throws {
        main = try Generator(s.sub("vocoder."), rates: [5, 2, 2, 2, 2, 2], kernelsUp: [11, 4, 4, 4, 4, 4], finalClamp: true)
        bwe = try Generator(s.sub("bwe_generator."), rates: [6, 5, 2, 2, 2], kernelsUp: [12, 11, 4, 4, 4], finalClamp: false)
        basis = try s["mel_stft.stft_fn.forward_basis"].asType(.float32).reshaped(514, 512).T
        melBasis = try s["mel_stft.mel_basis"].asType(.float32)
        // hann-window resampler (ratio 3): torch.sinc(t) * cos^2(clamp(t) * pi / 12) * rolloff / ratio
        let ratio = 3.0, width = 7.0, rolloff = 0.99, lw = 6.0
        let k = Int(2 * width * ratio + 1)
        resampler = MLXArray((0 ..< k).map { i -> Float in
            let t = (Double(i) / ratio - width) * rolloff
            let c = min(max(t, -lw), lw)
            let win = pow(cos(c * Double.pi / lw / 2), 2)
            let sinc = t == 0 ? 1.0 : sin(Double.pi * t) / (Double.pi * t)
            return Float(sinc * win * rolloff / ratio)
        })
    }

    /// Causal STFT magnitude -> mel (log, clamp 1e-5). x: (B, L, 2) -> (B, frames, 2, 64) as the BWE generator input.
    func melSTFT(_ x: MLXArray) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let flat = x.transposed(0, 2, 1).reshaped(b * 2, l)  // (B*2, L)
        let p = padded(flat, widths: [0, [432, 0]])
        // framing: hop 80, window 512
        let frames = (p.dim(1) - 512) / 80 + 1
        let idx = MLXArray(0 ..< Int32(frames)).reshaped(-1, 1) * 80 + MLXArray(0 ..< Int32(512)).reshaped(1, -1)
        let framed = p[0..., idx.reshaped(-1)].reshaped(b * 2, frames, 512)  // (B*2, frames, 512)
        let spec = matmul(framed, basis)  // (B*2, frames, 514)
        let re = spec[.ellipsis, 0 ..< 257], im = spec[.ellipsis, 257...]
        let mag = sqrt(re * re + im * im)  // (B*2, frames, 257)
        let mel = matmul(mag, melBasis.T)  // (B*2, frames, 64)
        let lm = log(maximum(mel, 1e-5))
        return lm.reshaped(b, 2, frames, 64)
    }

    /// mel (1, 2, T, 64) from the audio VAE -> waveform (2, N) at 48 kHz.
    public func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var x = main(mel.asType(.float32))  // (1, L16, 2)
        let lowLen = x.dim(1)
        let outLen = lowLen * 48000 / 16000
        let rem = lowLen % 80
        if rem != 0 { x = padded(x, widths: [0, [0, 80 - rem], 0]) }
        eval(x)
        let m = melSTFT(x)  // (1, 2, frames, 64)
        let residual = bwe(m)  // (1, L48, 2)
        // resampler: UpSample1d(ratio 3, hann): pad 7, K 43, pad_left 42, pad_right 40
        let skip = Self.upsample(x, filter: resampler, ratio: 3, pad: 7, padLeft: 42, padRight: 40)
        let y = clip(residual + skip, min: -1, max: 1)[0..., 0 ..< outLen]
        return y[0].T  // (2, N)
    }
}
