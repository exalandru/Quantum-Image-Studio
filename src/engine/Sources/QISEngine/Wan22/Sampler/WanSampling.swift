import Foundation
import MLX

/// First-frame conditioning of TI2V-5B (`expand_timesteps`, `textimage2video.py:548`): the clean first-frame latent `z` `(C, 1, h, w)` replaces
/// latent frame 0 before every step and after it; its tokens are evaluated at t = 0.
public struct WanFirstFrame {
    public var latent: MLXArray
    public init(latent: MLXArray) { self.latent = latent }
}

public enum WanSampling {
    /// Denoising loop of `WanTI2V.t2v` / `WanTI2V.i2v` (single expert, CFG with two forwards, UniPC). `noise` `(C, F, h, w)` float32.
    /// `onStep(index, schedulerOutput, blended)` sees each step (parity and progress); returns the final latent `(C, F, h, w)`.
    public static func ti2v(
        dit: WanDiT, cond: MLXArray, uncond: MLXArray, noise: MLXArray, firstFrame: WanFirstFrame?, steps: Int, shift: Double, guide: Float,
        isCancelled: () -> Bool = { false }, onStep: ((Int, MLXArray, MLXArray) -> Void)? = nil, onForward: ((MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let sched = FlowUniPC(steps: steps, shift: shift)
        let frames = noise.dim(1), h = noise.dim(2), w = noise.dim(3)
        let cfg = dit.config
        let perFrame = (h / cfg.patchH) * (w / cfg.patchW)
        func blend(_ x: MLXArray) -> MLXArray {
            guard let ff = firstFrame else { return x }
            return concatenated([ff.latent[0..., 0..<1], x[0..., 1...]], axis: 1)
        }
        var latent = blend(noise)
        let total = frames / cfg.patchT * perFrame
        for (i, t) in sched.timesteps.enumerated() {
            if isCancelled() { throw QISCancelled() }
            let tf = Float(t)
            let segs: [WanTimeSegment] = firstFrame == nil
                ? [WanTimeSegment(tokenStart: 0, tokenEnd: total, t: tf)]
                : [WanTimeSegment(tokenStart: 0, tokenEnd: perFrame, t: 0), WanTimeSegment(tokenStart: perFrame, tokenEnd: total, t: tf)]
            let c = dit.forward(latent: latent, segments: segs, context: cond)
            eval(c); onForward?(c)
            let u = dit.forward(latent: latent, segments: segs, context: uncond)
            eval(u); onForward?(u)
            let pred = u + guide * (c - u)
            let next = sched.step(modelOutput: pred, sample: latent)
            latent = blend(next)
            eval(latent)
            onStep?(i, next, latent)
        }
        return latent
    }
}

/// `best_output_size`, the resize + centre crop and the normalisation of the first frame (`textimage2video.py:461`).
public enum WanImagePrep {
    /// `utils.best_output_size(w, h, dw, dh, expected_area)`
    public static func bestOutputSize(w: Int, h: Int, dw: Int, dh: Int, maxArea: Int) -> (w: Int, h: Int) {
        let ratio = Double(w) / Double(h), area = Double(maxArea)
        let ow = (area * ratio).squareRoot(), oh = area / ow
        let ow1 = Int(floor(ow / Double(dw)) * Double(dw))
        let oh1 = Int(floor(floor(area / Double(ow1)) / Double(dh)) * Double(dh))
        let ratio1 = Double(ow1) / Double(oh1)
        let oh2 = Int(floor(oh / Double(dh)) * Double(dh))
        let ow2 = Int(floor(floor(area / Double(oh2)) / Double(dw)) * Double(dw))
        let ratio2 = Double(ow2) / Double(oh2)
        return max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio) ? (ow1, oh1) : (ow2, oh2)
    }

    /// Image -> `(3, 1, H, W)` float32 in [-1, 1] at `width x height` (Pillow LANCZOS resize with the short side covering, centre crop,
    /// `to_tensor().sub(0.5).div(0.5)`); `bestOutputSize` picks the canvas in the official pipeline.
    /// The same resize + centre crop to a size the caller chose (identical to the official when that size is `bestOutputSize`).
    public static func firstFrame(_ image: StillImage, width ow: Int, height oh: Int) -> (frame: MLXArray, width: Int, height: Int) {
        let scale = max(Double(ow) / Double(image.width), Double(oh) / Double(image.height))
        let rw = Int((Double(image.width) * scale).rounded(.toNearestOrEven)), rh = Int((Double(image.height) * scale).rounded(.toNearestOrEven))
        let resized = (rw == image.width && rh == image.height) ? image.pixels : lanczosResizeRGB(image.pixels, srcWidth: image.width, srcHeight: image.height, dstWidth: rw, dstHeight: rh)
        let x1 = (rw - ow) / 2, y1 = (rh - oh) / 2
        var crop = [UInt8](repeating: 0, count: ow * oh * 3)
        for y in 0..<oh { for x in 0..<(ow * 3) { crop[y * ow * 3 + x] = resized[(y + y1) * rw * 3 + x1 * 3 + x] } }
        let a = MLXArray(crop, [oh, ow, 3]).asType(.float32)
        let t = ((a / 255) - 0.5) / 0.5
        return (t.transposed(2, 0, 1).reshaped(3, 1, oh, ow), ow, oh)
    }
}

/// The two denoisers of an A14B model, one resident at a time: `model(for:)` releases the expert not needed before loading the other (the
/// switch happens once per run because timesteps decrease), so the resident set is one 15 GB q8 expert, never both.
public final class WanExperts {
    let loadHigh: () throws -> WanDiT
    let loadLow: () throws -> WanDiT
    private var current: (high: Bool, dit: WanDiT)?
    public private(set) var loads = 0
    public var onLoad: (String) -> Void = { _ in }

    public init(high: @escaping () throws -> WanDiT, low: @escaping () throws -> WanDiT) { loadHigh = high; loadLow = low }

    /// Official `_prepare_model_for_timestep`: `t >= boundary` -> high noise expert.
    public func model(for t: Float, boundary: Float) throws -> WanDiT {
        let high = t >= boundary
        if let c = current, c.high == high { return c.dit }
        current = nil
        Memory.clearCache()
        onLoad(high ? "high-noise expert" : "low-noise expert")
        let dit = try (high ? loadHigh : loadLow)()
        current = (high, dit)
        loads += 1
        return dit
    }

    public func release() { current = nil; Memory.clearCache() }
}

extension WanSampling {
    /// Denoising loop of `WanT2V.generate` / `WanI2V.generate`: expert chosen per step by the boundary, guidance scale per expert, CFG with two
    /// forwards (`uncond == nil`: one forward, Lightning), `y` the I2V conditioning `(20, F, h, w)`. Returns the final latent `(16, F, h, w)`.
    public static func a14b(
        experts: WanExperts, stepper: WanStepper, cond: MLXArray, uncond: MLXArray?, noise: MLXArray, y: MLXArray?, boundary: Float,
        guide: (low: Float, high: Float), isCancelled: () -> Bool = { false },
        onStep: ((Int, Float, MLXArray) -> Void)? = nil, onForward: ((Int, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        var latent = noise
        let tokens = noise.dim(1) * (noise.dim(2) / 2) * (noise.dim(3) / 2)
        for (i, t) in stepper.modelTimesteps.enumerated() {
            if isCancelled() { throw QISCancelled() }
            let dit = try experts.model(for: t, boundary: boundary)
            let segs = [WanTimeSegment(tokenStart: 0, tokenEnd: tokens, t: t)]
            let c = dit.forward(latent: latent, y: y, segments: segs, context: cond)
            eval(c); onForward?(i, c)
            var pred = c
            if let uncond {
                let u = dit.forward(latent: latent, y: y, segments: segs, context: uncond)
                eval(u); onForward?(i, u)
                pred = u + (t >= boundary ? guide.high : guide.low) * (c - u)
            }
            latent = stepper.step(velocity: pred, sample: latent)
            eval(latent)
            onStep?(i, t, latent)
        }
        return latent
    }
}

extension WanImagePrep {
    /// `torch.nn.functional.interpolate(mode="bicubic", align_corners=False)` (no antialiasing, cubic convolution A = -0.75, taps clamped to the
    /// border) of `(3, H, W)` float planes to `(3, h, w)`; I2V-A14B resizes the first frame this way (`image2video.py`).
    public static func bicubicResize(_ planes: [Float], channels: Int, srcH: Int, srcW: Int, dstH: Int, dstW: Int) -> [Float] {
        func weights(_ inSize: Int, _ outSize: Int) -> [(start: Int, w: [Float])] {
            let scale = Float(inSize) / Float(outSize)
            let a: Float = -0.75
            func c1(_ x: Float) -> Float { ((a + 2) * x - (a + 3)) * x * x + 1 }
            func c2(_ x: Float) -> Float { ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
            return (0..<outSize).map { i in
                let src = (Float(i) + 0.5) * scale - 0.5
                let f = floor(src), t = src - f
                return (Int(f) - 1, [c2(t + 1), c1(t), c1(1 - t), c2(2 - t)])
            }
        }
        let wx = weights(srcW, dstW), wy = weights(srcH, dstH)
        var out = [Float](repeating: 0, count: channels * dstH * dstW)
        for c in 0..<channels {
            let base = c * srcH * srcW
            for y in 0..<dstH {
                for x in 0..<dstW {
                    var acc: Float = 0
                    for j in 0..<4 {
                        let yy = min(max(wy[y].start + j, 0), srcH - 1)
                        var row: Float = 0
                        for i in 0..<4 {
                            let xx = min(max(wx[x].start + i, 0), srcW - 1)
                            row += planes[base + yy * srcW + xx] * wx[x].w[i]
                        }
                        acc += row * wy[y].w[j]
                    }
                    out[(c * dstH + y) * dstW + x] = acc
                }
            }
        }
        return out
    }

    /// Output size of `WanI2V.generate` from the image and `max_area`: `round(sqrt(area * ratio) // stride // patch * patch)` per side, times the stride.
    public static func i2vSize(imageWidth: Int, imageHeight: Int, maxArea: Int, stride: Int = 8, patch: Int = 2) -> (width: Int, height: Int) {
        let ratio = Double(imageHeight) / Double(imageWidth)
        let latH = Int(floor(floor((Double(maxArea) * ratio).squareRoot() / Double(stride)) / Double(patch))) * patch
        let latW = Int(floor(floor((Double(maxArea) / ratio).squareRoot() / Double(stride)) / Double(patch))) * patch
        return (latW * stride, latH * stride)
    }

    /// `image` centre-cropped to the aspect of `width x height` (a no-op within 1 %): the official I2V sizes the clip from the image, a host that
    /// asks for another aspect gets the cover crop instead of a stretched frame.
    public static func croppedToAspect(_ image: StillImage, width: Int, height: Int) -> StillImage {
        let want = Double(width) / Double(height), have = Double(image.width) / Double(image.height)
        guard abs(want / have - 1) > 0.01 else { return image }
        var cw = image.width, ch = image.height
        if have > want { cw = Int((Double(image.height) * want).rounded()) } else { ch = Int((Double(image.width) / want).rounded()) }
        let x0 = (image.width - cw) / 2, y0 = (image.height - ch) / 2
        var px = [UInt8](repeating: 0, count: cw * ch * 3)
        for y in 0..<ch { for x in 0..<(cw * 3) { px[y * cw * 3 + x] = image.pixels[(y + y0) * image.width * 3 + x0 * 3 + x] } }
        return StillImage(pixels: px, height: ch, width: cw)
    }

    /// The I2V-A14B conditioning `y` `(20, F', h, w)` float32: 4 mask channels (1 on the first latent frame, 0 elsewhere) then the VAE encoding of
    /// [first frame, zeros for the other frames] (`image2video.py`, `y = concat([msk, vae.encode(...)])`).
    public static func i2vConditioning(image: StillImage, width: Int, height: Int, frames: Int, vae: WanVAE) -> MLXArray {
        let n = image.height * image.width
        var planes = [Float](repeating: 0, count: 3 * n)
        for p in 0..<n { for c in 0..<3 { planes[c * n + p] = (Float(image.pixels[p * 3 + c]) / 255 - 0.5) / 0.5 } }
        let r = bicubicResize(planes, channels: 3, srcH: image.height, srcW: image.width, dstH: height, dstW: width)
        let first = MLXArray(r, [3, 1, height, width])
        let video = concatenated([first, MLXArray.zeros([3, frames - 1, height, width])], axis: 1)
        let z = vae.encode(video)                                              // (16, F', h/8, w/8)
        let lf = z.dim(1), lh = z.dim(2), lw = z.dim(3)
        let mask = concatenated([MLXArray.ones([4, 1, lh, lw]), MLXArray.zeros([4, lf - 1, lh, lw])], axis: 1)
        return concatenated([mask, z], axis: 0)
    }
}
