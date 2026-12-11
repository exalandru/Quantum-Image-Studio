import Foundation
import MLX
import MLXNN
import MLXRandom

/// Dev-only profile of the conv video decoder (brief P4 part B): production chunking over a random latent plus per-block
/// timings of one middle window, all with `eval` barriers. Used by `qis-bench --profile-decode`.
public enum DecoderProfile {
    public static func run(vaeFile: URL, width: Int, height: Int, frames: Int, chunk: Int = 2, context: Int = 3, log: (String) -> Void) throws {
        let dec = try VideoDecoder(vaeStore: try LTXWeights.load(url: vaeFile))
        let fl = (frames - 1) / 8 + 1
        let lat = MLXRandom.normal([1, 128, fl, height / 32, width / 32], dtype: .bfloat16, key: MLXRandom.key(5))
        eval(lat)
        // warm-up: kernels compiled, weights materialised
        var sink = 0
        dec.decodeChunked(lat[0..., 0..., 0 ..< min(4, fl)], chunk: 2, context: 2) { p in eval(p); sink += p.dim(0) }
        Memory.clearCache()

        func production() -> Double {
            Memory.peakMemory = 0
            let t0 = Date()
            var rgb = [UInt8](); rgb.reserveCapacity(frames * height * width * 3)
            dec.decodeChunked(lat, chunk: chunk, context: context) { part in
                let u8 = round(part * 255).asType(.uint8)
                eval(u8)
                u8.asArray(UInt8.self).withUnsafeBufferPointer { rgb.append(contentsOf: $0) }
            }
            return Date().timeIntervalSince(t0)
        }
        let total = production()
        log(String(format: "[decode] %dx%dx%d chunk %d ctx %d: %.2f s (MLX peak %.1f GB)", width, height, frames, chunk, context, total, Double(Memory.peakMemory) / 1e9))

        // per-block timings of one middle window (chunk + context on both sides)
        let a = max(0, fl / 2 - context), z = min(fl, fl / 2 + chunk + context)
        let window = lat[0..., 0..., a ..< z]
        eval(window)
        var rows: [(String, [Int], Double)] = []
        dec.onLayer = { rows.append(($0, $1, $2)) }
        _ = dec(window)   // warm
        rows.removeAll()
        let tw = Date()
        let out = dec(window)
        eval(out)
        let wall = Date().timeIntervalSince(tw)
        dec.onLayer = nil
        let sum = rows.reduce(0) { $0 + $1.2 }
        log(String(format: "[window] latent frames %d (%d..<%d): %.3f s, blocks sum %.3f s", z - a, a, z, wall, sum))
        for r in rows { log(String(format: "  %-18@ in %@  %.3f s  %4.1f %%", r.0 as NSString, "\(r.1)" as NSString, r.2, r.2 / sum * 100)) }
    }

    /// Time of the pieces of one res-block conv at (F, H, W, C): concat, conv3d, bias, pixelNorm, silu, residual add.
    public static func micro(vaeFile: URL, f: Int, h: Int, w: Int, c: Int, log: (String) -> Void) throws {
        let store = try LTXWeights.load(url: vaeFile)
        let name = c == 128 ? "decoder.up_blocks.8.res_blocks.0.conv1.conv" : (c == 256 ? "decoder.up_blocks.6.res_blocks.0.conv1.conv" : "decoder.up_blocks.4.res_blocks.0.conv1.conv")
        let cw = try ConvW(store, name)
        let x = MLXRandom.normal([1, f, h, w, c], dtype: .bfloat16, key: MLXRandom.key(1))
        eval(x, cw.w)
        func time(_ label: String, _ n: Int = 3, _ body: () -> MLXArray) {
            eval(body())
            let t0 = Date()
            for _ in 0 ..< n { eval(body()) }
            log(String(format: "  %-34@ %.1f ms", label as NSString, Date().timeIntervalSince(t0) / Double(n) * 1000))
        }
        log("[micro] x (1,\(f),\(h),\(w),\(c)) bf16 = \(String(format: "%.0f", Double(x.nbytes) / 1e6)) MB; conv weight \(cw.w.shape)")
        time("concat replicate pad") { concatenated([x[0..., 0 ..< 1], x, x[0..., (f - 1)...]], axis: 1) }
        let padded = concatenated([x[0..., 0 ..< 1], x, x[0..., (f - 1)...]], axis: 1); eval(padded)
        time("conv3d (no bias)") { MLX.conv3d(padded, cw.w, stride: 1, padding: .init((0, 1, 1))) }
        time("conv3d + bias") { cw.conv3d(padded, padding: .init((0, 1, 1))) }
        time("conv3d zero-pad t (no concat)") { MLX.conv3d(x, cw.w, stride: 1, padding: .init((1, 1, 1))) }
        time("pixelNorm (fp32 internally)") { VAEOps.pixelNorm(x, eps: 1e-8) }
        time("silu") { silu(x) }
        time("x + x (residual add)") { x + x }
        time("pixelNorm + silu (unfused)") { silu(VAEOps.pixelNorm(x, eps: 1e-8)) }
        time("pixelNorm + silu (compiled)") { VAEOps.pixelNormSiluEps8(x) }
    }

    /// Output difference between decode configurations on one random latent (worst case for chunk boundaries):
    /// R = whole clip, Winograd off, unfused (the parity-test configuration); A = the old production setup (Winograd on, unfused, chunk 2 / ctx 3);
    /// B = the new setup (given chunk, Winograd off, fused). Prints relL2 / maxAbs of A-R, B-R, A-B on the bf16 -> [0, 1] frames.
    public static func compare(vaeFile: URL, width: Int, height: Int, frames: Int, newChunk: Int, context: Int = 3, log: (String) -> Void) throws {
        let dec = try VideoDecoder(vaeStore: try LTXWeights.load(url: vaeFile))
        let fl = (frames - 1) / 8 + 1
        let lat = MLXRandom.normal([1, 128, fl, height / 32, width / 32], dtype: .bfloat16, key: MLXRandom.key(7))
        eval(lat)
        func run(wino: Bool, fuse: Bool, chunk: Int) -> MLXArray {
            setenv("MLX_CONV_WINOGRAD", wino ? "1" : "0", 1)
            VideoDecoder.fuse = fuse
            var parts: [MLXArray] = []
            dec.decodeChunked(lat, chunk: chunk, context: context) { parts.append($0.asType(.float32)) }
            let out = concatenated(parts, axis: 0)
            eval(out)
            return out
        }
        let r = run(wino: false, fuse: false, chunk: fl)
        let a = run(wino: true, fuse: false, chunk: 2)
        let b = run(wino: false, fuse: true, chunk: newChunk)
        let c = run(wino: false, fuse: false, chunk: 2)
        let q = round(r * 255)
        func d(_ n: String, _ x: MLXArray, _ y: MLXArray) {
            let diff = abs(x - y)
            let rel = (diff * diff).sum().sqrt() / ((y * y).sum().sqrt())
            let u8 = (round(x * 255) .!= q).asType(.float32).mean()  // fraction of 8-bit values that differ from R's
            log(String(format: "[compare] %-26@ relL2 %.3e  maxAbs %.3e  8-bit values differing from R: %.4f %%", n as NSString, rel.item(Float.self), diff.max().item(Float.self), u8.item(Float.self) * 100))
        }
        d("A old (wino, chunk 2) vs R", a, r)
        d("B new (chunk \(newChunk), fused) vs R", b, r)
        d("A vs B", a, b)
        d("C (chunk 2, no wino) vs R", c, r)
        setenv("MLX_CONV_WINOGRAD", "0", 1)
    }
}
