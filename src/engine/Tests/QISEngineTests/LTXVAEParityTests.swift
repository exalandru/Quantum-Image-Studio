import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import QISEngine

/// Spatial latent upsampler, conv video decoder (+ temporal chunking), audio VAE decoder and vocoder against the
/// official fp32 goldens (`vae/`).
final class LTXVAEParityTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }
    func g(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("vae/\(k)") }

    func testSpatialUpsampler() throws {
        let up = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.spatialUpscaler))
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let m = try LatentUpsampler(upsamplerStore: up, vaeStore: vae)
        let out = m(try g("up_in"))
        parity("spatial upsampler x2 (fp32)", out, try g("up_out"), rel: 1e-5)
    }

    func testConvVideoDecoder() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let dec = try VideoDecoder(vaeStore: vae)
        let lat = try g("vdec_in")
        let out = dec(lat)
        eval(out)
        let want = try g("vdec_out")
        parity("conv video decoder (fp32), [0,1] frames", out, want, rel: 4e-6, abs: 5e-5)
        // temporal chunking must reproduce the whole-clip decode
        var parts: [MLXArray] = []
        dec.decodeChunked(lat, chunk: 1, context: 4) { parts.append($0) }
        parity("conv video decoder chunked (1 latent frame, ctx 4)", concatenated(parts, axis: 0), out, rel: 1e-5, abs: 1e-4)
    }

    func testAudioVAEAndVocoder() throws {
        let file = try LTXTestPaths.require(LTXTestPaths.audioVAE)
        let dec = try AudioVAEDecoder(store: try LTXWeights.load(url: file, prefix: "audio_vae."))
        let mel = dec(try g("adec_in"))
        parity("audio VAE decoder mel (fp32)", mel, try g("adec_mel"), rel: 1e-6)
        let voc = try Vocoder(store: try LTXWeights.load(url: file, prefix: "vocoder."))
        let wave = voc(try g("adec_mel"))  // fed the GOLDEN mel: isolates the vocoder
        parity("vocoder + BWE waveform (golden mel in)", wave, try g("voc_wave")[0], rel: 3e-5)
    }

    /// Temporal chunking. The decoder's temporal receptive field is ~13 latent frames at its tails but decays fast:
    /// with context covering the clip the chunked decode is exact; with the production context (4 latent frames)
    /// it stays within 2e-3 relL2 on random (out-of-distribution, worst-case) latents. The official tiled decode
    /// (80-frame tiles, 24-frame overlap, blended) is an approximation of the same kind.
    func testChunkedDecodeLongClip() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let dec = try VideoDecoder(vaeStore: vae)
        let lat = MLXRandom.normal([1, 128, 12, 4, 4], key: MLXRandom.key(7))
        let whole = dec(lat)
        eval(whole)
        var exact: [MLXArray] = []
        dec.decodeChunked(lat, chunk: 3, context: 12) { exact.append($0) }
        parity("chunked decode, ctx covers clip vs whole", concatenated(exact, axis: 0), whole, rel: 1e-6, abs: 1e-5)
        var parts: [MLXArray] = []
        dec.decodeChunked(lat, chunk: 3, context: 4) { parts.append($0) }
        parity("chunked decode, 12 latent frames (chunk 3, ctx 4) vs whole", concatenated(parts, axis: 0), whole, rel: 2e-3)
    }

    // MARK: brief P4 part B (added; the parity tests above are unchanged)

    /// The compiled `silu(pixelNorm(x))` runs the same ops in the same dtypes as the graph it replaces: bit-identical output.
    func testFusedPixelNormSiluIsBitIdenticalToTheUnfusedGraph() throws {
        for dtype in [DType.bfloat16, .float32] {
            let x = (MLXRandom.normal([1, 5, 12, 16, 128], key: MLXRandom.key(3)) * 3).asType(dtype)
            let fused = VAEOps.pixelNormSiluEps8(x)
            let ref = silu(VAEOps.pixelNorm(x, eps: 1e-8))
            eval(fused, ref)
            XCTAssertEqual(fused.dtype, dtype)
            XCTAssertEqual(maxAbs(fused.asType(.float32), ref.asType(.float32)), 0, "\(dtype): fused differs from the unfused graph")
        }
    }

    /// The whole decoder, fused vs unfused, on the golden latent: identical frames.
    func testDecoderFusedEqualsUnfusedOnTheGoldenLatent() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let dec = try VideoDecoder(vaeStore: vae)
        let lat = try g("vdec_in")
        let saved = VideoDecoder.fuse
        defer { VideoDecoder.fuse = saved }
        VideoDecoder.fuse = true; let a = dec(lat); eval(a)
        VideoDecoder.fuse = false; let b = dec(lat); eval(b)
        XCTAssertEqual(maxAbs(a, b), 0)
        parity("fused decoder vs goldens", a, try g("vdec_out"), rel: 4e-6, abs: 5e-5)
    }

    /// Decode window budget: the whole clip at 768x512, 8 latent frames at 1344x768 (25 GB MLX peak measured), never below 2.
    func testDecodeChunkBudget() {
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 16 * 24), 16)
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 24 * 42), 8)
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 100_000), 2)
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 4, tokensPerFrame: 16 * 24), 4)
    }
}
