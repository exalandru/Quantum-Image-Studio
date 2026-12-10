import MLX
import XCTest
@testable import QISEngine

/// First/last-frame image conditioning against the official pipeline pieces (`venc/`, `cond/` goldens, fp32, small
/// shape: 33 frames, stage 1 = 4x6 latent (128x192 px), stage 2 = 8x12 latent (256x384 px)).
final class LTXConditioningParityTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }
    func v(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("venc/\(k)") }
    func c(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("cond/\(k)") }
    static var dit: LTXDiT?

    func png(_ name: String) throws -> StillImage {
        let url = Goldens.directory.appendingPathComponent("venc/\(name).png")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "golden image missing: \(url.path)")
        return try StillImage.load(url: url)
    }

    func testImagePreprocessMatchesOfficial() throws {
        for name in ["first", "last"] {
            let img = try png(name)
            for (h, w) in [(128, 192), (256, 384)] {
                parity("image \(name) -> \(h)x\(w) (resize+crop+range)", img.tensor(height: h, width: w), try v("img_\(name)_\(h)x\(w)"), rel: 1e-6, abs: 1e-5)
            }
        }
    }

    func testEncodedStillLatents() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let enc = VideoEncoder(vaeStore: vae)
        let first = enc(try png("first").tensor(height: 128, width: 192)), last = enc(try png("last").tensor(height: 128, width: 192))
        eval(first, last)
        parity("encoded first-frame latent (PNG -> latent)", first, try c("crf0_first_latent"), rel: 2e-5)
        parity("encoded last-frame latent (PNG -> latent)", last, try c("crf0_last_latent"), rel: 2e-5)
    }

    func stage1(ignore: Bool = false) throws -> ConditionedVideo {
        let noise = try c("s1_noise").expandedDimensions(axis: 0)
        return ImageConditioning.build(
            grid: (5, 4, 6), fps: 24,
            images: [EncodedImage(latent: try c("crf0_first_latent"), frameIdx: 0), EncodedImage(latent: try c("crf0_last_latent"), frameIdx: 32)],
            initial: nil, dtype: .float32, noiseScale: 1.0, noise: { _ in noise })
    }

    func testStage1ConditionedState() throws {
        let s = try stage1()
        XCTAssertEqual(s.state.latent.shape, [1, 144, 128])
        parity("stage 1 conditioned noised latent", s.state.latent[0], try c("s1_latent"), rel: 0, abs: 0)
        parity("stage 1 clean latent (image tokens)", s.state.clean![0], try c("s1_clean"), rel: 0, abs: 0)
        parity("stage 1 denoise mask", s.state.denoiseMask![0], try c("s1_mask"), rel: 0, abs: 0)
        let pos = try c("s1_positions")
        for d in 0 ..< 3 {
            parity("stage 1 token positions axis \(d) (mid of bounds)", MLXArray(s.mids[d]), (pos[0, d, 0..., 0] + pos[0, d, 0..., 1]) / 2.0, rel: 1e-7, abs: 1e-6)
        }
        // timesteps at sigma 1.0: sigma * mask per token
        let ts = s.timesteps(sigma: 1.0)
        let per = ts.values.take(ts.indices!, axis: 0)
        parity("stage 1 per-token timesteps", per, try c("s1_timesteps_per_token")[0..., 0], rel: 0, abs: 0)
        XCTAssertEqual(s.maskValues, [0, 1])
        // conditioned tokens are frame 0 and the 24 appended keyframe tokens; the first latent frame is marked as keyframe
        let m = try c("s1_mask")[0..., 0].asArray(Float.self)
        XCTAssertEqual(m.enumerated().filter { $0.element == 0 }.map(\.offset), Array(0 ..< 24) + Array(120 ..< 144))
    }

    func testStage2ConditionedState() throws {
        let up = LTXLatents.patchifyVideo(try c("s2_up_latent"))
        let noise = try c("s2_noise").expandedDimensions(axis: 0)
        let s = ImageConditioning.build(
            grid: (5, 8, 12), fps: 24,
            images: [EncodedImage(latent: try c("s2_first_latent"), frameIdx: 0), EncodedImage(latent: try c("s2_last_latent"), frameIdx: 32)],
            initial: up, dtype: .float32, noiseScale: 0.909375, noise: { _ in noise })
        XCTAssertEqual(s.state.latent.shape, [1, 576, 128])
        parity("stage 2 conditioned noised latent (scale 0.909375)", s.state.latent[0], try c("s2_latent"), rel: 1e-6, abs: 1e-5)
        parity("stage 2 clean latent", s.state.clean![0], try c("s2_clean"), rel: 0, abs: 0)
        parity("stage 2 denoise mask", s.state.denoiseMask![0], try c("s2_mask"), rel: 0, abs: 0)
        let pos = try c("s2_positions")
        for d in 0 ..< 3 {
            parity("stage 2 token positions axis \(d)", MLXArray(s.mids[d]), (pos[0, d, 0..., 0] + pos[0, d, 0..., 1]) / 2.0, rel: 1e-7, abs: 1e-6)
        }
    }

    /// The first transformer call with conditioning (blocks 0 + 47 of the real weights, fp32): patchify of the
    /// conditioned tokens (incl. the keyframe embedding on frame 0), per-token modulation, rope, velocity, x0, blend.
    func testFirstTransformerCallWithConditioning() throws {
        let s = try stage1()
        let url = try LTXTestPaths.require(LTXTestPaths.transformer)
        let dit: LTXDiT
        if let d = Self.dit { dit = d } else {
            let store = try LTXWeights.load(url: url, prefix: "model.diffusion_model.", keep: {
                let k = $0.dropFirst("model.diffusion_model.".count)
                if k.hasPrefix("transformer_blocks.") { return k.hasPrefix("transformer_blocks.0.") || k.hasPrefix("transformer_blocks.47.") }
                return !k.contains("_embeddings_connector.")
            })
            dit = LTXDiT(store: store, computeDtype: .float32, blockIndices: [0, 47])
            Self.dit = dit
        }
        let sigma: Float = 1.0
        let dd = Goldens.directory.appendingPathComponent("dit")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dd.path), "dit goldens missing")
        let al = try LTXTestSupport.golden("dit/in_audio_latent"), cv = try LTXTestSupport.golden("dit/in_ctx_video").expandedDimensions(axis: 0)
        let ca = try LTXTestSupport.golden("dit/in_ctx_audio").expandedDimensions(axis: 0)
        let vm = LTXModality(latent: s.state.latent, sigma: sigma, timesteps: s.timesteps(sigma: sigma), context: cv, mids: s.mids,
                          keyframeTokens: 24, ropeKey: nil)
        let am = LTXModality(latent: al.transposed(0, 2, 1, 3).reshaped(1, 34, 128), sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])),
                          context: ca, mids: LTXRoPE.audioMids(tokens: 34))
        let (va, _) = dit.prepareBoth(video: vm, audio: am)
        parity("conditioned video patchify_proj (+ keyframe embedding)", va.x[0], try c("s1_v_x0_patch"), rel: 1e-6)
        parity("conditioned video adaln modulation table (K=2: sigma*{0,1})", va.modulation[0], try c("s1_v_modulation"), rel: 5e-6)
        parity("conditioned video rope cos", va.pe.0, try c("s1_v_pe_cos"), rel: 1e-6, abs: 1e-5)
        parity("conditioned video rope sin", va.pe.1, try c("s1_v_pe_sin"), rel: 1e-6, abs: 1e-5)
        let vel = dit.velocity(video: vm, audio: am)
        parity("conditioned video velocity (blocks 0+47)", vel.video[0], try c("s1_v_velocity"), rel: 1.5e-5)
        parity("audio velocity under conditioned video", vel.audio[0], try c("s1_a_velocity"), rel: 1e-5)
        let x0 = dit.denoised(video: vm, audio: am).video
        parity("conditioned video x0 (per-token timesteps)", x0[0], try c("s1_v_x0"), rel: 1e-5)
        // x0 on conditioned tokens must equal their (clean) input: timestep 0
        parity("x0 of conditioned tokens == clean latent", x0[0, 0 ..< 24], s.state.clean![0, 0 ..< 24], rel: 1e-6, abs: 1e-6)
        let post = LTXSampler.postProcess(x0, s.state)
        parity("post_process_latent blend", post[0], try c("s1_v_post"), rel: 1e-5)
    }

    func testCRFDeviationIsMeasured() throws {
        // documented deviation: Swift never re-compresses (crf 0); the official default for this checkpoint is CRF 18
        let a = try c("crf0_first_latent"), b = try c("crf18_first_latent")
        let d = relL2(b, a)
        print("[crf] relL2 of the first-frame latent, crf 18 vs crf 0: \(d)")
        XCTAssertGreaterThan(d, 0)
        XCTAssertLessThan(d, 0.2)
    }
}
