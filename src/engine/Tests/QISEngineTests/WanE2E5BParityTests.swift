import MLX
import XCTest
@testable import QISEngine

/// TI2V-5B end to end against the official `WanTI2V.t2v` / `.i2v` (run as written on CPU, `e2e5b_twin`): 160 x 160, 9 frames, 6 steps, CFG 5,
/// fed noise and fed umT5 outputs, weights = the q8 twin, fp32 compute. Compared per step: both DiT predictions, the scheduler output, the final video.
/// The first two forwards see identical inputs (same noise): they are held to the single-forward DiT bound. Later forwards depend on earlier
/// results through the solver and CFG (scale 5), which amplify rounding: the official code itself, run with the noise multiplied by (1 + 1e-6 N(0,1))
/// (`e2e5b_twin_pert`), moves by up to 6.8e-5 (T2V) / 2.2e-5 (I2V) in its forward outputs and 6.3e-5 / 1.6e-5 in the video. The bound 2.5e-4 for the
/// chained quantities is 2x the largest Swift-vs-official difference observed (1.45e-4), which is 1.3x the perturbation response scaled to the
/// 1.6e-6 first-forward difference.
final class WanE2E5BParityTests: WanTestCase {
    static let chainedBound: Float = 2.5e-4
    func run(_ mode: String, case_: String = "e2e5b_twin", steps: Int = 6, pertCase: String? = nil) throws {
        let dit = try WanDiT(weights: try LTXWeights.load(files: try WanTestPaths.shards(try WanTestPaths.require(WanTestPaths.ti25BQ8Dir, "converted TI2V-5B q8"))), config: .ti2v5B, dtype: .float32)
        let cond = try WanTestSupport.golden("t5_twin", "fox_out_f32"), uncond = try WanTestSupport.golden("t5_twin", "neg_out_f32")
        let noise = try WanTestSupport.golden(case_, "\(mode)_noise")
        var first: WanFirstFrame?
        if mode == "i2v" {
            let vae = try WanVAE(url: WanTestPaths.vae22, kind: .v22, dtype: .float32)
            let u8 = try WanTestSupport.golden(case_, "image_u8")    // (160, 160, 3)
            let img = StillImage(pixels: u8.asType(.uint8).asArray(UInt8.self), height: u8.dim(0), width: u8.dim(1))
            let best = WanImagePrep.bestOutputSize(w: img.width, h: img.height, dw: 32, dh: 32, maxArea: 160 * 160)
            XCTAssertEqual(best.w, 160); XCTAssertEqual(best.h, 160)
            let (frame, _, _) = WanImagePrep.firstFrame(img, width: best.w, height: best.h)
            let z = vae.encode(frame)
            parity("i2v first-frame latent", z, try WanTestSupport.golden(case_, "i2v_z"), rel: 5e-6)
            first = WanFirstFrame(latent: z)
        }
        let wantSteps = try WanTestSupport.golden(case_, "\(mode)_steps"), wantPreds = try WanTestSupport.golden(case_, "\(mode)_preds")
        var calls = 0
        // long chains: the bound at each point is twice the official code's own response to a 1e-6 noise perturbation there (+ the short-chain bound)
        let pSteps = try pertCase.map { try WanTestSupport.golden($0, "\(mode)_steps") }, pPreds = try pertCase.map { try WanTestSupport.golden($0, "\(mode)_preds") }
        func rel(_ a: MLXArray, _ b: MLXArray) -> Float { (sqrt(((a - b) * (a - b)).sum()) / sqrt((a * a).sum())).item(Float.self) }
        func allowed(_ base: Float, _ ref: MLXArray, _ pert: MLXArray?) -> Float { pert.map { base + 2 * rel(ref, $0) } ?? base }
        let latent = try WanSampling.ti2v(
            dit: dit, cond: cond, uncond: uncond, noise: noise, firstFrame: first, steps: steps, shift: 5, guide: 5,
            onStep: { i, out, _ in parity("\(mode) step \(i) scheduler output", out, wantSteps[i][0], rel: allowed(Self.chainedBound, wantSteps[i][0], pSteps?[i][0])) },
            onForward: { p in parity("\(mode) forward \(calls)", p, wantPreds[calls], rel: calls < 2 ? WanDiTParityTests.relBound : allowed(Self.chainedBound, wantPreds[calls], pPreds?[calls])); calls += 1 })
        XCTAssertEqual(calls, 2 * steps)
        let vae = try WanVAE(url: WanTestPaths.vae22, kind: .v22, dtype: .float32)
        parity("\(mode) video", vae.decode(latent), try WanTestSupport.golden(case_, "\(mode)_video"), rel: allowed(Self.chainedBound, try WanTestSupport.golden(case_, "\(mode)_video"), try pertCase.map { try WanTestSupport.golden($0, "\(mode)_video") }))
    }
    /// 320 x 192, 9 frames, 20 steps: a longer chain (the official run of `qis-wan-capture e2e5b` with QIS_WAN_E2E_SIZE=320x192).
    func testT2V320x192Steps20() throws { try run("t2v", case_: "e2e5b_twin_320x192", steps: 20, pertCase: "e2e5b_twin_pert_320x192") }
    func testT2V() throws { try run("t2v") }
    func testI2V() throws { try run("i2v") }
}
