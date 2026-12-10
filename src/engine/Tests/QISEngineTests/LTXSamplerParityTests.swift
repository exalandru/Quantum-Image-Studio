import MLX
import XCTest
@testable import QISEngine

/// Distilled euler-ancestral sampler with FED noise against the official pipeline run (`e2e_small`, bf16 latents):
/// all 8 stage-1 steps + the 3 stage-2 steps, video and audio, plus the noiser and the upscale hand-over.
final class LTXSamplerParityTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }
    func g(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("e2e_small/\(k)") }
    func bf(_ k: String) throws -> MLXArray { try g(k).asType(.bfloat16) }

    func checkStage(_ stage: Int, steps: Int, sigmas: [Float], first: String? = nil) throws {
        for i in 0 ..< steps {
            let s = "s\(stage)_t\(i)"
            for m in ["video", "audio"] {
                let sample = try bf("\(s)_\(m)_in"), x0 = try bf("\(s)_\(m)_x0")
                let terminal = sigmas[i + 1] == 0
                let noise = terminal ? MLXArray.zeros(like: sample) : try g("stage\(stage)_anc_noise_\(i)_\(m == "video" ? "v" : "a")")
                let next = LTXSampler.eulerAncestralStep(
                    sample: sample, denoised: x0, sigma: sigmas[i], sigmaNext: sigmas[i + 1], noise: noise.expandedDimensions(axis: 0).reshaped(sample.shape))
                if !terminal {
                    let want = try bf("s\(stage)_t\(i + 1)_\(m)_in")
                    let (mx, r) = parity("stage \(stage) step \(i) \(m) -> next latent (bf16)", next, want, rel: 0, abs: 0)
                    _ = (mx, r)
                } else {
                    XCTAssertEqual(maxAbs(next, x0), 0, "terminal step returns the denoised prediction")
                }
            }
        }
    }

    func testStage1AllEightSteps() throws {
        _ = try g("stage1_sigmas")
        let sig = try g("stage1_sigmas").asArray(Float.self)
        XCTAssertEqual(sig, DistilledSchedule.stage1)
        // initial noise (zeros latent, scale 1): the first transformer input
        let z = LatentState(latent: MLXArray.zeros([1, 120, 128], dtype: .bfloat16))
        let n0 = try g("init_noise_0").expandedDimensions(axis: 0)
        parity("stage 1 initial video latent (noiser)", LTXSampler.addNoise(z, noise: n0, scale: 1.0).latent, try bf("s1_t0_video_in").expandedDimensions(axis: 0), rel: 0, abs: 0)
        try checkStage(1, steps: 8, sigmas: DistilledSchedule.stage1)
        // terminal stage-1 prediction == the upsampler input (unpatchified)
        let fin = try bf("s1_t7_video_x0").expandedDimensions(axis: 0)
        let upIn = try g("upsampler_in").expandedDimensions(axis: 0)  // (1, 128, 5, 4, 6)
        parity("stage 1 final latent vs upsampler input", LTXLatents.unpatchifyVideo(fin, frames: 5, height: 4, width: 6).asType(.float32), upIn, rel: 0, abs: 0)
    }

    func testStage2AndHandOver() throws {
        let sig = try g("stage2_sigmas").asArray(Float.self)
        XCTAssertEqual(sig, DistilledSchedule.stage2)
        // stage 2 initial latents: lerp(upscaled / stage-1 audio, fed noise, 0.909375), rounded to bf16
        let upOut = try g("upsampler_out").expandedDimensions(axis: 0)  // (1, 128, 5, 8, 12)
        let v0 = LatentState(latent: LTXLatents.patchifyVideo(upOut).asType(.bfloat16))
        let n2 = try g("init_noise_2").expandedDimensions(axis: 0)
        parity("stage 2 initial video latent (noiser 0.909375)", LTXSampler.addNoise(v0, noise: n2, scale: 0.909375).latent,
               try bf("s2_t0_video_in").expandedDimensions(axis: 0), rel: 1e-6)
        let a0 = LatentState(latent: try bf("s1_t7_audio_x0").expandedDimensions(axis: 0))
        let n3 = try g("init_noise_3").expandedDimensions(axis: 0)
        parity("stage 2 initial audio latent (noiser 0.909375)", LTXSampler.addNoise(a0, noise: n3, scale: 0.909375).latent,
               try bf("s2_t0_audio_in").expandedDimensions(axis: 0), rel: 0, abs: 0)
        try checkStage(2, steps: 3, sigmas: DistilledSchedule.stage2)
    }
}
