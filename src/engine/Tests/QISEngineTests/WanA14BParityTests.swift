import MLX
import XCTest
@testable import QISEngine

/// A14B experts against the official `WanModel.forward` (unmodified, blocks streamed, attention = the official fallback in fp32), weights = the
/// exact twin of the converted q8 bytes; with Lightning the twin gets lightx2v's merge (`W + up @ down`, `diff*` deltas), the Swift side applies the
/// LoRA at runtime on the q8 weights. Goldens `dit_<variant>_<expert>[_lightning]`.
final class WanA14BParityTests: WanTestCase {
    /// Output bound: the 5B bound (`WanDiTParityTests`; measured here 1.7e-6 .. 5.2e-6). Mid-network residual bound: the float64 evidence
    /// (`testFloat64EvidenceI2VLowNoiseExpert`) puts the official fp32 residual 1.6e-5 and the Swift fp32 residual 1.2e-5 away from the exact value at
    /// block 20 (two independent fp32 evaluations: sqrt(1.6^2 + 1.2^2) = 2.0e-5 apart expected), so 2.0e-5 + 60 % = 3.2e-5.
    static let relBound: Float = 1.5e-5
    static let midBound: Float = 3.2e-5
    /// T2V Lightning experts (1217 distillation): the float64 evidence (`testFloat64EvidenceT2VHighNoiseExpertWithLightning`) puts the official fp32
    /// output 1.8e-5 and the Swift fp32 output 1.3e-5 from the exact value (block 39: 2.3e-5 and 1.8e-5): two fp32 evaluations are then
    /// sqrt(1.8^2 + 1.3^2) = 2.2e-5 (block 39: 3.0e-5) apart, plus 60 % = 3.5e-5 (block 39: 4.7e-5). Measured: 1.4e-5 .. 1.9e-5 (block 39 up to 2.5e-5).
    static let lightningOutBound: Float = 3.5e-5
    static let lightningMidBound: Float = 4.7e-5

    func expert(_ model: String, _ component: String, config: WanDiTConfig, lora: String? = nil) throws -> WanDiT {
        let dir = try WanTestPaths.require(WanTestPaths.converted.appendingPathComponent("\(model)/\(component)", isDirectory: true), "converted \(model)/\(component)")
        var w = try LTXWeights.load(files: try WanTestPaths.shards(dir))
        if let lora {
            let u = try WanTestPaths.require(WanTestPaths.weights.appendingPathComponent("lora/\(lora)"), "Lightning LoRA \(lora)")
            w = try WanLoRA.merged(base: w, lora: try LTXWeights.load(url: u))
        }
        return try WanDiT(weights: w, config: config, dtype: .float32)
    }

    func check(_ dit: WanDiT, _ case_: String, out outBound: Float = relBound, mid midBound: Float = midBound) throws {
        let latent = try WanTestSupport.golden(case_, "latent"), ctx = try WanTestSupport.golden(case_, "context")
        let y = try? WanTestSupport.golden(case_, "y")
        let seq = latent.dim(1) * latent.dim(2) / 2 * latent.dim(3) / 2
        var taps: [Int: MLXArray] = [:]
        let layers = dit.config.layers
        let out = dit.forward(latent: latent, y: y, segments: [WanTimeSegment(tokenStart: 0, tokenEnd: seq, t: 800)], context: ctx,
                              observe: { i, h in if [0, layers / 2, layers - 1].contains(i) { taps[i] = h } })
        for i in [0, layers / 2, layers - 1] { parity("\(case_) block\(i)", taps[i]!, try WanTestSupport.golden(case_, "block\(i)"), rel: midBound) }
        parity("\(case_) output", out, try WanTestSupport.golden(case_, "out"), rel: outBound)
    }

    func testI2VHighNoiseExpert() throws { try check(try expert("i2v-a14b-q8", "transformer_high_noise", config: .i2vA14B), "dit_i2va14_high") }
    func testT2VHighNoiseExpert() throws { try check(try expert("t2v-a14b-q8", "transformer_high_noise", config: .t2vA14B), "dit_t2va14_high") }
    func testT2VLowNoiseExpert() throws { try check(try expert("t2v-a14b-q8", "transformer_low_noise", config: .t2vA14B), "dit_t2va14_low") }
    func testT2VHighNoiseExpertWithLightning() throws {
        try check(try expert("t2v-a14b-q8", "transformer_high_noise", config: .t2vA14B, lora: "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"), "dit_t2va14_high_lightning", out: Self.lightningOutBound, mid: Self.lightningMidBound)
    }
    func testT2VLowNoiseExpertWithLightning() throws {
        try check(try expert("t2v-a14b-q8", "transformer_low_noise", config: .t2vA14B, lora: "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"), "dit_t2va14_low_lightning", out: Self.lightningOutBound, mid: Self.lightningMidBound)
    }
    func testI2VLowNoiseExpert() throws { try check(try expert("i2v-a14b-q8", "transformer_low_noise", config: .i2vA14B), "dit_i2va14_low") }
    func testI2VLowNoiseExpertWithLightning() throws {
        try check(try expert("i2v-a14b-q8", "transformer_low_noise", config: .i2vA14B, lora: "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"), "dit_i2va14_low_lightning")
    }
    func testI2VHighNoiseExpertWithLightning() throws {
        try check(try expert("i2v-a14b-q8", "transformer_high_noise", config: .i2vA14B, lora: "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"), "dit_i2va14_high_lightning")
    }

    /// `torch.nn.functional.interpolate(mode="bicubic")` against the official call (down and up scale), and the lightx2v distill scheduler
    /// (timesteps, sigmas and a 4-step Euler chain) formula for formula.
    func testBicubicResizeMatchesTorch() throws {
        for (tag, sh) in [("down", (100, 150, 48, 72)), ("up", (37, 29, 80, 64))] {
            let inp = try WanTestSupport.golden("cond", "bicubic_\(tag)_in"), want = try WanTestSupport.golden("cond", "bicubic_\(tag)_out")
            let got = WanImagePrep.bicubicResize(inp.asArray(Float.self), channels: 3, srcH: sh.0, srcW: sh.1, dstH: sh.2, dstW: sh.3)
            parity("bicubic \(tag)", MLXArray(got, [3, sh.2, sh.3]), want, rel: 2e-6)
        }
    }

    func testDistillEulerMatchesLightx2v() throws {
        for shift in [5, 12] {
            let st = WanDistillEuler(shift: Double(shift))
            let ts = try WanTestSupport.golden("cond", "distill\(shift)_timesteps").asArray(Float.self)
            for (a, b) in zip(st.modelTimesteps, ts) { XCTAssertEqual(a, b, accuracy: 2e-3, "timestep shift \(shift)") }
            var x = try WanTestSupport.golden("cond", "distill\(shift)_x0")
            let chain = try WanTestSupport.golden("cond", "distill\(shift)_chain")
            for i in 0..<4 {
                x = st.step(velocity: try WanTestSupport.golden("cond", "distill\(shift)_v\(i)"), sample: x)
                parity("distill shift \(shift) step \(i)", x, chain[i], rel: 2e-6)
            }
        }
    }

    /// Evidence for the bound (as `WanDiTParityTests.testFloat64Chain...`): the same blocks in float64 on the CPU, one block resident at a time, give
    /// the exact result of the twin weights; at the tapped blocks the official fp32 residual and the Swift fp32 residual are each measured against it.
    func testFloat64EvidenceI2VLowNoiseExpert() throws {
        try evidence(model: "i2v-a14b-q8", component: "transformer_low_noise", config: .i2vA14B, lora: nil, case_: "dit_i2va14_low")
    }

    /// The T2V Lightning high-noise output sits above the plain-model figures (1.9e-5): the same evidence says whether that is the official fp32 error
    /// of this distilled expert (the exact result is the reference for both).
    func testFloat64EvidenceT2VHighNoiseExpertWithLightning() throws {
        try evidence(model: "t2v-a14b-q8", component: "transformer_high_noise", config: .t2vA14B,
                     lora: "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors", case_: "dit_t2va14_high_lightning")
    }

    func evidence(model: String, component: String, config: WanDiTConfig, lora: String?, case_: String) throws {
        let dir = try WanTestPaths.require(WanTestPaths.converted.appendingPathComponent("\(model)/\(component)", isDirectory: true), "converted \(model)/\(component)")
        var w = try LTXWeights.load(files: try WanTestPaths.shards(dir))
        if let lora { w = try WanLoRA.merged(base: w, lora: try LTXWeights.load(url: try WanTestPaths.require(WanTestPaths.weights.appendingPathComponent("lora/\(lora)"), "LoRA"))) }
        let dit32 = try WanDiT(weights: w, config: config, dtype: .float32)
        let latent = try WanTestSupport.golden(case_, "latent"), ctx = try WanTestSupport.golden(case_, "context"), y = try? WanTestSupport.golden(case_, "y")
        let seq = latent.dim(1) * latent.dim(2) / 2 * latent.dim(3) / 2
        let segs = [WanTimeSegment(tokenStart: 0, tokenEnd: seq, t: 800)]
        let (tok, grid) = dit32.embedPatches(y.map { concatenated([latent, $0], axis: 0) } ?? latent)
        let (inp32, es) = dit32.prepare(grid: grid, segments: segs, context: ctx)
        let layers = config.layers, tapIdx = [0, layers / 2, layers - 1]
        var taps32: [Int: MLXArray] = [:]
        let out32 = dit32.forward(latent: latent, y: y, segments: segs, context: ctx, observe: { i, h in if tapIdx.contains(i) { taps32[i] = h } })
        var taps64: [Int: MLXArray] = [:]
        var h32 = tok
        Device.withDefaultDevice(.cpu) {
            var h = tok.asType(.float64)
            let inp = WanBlockInputs(segments: segs, e0: inp32.e0.map { $0.asType(.float64) }, context: inp32.context.asType(.float64), cos: inp32.cos, sin: inp32.sin)
            for i in 0..<layers {
                h = try! WanBlock(w.sub("blocks.\(i)."), config: config, dtype: .float64)(h, inp)
                eval(h)
                if tapIdx.contains(i) { taps64[i] = h.asType(.float32); eval(taps64[i]!) }
            }
            h32 = h.asType(.float32); eval(h32)
        }
        let out64 = dit32.finish(h32, segments: segs, e: es, grid: grid)
        for i in tapIdx {
            let off = try WanTestSupport.golden(case_, "block\(i)")
            print(String(format: "[evidence] %@ block%d official fp32 vs exact %.3e | swift fp32 vs exact %.3e | swift vs official %.3e", case_ as NSString, i, relL2(off, taps64[i]!), relL2(taps32[i]!, taps64[i]!), relL2(taps32[i]!, off)))
        }
        let off = try WanTestSupport.golden(case_, "out")
        print(String(format: "[evidence] %@ output official fp32 vs exact %.3e | swift fp32 vs exact %.3e | swift vs official %.3e", case_ as NSString, relL2(off, out64), relL2(out32, out64), relL2(out32, off)))
    }

    /// I2V-A14B end to end against the official `WanI2V.generate` (run as written on CPU, `e2e_i2va14_192x128_9f_4s`): 192 x 128, 9 frames, 4 UniPC
    /// steps, boundary 0.9 (steps 1-2 high noise expert, 3-4 low noise), CFG 3.5, fed noise and umT5 outputs, twin weights, fp32. Includes the first-frame
    /// conditioning `y` (bicubic resize of a 150 x 100 image, mask, VAE 2.1 encode). Chained bounds: the solver and CFG amplify any initial discrepancy, so
    /// the error at later points must follow the official code's own response to a 1e-6 noise perturbation (`..._pert`) scaled by the measured ratio
    /// k of the Swift step-0 discrepancy to the perturbation's step-0 response (a 6-fold or larger ratio is itself a failure): bound = 2.5e-4 + 1.5 k response.
    /// (First run with the factor 2 and k = 1 measured the later points at 2.8 .. 3.1 x the response: the initial fp32 discrepancy of two evaluations
    /// is about 3 x the 1e-6 perturbation, so the ratio is a measured property and not a loosening.)
    func testI2VEndToEndAgainstOfficialWanI2V() throws { try endToEnd(i2v: true) }

    /// T2V-A14B end to end against the official `WanT2V.generate` (`e2e_t2va14_192x128_9f_4s`): boundary 0.875 with shift 12 puts steps 1-3 on the high
    /// noise expert (CFG 4) and step 4 on the low noise expert (CFG 3); same chained-bound rule as the I2V test.
    func testT2VEndToEndAgainstOfficialWanT2V() throws { try endToEnd(i2v: false) }

    func endToEnd(i2v: Bool) throws {
        let tag = i2v ? "i2v" : "t2v", model = "\(tag)-a14b-q8", config: WanDiTConfig = i2v ? .i2vA14B : .t2vA14B
        let case_ = "e2e_\(tag)a14_192x128_9f_4s", pertCase = case_ + "_pert"
        let boundary: Float = i2v ? 900 : 875, shift = i2v ? 5.0 : 12.0, guide = i2v ? (low: Float(3.5), high: Float(3.5)) : (low: Float(3), high: Float(4))
        func ex(_ c: String) throws -> () throws -> WanDiT { { try self.expert(model, c, config: config) } }
        let experts = WanExperts(high: try ex("transformer_high_noise"), low: try ex("transformer_low_noise"))
        let cond = try WanTestSupport.golden("t5_twin", "fox_out_f32"), uncond = try WanTestSupport.golden("t5_twin", "neg_out_f32")
        let noise = try WanTestSupport.golden(case_, "noise")
        var y: MLXArray?
        if i2v {
            let u8 = try WanTestSupport.golden(case_, "image_u8")
            let img = StillImage(pixels: u8.asType(.uint8).asArray(UInt8.self), height: u8.dim(0), width: u8.dim(1))
            let size = WanImagePrep.i2vSize(imageWidth: img.width, imageHeight: img.height, maxArea: 192 * 128)
            XCTAssertEqual(size.width, 192); XCTAssertEqual(size.height, 128)
            let vae = try WanVAE(url: try WanTestPaths.require(WanTestPaths.vae21, "Wan2.1 VAE"), kind: .v21, dtype: .float32)
            let cond = WanImagePrep.i2vConditioning(image: img, width: 192, height: 128, frames: 9, vae: vae)
            parity("\(tag) y (mask + first-frame latent)", cond, try WanTestSupport.golden(case_, "y"), rel: 2e-5)
            y = cond
        }
        let wantSteps = try WanTestSupport.golden(case_, "steps"), wantPreds = try WanTestSupport.golden(case_, "preds")
        let pSteps = try WanTestSupport.golden(pertCase, "steps"), pPreds = try WanTestSupport.golden(pertCase, "preds")
        func rel(_ a: MLXArray, _ b: MLXArray) -> Float { (sqrt(((a - b) * (a - b)).sum()) / sqrt((a * a).sum())).item(Float.self) }
        var k: Float = 1                       // set at step 0 (the first two forwards see identical inputs, so step 0 is the clean measurement)
        func allowed(_ a: MLXArray, _ p: MLXArray) -> Float { 2.5e-4 + 1.5 * k * rel(a, p) }
        var calls = 0
        let latent = try WanSampling.a14b(
            experts: experts, stepper: FlowUniPC(steps: 4, shift: shift), cond: cond, uncond: uncond, noise: noise, y: y, boundary: boundary, guide: guide,
            onStep: { i, _, x in
                if i == 0 {
                    k = rel(x, wantSteps[0][0]) / rel(pSteps[0][0], wantSteps[0][0])
                    print(String(format: "[chain] \(tag) step 0: swift %.3e, perturbation response %.3e, k = %.2f", rel(x, wantSteps[0][0]), rel(pSteps[0][0], wantSteps[0][0]), k))
                    XCTAssertLessThan(k, 6, "initial discrepancy against the official perturbation response")
                }
                parity("\(tag) step \(i) latent", x, wantSteps[i][0], rel: allowed(wantSteps[i][0], pSteps[i][0]))
            },
            onForward: { _, p in
                parity("\(tag) forward \(calls)", p, wantPreds[calls], rel: calls < 2 ? Self.relBound : allowed(wantPreds[calls], pPreds[calls])); calls += 1
            })
        XCTAssertEqual(calls, 8)
        XCTAssertEqual(experts.loads, 2, "the expert switch must happen once")
        experts.release()
        let dec = try WanVAE(url: try WanTestPaths.require(WanTestPaths.vae21, "Wan2.1 VAE"), kind: .v21, dtype: .float32)
        let want = try WanTestSupport.golden(case_, "video")
        parity("\(tag) video", dec.decode(latent), want, rel: allowed(want, try WanTestSupport.golden(pertCase, "video")))
    }
}
