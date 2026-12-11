import MLX
import XCTest
@testable import QISEngine

/// `FlowUniPC` against the official `FlowUniPCMultistepScheduler` (fp32) driven by identical fed model outputs: timestep and sigma tables exactly,
/// the sample after every step to float32 round-off of the coefficient math (the official computes the coefficients as float32 tensors).
final class WanUniPCParityTests: WanTestCase {
    func testAgainstOfficialScheduler() throws {
        for (name, steps, shift) in [("s50_shift5", 50, 5.0), ("s40_shift12", 40, 12.0), ("s4_shift5", 4, 5.0), ("s2_shift3", 2, 3.0)] {
            let sch = FlowUniPC(steps: steps, shift: shift)
            let ts = try WanTestSupport.golden("unipc", "\(name)_timesteps").asArray(Int64.self).map(Int.init)
            XCTAssertEqual(sch.timesteps, ts, "\(name) timesteps")
            let sg = try WanTestSupport.golden("unipc", "\(name)_sigmas").asArray(Float.self)
            XCTAssertEqual(sch.sigmas.count, sg.count)
            XCTAssertEqual(zip(sch.sigmas, sg).map { abs($0 - $1) }.max() ?? 0, 0, accuracy: 1e-7, "\(name) sigmas")
            var x = try WanTestSupport.golden("unipc", "\(name)_x0")
            let mo = try WanTestSupport.golden("unipc", "\(name)_model_outputs")
            let want = try WanTestSupport.golden("unipc", "\(name)_samples")
            var worst: Float = 0
            for i in 0..<steps {
                x = sch.step(modelOutput: mo[i...i], sample: x)
                worst = max(worst, relL2(x, want[i...i]))
            }
            print(String(format: "[parity] unipc %@: worst per-step relL2 %.3e, final maxAbs %.3e", name as NSString, worst, maxAbs(x, want[(steps - 1)...(steps - 1)])))
            XCTAssertLessThan(worst, 2e-6, name)
        }
    }
}
