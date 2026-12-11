import MLX
import XCTest
@testable import QISEngine

/// Wan DiT (TI2V-5B) against the official `WanModel.forward` (unmodified, blocks streamed, attention = the official fallback `attention()` in fp32).
/// Goldens `dit5b_orig` (shipped F32 weights) and `dit5b_twin` (dequantized converted q8 bytes). Sensitivity of the official forward measured by
/// perturbation (amplification ~7) predicted ~4e-7, which the float64 chain below REFUTED: the official fp32 forward is itself 8.0e-6 (relL2) away from the
/// exact (float64) result of the same weights and inputs, the Swift fp32 forward 5.1e-6, so two independent fp32 evaluations differ by sqrt(8.0^2 + 5.1^2) = 9.4e-6.
/// The bound 1.5e-5 is that measured figure plus 60 %, and `testFloat64ChainIsAsAccurateAsTheOfficialFp32` pins the evidence (port exactness).
final class WanDiTParityTests: WanTestCase {
    static let relBound: Float = 1.5e-5

    private func run(_ dit: WanDiT, case_: String) throws {
        let latent = try WanTestSupport.golden(case_, "latent")
        let ctx = try WanTestSupport.golden(case_, "context")
        let ts = try WanTestSupport.golden(case_, "i2v_timesteps").asArray(Float.self)
        for mode in ["i2v", "t2v"] {
            let t = mode == "i2v" ? ts : try WanTestSupport.golden(case_, "t2v_timesteps").asArray(Float.self)
            // segments from the per-token timestep vector (runs of equal t)
            var segs: [WanTimeSegment] = []
            for (i, v) in t.enumerated() {
                if let last = segs.last, last.t == v { segs[segs.count - 1].tokenEnd = i + 1 } else { segs.append(WanTimeSegment(tokenStart: i, tokenEnd: i + 1, t: v)) }
            }
            var taps: [Int: MLXArray] = [:]
            let out = dit.forward(latent: latent, segments: segs, context: ctx, observe: { i, h in if [0, 14, 29].contains(i) { taps[i] = h } })
            for i in [0, 14, 29] {
                parity("\(case_) \(mode) block\(i)", taps[i]!, try WanTestSupport.golden(case_, "\(mode)_f32_block\(i)"), rel: Self.relBound)
            }
            parity("\(case_) \(mode) output", out, try WanTestSupport.golden(case_, "\(mode)_f32_out"), rel: Self.relBound)
        }
    }

    func testTwinQ8Fp32MatchesOfficial() throws {
        let dir = try WanTestPaths.require(WanTestPaths.ti25BQ8Dir, "converted TI2V-5B q8")
        _ = try WanTestSupport.golden("dit5b_twin", "latent")
        let dit = try WanDiT(weights: try LTXWeights.load(files: try WanTestPaths.shards(dir)), config: .ti2v5B, dtype: .float32)
        try run(dit, case_: "dit5b_twin")
    }

    /// Realistic, asymmetric latent grid (5 x 48 x 96 = 5 x 24 x 48 patches, 5760 tokens): RoPE axes at working extents and h != w, which the 3 x 4 x 4
    /// patch grid above cannot catch. Same bound; the official forward is the same unmodified code.
    func testTwinQ8Fp32MatchesOfficialOnALargeAsymmetricGrid() throws {
        let dir = try WanTestPaths.require(WanTestPaths.ti25BQ8Dir, "converted TI2V-5B q8")
        _ = try WanTestSupport.golden("dit5b_twin_grid5x48x96", "latent")
        let dit = try WanDiT(weights: try LTXWeights.load(files: try WanTestPaths.shards(dir)), config: .ti2v5B, dtype: .float32)
        try run(dit, case_: "dit5b_twin_grid5x48x96")
    }

    func testDenseF32MatchesOfficialOnShippedWeights() throws {
        for u in WanTestPaths.ti2vOriginalShards { try WanTestPaths.require(u, "TI2V-5B F32 shard") }
        _ = try WanTestSupport.golden("dit5b_orig", "latent")
        let dit = try WanDiT(weights: try LTXWeights.load(files: WanTestPaths.ti2vOriginalShards), config: .ti2v5B, dtype: .float32)
        try run(dit, case_: "dit5b_orig")
    }

    /// Evidence for the bound: the same blocks in float64 on the CPU (one block resident at a time), weights = the twin. Against the official fp32
    /// output this measures the OFFICIAL fp32 error plus any port deviation; both must stay below the bound, so a structural deviation cannot hide.
    func testFloat64ChainIsAsAccurateAsTheOfficialFp32() throws {
        let case_ = "dit5b_twin"
        let w = try LTXWeights.load(files: try WanTestPaths.shards(try WanTestPaths.require(WanTestPaths.ti25BQ8Dir, "converted TI2V-5B q8")))
        let ctx = try WanTestSupport.golden(case_, "context")
        let latent = try WanTestSupport.golden(case_, "latent")
        let dit32 = try WanDiT(weights: w, config: .ti2v5B, dtype: .float32)
        for mode in ["t2v", "i2v"] {
            let ts = try WanTestSupport.golden(case_, "\(mode)_timesteps").asArray(Float.self)
            var segs: [WanTimeSegment] = []
            for (i, v) in ts.enumerated() {
                if let last = segs.last, last.t == v { segs[segs.count - 1].tokenEnd = i + 1 } else { segs.append(WanTimeSegment(tokenStart: i, tokenEnd: i + 1, t: v)) }
            }
            let (tok, grid) = dit32.embedPatches(latent)
            let (inp32, es) = dit32.prepare(grid: grid, segments: segs, context: ctx)
            let out32 = dit32.forward(latent: latent, segments: segs, context: ctx)
            var h32 = tok
            Device.withDefaultDevice(.cpu) {
                var h = tok.asType(.float64)
                let inp = WanBlockInputs(segments: segs, e0: inp32.e0.map { $0.asType(.float64) }, context: inp32.context.asType(.float64), cos: inp32.cos, sin: inp32.sin)
                for i in 0..<WanDiTConfig.ti2v5B.layers {
                    h = try! WanBlock(w.sub("blocks.\(i)."), config: .ti2v5B, dtype: .float64)(h, inp)
                    eval(h)
                }
                h32 = h.asType(.float32)
                eval(h32)
            }
            let out64 = dit32.finish(h32, segments: segs, e: es, grid: grid)
            let off = try WanTestSupport.golden(case_, "\(mode)_f32_out")
            let officialErr = relL2(off, out64), swiftErr = relL2(out32, out64)
            print(String(format: "[evidence] %@ official fp32 vs exact %.3e | swift fp32 vs exact %.3e | swift fp32 vs official fp32 %.3e", mode as NSString, officialErr, swiftErr, relL2(out32, off)))
            XCTAssertLessThan(officialErr, Self.relBound, "\(mode): swift float64 chain vs official fp32")
            XCTAssertLessThan(swiftErr, Self.relBound, "\(mode): swift fp32 vs swift float64")
        }
    }
}
