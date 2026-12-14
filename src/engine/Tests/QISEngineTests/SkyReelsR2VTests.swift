import Foundation
import MLX
import QISTestSupport
import XCTest
@testable import QISEngine

/// SkyReels V3 R2V against the official code (`SkyworkAI/SkyReels-V3` @28c771e8, diffusers 0.34.0, torch CPU fp32; goldens `skyreels/<case>`,
/// producer `tools/goldens/skyreels_capture.py`): the official `SkyReelsA2WanI2v3DModel` on the exact twin of the converted q8 denoiser, the official
/// `WanSkyReelsA2WanT2VPipeline.__call__` run as written with a recorded noise, the official size table and reference-image letterbox.
/// Real-weight cases skip when the model or the goldens are absent (strict with `QIS_REQUIRE_WEIGHTS=wan22`).
enum SkyReelsTestPaths {
    /// The converted model (`qis-bench convert wan`, diffusers-layout source): `$QIS_SKYREELS_CONVERTED` or `$QUANTUM_DEV_DATA/QIS/converted/skyreels-q8`.
    static var converted: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIS_SKYREELS_CONVERTED"] ?? RealWeights.devData("QIS/converted/skyreels-q8"), isDirectory: true)
    }
    static func golden(_ case_: String, _ name: String) throws -> MLXArray {
        let u = SkyReelsGoldens.url(case_, name)
        try WanTestPaths.require(u, "golden skyreels/\(case_)/\(name)")
        return try SkyReelsGoldens.load(case_, name)
    }
    static func dit() throws -> WanDiT {
        let dir = try WanTestPaths.require(converted.appendingPathComponent("transformer", isDirectory: true), "converted SkyReels transformer")
        return try WanDiT(weights: try LTXWeights.load(files: try WanTestPaths.shards(dir)), config: .t2vA14B, dtype: .float32)
    }
    static func vaeURL() throws -> URL {
        try WanTestPaths.require(converted.appendingPathComponent("vae/Wan2.1_VAE.safetensors"), "Wan 2.1 VAE of the converted SkyReels model")
    }
}

/// Everything that needs no weights: the key map, the converter's rename, the variant rules, validation.
final class SkyReelsLogicTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }

    func diffusersBlockNames(_ n: Int) -> [String] {
        var names: [String] = []
        for a in ["attn1", "attn2"] {
            for p in ["to_q", "to_k", "to_v"] { names += ["blocks.\(n).\(a).\(p).weight", "blocks.\(n).\(a).\(p).bias"] }
            names += ["blocks.\(n).\(a).to_out.0.weight", "blocks.\(n).\(a).to_out.0.bias", "blocks.\(n).\(a).norm_q.weight", "blocks.\(n).\(a).norm_k.weight"]
        }
        names += ["blocks.\(n).ffn.net.0.proj.weight", "blocks.\(n).ffn.net.0.proj.bias", "blocks.\(n).ffn.net.2.weight", "blocks.\(n).ffn.net.2.bias",
                  "blocks.\(n).norm2.weight", "blocks.\(n).norm2.bias", "blocks.\(n).scale_shift_table"]
        return names
    }

    func testKeyMapGivesTheOriginalWanNames() {
        let want: Set<String> = Set((["self_attn", "cross_attn"].flatMap { a in
            ["q", "k", "v", "o"].flatMap { ["blocks.7.\(a).\($0).weight", "blocks.7.\(a).\($0).bias"] } + ["blocks.7.\(a).norm_q.weight", "blocks.7.\(a).norm_k.weight"]
        }) + ["blocks.7.ffn.0.weight", "blocks.7.ffn.0.bias", "blocks.7.ffn.2.weight", "blocks.7.ffn.2.bias", "blocks.7.norm3.weight", "blocks.7.norm3.bias", "blocks.7.modulation"])
        let got = Set(diffusersBlockNames(7).compactMap(WanKeyMap.originalName))
        XCTAssertEqual(got, want)
        XCTAssertEqual(diffusersBlockNames(7).count, 27)
        let top = ["condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight", "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
                   "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight", "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
                   "condition_embedder.time_proj.weight": "time_projection.1.weight", "patch_embedding.weight": "patch_embedding.weight", "proj_out.bias": "head.head.bias",
                   "scale_shift_table": "head.modulation"]
        for (k, v) in top { XCTAssertEqual(WanKeyMap.originalName(k), v, k) }
        for bad in ["blocks.0.attn3.to_q.weight", "blocks.x.attn1.to_q.weight", "image_embedder.norm1.weight", "blocks.0.scale_shift_table2", "decoder.x"] {
            XCTAssertNil(WanKeyMap.originalName(bad), bad)
        }
        XCTAssertTrue(WanKeyMap.isDiffusers(["condition_embedder.time_proj.weight"]))
        XCTAssertFalse(WanKeyMap.isDiffusers(["time_projection.1.weight", "blocks.0.modulation"]))
    }

    func testConverterRenamesADiffusersFileAndRefusesStrangers() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("sky-conv-\(getpid())", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        func write(_ name: String, _ t: [String: MLXArray]) throws -> URL {
            for k in t.keys { eval(t[k]!) }
            let planned = try t.keys.sorted().map { try PlannedOutputTensor(name: $0, dtype: SafetensorsDType.from(mlxDType: t[$0]!.dtype), shape: t[$0]!.shape) }
            let url = tmp.appendingPathComponent(name)
            let w = try SafetensorsSingleShardWriter(url: url, plannedTensors: planned)
            for p in planned { try w.append(name: p.name, array: t[p.name]!) }
            _ = try w.finalize()
            return url
        }
        let src = try write("d.safetensors", [
            "blocks.0.attn1.to_q.weight": MLXArray.ones([64, 128]).asType(.bfloat16), "blocks.0.attn1.to_q.bias": MLXArray.zeros([64]).asType(.bfloat16),
            "blocks.0.ffn.net.2.weight": MLXArray.ones([64, 128]).asType(.bfloat16), "blocks.0.norm2.weight": MLXArray.ones([64]).asType(.bfloat16),
            "blocks.0.scale_shift_table": MLXArray.ones([1, 6, 64]).asType(.bfloat16), "condition_embedder.text_embedder.linear_1.weight": MLXArray.ones([64, 128]).asType(.bfloat16),
            "scale_shift_table": MLXArray.ones([1, 2, 64]).asType(.bfloat16), "proj_out.weight": MLXArray.ones([16, 64]).asType(.bfloat16),
        ])
        let out = tmp.appendingPathComponent("o", isDirectory: true)
        let r = try WanConverter.convertFile(WanConverter.Options(source: src, component: "transformer", outDir: out))
        XCTAssertEqual(r.quantized, 3, "attn1.to_q, ffn.net.2, text_embedder.linear_1")
        let shard = try SafetensorsReader(url: out.appendingPathComponent("model-00001.safetensors"))
        for k in ["blocks.0.self_attn.q.weight", "blocks.0.self_attn.q.scales", "blocks.0.self_attn.q.bias", "blocks.0.ffn.2.weight", "blocks.0.norm3.weight", "blocks.0.modulation",
                  "text_embedding.0.weight", "head.modulation", "head.head.weight"] {
            XCTAssertNotNil(shard.tensors[k], k)
        }
        XCTAssertNil(shard.tensors["blocks.0.attn1.to_q.weight"])
        let bad = try write("bad.safetensors", ["condition_embedder.time_proj.weight": MLXArray.ones([64, 64]).asType(.bfloat16), "mystery.weight": MLXArray.ones([4, 64]).asType(.bfloat16)])
        XCTAssertThrowsError(try WanConverter.convertFile(WanConverter.Options(source: bad, component: "transformer", outDir: tmp.appendingPathComponent("o2"))))
    }

    func testVariantRulesAndValidation() throws {
        let v = WanVariant.skyreelsR2V
        XCTAssertEqual(v.config, .t2vA14B)
        XCTAssertEqual(v.fps, 24); XCTAssertEqual(v.defaultSteps, 8); XCTAssertEqual(v.shift, 5); XCTAssertEqual(v.guidance.low, 1)
        XCTAssertFalse(v.hasTwoExperts); XCTAssertNil(v.boundary); XCTAssertEqual(v.sizeDivisor, 16)
        XCTAssertTrue(v.acceptsReferences); XCTAssertFalse(WanVariant.i2vA14B.acceptsReferences)
        // the other variants are unchanged
        XCTAssertTrue(WanVariant.t2vA14B.hasTwoExperts); XCTAssertTrue(WanVariant.i2vA14B.hasTwoExperts); XCTAssertFalse(WanVariant.ti2v5B.hasTwoExperts)
        XCTAssertEqual(WanVariant.t2vA14B.fps, 16); XCTAssertEqual(WanVariant.ti2v5B.fps, 24); XCTAssertEqual(WanVariant.t2vA14B.shift, 12)
        XCTAssertTrue(WanVariant.ti2v5B.acceptsImage); XCTAssertFalse(WanVariant.t2vA14B.acceptsImage); XCTAssertFalse(v.acceptsImage)
        for n in 1...4 { XCTAssertNoThrow(try WanPipeline.validate(width: 848, height: 480, frames: 49, hasImage: false, lightning: false, variant: v, references: n)) }
        for n in [0, 5] { XCTAssertThrowsError(try WanPipeline.validate(width: 848, height: 480, frames: 49, hasImage: false, lightning: false, variant: v, references: n), "\(n) refs") }
        XCTAssertThrowsError(try WanPipeline.validate(width: 850, height: 480, frames: 49, hasImage: false, lightning: false, variant: v, references: 1), "width off the 16 grid")
        XCTAssertThrowsError(try WanPipeline.validate(width: 848, height: 480, frames: 48, hasImage: false, lightning: false, variant: v, references: 1), "frames 4k+1")
        XCTAssertThrowsError(try WanPipeline.validate(width: 848, height: 480, frames: 49, hasImage: true, lightning: false, variant: v, references: 1), "first frame refused")
        XCTAssertThrowsError(try WanPipeline.validate(width: 848, height: 480, frames: 49, hasImage: false, lightning: true, variant: v, references: 1), "no Lightning")
        XCTAssertThrowsError(try WanPipeline.validate(width: 832, height: 480, frames: 49, hasImage: false, lightning: false, variant: .t2vA14B, references: 1), "references only for R2V")
    }

    func testReferenceCanvasFitsAndPadsWhite() {
        // 2x1 image (wide) on a 4x4 canvas: fitted to width 4 -> height 2, centred (top 1 / bottom 1), white elsewhere
        let img = StillImage(pixels: [255, 0, 0, 0, 0, 255], height: 1, width: 2)
        let c = SkyReelsR2V.referenceCanvas(img, width: 4, height: 4)
        XCTAssertEqual(c.shape, [3, 1, 4, 4])
        let a = c.asArray(Float.self)
        func px(_ ch: Int, _ y: Int, _ x: Int) -> Float { a[(ch * 4 + y) * 4 + x] }
        XCTAssertEqual(px(0, 0, 0), 1); XCTAssertEqual(px(1, 3, 3), 1); XCTAssertEqual(px(2, 0, 2), 1)       // white padding rows
        XCTAssertEqual(px(0, 1, 0), 1, accuracy: 1e-5); XCTAssertEqual(px(1, 1, 0), -1, accuracy: 1e-5)        // left edge of the fitted image is red
        XCTAssertEqual(px(2, 2, 3), 1, accuracy: 1e-5)                                                         // right edge is blue
    }
}

/// Real-weight parity with the official code.
final class SkyReelsParityTests: WanTestCase {
    /// Same bounds as the Wan A14B experts (`WanA14BParityTests`): the same 40-block 5120-wide network, the same fp32 comparison.
    static let outBound: Float = 1.5e-5
    static let midBound: Float = 3.2e-5
    /// The forwards of step 0 see identical inputs (no chain yet): the output bound, 2.4e-5 where the zeroed-slot forward is involved (its measured
    /// sensitivity is 1.57e-5, `testDenoiserMatchesOfficialModel`: bound 1.5 x).
    static let firstStepBound: Float = 2.4e-5

    func testSizeTableMatchesOfficial() throws {
        let u = SkyReelsGoldens.url("sizes", "sizes.json")
        try WanTestPaths.require(u, "golden sizes.json")
        let rows = try JSONSerialization.jsonObject(with: Data(contentsOf: u)) as! [[String: Any]]
        XCTAssertEqual(rows.count, 30)
        for r in rows {
            let w = r["w"] as! Int, h = r["h"] as! Int, res = r["resolution"] as! String
            let got = SkyReelsR2V.tierSize(imageWidth: w, imageHeight: h, tier: res)!
            XCTAssertEqual(got.height, r["height"] as! Int, "\(w)x\(h) \(res) height")
            XCTAssertEqual(got.width, r["width"] as! Int, "\(w)x\(h) \(res) width")
        }
    }

    func testReferenceCanvasMatchesOfficialLetterbox() throws {
        for i in 0..<4 {
            let src = try SkyReelsTestPaths.golden("sizes", "img\(i)"), want = try SkyReelsTestPaths.golden("sizes", "canvas\(i)")
            let img = StillImage(pixels: src.asType(.uint8).asArray(UInt8.self), height: src.dim(0), width: src.dim(1))
            let c = SkyReelsR2V.referenceCanvas(img, width: 128, height: 96)                       // (3, 1, 96, 128) in [-1, 1]
            let u8 = clip(round((c + 1) * 127.5), min: 0, max: 255).reshaped(3, 96, 128).transposed(1, 2, 0).asType(.int32)
            let d = abs(u8 - want.asType(.int32))
            let worst = d.max().item(Int32.self), bad = (d .> 1).sum().item(Int32.self)
            print("[parity] canvas \(i): max |diff| \(worst) of 255, pixels off by more than 1: \(bad)")
            XCTAssertLessThanOrEqual(worst, 1, "canvas \(i) against Pillow LANCZOS + ImageOps.expand")
        }
    }

    func testReferenceLatentsMatchOfficialPrepareLatents() throws {
        let vae = try WanVAE(url: try SkyReelsTestPaths.vaeURL(), kind: .v21, dtype: .float32)
        var imgs: [StillImage] = []
        for i in 0..<4 {
            let src = try SkyReelsTestPaths.golden("refs", "src\(i)")
            imgs.append(StillImage(pixels: src.asType(.uint8).asArray(UInt8.self), height: src.dim(0), width: src.dim(1)))
        }
        for n in [1, 2, 4] {
            let got = SkyReelsR2V.referenceLatents(Array(imgs.prefix(n)), width: 128, height: 96, vae: vae)
            XCTAssertEqual(got.shape, [16, 4, 12, 16])
            parity("ref latents n=\(n)", got, try SkyReelsTestPaths.golden("refs", "ref\(n)_mean"), rel: 5e-6)
            if n < 4 { XCTAssertEqual(abs(got[0..., n...]).max().item(Float.self), 0, "unused slots are zero latents") }
        }
    }

    func testSchedulerMatchesDiffusersUniPCFlow() throws {
        for (name, steps) in [("s8_shift5", 8), ("s4_shift5", 4), ("s2_shift5", 2), ("s30_shift5", 30)] {
            let sch = FlowUniPC(steps: steps, shift: 5)
            XCTAssertEqual(sch.timesteps, try SkyReelsTestPaths.golden("unipc", "\(name)_timesteps").asArray(Int64.self).map(Int.init), "\(name) timesteps")
            let sg = try SkyReelsTestPaths.golden("unipc", "\(name)_sigmas").asArray(Float.self)
            XCTAssertEqual(zip(sch.sigmas, sg).map { abs($0 - $1) }.max() ?? 0, 0, accuracy: 1e-6, "\(name) sigmas")
            var x = try SkyReelsTestPaths.golden("unipc", "\(name)_x0")
            let mo = try SkyReelsTestPaths.golden("unipc", "\(name)_model_outputs"), want = try SkyReelsTestPaths.golden("unipc", "\(name)_samples")
            var worst: Float = 0
            for i in 0..<steps { x = sch.step(modelOutput: mo[i...i], sample: x); worst = max(worst, relL2(x, want[i...i])) }
            print(String(format: "[parity] diffusers unipc %@: worst per-step relL2 %.3e", name as NSString, worst))
            XCTAssertLessThan(worst, 2e-6, name)
        }
    }

    func segs(_ frames: Int, _ h: Int, _ w: Int, t: Float = 800) -> [WanTimeSegment] {
        [WanTimeSegment(tokenStart: 0, tokenEnd: frames * (h / 2) * (w / 2), t: t)]
    }

    /// The whole denoiser on [video latents | 4 reference frames] (frame axis), four reference slots, one reference + zero slots, all-zero slots (the
    /// unconditional input): output (all T + 4 frames) and the residual stream after blocks 0, 20, 39.
    func testDenoiserMatchesOfficialModel() throws {
        let dit = try SkyReelsTestPaths.dit()
        for mode in ["ref4", "ref1", "zeros"] { try check(dit, "dit_twin", mode) }
    }

    func testDenoiserOnALargerGrid() throws {
        try check(try SkyReelsTestPaths.dit(), "dit_twin_grid4x16x24", "ref4")
    }

    func check(_ dit: WanDiT, _ case_: String, _ mode: String, out outBound: Float = outBound, mid midBound: Float = midBound) throws {
        let latent = try SkyReelsTestPaths.golden(case_, "latent"), refs = try SkyReelsTestPaths.golden(case_, "refs"), ctx = try SkyReelsTestPaths.golden(case_, "context")
        let slots: MLXArray
        switch mode {
        case "ref4": slots = refs
        case "ref1": slots = concatenated([refs[0..., 0..<1], MLXArray.zeros([16, 3, refs.dim(2), refs.dim(3)])], axis: 1)
        default: slots = MLXArray.zeros(refs.shape)
        }
        let x = concatenated([latent, slots], axis: 1)
        // the official fp32 forward's own conditioning at this input: its output moves by `response` when the latent is perturbed by 1e-6 (relative);
        // two independent fp32 evaluations of the same network sit about that far apart (measured 0.95 .. 1.1 x), so the bound is 1.5 x that, never below `outBound`
        var outBound = outBound
        if SkyReelsGoldens.exists(case_, "\(mode)_f32b_out") {
            let response = relL2(try SkyReelsTestPaths.golden(case_, "\(mode)_f32b_out"), try SkyReelsTestPaths.golden(case_, "\(mode)_f32_out"))
            outBound = max(outBound, 1.5 * response)
            print(String(format: "[sensitivity] %@ %@: official response to a 1e-6 perturbation %.3e -> output bound %.3e", case_ as NSString, mode as NSString, response, outBound))
        }
        var taps: [Int: MLXArray] = [:]
        let out = dit.forward(latent: x, segments: segs(x.dim(1), x.dim(2), x.dim(3)), context: ctx, observe: { i, h in if [0, 20, 39].contains(i) { taps[i] = h } })
        for i in [0, 20, 39] { parity("\(case_) \(mode) block\(i)", taps[i]!, try SkyReelsTestPaths.golden(case_, "\(mode)_f32_block\(i)"), rel: midBound) }
        parity("\(case_) \(mode) output", out, try SkyReelsTestPaths.golden(case_, "\(mode)_f32_out"), rel: outBound)
    }

    /// Evidence for the bound (as `WanA14BParityTests.evidence`): the same blocks in float64 on the CPU give the exact result of the twin weights; the official
    /// fp32 residual and the Swift fp32 residual are each measured against it at blocks 0, 20, 39 and at the output.
    func testFloat64EvidenceFourReferences() throws {
        let case_ = "dit_twin", mode = "ref4"
        let dir = try WanTestPaths.require(SkyReelsTestPaths.converted.appendingPathComponent("transformer", isDirectory: true), "converted SkyReels transformer")
        let w = try LTXWeights.load(files: try WanTestPaths.shards(dir))
        let config = WanDiTConfig.t2vA14B
        let dit32 = try WanDiT(weights: w, config: config, dtype: .float32)
        let x = concatenated([try SkyReelsTestPaths.golden(case_, "latent"), try SkyReelsTestPaths.golden(case_, "refs")], axis: 1)
        let ctx = try SkyReelsTestPaths.golden(case_, "context")
        let sg = segs(x.dim(1), x.dim(2), x.dim(3))
        let (tok, grid) = dit32.embedPatches(x)
        let (inp32, es) = dit32.prepare(grid: grid, segments: sg, context: ctx)
        let tapIdx = [0, 20, 39]
        var taps32: [Int: MLXArray] = [:], taps64: [Int: MLXArray] = [:]
        let out32 = dit32.forward(latent: x, segments: sg, context: ctx, observe: { i, h in if tapIdx.contains(i) { taps32[i] = h } })
        var h32 = tok
        Device.withDefaultDevice(.cpu) {
            var h = tok.asType(.float64)
            let inp = WanBlockInputs(segments: sg, e0: inp32.e0.map { $0.asType(.float64) }, context: inp32.context.asType(.float64), cos: inp32.cos, sin: inp32.sin)
            for i in 0..<config.layers {
                h = try! WanBlock(w.sub("blocks.\(i)."), config: config, dtype: .float64)(h, inp)
                eval(h)
                if tapIdx.contains(i) { taps64[i] = h.asType(.float32); eval(taps64[i]!) }
            }
            h32 = h.asType(.float32); eval(h32)
        }
        let out64 = dit32.finish(h32, segments: sg, e: es, grid: grid)
        for i in tapIdx {
            let off = try SkyReelsTestPaths.golden(case_, "\(mode)_f32_block\(i)")
            print(String(format: "[evidence] %@ block%d official fp32 vs exact %.3e | swift fp32 vs exact %.3e | swift vs official %.3e", mode as NSString, i, relL2(off, taps64[i]!), relL2(taps32[i]!, taps64[i]!), relL2(taps32[i]!, off)))
        }
        let off = try SkyReelsTestPaths.golden(case_, "\(mode)_f32_out")
        let sw = relL2(out32, out64)
        print(String(format: "[evidence] %@ output official fp32 vs exact %.3e | swift fp32 vs exact %.3e | swift vs official %.3e", mode as NSString, relL2(off, out64), sw, relL2(out32, off)))
        XCTAssertLessThan(sw, Self.outBound, "the Swift fp32 forward is within the output bound of the exact result")
    }

    /// Mutation witness of the reference path: the same forward with the reference frames put in front of the video frames (RoPE frame index
    /// shifted), in reverse slot order, and dropped (zeros): each must break the parity this suite demands by orders of magnitude.
    func testReferencePathMutationsBreakParity() throws {
        let dit = try SkyReelsTestPaths.dit()
        let case_ = "dit_twin"
        let latent = try SkyReelsTestPaths.golden(case_, "latent"), refs = try SkyReelsTestPaths.golden(case_, "refs"), ctx = try SkyReelsTestPaths.golden(case_, "context")
        let want = try SkyReelsTestPaths.golden(case_, "ref4_f32_out")
        let f = latent.dim(1)
        func run(_ x: MLXArray) -> MLXArray { dit.forward(latent: x, segments: segs(x.dim(1), x.dim(2), x.dim(3)), context: ctx) }
        let good = relL2(run(concatenated([latent, refs], axis: 1)), want)
        XCTAssertLessThan(good, Self.outBound)
        let frontOut = run(concatenated([refs, latent], axis: 1))
        let front = relL2(concatenated([frontOut[0..., 4...], frontOut[0..., 0..<4]], axis: 1), want)
        let reversed = relL2(run(concatenated([latent, concatenated((0..<4).reversed().map { refs[0..., $0...$0] }, axis: 1)], axis: 1)), want)
        let dropped = relL2(run(concatenated([latent, MLXArray.zeros(refs.shape)], axis: 1)), want)
        let noRefFrames = relL2(run(latent), want[0..., 0..<f])      // no reference frames at all (T frames in, T frames out) against the first T frames
        print(String(format: "[witness] good %.2e | refs in front %.2e | slot order reversed %.2e | refs dropped %.2e | no ref frames %.2e (bound %.1e)", good, front, reversed, dropped, noRefFrames, Self.outBound))
        for (name, v) in [("front", front), ("reversed", reversed), ("dropped", dropped), ("none", noRefFrames)] {
            XCTAssertGreaterThan(v, 100 * Self.outBound, "mutation '\(name)' must break the parity")
        }
    }

    /// End to end against the official `WanSkyReelsA2WanT2VPipeline.__call__` (run as written on CPU): 128 x 96, 9 frames, 4 UniPC steps, three reference
    /// images, guidance 1 (the script default: one forward per step), recorded noise and umT5 output, twin weights, fp32, VAE decode of the diffusers VAE.
    /// Chained bound as the Wan end-to-end tests: 2.5e-4 + 1.5 k x the official code's own response to a 1e-6 noise perturbation (`_pert`).
    func testEndToEndDefaultsAgainstOfficialPipeline() throws { try endToEnd("e2e_128x96_9f_4s_3r", steps: 4, guide: 1, guideImage: 1, refs: 3) }

    /// The dual-guidance branch of the pipeline (text scale 5, image scale 3: three forwards per step, the third with zeroed reference slots), 2 steps, 2 refs.
    func testEndToEndDualGuidanceAgainstOfficialPipeline() throws { try endToEnd("e2e_128x96_9f_2s_2r_g5_3", steps: 2, guide: 5, guideImage: 3, refs: 2) }

    func endToEnd(_ case_: String, steps: Int, guide: Float, guideImage: Float, refs nRefs: Int) throws {
        let pertCase = case_ + "_pert"
        let dit = try SkyReelsTestPaths.dit()
        let cond = try WanTestSupport.golden("t5_twin", "fox_out_f32")
        let noise = try SkyReelsTestPaths.golden(case_, "noise")
        let refsLat = try SkyReelsTestPaths.golden(case_, "ref_latents")
        let wantSteps = try SkyReelsTestPaths.golden(case_, "steps")[0..., 0], wantPreds = try SkyReelsTestPaths.golden(case_, "preds")[0..., 0..., 0..<noise.dim(1)]
        let pSteps = try SkyReelsTestPaths.golden(pertCase, "steps")[0..., 0], pPreds = try SkyReelsTestPaths.golden(pertCase, "preds")[0..., 0..., 0..<noise.dim(1)]
        // reference latents from the three canvases the official code saw
        let vae = try WanVAE(url: try SkyReelsTestPaths.vaeURL(), kind: .v21, dtype: .float32)
        var canvases: [MLXArray] = []
        for i in 0..<nRefs {
            let c = try SkyReelsTestPaths.golden(case_, "canvas\(i)")     // (96, 128, 3) uint8 after the official letterbox
            canvases.append(((c.asType(.float32) / 255 - 0.5) / 0.5).transposed(2, 0, 1).reshaped(3, 1, 96, 128))
        }
        var frames = canvases.map { vae.encode($0).asType(.float32) }
        while frames.count < 4 { frames.append(MLXArray.zeros([16, 1, 12, 16])) }
        let gotRefs = concatenated(frames, axis: 1)
        parity("e2e reference latents", gotRefs, refsLat, rel: 5e-6)
        eval(gotRefs)
        func rel(_ a: MLXArray, _ b: MLXArray) -> Float { (sqrt(((a - b) * (a - b)).sum()) / sqrt((a * a).sum())).item(Float.self) }
        var k: Float = 1
        func allowed(_ a: MLXArray, _ p: MLXArray) -> Float { 2.5e-4 + 1.5 * k * rel(a, p) }
        var calls = 0
        // the golden's negative context is `zeros_like(ctx)` (512 rows): it goes through the same `embedContext` path (n = 512 rows, no padding)
        let negCtx = try SkyReelsTestPaths.golden(case_, "context_neg")
        let latent = try WanSampling.r2v(
            dit: dit, cond: cond, uncond: guide > 1 ? negCtx : nil, noise: noise, refs: gotRefs, steps: steps, shift: 5, guide: guide, guideImage: guideImage,
            onStep: { i, x in
                if i == 0 {
                    k = rel(x, wantSteps[0]) / rel(pSteps[0], wantSteps[0])
                    print(String(format: "[chain] %@ step 0: swift %.3e, perturbation response %.3e, k = %.2f", case_ as NSString, rel(x, wantSteps[0]), rel(pSteps[0], wantSteps[0]), k))
                    XCTAssertLessThan(k, 6, "initial discrepancy against the official perturbation response")
                }
                parity("\(case_) step \(i) latent", x, wantSteps[i], rel: allowed(wantSteps[i], pSteps[i]))
            },
            onForward: { p in
                parity("\(case_) forward \(calls)", p, wantPreds[calls], rel: calls < (guide > 1 ? 3 : 1) ? Self.firstStepBound : allowed(wantPreds[calls], pPreds[calls])); calls += 1
            })
        XCTAssertEqual(calls, steps * (guide > 1 ? 3 : 1))
        let dec = try WanVAE(url: try SkyReelsTestPaths.vaeURL(), kind: .v21, dtype: .float32)
        let v = clip(dec.decode(latent) / 2 + 0.5, min: 0, max: 1).transposed(1, 0, 2, 3)      // (F, 3, H, W) in [0, 1] as `postprocess_video(output_type="pt")`
        let want = try SkyReelsTestPaths.golden(case_, "video")
        parity("\(case_) video", v, want, rel: allowed(want, try SkyReelsTestPaths.golden(pertCase, "video")))
    }
}
