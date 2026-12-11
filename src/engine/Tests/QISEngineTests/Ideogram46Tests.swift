import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Ideogram 4.6 engine family: CPU-only checks with tiny synthetic configs (no real weights, no GPU).
/// Numerics against the PyTorch reference are NOT covered here (they need the goldens: `Ideogram46ParityTests`).
final class Ideogram46Tests: XCTestCase {
    private var tempDir: URL!

    override func invokeTest() {
        Device.withDefaultDevice(.cpu) { super.invokeTest() }
    }

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-ideo46-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
    }

    // MARK: - Config and constants

    func testConfigMatchesTheTransformerConfigJSON() {
        // transformer/config.json of ideogram-ai/Ideogram-4.6-dev @ 3293483f
        let c = Ideogram46Config.default
        XCTAssertEqual(c.embDim, 4608)
        XCTAssertEqual(c.numLayers, 34)
        XCTAssertEqual(c.numHeads, 18)
        XCTAssertEqual(c.headDim, 256, "attention_head_dim 256; norm_q / norm_k are [256] in the header")
        XCTAssertEqual(c.intermediateSize, 12288)
        XCTAssertEqual(c.adalnDim, 512)
        XCTAssertEqual(c.inChannels, 128)
        XCTAssertEqual(c.refInChannels, 512)
        XCTAssertEqual(c.llmFeaturesDim, 53248)
        XCTAssertEqual(c.ropeTheta, 5_000_000)
        XCTAssertEqual(c.mropeSection, [24, 20, 20])
        XCTAssertEqual(c.normEps, 1e-5)
        XCTAssertEqual(Ideogram46Constants.activationLayers, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35])
        XCTAssertEqual(Ideogram46Constants.activationLayers.count * 4096, c.llmFeaturesDim)
        XCTAssertEqual(Ideogram46Constants.outputImageIndicator, 2)
        XCTAssertEqual(Ideogram46Constants.llmTokenIndicator, 3)
        XCTAssertEqual(Ideogram46Constants.inputImageLatentIndicator, 5)
        XCTAssertEqual(Ideogram46Constants.imagePositionOffset, 65536)
    }

    func testTextEncoderConfigIsTheLanguageTowerOnly() {
        let c = Qwen3TextConfig.ideogram46
        XCTAssertEqual([c.hiddenSize, c.numHiddenLayers, c.numAttentionHeads, c.numKeyValueHeads, c.headDim, c.intermediateSize, c.vocabSize],
                       [4096, 36, 32, 8, 128, 12288, 151_936])
        XCTAssertEqual(c.ropeTheta, 5_000_000)
        XCTAssertEqual(c.mropeSection, [24, 20, 20])
        XCTAssertFalse(c.loadVisionTower, "plan I-D3: the vision tower is not loaded")
        XCTAssertNil(c.visionConfig)
        XCTAssertFalse(c.loadFinalNorm)
        XCTAssertFalse(c.ropeOutputFloat32)
        XCTAssertTrue(c.roundNormBeforeWeight)
        // The upstream header keys: `language_model.*` (prefix detected) and `visual.*` (never needed).
        XCTAssertTrue(Qwen3TextEncoder.isNeededKey("language_model.layers.35.mlp.up_proj.weight", prefix: "language_model.", config: c))
        XCTAssertTrue(Qwen3TextEncoder.isNeededKey("language_model.embed_tokens.weight", prefix: "language_model.", config: c))
        XCTAssertFalse(Qwen3TextEncoder.isNeededKey("language_model.norm.weight", prefix: "language_model.", config: c))
        XCTAssertFalse(Qwen3TextEncoder.isNeededKey("visual.blocks.0.attn.qkv.weight", prefix: "language_model.", config: c))
        XCTAssertFalse(Qwen3TextEncoder.isNeededKey("visual.pos_embed.weight", prefix: "language_model.", config: c))
    }

    func testChatTemplateAndAssistantPrefixRule() {
        // ref: pipeline_ideogram4_6.py:504-507; the assistant prefix is dropped when the prompt has reference images (:627)
        XCTAssertEqual(
            Ideogram46PromptEncoder.chatText(prompt: "a red mug", addGenerationPrompt: true),
            "<|im_start|>user\na red mug<|im_end|>\n<|im_start|>assistant\n"
        )
        XCTAssertEqual(
            Ideogram46PromptEncoder.chatText(prompt: "make it blue", addGenerationPrompt: false),
            "<|im_start|>user\nmake it blue<|im_end|>\n"
        )
    }

    // MARK: - Scheduler

    private func assertClose(_ got: [Float], _ want: [Float], _ label: String, tol: Float = 3e-6, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(got.count, want.count, label, file: file, line: line)
        for (i, (g, w)) in zip(got, want).enumerated() {
            XCTAssertEqual(g, w, accuracy: tol * abs(w), "\(label)[\(i)]", file: file, line: line)
        }
    }

    func testPresetIsTheOnlyOneAndCarriesTheReferenceConstants() throws {
        // ref: sampler_configs.py:7-12
        let p = try Ideogram46SamplerPreset.named(nil)
        XCTAssertEqual(p, .v46Turbo12)
        XCTAssertEqual([p.mu, p.std, p.alpha], [1.25, 2.25, 0.25])
        XCTAssertEqual(p.numSteps, 12)
        XCTAssertEqual(p.name, "V4_6_TURBO_12")
        XCTAssertEqual(try Ideogram46SamplerPreset.named(" v4_6_turbo_12 "), .v46Turbo12)
        for old in ["V4_TURBO_12", "V4_DEFAULT_20", "V4_QUALITY_48", "nope"] {
            XCTAssertThrowsError(try Ideogram46SamplerPreset.named(old), old) {
                XCTAssertTrue("\($0)".contains("V4_6_TURBO_12"), "\($0)")
            }
        }
    }

    func testStepIntervalsAreTorchLinspaceFloat32() throws {
        // Expected from Python stdlib float32 emulation of `torch.linspace(0, 1, 13, dtype=float32)` (start + step * i, end - step * (n - i - 1)).
        let want: [Float] = [
            0.0, 0.0833333358168602, 0.1666666716337204, 0.25, 0.3333333432674408, 0.4166666865348816, 0.5,
            0.5833333134651184, 0.6666666269302368, 0.75, 0.8333333134651184, 0.9166666865348816, 1.0,
        ]
        XCTAssertEqual(try Ideogram46Scheduler.makeStepIntervals(numSteps: 12), want)
        XCTAssertThrowsError(try Ideogram46Scheduler.makeStepIntervals(numSteps: 0))
    }

    func testTimestepsMatchTheReferenceFormula() throws {
        // Expected values: Python stdlib (math + statistics.NormalDist.inv_cdf as ndtri), the formulas of scheduler.py:
        //   mean = mu + alpha * log(h * w / 512^2); t = clamp(1 - sigmoid(mean + std * ndtri(w)), t_min, t_max) with
        //   t_min = 1 / (1 + exp(0.5 * 18)), t_max = 1 / (1 + exp(0.5 * -15)); t = schedule(interval[i + 1]), s = schedule(interval[i]).
        let cases: [(h: Int, w: Int, t: [Float], s: [Float])] = [
            (512, 512,
             [0.865499258, 0.716404974, 0.566504061, 0.430242062, 0.315066874, 0.222700134, 0.15142554, 0.0980451703, 0.0591002218, 0.0314714126, 0.012595539, 0.00012339458],
             [0.999447227, 0.865499258, 0.716404974, 0.566504061, 0.430242062, 0.315066874, 0.222700134, 0.15142554, 0.0980451703, 0.0591002218, 0.0314714126, 0.012595539]),
            (1024, 1024,
             [0.819825113, 0.641096115, 0.480267346, 0.348091871, 0.245434895, 0.168461055, 0.112043321, 0.0713781491, 0.042526301, 0.0224606879, 0.00893936958, 0.00012339458],
             [0.999447227, 0.819825113, 0.641096115, 0.480267346, 0.348091871, 0.245434895, 0.168461055, 0.112043321, 0.0713781491, 0.042526301, 0.0224606879, 0.00893936958]),
            (1024, 2048,
             [0.79279834, 0.600329459, 0.437267691, 0.30987066, 0.21477209, 0.145559698, 0.0959268659, 0.0607111007, 0.0360038206, 0.0189548489, 0.0075277905, 0.00012339458],
             [0.999447227, 0.79279834, 0.600329459, 0.437267691, 0.30987066, 0.21477209, 0.145559698, 0.0959268659, 0.0607111007, 0.0360038206, 0.0189548489, 0.0075277905]),
        ]
        let p = Ideogram46SamplerPreset.v46Turbo12
        for c in cases {
            let (t, s) = try Ideogram46Scheduler.makeTimesteps(numSteps: p.numSteps, height: c.h, width: c.w, mu: p.mu, std: p.std, alpha: p.alpha)
            assertClose(t, c.t, "t \(c.h)x\(c.w)")
            assertClose(s, c.s, "s \(c.h)x\(c.w)")
        }
        // alpha is 0.25, not the 0.5 of Ideogram 4: at 1024 x 1024 the mean is 1.25 + 0.25 * log 4 = 1.5966.
        let sched = Ideogram46Scheduler.schedule(height: 1024, width: 1024, mu: 1.25, std: 2.25, alpha: 0.25)
        XCTAssertEqual(sched.mean, 1.25 + 0.25 * Foundation.log(4.0), accuracy: 1e-12)
        XCTAssertEqual(sched.std, 2.25)
    }

    // MARK: - Size rules and the reference budget

    func testSnapReferenceSize() {
        func snap(_ w: Int, _ h: Int) -> [Int] {
            let s = Ideogram46Sizes.snapReferenceSize(width: w, height: h)
            return [s.width, s.height]
        }
        XCTAssertEqual(snap(1024, 1024), [1024, 1024])
        XCTAssertEqual(snap(1000, 700), [992, 672], "sides snap DOWN to multiples of 32")
        XCTAssertEqual(snap(10, 10), [32, 32], "at least one token")
        // above 4096 x 4096 pixels: scaled by sqrt(max / pixels) first (8192^2 -> 0.5 -> 4096)
        XCTAssertEqual(snap(8192, 8192), [4096, 4096])
        XCTAssertEqual(snap(8192, 4096), [5792, 2880], "scale sqrt(1/2): 5792.6 -> 5792, 2896.3 -> 2896 -> 2880")
    }

    func testOutputSizeRules() throws {
        func check(_ w: Int, _ h: Int) throws { try Ideogram46Sizes.checkImageSize("the output image", width: w, height: h) }
        XCTAssertNoThrow(try check(1024, 1024))
        XCTAssertNoThrow(try check(256, 256))
        XCTAssertNoThrow(try check(1536, 256), "6:1 is allowed")
        XCTAssertNoThrow(try check(8192, 2048), "8192 x 2048 = 4096^2 pixels, 4:1")
        XCTAssertThrowsError(try check(1568, 256), "more than 6:1")
        XCTAssertThrowsError(try check(8192, 1024), "8:1")
        XCTAssertThrowsError(try check(255, 512), "side below 256")
        XCTAssertThrowsError(try check(8208, 1024), "side above 8192")
        XCTAssertThrowsError(try check(4112, 4112), "more than 4096^2 pixels")
        XCTAssertThrowsError(try Ideogram46Sizes.checkSizes(references: [], width: 1000, height: 1024)) {
            XCTAssertEqual($0 as? Ideogram46Error, .notMultiple(width: 1000, height: 1024, step: 16))
        }
        XCTAssertThrowsError(try Ideogram46Sizes.checkSizes(references: [], width: nil, height: nil)) {
            XCTAssertTrue("\($0)".contains("height and width are required"), "\($0)")
        }
        XCTAssertThrowsError(try Ideogram46Sizes.checkSizes(references: [], width: 1024, height: nil)) {
            XCTAssertTrue("\($0)".contains("pass both height and width"), "\($0)")
        }
        // No size given and references present: the first reference's size snapped to the 32-pixel grid.
        let out = try Ideogram46Sizes.checkSizes(references: [(width: 1000, height: 700)], width: nil, height: nil)
        XCTAssertEqual([out.width, out.height], [992, 672])
    }

    func testReferenceTokenBudgetIs20480AndErrorsClearly() throws {
        func tokens(_ sizes: [(Int, Int)]) throws -> Int {
            try Ideogram46Sizes.checkReferenceSizes(sizes.map { (width: $0.0, height: $0.1) }).tokens
        }
        // one reference token = 32 x 32 pixels: 1024^2 -> 1024 tokens, 2048^2 -> 4096 tokens
        XCTAssertEqual(try tokens([(1024, 1024)]), 1024)
        XCTAssertEqual(try tokens([(2048, 2048)]), 4096)
        XCTAssertEqual(try tokens(Array(repeating: (2048, 2048), count: 5)), 20480, "five 2048^2 references fill the budget exactly")
        XCTAssertEqual(try tokens(Array(repeating: (1024, 1024), count: 20)), 20480)
        XCTAssertThrowsError(try tokens(Array(repeating: (2048, 2048), count: 6))) { error in
            XCTAssertEqual(error as? Ideogram46Error, .referenceBudget(count: 6, tokens: 24576, sizes: Array(repeating: [2048, 2048], count: 6), max: 20480))
            let message = "\(error)"
            XCTAssertTrue(message.contains("6 reference image(s) need 24576 tokens"), message)
            XCTAssertTrue(message.contains("exceeding max_reference_tokens=20480"), message)
        }
        XCTAssertThrowsError(try tokens(Array(repeating: (1024, 1024), count: 21)), "21 x 1024 tokens = 21504")
        // a reference too thin to be an image at all (snapped 32 x 4096 -> ratio 128:1, side < 256)
        XCTAssertThrowsError(try tokens([(32, 4096)])) { XCTAssertTrue("\($0)".contains("reference image 0"), "\($0)") }
        // the budget is also part of the whole-request check
        XCTAssertThrowsError(try Ideogram46Sizes.checkSizes(
            references: Array(repeating: (width: 2048, height: 2048), count: 6), width: 1024, height: 1024
        ))
    }

    // MARK: - Layout: mRoPE positions, indicators, segments (hand-computed from pipeline_ideogram4_6.py)

    func testReferencePositionsForTwoReferencesByHand() {
        // numText 3; reference 1 grid 2 x 3, reference 2 grid 1 x 2.
        // _reference_position_ids: ref 1: offset = 0 + 1 = 1 -> (t, h, w) = (1, 1 + h, 1 + w), h in 0..<2, w in 0..<3; next_start = 1 + max(2, 3) = 4
        //                          ref 2: offset = 4 + 1 = 5 -> (5, 5, 5), (5, 5, 6); min over all = 1; shift = start_position - 1 = 3 - 1 = 2.
        let got = Ideogram46Layout.referencePositionIds(grids: [(h: 2, w: 3), (h: 1, w: 2)], startPosition: 3)
        let want: [[Int32]] = [
            [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5],  // reference 1
            [7, 7, 7], [7, 7, 8],  // reference 2: starts one position past block 1's extent (max(2, 3)) plus the vision_start slot
        ]
        XCTAssertEqual(got, want.flatMap { $0 })
        XCTAssertEqual(Ideogram46Layout.referencePositionIds(grids: [], startPosition: 3), [])
    }

    func testPackedSequenceLayoutForAnEditPrompt() {
        let layout = Ideogram46Layout.make(numText: 3, referenceGrids: [(h: 2, w: 3), (h: 1, w: 2)], outputGridH: 2, outputGridW: 2)
        XCTAssertEqual([layout.numText, layout.numRef, layout.numImage, layout.seqLen], [3, 8, 4, 15])
        XCTAssertEqual([layout.refStart, layout.imageStart], [3, 11])
        // indicators: text 3, reference latent 5, output image 2 (constants.py:3-5)
        XCTAssertEqual(layout.indicator, [3, 3, 3] + Array(repeating: 5, count: 8) + [2, 2, 2, 2])
        XCTAssertEqual(layout.segmentIds, Array(repeating: 1, count: 15))
        func row(_ i: Int) -> [Int32] { Array(layout.positionIds[(i * 3) ..< (i * 3 + 3)]) }
        // text: (i, i, i)
        XCTAssertEqual([row(0), row(1), row(2)], [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        // references as in the by-hand test above
        XCTAssertEqual(row(3), [3, 3, 3])
        XCTAssertEqual(row(8), [3, 4, 5])
        XCTAssertEqual(row(9), [7, 7, 7])
        XCTAssertEqual(row(10), [7, 7, 8])
        // output image: (0, h, w) + 65536 on every axis (pipeline:659-662)
        XCTAssertEqual([row(11), row(12), row(13), row(14)], [
            [65536, 65536, 65536], [65536, 65536, 65537], [65536, 65537, 65536], [65536, 65537, 65537],
        ])
    }

    func testTextToImageLayoutHasNoReferenceSlots() {
        let layout = Ideogram46Layout.make(numText: 5, referenceGrids: [], outputGridH: 2, outputGridW: 3)
        XCTAssertEqual(layout.numRef, 0)
        XCTAssertEqual(layout.indicator, Array(repeating: 3, count: 5) + Array(repeating: 2, count: 6))
        XCTAssertEqual(layout.seqLen, 11)
        XCTAssertEqual(Array(layout.positionIds[(5 * 3) ..< (6 * 3)]), [65536, 65536, 65536])
    }

    func testMRoPEPicksTheAxisPerFrequencyIndexLikeTheReference() throws {
        // modeling_ideogram4_6.py:68-107: freqs over (t, h, w); interleaved: index i takes h if i % 3 == 1 and i < 3 * section[1],
        // w if i % 3 == 2 and i < 3 * section[2], else t; emb = cat(freqs, freqs).
        let headDim = 64
        let sections = [12, 10, 10]  // sums to headDim / 2 = 32
        let rope = IdeogramMRoPE(headDim: headDim, base: 5_000_000, mropeSection: sections)
        let pos: [Int32] = [3, 11, 17,  0, 0, 0,  2, 5, 7]
        let (cosA, sinA) = rope(MLXArray(pos).reshaped(1, 3, 3))
        eval(cosA, sinA)
        XCTAssertEqual(cosA.shape, [1, 3, headDim])
        let cosV = cosA.asArray(Float.self), sinV = sinA.asArray(Float.self)
        let half = headDim / 2
        for token in 0 ..< 3 {
            for i in 0 ..< half {
                let axis: Int
                if i % 3 == 1 && i < 3 * sections[1] { axis = 1 } else if i % 3 == 2 && i < 3 * sections[2] { axis = 2 } else { axis = 0 }
                let invFreq = 1.0 / Foundation.pow(5_000_000.0, Double(2 * i) / Double(headDim))
                let angle = Double(pos[token * 3 + axis]) * invFreq
                for copy in 0 ..< 2 {
                    XCTAssertEqual(Double(cosV[token * headDim + copy * half + i]), Foundation.cos(angle), accuracy: 2e-5, "cos token \(token) i \(i)")
                    XCTAssertEqual(Double(sinV[token * headDim + copy * half + i]), Foundation.sin(angle), accuracy: 2e-5, "sin token \(token) i \(i)")
                }
            }
        }
    }

    // MARK: - Reference tokens

    func testReferenceTokensAreNormalizedPerSlotAndGroupedFourByFour() throws {
        // latent (32, 8, 12) -> grid 2 x 3, 16 * 32 = 512-dim tokens, ordered (patch row, patch col, channel).
        let lh = 8, lw = 12
        var values = [Float](repeating: 0, count: 32 * lh * lw)
        for c in 0 ..< 32 { for y in 0 ..< lh { for x in 0 ..< lw { values[(c * lh + y) * lw + x] = Float(c * 1000 + y * 20 + x) * 0.01 } } }
        let (tokens, grid) = Ideogram46ReferenceImages.normalizeAndGroup(MLXArray(values, [32, lh, lw]))
        XCTAssertEqual(grid.h, 2)
        XCTAssertEqual(grid.w, 3)
        XCTAssertEqual(tokens.shape, [6, 512])
        XCTAssertEqual(tokens.dtype, .float32)
        let got = tokens.asArray(Float.self)
        let shift = IdeogramLatentNorm.shift, scale = IdeogramLatentNorm.scale
        for gi in 0 ..< 2 { for gj in 0 ..< 3 { for py in 0 ..< 4 { for px in 0 ..< 4 { for c in [0, 1, 17, 31] {
            let y = gi * 4 + py, x = gj * 4 + px
            // statistics slot of latent pixel (y, x): (y % 2, x % 2, channel) of the 2 x 2 x 32 packing
            let slot = (y % 2) * 64 + (x % 2) * 32 + c
            let expected = (values[(c * lh + y) * lw + x] - shift[slot]) / scale[slot]
            let idx = (gi * 3 + gj) * 512 + (py * 4 + px) * 32 + c
            XCTAssertEqual(got[idx], expected, accuracy: 1e-5, "token (\(gi),\(gj)) patch (\(py),\(px)) channel \(c)")
        } } } } }
    }

    func testBicubicResizeKeepsSizeAndIdentity() {
        let img = RGBImageU8(width: 8, height: 4, rgb: (0 ..< 8 * 4 * 3).map { UInt8($0 % 251) })
        XCTAssertEqual(Ideogram46ReferenceImages.resizeBicubic(img, width: 8, height: 4).rgb, img.rgb)
        let small = Ideogram46ReferenceImages.resizeBicubic(img, width: 4, height: 2)
        XCTAssertEqual([small.width, small.height, small.rgb.count], [4, 2, 4 * 2 * 3])
    }

    // MARK: - Snapback

    private func gradientImage(_ w: Int, _ h: Int) -> RGBImageU8 {
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h { for x in 0 ..< w {
            rgb[(y * w + x) * 3] = UInt8((x * 255) / max(w - 1, 1))
            rgb[(y * w + x) * 3 + 1] = UInt8((y * 255) / max(h - 1, 1))
            rgb[(y * w + x) * 3 + 2] = 90
        } }
        return RGBImageU8(width: w, height: h, rgb: rgb)
    }

    func testSnapbackOfAnUnchangedOutputIsTheReference() {
        let ref = gradientImage(48, 40)
        XCTAssertEqual(Ideogram46Snapback.apply(output: ref, reference: ref).rgb, ref.rgb)
        // a small uniform shift is below the change threshold 15: the reference comes back exactly
        let nearly = RGBImageU8(width: 48, height: 40, rgb: ref.rgb.map { UInt8(min(255, Int($0) + 6)) })
        XCTAssertEqual(Ideogram46Snapback.apply(output: nearly, reference: ref).rgb, ref.rgb)
    }

    func testSnapbackKeepsTheEditAndRestoresTheFarBackground() {
        let w = 200, h = 200
        let ref = gradientImage(w, h)
        var rgb = ref.rgb
        for y in 60 ..< 140 { for x in 60 ..< 140 {  // a big edited square (80 x 80, far above the blur radius)
            rgb[(y * w + x) * 3] = 255 - rgb[(y * w + x) * 3]
            rgb[(y * w + x) * 3 + 1] = 255 - rgb[(y * w + x) * 3 + 1]
            rgb[(y * w + x) * 3 + 2] = 250
        } }
        let output = RGBImageU8(width: w, height: h, rgb: rgb)
        // also drift the far background slightly, as a sampler does: it must be undone
        var drift = output.rgb
        for y in 0 ..< 20 { for x in 0 ..< w { for c in 0 ..< 3 { drift[(y * w + x) * 3 + c] = UInt8(min(255, Int(drift[(y * w + x) * 3 + c]) + 9)) } } }
        let result = Ideogram46Snapback.apply(output: RGBImageU8(width: w, height: h, rgb: drift), reference: ref)
        func px(_ img: RGBImageU8, _ x: Int, _ y: Int) -> [UInt8] { Array(img.rgb[((y * w + x) * 3) ..< ((y * w + x) * 3 + 3)]) }
        // far background (top-left, > feather 60 px from the square) is the reference again
        XCTAssertEqual(px(result, 5, 5), px(ref, 5, 5))
        // deep inside the edit the output survives (shade matching may move it a little)
        let inside = px(result, 100, 100), edited = px(output, 100, 100)
        for c in 0 ..< 3 { XCTAssertEqual(Int(inside[c]), Int(edited[c]), accuracy: 12, "channel \(c)") }
    }

    /// Against the reference's own `diff_snapback` (OpenCV 5.1, numpy): inputs and expected output are PNG fixtures regenerated by
    /// `tools/goldens/ideogram46_snapback_fixture.py`. The OpenCV calls are re-implemented by hand, so a small rounding difference is allowed.
    func testSnapbackAgainstTheOpenCVReferenceOutput() throws {
        let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/ideogram46-snapback", isDirectory: true)
        let ref = try readPNGImage(from: dir.appendingPathComponent("snapback_ref.png"))
        let out = try readPNGImage(from: dir.appendingPathComponent("snapback_out.png"))
        let expected = try readPNGImage(from: dir.appendingPathComponent("snapback_expected_cv2.png"))
        XCTAssertEqual([ref.width, ref.height], [288, 192])
        let got = Ideogram46Snapback.apply(output: RGBImageU8(width: out.width, height: out.height, rgb: out.rgb), reference: RGBImageU8(width: ref.width, height: ref.height, rgb: ref.rgb))
        XCTAssertEqual(got.rgb.count, expected.rgb.count)
        var maxDiff = 0, differing = 0
        for i in 0 ..< got.rgb.count {
            let d = abs(Int(got.rgb[i]) - Int(expected.rgb[i]))
            maxDiff = max(maxDiff, d)
            if d > 0 { differing += 1 }
        }
        print("[snapback vs cv2] max |diff| \(maxDiff), differing channel values \(differing) of \(got.rgb.count)")
        // the unchanged far corner must be the reference exactly, in both
        let w = ref.width
        for (x, y) in [(250, 170), (285, 190), (200, 150)] {
            for c in 0 ..< 3 { XCTAssertEqual(got.rgb[(y * w + x) * 3 + c], ref.rgb[(y * w + x) * 3 + c], "(\(x),\(y))") }
        }
        XCTAssertLessThanOrEqual(maxDiff, 2)
    }

    func testChamferDistanceTransformMatchesOpenCVMask5Constants() {
        // cv2.distanceTransform(DIST_L2, 5): a = 1 (side), b = 1.4 (diagonal), c = 2.1969 (knight move), one zero pixel at (4, 4).
        var core = [UInt8](repeating: 0, count: 9 * 9)
        core[4 * 9 + 4] = 1
        let d = Ideogram46Snapback.distanceTransformL2Mask5(zeroWhere: core, width: 9, height: 9)
        func at(_ dx: Int, _ dy: Int) -> Float { d[(4 + dy) * 9 + 4 + dx] }
        XCTAssertEqual(at(0, 0), 0)
        XCTAssertEqual(at(1, 0), 1.0, accuracy: 1e-6)
        XCTAssertEqual(at(1, 1), 1.4, accuracy: 1e-6)
        XCTAssertEqual(at(2, 1), 2.1969, accuracy: 1e-5)
        XCTAssertEqual(at(0, 2), 2.0, accuracy: 1e-6)
        XCTAssertEqual(at(2, 2), 2.8, accuracy: 1e-6)
        // no core pixel at all: nothing is near anything (a = 0 everywhere, the reference is returned)
        let none = Ideogram46Snapback.distanceTransformL2Mask5(zeroWhere: [UInt8](repeating: 0, count: 16), width: 4, height: 4)
        XCTAssertTrue(none.allSatisfy { $0 > 1e5 })
    }

    func testGaussianBlurAndLabRoundTrip() {
        let w = 40, h = 30
        let constant = [Float](repeating: 7, count: w * h)
        for v in Ideogram46Snapback.gaussianBlur(constant, width: w, height: h, sigma: 8) { XCTAssertEqual(v, 7, accuracy: 1e-4) }
        var impulse = [Float](repeating: 0, count: w * h)
        impulse[15 * w + 20] = 1
        let blurred = Ideogram46Snapback.gaussianBlur(impulse, width: w, height: h, sigma: 2)
        XCTAssertEqual(blurred.reduce(0, +), 1, accuracy: 1e-3)
        XCTAssertGreaterThan(blurred[15 * w + 20], blurred[15 * w + 23])
        // cv2 RGB2Lab on white / black / mid grey
        let lab = Ideogram46Snapback.toLab([255, 255, 255, 0, 0, 0, 128, 128, 128])
        XCTAssertEqual(lab[0], 100, accuracy: 0.05)
        XCTAssertEqual(lab[1], 0, accuracy: 0.2)
        XCTAssertEqual(lab[3], 0, accuracy: 0.05)
        XCTAssertEqual(lab[6], 53.585, accuracy: 0.1)
        let samples: [UInt8] = [255, 0, 0, 0, 255, 0, 0, 0, 255, 12, 200, 99, 250, 250, 20, 5, 5, 5]
        let back = Ideogram46Snapback.fromLab(Ideogram46Snapback.toLab(samples))
        for (a, b) in zip(samples, back) { XCTAssertEqual(Int(a), Int(b), accuracy: 1) }
    }

    // MARK: - Captions

    func testCaptionVerifierAcceptsBothSchemasAndFlagsDeviations() {
        let v = Ideogram46CaptionVerifier()
        let t2i = ##"{"high_level_description":"A mug.","style_description":{"aesthetics":"clean","lighting":"soft","photo":"50mm","medium":"photo","color_palette":["#FFFFFF","#000000"]},"compositional_deconstruction":{"background":"white","elements":[{"type":"obj","bbox":[0,0,500,500],"desc":"a mug","color_palette":["#112233"]},{"type":"text","bbox":[10,10,20,20],"text":"HI","desc":"label"}]}}"##
        XCTAssertEqual(v.verifyRaw(t2i), [])
        let edit = #"{"instruction_caption":{"high_level_instruction":"Make the mug blue.","content_change_instructions":[{"type":"recolor","desc":"mug becomes blue"}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"lighting","desc":"soft"}]}}"#
        XCTAssertEqual(v.verifyRaw(edit), [])
        // instruction caption: key order, missing keys, wrong entry shape, extra top-level key
        let swapped = #"{"instruction_caption":{"content_change_instructions":[],"high_level_instruction":"x","content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#
        XCTAssertTrue(v.verifyRaw(swapped).contains { $0.contains("instruction_caption: key order is") }, "\(v.verifyRaw(swapped))")
        let missing = #"{"instruction_caption":{"high_level_instruction":"x"}}"#
        XCTAssertTrue(v.verifyRaw(missing).contains { $0.contains("instruction_caption: keys ['content_change_instructions'") && $0.contains("must exist") })
        let badEntry = #"{"instruction_caption":{"high_level_instruction":"x","content_change_instructions":[{"desc":"d","type":"t"}],"content_that_stay_the_same":[3],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#
        let issues = v.verifyRaw(badEntry)
        XCTAssertTrue(issues.contains { $0.contains("instruction_caption.content_change_instructions[0]: key order is ('desc', 'type')") || $0.contains("key order is ('type', 'desc')") }, "\(issues)")
        XCTAssertTrue(issues.contains { $0.contains("content_that_stay_the_same[0]: expected a dict") }, "\(issues)")
        XCTAssertTrue(v.verifyRaw(#"{"instruction_caption":{},"style_description":{}}"#).contains { $0.contains("root: unknown keys ['style_description']") })
        // text-to-image: missing compositional_deconstruction, bbox range, both photo and art_style
        XCTAssertTrue(v.verifyRaw(#"{"high_level_description":"x"}"#).contains("root: 'compositional_deconstruction' must exist"))
        XCTAssertTrue(v.verifyRaw(#"{"compositional_deconstruction":{"background":"b","elements":[{"type":"obj","bbox":[0,0,1001,5],"desc":"d"}]}}"#)
            .contains { $0.contains("elements[0].bbox: values must be in [0, 1000]") })
        XCTAssertTrue(v.verifyRaw(#"{"style_description":{"photo":"p","art_style":"a"},"compositional_deconstruction":{"background":"b","elements":[]}}"#)
            .contains("style_description: contains both 'photo' and 'art_style'; expected exactly one"))
        XCTAssertTrue(v.verifyRaw("{not json").first?.hasPrefix("invalid JSON") == true)
    }

    func testPlainPromptsAreNotCheckedAndJSONPromptsAreVerifiedBeforeAnyLoad() {
        // ref: pipeline_ideogram4_6.py:797-821: only prompts starting with `{` (after lstrip) go through the verifier
        XCTAssertEqual(Ideogram46Caption.issues(for: "a red ceramic mug on a table"), [])
        XCTAssertEqual(Ideogram46Caption.issues(for: "make the sky purple"), [])
        XCTAssertNoThrow(try Ideogram46Caption.validate("  plain text"))
        XCTAssertThrowsError(try Ideogram46Caption.validate("  {\"high_level_description\": 3}")) {
            XCTAssertTrue("\($0)".contains("caption verifier flagged prompt[0]"), "\($0)")
        }
    }

    // MARK: - Converter: predicate, attention fusion, bf16 exclusions

    func testQuantizePredicateKeepsIndicatorAndRefProjectionBF16() {
        func q(_ key: String, _ shape: [Int], family: QISModelFamily = .ideogram46) -> Bool {
            QISQuantizationPredicate.shouldQuantize(family: family, component: .transformer, key: key, shape: shape)
        }
        // real shapes from the 4.6 safetensors headers (post fusion for attention)
        XCTAssertTrue(q("layers.0.attention.qkv.weight", [13824, 4608]))
        XCTAssertTrue(q("layers.33.attention.o.weight", [4608, 4608]))
        XCTAssertTrue(q("layers.5.feed_forward.w1.weight", [12288, 4608]))
        XCTAssertTrue(q("layers.5.feed_forward.w2.weight", [4608, 12288]))
        XCTAssertTrue(q("layers.5.adaln_modulation.weight", [18432, 512]))
        XCTAssertTrue(q("llm_cond_proj.weight", [4608, 53248]))
        // the new reference path stays bf16 (plan I-D2); without the exclusions both would be quantized (second dim % 64 == 0)
        XCTAssertEqual(4608 % 64, 0)
        XCTAssertEqual(512 % 64, 0)
        XCTAssertFalse(q("reference_latent_indicator.weight", [2, 4608]))
        XCTAssertFalse(q("ref_latent_proj.weight", [4608, 512]))
        XCTAssertFalse(q("ref_latent_proj.bias", [4608]))
        // the exclusions of the transformer's own dense weights
        for key in ["embed_image_indicator.weight", "input_proj.weight", "t_embedding.mlp_in.weight", "t_embedding.mlp_out.weight", "adaln_proj.weight", "final_layer.linear.weight", "final_layer.adaln_modulation.weight"] {
            XCTAssertFalse(q(key, [4608, 4608]), key)
        }
        XCTAssertFalse(q("llm_cond_norm.weight", [53248]), "1-D")
        XCTAssertFalse(q("layers.0.attention.norm_q.weight", [256]), "1-D")
        // the text encoder and the VAE follow the shared rules
        XCTAssertTrue(QISQuantizationPredicate.shouldQuantize(family: .ideogram46, component: .textEncoder, key: "language_model.layers.0.self_attn.q_proj.weight", shape: [4096, 4096]))
        XCTAssertFalse(QISQuantizationPredicate.shouldQuantize(family: .ideogram46, component: .textEncoder, key: "language_model.embed_tokens.weight", shape: [151936, 4096]))
        XCTAssertFalse(QISQuantizationPredicate.shouldQuantize(family: .ideogram46, component: .vae, key: "decoder.conv_in.weight", shape: [512, 32]))
        XCTAssertEqual(QISQuantizationPredicate.supportedBits(for: .ideogram46), [8, 6, 4])
        XCTAssertNil(QISModelConverter.fileMapRequirements(for: .ideogram46), "published ready-made, not converted on the device")
        XCTAssertEqual(QISStoreModel.requiredComponents(family: .ideogram46), [.textEncoder, .transformer, .vae])
    }

    func testFuseAndRenameRules() {
        XCTAssertEqual(Ideogram46Weights.keyTransform("layers.3.attention.to_out.0.weight"), "layers.3.attention.o.weight")
        XCTAssertEqual(Ideogram46Weights.keyTransform("layers.3.attention.norm_q.weight"), "layers.3.attention.norm_q.weight")
        XCTAssertEqual(Ideogram46Weights.keyTransform("ref_latent_proj.weight"), "ref_latent_proj.weight")
        let r = Ideogram46Weights.fuseRule
        XCTAssertEqual(r.parts, 3)
        XCTAssertEqual(r.group("layers.3.attention.to_q.weight")?.outputKey, "layers.3.attention.qkv.weight")
        XCTAssertEqual(r.group("layers.3.attention.to_q.weight")?.part, 0)
        XCTAssertEqual(r.group("layers.33.attention.to_k.weight")?.part, 1)
        XCTAssertEqual(r.group("layers.33.attention.to_v.weight")?.part, 2)
        XCTAssertNil(r.group("layers.3.attention.to_out.0.weight"))
        XCTAssertNil(r.group("layers.3.feed_forward.w1.weight"))
    }

    /// A whole conversion of a synthetic upstream snapshot: attention is fused [q; k; v] and renamed, the indicator and `ref_latent_proj`
    /// stay bf16 and bit-identical, the text encoder drops `visual.*` and the final norm, the output is named by logical path.
    private func ent(_ e: [(String, SafetensorsDType, MLXArray)]) -> [(name: String, dtype: SafetensorsDType, array: MLXArray)] {
        e.map { (name: $0.0, dtype: $0.1, array: $0.2) }
    }

    func testConvertingASyntheticSnapshotFusesAttentionAndKeepsTheReferencePathBF16() throws {
        MLXRandom.seed(11)
        let e = 64
        func bf(_ shape: [Int]) -> MLXArray { MLXRandom.normal(shape).asType(.bfloat16) }
        let q = bf([e, e]), k = bf([e, e]), v = bf([e, e]), o = bf([e, e])
        let indicator = bf([2, e]), refProj = bf([e, e]), refBias = bf([e])
        let root = tempDir.appendingPathComponent("snapshot", isDirectory: true)
        try writeSyntheticSafetensors(to: root.appendingPathComponent("transformer/diffusion_pytorch_model-00001-of-00002.safetensors"), entries: ent([
            ("layers.0.attention.to_q.weight", .bf16, q), ("layers.0.attention.to_k.weight", .bf16, k),
            ("layers.0.attention.to_out.0.weight", .bf16, o), ("layers.0.attention.norm_q.weight", .bf16, bf([32])),
            ("reference_latent_indicator.weight", .bf16, indicator), ("ref_latent_proj.weight", .bf16, refProj), ("ref_latent_proj.bias", .bf16, refBias),
        ]))
        try writeSyntheticSafetensors(to: root.appendingPathComponent("transformer/diffusion_pytorch_model-00002-of-00002.safetensors"), entries: ent([
            ("layers.0.attention.to_v.weight", .bf16, v), ("layers.0.feed_forward.w1.weight", .bf16, bf([128, e])),
        ]))
        let index: [String: Any] = ["metadata": ["total_size": 0], "weight_map": [
            "layers.0.attention.to_q.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "layers.0.attention.to_k.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "layers.0.attention.to_out.0.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "layers.0.attention.norm_q.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "reference_latent_indicator.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "ref_latent_proj.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "ref_latent_proj.bias": "diffusion_pytorch_model-00001-of-00002.safetensors",
            "layers.0.attention.to_v.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
            "layers.0.feed_forward.w1.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
        ]]
        try JSONSerialization.data(withJSONObject: index).write(to: root.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors.index.json"))
        try Data("{\"_class_name\":\"Ideogram46Transformer2DModel\"}".utf8).write(to: root.appendingPathComponent("transformer/config.json"))
        try writeSyntheticSafetensors(to: root.appendingPathComponent("text_encoder/model.safetensors"), entries: ent([
            ("language_model.embed_tokens.weight", .bf16, bf([16, e])), ("language_model.layers.0.self_attn.q_proj.weight", .bf16, bf([e, e])),
            ("language_model.layers.0.input_layernorm.weight", .bf16, bf([e])), ("language_model.norm.weight", .bf16, bf([e])),
            ("visual.blocks.0.attn.qkv.weight", .bf16, bf([3 * e, e])), ("visual.pos_embed.weight", .bf16, bf([4, e])),
        ]))
        try writeSyntheticSafetensors(to: root.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"), entries: ent([("conv.weight", .bf16, bf([4, 4]))]))
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            try Data("{}".utf8).write(to: root.appendingPathComponent("tokenizer/" + name).creatingParent())
        }

        let out = tempDir.appendingPathComponent("converted", isDirectory: true)
        let result = try QISModelConverter.convert(
            family: .ideogram46, source: QISConvertSource(root: root, modelId: "ideogram-4.6-dev", sourceRepo: "ideogram-ai/Ideogram-4.6-dev", sourceRevision: "3293483f"),
            bits: 8, out: out
        )
        XCTAssertEqual(Set(result.manifest.components.keys), ["text_encoder", "transformer", "vae", "tokenizer"])
        XCTAssertEqual(result.manifest.family, "ideogram46")

        let shards = try ModelFiles(directory: out).requiredURLs(under: "transformer/", suffix: ".safetensors")
        var tensors: [String: MLXArray] = [:]
        for shard in shards { tensors.merge(try loadSafetensors(shard)) { a, _ in a } }
        XCTAssertEqual(Set(tensors.keys), [
            "layers.0.attention.qkv.weight", "layers.0.attention.qkv.scales", "layers.0.attention.qkv.biases",
            "layers.0.attention.o.weight", "layers.0.attention.o.scales", "layers.0.attention.o.biases",
            "layers.0.attention.norm_q.weight",
            "layers.0.feed_forward.w1.weight", "layers.0.feed_forward.w1.scales", "layers.0.feed_forward.w1.biases",
            "reference_latent_indicator.weight", "ref_latent_proj.weight", "ref_latent_proj.bias",
        ])
        // fused shapes: rows [q; k; v] -> [3e, e] quantized to 8 bit, group 64: packed [3e, e * 8 / 32], scales [3e, e / 64]
        XCTAssertEqual(tensors["layers.0.attention.qkv.weight"]!.shape, [3 * e, e * 8 / 32])
        XCTAssertEqual(tensors["layers.0.attention.qkv.scales"]!.shape, [3 * e, 1])
        let deq = dequantized(
            tensors["layers.0.attention.qkv.weight"]!, scales: tensors["layers.0.attention.qkv.scales"]!,
            biases: tensors["layers.0.attention.qkv.biases"]!, groupSize: 64, bits: 8
        )
        let expectedFused = concatenated([q, k, v], axis: 0).asType(.float32)
        let err = abs(deq.asType(.float32) - expectedFused).max().item(Float.self)
        let range = abs(expectedFused).max().item(Float.self)
        XCTAssertLessThan(err, range / 100, "dequantized rows must be q, k, v in this order (max err \(err), range \(range))")
        // a swapped order would not pass the same check
        let swapped = concatenated([k, q, v], axis: 0).asType(.float32)
        XCTAssertGreaterThan(abs(deq.asType(.float32) - swapped).max().item(Float.self), range / 10)
        // bf16 exclusions: bit-identical, same dtype
        for (key, original) in [("reference_latent_indicator.weight", indicator), ("ref_latent_proj.weight", refProj), ("ref_latent_proj.bias", refBias)] {
            let t = try XCTUnwrap(tensors[key], key)
            XCTAssertEqual(t.dtype, .bfloat16, key)
            XCTAssertEqual(t.shape, original.shape, key)
            XCTAssertTrue(allClose(t.asType(.float32), original.asType(.float32), rtol: 0, atol: 0).item(Bool.self), key)
        }
        // text encoder: the language tower only
        let teShards = try ModelFiles(directory: out).requiredURLs(under: "text_encoder/", suffix: ".safetensors")
        var teKeys = Set<String>()
        for shard in teShards { teKeys.formUnion(try loadSafetensors(shard).keys) }
        XCTAssertEqual(teKeys, [
            "language_model.embed_tokens.weight",
            "language_model.layers.0.self_attn.q_proj.weight", "language_model.layers.0.self_attn.q_proj.scales", "language_model.layers.0.self_attn.q_proj.biases",
            "language_model.layers.0.input_layernorm.weight",
        ])
        // the logical paths a store manifest would list
        let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: out.appendingPathComponent("qis-model.json")))
        let paths = Set(record.components.values.flatMap(\.files).map(\.path))
        XCTAssertTrue(paths.isSuperset(of: [
            "transformer/diffusion_pytorch_model.safetensors", "transformer/config.json",
            "vae/diffusion_pytorch_model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja",
        ]), "\(paths.sorted())")
    }

    // MARK: - Tiny transformer: shapes, the reference path, the weight layout

    private struct Tiny {
        static let config = Ideogram46Config(
            embDim: 128, numLayers: 2, numHeads: 2, intermediateSize: 128, adalnDim: 64, inChannels: 128, refInChannels: 64,
            llmFeaturesDim: 128, ropeTheta: 5_000_000, mropeSection: [12, 10, 10], normEps: 1e-5
        )
    }

    /// Random weights under the logical layout, quantized or dense exactly as `shouldQuantize` decides.
    private func tinyStore(_ c: Ideogram46Config = Tiny.config, bits: Int = 8, indicatorRow0: Float? = nil) -> QuantizedWeightStore {
        MLXRandom.seed(3)
        var dense: [String: MLXArray] = [:]
        var quant: [String: QuantizedWeightStore.QuantizedWeight] = [:]
        func add(_ key: String, _ shape: [Int], scale: Float = 0.05) {
            let w = (MLXRandom.normal(shape) * scale).asType(.bfloat16)
            if QISQuantizationPredicate.shouldQuantize(family: .ideogram46, component: .transformer, key: key, shape: shape) {
                let (wq, s, b) = QISQuantizationPredicate.quantizeWeight(w, bits: bits)
                quant[key] = QuantizedWeightStore.QuantizedWeight(wq: wq, scales: s, biases: b, originalShape: shape)
            } else {
                dense[key] = w
            }
        }
        func norm(_ key: String, _ n: Int) { dense[key] = (MLXArray.ones([n]) + MLXRandom.normal([n]) * 0.01).asType(.bfloat16) }
        let e = c.embDim
        add("input_proj.weight", [e, c.inChannels]); add("input_proj.bias", [e])
        add("ref_latent_proj.weight", [e, c.refInChannels]); add("ref_latent_proj.bias", [e])
        norm("llm_cond_norm.weight", c.llmFeaturesDim)
        add("llm_cond_proj.weight", [e, c.llmFeaturesDim]); add("llm_cond_proj.bias", [e])
        for m in ["mlp_in", "mlp_out"] { add("t_embedding.\(m).weight", [e, e]); add("t_embedding.\(m).bias", [e]) }
        add("adaln_proj.weight", [c.adalnDim, e]); add("adaln_proj.bias", [c.adalnDim])
        add("embed_image_indicator.weight", [2, e], scale: 0.5)
        add("reference_latent_indicator.weight", [2, e], scale: 0.5)
        if let indicatorRow0 { dense["reference_latent_indicator.weight"] = concatenated([MLXArray.full([1, e], values: MLXArray(indicatorRow0)), dense["reference_latent_indicator.weight"]![1...]], axis: 0).asType(.bfloat16) }
        for i in 0 ..< c.numLayers {
            let p = "layers.\(i)"
            add("\(p).adaln_modulation.weight", [4 * e, c.adalnDim]); add("\(p).adaln_modulation.bias", [4 * e])
            add("\(p).attention.qkv.weight", [3 * e, e]); add("\(p).attention.o.weight", [e, e])
            norm("\(p).attention.norm_q.weight", c.headDim); norm("\(p).attention.norm_k.weight", c.headDim)
            for n in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] { norm("\(p).\(n).weight", e) }
            add("\(p).feed_forward.w1.weight", [c.intermediateSize, e]); add("\(p).feed_forward.w2.weight", [e, c.intermediateSize]); add("\(p).feed_forward.w3.weight", [c.intermediateSize, e])
        }
        add("final_layer.linear.weight", [c.inChannels, e]); add("final_layer.linear.bias", [c.inChannels])
        add("final_layer.adaln_modulation.weight", [e, c.adalnDim]); add("final_layer.adaln_modulation.bias", [e])
        return QuantizedWeightStore(dense: dense, quant: quant, groupSize: 64, bits: bits)
    }

    private func tinyInputs(numText: Int, refGrids: [(h: Int, w: Int)], gridH: Int, gridW: Int, seed: UInt64 = 5) -> (llm: MLXArray, x: MLXArray, ref: MLXArray?, t: MLXArray, pos: MLXArray, seg: MLXArray, ind: MLXArray, layout: Ideogram46Layout) {
        MLXRandom.seed(seed)
        let layout = Ideogram46Layout.make(numText: numText, referenceGrids: refGrids, outputGridH: gridH, outputGridW: gridW)
        let c = Tiny.config
        return (
            MLXRandom.normal([1, layout.numText, c.llmFeaturesDim]),
            MLXRandom.normal([1, layout.numImage, c.inChannels]),
            layout.numRef > 0 ? MLXRandom.normal([1, layout.numRef, c.refInChannels]) : nil,
            MLXArray([Float(0.5)]),
            MLXArray(layout.positionIds).reshaped(1, layout.seqLen, 3),
            MLXArray(layout.segmentIds).reshaped(1, layout.seqLen),
            MLXArray(layout.indicator).reshaped(1, layout.seqLen),
            layout
        )
    }

    func testTinyTransformerLoadsTheLogicalLayoutAndConsumesEveryKey() throws {
        for bits in [8, 6, 4] {
            let store = tinyStore(bits: bits)
            XCTAssertNoThrow(try Ideogram46Transformer(quantizedStore: store, config: Tiny.config))
            // every key of the layout is read, none is left over
            XCTAssertNoThrow(try store.finish(), "bits \(bits)")
        }
        // upstream (diffusers-split) names are not a layout the engine reads
        let dense: [String: MLXArray] = ["layers.0.attention.to_q.weight": MLXArray.zeros([64, 64])]
        XCTAssertThrowsError(try Ideogram46Transformer(quantizedStore: QuantizedWeightStore(dense: dense, quant: [:]), config: Tiny.config))
    }

    func testTinyTransformerForwardShapesForTextToImageAndEdit() throws {
        let tr = try Ideogram46Transformer(quantizedStore: tinyStore(), config: Tiny.config)
        // text to image: 5 text tokens + 2 x 3 output tokens
        let t2i = tinyInputs(numText: 5, refGrids: [], gridH: 2, gridW: 3)
        let out0 = tr(llmFeatures: t2i.llm, x: t2i.x, refLatents: nil, t: t2i.t, positionIds: t2i.pos, segmentIds: t2i.seg, indicator: t2i.ind)
        eval(out0)
        XCTAssertEqual(out0.shape, [1, 11, 128])
        XCTAssertEqual(out0.dtype, .float32)
        XCTAssertTrue(out0.asArray(Float.self).allSatisfy { $0.isFinite })
        // edit: two references (2 x 2 and 1 x 3 tokens)
        let edit = tinyInputs(numText: 4, refGrids: [(h: 2, w: 2), (h: 1, w: 3)], gridH: 2, gridW: 3)
        let trace = tr.forwardWithTrace(
            llmFeatures: edit.llm, x: edit.x, refLatents: edit.ref, t: edit.t, positionIds: edit.pos, segmentIds: edit.seg, indicator: edit.ind,
            recordLayers: [0, 1]
        )
        XCTAssertEqual(trace.output.shape, [1, 4 + 7 + 6, 128])
        XCTAssertEqual(trace.layers[0]?.shape, [1, 17, 128], "block output (B, L, emb_dim)")
        XCTAssertEqual(trace.layers[1]?.shape, [1, 17, 128])
        XCTAssertTrue(trace.output.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    func testReferenceTokensAndIndicatorChangeTheOutputAndNoReferenceDoesNot() throws {
        let edit = tinyInputs(numText: 4, refGrids: [(h: 2, w: 2)], gridH: 2, gridW: 2)
        func run(_ store: QuantizedWeightStore, refs: MLXArray?, indicator: MLXArray? = nil, layout: Ideogram46Layout? = nil) throws -> [Float] {
            let tr = try Ideogram46Transformer(quantizedStore: store, config: Tiny.config)
            let out = tr(llmFeatures: edit.llm, x: edit.x, refLatents: refs, t: edit.t, positionIds: edit.pos, segmentIds: edit.seg, indicator: edit.ind)
            eval(out)
            return out.asArray(Float.self)
        }
        let base = try run(tinyStore(), refs: edit.ref)
        let again = try run(tinyStore(), refs: edit.ref)
        XCTAssertEqual(base, again, "deterministic")
        let otherRef = try run(tinyStore(), refs: edit.ref! * Float(3.0) + Float(1.0))
        XCTAssertNotEqual(base, otherRef, "the reference tokens reach the output (ref_latent_proj path)")
        // the reference indicator embedding (row 1 is added at reference tokens, row 0 elsewhere) is part of the sum
        let altered = try run(tinyStore(indicatorRow0: 0.9), refs: edit.ref)
        XCTAssertNotEqual(base, altered, "reference_latent_indicator row 0 is looked up for every non-reference token")
        // the mask path equals the unmasked one for a single segment (the engine skips the L x L mask for one segment)
        let tr = try Ideogram46Transformer(quantizedStore: tinyStore(), config: Tiny.config)
        let masked = tr(llmFeatures: edit.llm, x: edit.x, refLatents: edit.ref, t: edit.t, positionIds: edit.pos, segmentIds: edit.seg, indicator: edit.ind, useSegmentMask: true)
        let unmasked = tr(llmFeatures: edit.llm, x: edit.x, refLatents: edit.ref, t: edit.t, positionIds: edit.pos, segmentIds: edit.seg, indicator: edit.ind, useSegmentMask: false)
        XCTAssertTrue(allClose(masked, unmasked, rtol: 1e-3, atol: 1e-3).item(Bool.self))
        // two segments (a second sample packed after the first) must not see each other: changing segment 2's tokens leaves segment 1's output unchanged
        let seg2 = MLXArray([Int32](repeating: 1, count: 8) + [Int32](repeating: 2, count: edit.layout.seqLen - 8)).reshaped(1, edit.layout.seqLen)
        func runSeg(_ x: MLXArray) -> MLXArray {
            let o = tr(llmFeatures: edit.llm, x: x, refLatents: edit.ref, t: edit.t, positionIds: edit.pos, segmentIds: seg2, indicator: edit.ind)
            eval(o)
            return o[0..., 0 ..< 8, 0...]
        }
        let xa = edit.x
        let xb = concatenated([edit.x[0..., 0 ..< 1, 0...], edit.x[0..., 1..., 0...] + Float(5.0)], axis: 1)
        XCTAssertTrue(allClose(runSeg(xa), runSeg(xb), rtol: 1e-3, atol: 1e-3).item(Bool.self), "block-diagonal mask by segment id")
    }

    func testTimeConditioningChangesTheOutput() throws {
        let tr = try Ideogram46Transformer(quantizedStore: tinyStore(), config: Tiny.config)
        let a = tinyInputs(numText: 3, refGrids: [], gridH: 2, gridW: 2)
        let o1 = tr(llmFeatures: a.llm, x: a.x, refLatents: nil, t: MLXArray([Float(0.2)]), positionIds: a.pos, segmentIds: a.seg, indicator: a.ind)
        let o2 = tr(llmFeatures: a.llm, x: a.x, refLatents: nil, t: MLXArray([Float(0.8)]), positionIds: a.pos, segmentIds: a.seg, indicator: a.ind)
        XCTAssertFalse(allClose(o1, o2, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    // MARK: - Sources: no `loadArrays(` added

    func testNoLoaderCallsInTheNewSources() throws {
        let dirs = ["Ideogram46", "IdeogramShared"].map {
            URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("Sources/QISEngine/\($0)", isDirectory: true)
        }
        var scanned = 0
        for dir in dirs {
            for url in try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) where url.pathExtension == "swift" {
                scanned += 1
                let text = try String(contentsOf: url, encoding: .utf8)
                XCTAssertFalse(text.contains("loadArrays("), url.lastPathComponent)
                XCTAssertFalse(text.contains("loadArraysAndMetadata("), url.lastPathComponent)
            }
        }
        XCTAssertGreaterThan(scanned, 8)
    }
}

private extension URL {
    /// Creates the parent directory (for writing a file into a fresh tree) and returns self.
    func creatingParent() throws -> URL {
        try FileManager.default.createDirectory(at: deletingLastPathComponent(), withIntermediateDirectories: true)
        return self
    }
}
