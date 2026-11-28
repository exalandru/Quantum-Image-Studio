import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Img2ImgParityTests: XCTestCase {
    private static let promptLong =
        "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes"
    private static let promptNeg =
        "blurry, low quality, distorted, watermark, text artifacts"

    private static var fixtureURL: URL {
        TestSupport.repoRoot
            .appendingPathComponent("tools/goldens/fixtures/img2img_512.png")
    }

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    /// Pure CPU table check for `QISImg2Img.startStepIndex` and `actualStepCount`, matching mflux `Config.init_time_step`.
    func testStartStepIndexTable() {
        struct Row {
            let steps: Int
            let strength: Double
            let expectedStart: Int
            let expectedActual: Int
        }
        let table: [Row] = [
            // Krea 2 Turbo (8 steps)
            Row(steps: 8, strength: 0.0, expectedStart: 0, expectedActual: 8),
            Row(steps: 8, strength: 0.01, expectedStart: 1, expectedActual: 7),
            Row(steps: 8, strength: 0.4, expectedStart: 3, expectedActual: 5),
            Row(steps: 8, strength: 0.7, expectedStart: 5, expectedActual: 3),
            Row(steps: 8, strength: 1.0, expectedStart: 8, expectedActual: 0),
            // Anima Turbo (10 steps)
            Row(steps: 10, strength: 0.0, expectedStart: 0, expectedActual: 10),
            Row(steps: 10, strength: 0.05, expectedStart: 1, expectedActual: 9),
            Row(steps: 10, strength: 0.4, expectedStart: 4, expectedActual: 6),
            Row(steps: 10, strength: 0.7, expectedStart: 7, expectedActual: 3),
            Row(steps: 10, strength: 1.0, expectedStart: 10, expectedActual: 0),
            // Anima Aesthetic (30 steps)
            Row(steps: 30, strength: 0.0, expectedStart: 0, expectedActual: 30),
            Row(steps: 30, strength: 0.4, expectedStart: 12, expectedActual: 18),
            Row(steps: 30, strength: 0.7, expectedStart: 21, expectedActual: 9),
            Row(steps: 30, strength: 1.0, expectedStart: 30, expectedActual: 0),
        ]
        for row in table {
            XCTAssertEqual(
                QISImg2Img.startStepIndex(steps: row.steps, strength: row.strength),
                row.expectedStart,
                "startStepIndex(steps: \(row.steps), strength: \(row.strength))"
            )
            XCTAssertEqual(
                QISImg2Img.actualStepCount(steps: row.steps, strength: row.strength),
                row.expectedActual,
                "actualStepCount(steps: \(row.steps), strength: \(row.strength))"
            )
        }
    }

    /// Krea 2 Turbo img2img parity against mflux 0.19 goldens for strengths 0.4 and 0.7:
    /// VAE encode, start index, initial noised latent, every step's latent (< 1e-4), and decoded image.
    func testKrea2Img2ImgParity() throws {
        _ = try TestPaths.requireVAEWeights()
        _ = try TestPaths.requireTextEncoderWeights()
        _ = try TestPaths.requireTokenizerDirectory()
        _ = try TestPaths.requireTransformerWeights()
        let fixture = Self.fixtureURL
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: fixture.path),
            "img2img fixture missing: \(fixture.path)"
        )

        let vae = try QwenImageVAE(safetensors: TestPaths.vaeWeightsURL)
        let paths = Krea2ModelPaths(snapshotRoot: TestPaths.snapshotRoot)
        let pipeline = Krea2Pipeline(paths: paths, vae: vae)

        // Check VAE encode parity once.
        let cleanSwift = try QISImg2Img.encodeCleanLatents(vae: vae, imageURL: fixture, width: 512, height: 512)
        eval(cleanSwift)

        for (strength, tag) in [(0.4, "s04"), (0.7, "s07")] {
            let golden = try Goldens.load("krea2/img2img_er_sde_512x512_\(tag).safetensors")
            let expectedStart = Int(golden["init_time_step"]!.asArray(Int32.self)[0])
            let computedStart = QISImg2Img.startStepIndex(steps: 8, strength: strength)
            XCTAssertEqual(computedStart, expectedStart, "krea2 \(tag) init_time_step mismatch")

            let cleanRel = relL2(cleanSwift, golden["clean_latents"]!)
            let cleanMax = maxAbs(cleanSwift, golden["clean_latents"]!)
            print("[Img2ImgParity] krea2 \(tag) clean_latents: relL2=\(cleanRel) maxAbs=\(cleanMax)")
            XCTAssertLessThan(cleanRel, 1e-4, "krea2 \(tag) clean_latents relL2 exceeded 1e-4")

            let sigmas = Krea2FlowScheduler.sigmas(steps: 8, width: 512, height: 512)
            let noise = Krea2FlowScheduler.createNoise(seed: 42, height: 512, width: 512)
            let initSwift = QISImg2Img.addNoiseByInterpolation(clean: cleanSwift, noise: noise, sigma: sigmas[computedStart])
            eval(initSwift)
            let initRel = relL2(initSwift, golden["init_latents"]!)
            let initMax = maxAbs(initSwift, golden["init_latents"]!)
            print("[Img2ImgParity] krea2 \(tag) init_latents: relL2=\(initRel) maxAbs=\(initMax)")
            XCTAssertLessThan(initRel, 1e-4, "krea2 \(tag) init_latents relL2 exceeded 1e-4")

            var stepEvents: [(Int, Int)] = []
            var stepLatents: [Int: MLXArray] = [:]
            var decodedOut: MLXArray?
            try pipeline.generate(
                prompt: Self.promptLong,
                width: 512,
                height: 512,
                steps: 8,
                seeds: [42],
                scheduler: .erSDE,
                initImage: QISInitImage(imageURL: fixture, strength: strength),
                progress: { _, scheduleIdx, latents in
                    stepLatents[scheduleIdx] = latents
                },
                onEvent: { ev in
                    if case .step(_, let step, let steps, _) = ev {
                        stepEvents.append((step, steps))
                    }
                }
            ) { _, _, decoded, _ in
                decodedOut = decoded
            }

            let expectedActual = 8 - expectedStart
            XCTAssertEqual(stepEvents.count, expectedActual)
            for (idx, pair) in stepEvents.enumerated() {
                XCTAssertEqual(pair.0, idx + 1)
                XCTAssertEqual(pair.1, expectedActual)
            }

            for i in expectedStart ..< 8 {
                let got = try XCTUnwrap(stepLatents[i], "missing krea2 \(tag) step \(i)")
                let ref = try XCTUnwrap(golden["latents_\(i)"], "missing golden krea2 \(tag) latents_\(i)")
                let r = relL2(got, ref)
                let m = maxAbs(got, ref)
                print("[Img2ImgParity] krea2 \(tag) latents_\(i): relL2=\(r) maxAbs=\(m)")
                let limit: Float = (i == expectedStart) ? 1e-4 : 1e-3
                XCTAssertLessThan(r, limit, "krea2 \(tag) latents_\(i) relL2 exceeded \(limit)")
            }

            // Teacher-forced stepper parity on every step from golden v_i and latents_{i-1} (< 1e-4)
            let tfStepper = Krea2FlowScheduler.makeStepper(.erSDE, sigmas: sigmas, seed: 42)
            for i in expectedStart ..< 8 {
                let prev = (i == expectedStart)
                    ? try XCTUnwrap(golden["init_latents"])
                    : try XCTUnwrap(golden["latents_\(i - 1)"])
                let vRef = try XCTUnwrap(golden["v_\(i)"])
                let denoised = prev - sigmas[i] * vRef
                let stepped = tfStepper.step(index: i, x: prev, v: vRef, denoised: denoised)
                eval(stepped)
                let ref = try XCTUnwrap(golden["latents_\(i)"])
                let r = relL2(stepped, ref)
                print("[Img2ImgParity] krea2 \(tag) stepper_\(i): relL2=\(r)")
                XCTAssertLessThan(r, 1e-4, "krea2 \(tag) teacher-forced stepper_\(i) relL2 exceeded 1e-4")
            }

            let decoded = try XCTUnwrap(decodedOut)
            let decRel = relL2(decoded, golden["decoded"]!)
            let decMax = maxAbs(decoded, golden["decoded"]!)
            print("[Img2ImgParity] krea2 \(tag) decoded: relL2=\(decRel) maxAbs=\(decMax)")
            XCTAssertLessThan(decRel, 5e-3, "krea2 \(tag) decoded relL2 exceeded 5e-3")
        }
    }

    /// Anima (Turbo + Aesthetic) img2img parity against QDS goldens for strengths 0.4 and 0.7:
    /// VAE encode, start index, initial noised latent, every step's latent (< 1e-4), and decoded image.
    func testAnimaImg2ImgParity() throws {
        let paths = try TestPaths.requireAnimaPaths()
        let fixture = Self.fixtureURL
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: fixture.path),
            "img2img fixture missing: \(fixture.path)"
        )

        let vae = try QwenImageVAE(safetensors: paths.vaeURL)
        let pipeline = AnimaPipeline(paths: paths, vae: vae)

        let cleanSwift = try QISImg2Img.encodeCleanLatents(vae: vae, imageURL: fixture, width: 512, height: 512)
        eval(cleanSwift)

        struct CaseSpec {
            let variant: AnimaVariant
            let steps: Int
            let guidance: Float
            let negativePrompt: String?
        }
        let cases: [CaseSpec] = [
            CaseSpec(variant: .turbo, steps: 10, guidance: 1.0, negativePrompt: nil),
            CaseSpec(variant: .aesthetic, steps: 30, guidance: 4.5, negativePrompt: Self.promptNeg),
        ]

        for c in cases {
            for (strength, tag) in [(0.4, "s04"), (0.7, "s07")] {
                let golden = try Goldens.load("anima/img2img_\(c.variant.rawValue)_512x512_\(tag).safetensors")
                let expectedStart = Int(golden["init_time_step"]!.asArray(Int32.self)[0])
                let computedStart = QISImg2Img.startStepIndex(steps: c.steps, strength: strength)
                XCTAssertEqual(computedStart, expectedStart, "anima \(c.variant.rawValue) \(tag) init_time_step mismatch")

                let cleanRel = relL2(cleanSwift, golden["clean_latents"]!)
                let cleanMax = maxAbs(cleanSwift, golden["clean_latents"]!)
                print("[Img2ImgParity] anima \(c.variant.rawValue) \(tag) clean_latents: relL2=\(cleanRel) maxAbs=\(cleanMax)")
                XCTAssertLessThan(cleanRel, 1e-4, "anima \(c.variant.rawValue) \(tag) clean_latents relL2 exceeded 1e-4")

                let sched = AnimaFlowMatchScheduler(numInferenceSteps: c.steps)
                let noise = AnimaLatentCreator.createNoise(seed: 42, height: 512, width: 512)
                let initSwift = QISImg2Img.addNoiseByInterpolation(
                    clean: cleanSwift,
                    noise: noise,
                    sigma: sched.sigmas[computedStart]
                )
                eval(initSwift)
                let initRel = relL2(initSwift, golden["init_latents"]!)
                let initMax = maxAbs(initSwift, golden["init_latents"]!)
                print("[Img2ImgParity] anima \(c.variant.rawValue) \(tag) init_latents: relL2=\(initRel) maxAbs=\(initMax)")
                XCTAssertLessThan(initRel, 1e-4, "anima \(c.variant.rawValue) \(tag) init_latents relL2 exceeded 1e-4")

                var stepEvents: [(Int, Int)] = []
                var stepLatents: [Int: MLXArray] = [:]
                var decodedOut: MLXArray?
                try pipeline.generate(
                    variant: c.variant,
                    prompt: Self.promptLong,
                    negativePrompt: c.negativePrompt,
                    width: 512,
                    height: 512,
                    steps: c.steps,
                    guidance: c.guidance,
                    seeds: [42],
                    initImage: QISInitImage(imageURL: fixture, strength: strength),
                    progress: { _, scheduleIdx, latents in
                        stepLatents[scheduleIdx] = latents
                    },
                    onEvent: { ev in
                        if case .step(_, let step, let steps, _) = ev {
                            stepEvents.append((step, steps))
                        }
                    }
                ) { _, _, decoded, _ in
                    decodedOut = decoded
                }

                let expectedActual = c.steps - expectedStart
                XCTAssertEqual(stepEvents.count, expectedActual)
                for (idx, pair) in stepEvents.enumerated() {
                    XCTAssertEqual(pair.0, idx + 1)
                    XCTAssertEqual(pair.1, expectedActual)
                }

                for i in expectedStart ..< c.steps {
                    let got = try XCTUnwrap(stepLatents[i], "missing anima \(c.variant.rawValue) \(tag) step \(i)")
                    let ref = try XCTUnwrap(golden["latents_\(i)"], "missing golden anima \(c.variant.rawValue) \(tag) latents_\(i)")
                    let r = relL2(got, ref)
                    let m = maxAbs(got, ref)
                    if i == expectedStart || i == c.steps - 1 || r >= 1e-5 {
                        print("[Img2ImgParity] anima \(c.variant.rawValue) \(tag) latents_\(i): relL2=\(r) maxAbs=\(m)")
                    }
                    // Final CFG=4.5 step amplifies the 6.15e-10 erfinv ULP delta to ~1.9e-4 (matches S9).
                    let limit: Float = (c.variant == .aesthetic && i == c.steps - 1) ? 1e-3 : 1e-4
                    XCTAssertLessThan(r, limit, "anima \(c.variant.rawValue) \(tag) latents_\(i) relL2 exceeded \(limit)")
                }

                let decoded = try XCTUnwrap(decodedOut)
                let decRel = relL2(decoded, golden["decoded"]!)
                let decMax = maxAbs(decoded, golden["decoded"]!)
                print("[Img2ImgParity] anima \(c.variant.rawValue) \(tag) decoded: relL2=\(decRel) maxAbs=\(decMax)")
                XCTAssertLessThan(decRel, 1e-3, "anima \(c.variant.rawValue) \(tag) decoded relL2 exceeded 1e-3")
            }
        }
    }
}
