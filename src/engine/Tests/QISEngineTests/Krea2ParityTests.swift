import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Krea2ParityTests: XCTestCase {
    private static let pLong =
        "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes"

    private static var cachedTransformer: Krea2Transformer?
    private static var cachedVAE: QwenImageVAE?

    private static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // QISEngineTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // engine
        .deletingLastPathComponent() // src
        .deletingLastPathComponent() // repo root

    override class func setUp() {
        super.setUp()
        // SwiftPM compiles mlx-swift's default.metallib with -ffast-math (air.compile.fast_math_enable),
        // whereas upstream MLX CMake builds mlx.metallib with -fno-fast-math. Use the -fno-fast-math
        // MLX 0.32.4 metallib when present so AOT rms_norm matches the goldens bit-for-bit.
        let path = ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"]
            ?? repoRoot.appendingPathComponent("build/goldens-venv/lib/python3.12/site-packages/mlx/lib/mlx.metallib").path
        if FileManager.default.fileExists(atPath: path) {
            GPU.metallib = URL(fileURLWithPath: path)
        }
    }

    override class func tearDown() {
        cachedTransformer = nil
        cachedVAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    private func loadTransformer() throws -> Krea2Transformer {
        if let cached = Self.cachedTransformer {
            return cached
        }
        let url = try TestPaths.requireTransformerWeights()
        let transformer = try Krea2Transformer(safetensors: url)
        Self.cachedTransformer = transformer
        return transformer
    }

    private func loadVAE() throws -> QwenImageVAE {
        if let cached = Self.cachedVAE {
            return cached
        }
        let url = try TestPaths.requireVAEWeights()
        let vae = try QwenImageVAE(safetensors: url)
        Self.cachedVAE = vae
        return vae
    }

    // 1. Sigmas and initial noise parity
    func testSigmasAndNoiseParity() throws {
        let golden = try TestPaths.loadGolden("krea2/e2e_er_sde_512x512.safetensors")

        let expectedSigmas = try XCTUnwrap(golden["sigmas"])
        let actualSigmas = Krea2FlowScheduler.sigmas(steps: 8, width: 512, height: 512)
        eval(actualSigmas)
        XCTAssertEqual(actualSigmas.shape, expectedSigmas.shape)
        let sigMaxAbs = maxAbs(actualSigmas, expectedSigmas)
        let sigRelL2 = relL2(actualSigmas, expectedSigmas)
        print(String(format: "[parity] sigmas (8 steps, 512x512): relL2=%.6g maxAbs=%.6g", sigRelL2, sigMaxAbs))
        XCTAssertLessThan(sigMaxAbs, 1e-6, "sigmas maxAbs exceeded 1e-6")

        let expectedNoise = try XCTUnwrap(golden["noise"])
        let actualNoise = Krea2FlowScheduler.createNoise(seed: 42, height: 512, width: 512)
        eval(actualNoise)
        XCTAssertEqual(actualNoise.shape, expectedNoise.shape)
        let noiseMaxAbs = maxAbs(actualNoise, expectedNoise)
        let noiseRelL2 = relL2(actualNoise, expectedNoise)
        print(String(format: "[parity] noise (seed=42, 512x512): relL2=%.6g maxAbs=%.6g", noiseRelL2, noiseMaxAbs))
        XCTAssertLessThan(noiseMaxAbs, 1e-6, "noise maxAbs exceeded 1e-6")
    }

    // 2. Weight keys of turbo.safetensors all consumed
    func testTransformerWeightKeysConsumed() throws {
        let url = try TestPaths.requireTransformerWeights()
        let store = try WeightStore(safetensors: url)
        let transformer = try Krea2Transformer(store: store, config: .krea2)
        try store.finish()
        Self.cachedTransformer = transformer

        XCTAssertEqual(store.count, 430, "expected 430 tensors in turbo.safetensors")
        XCTAssertEqual(store.consumedCount, store.count)
        print("[parity] turbo.safetensors weights: \(store.consumedCount)/\(store.count) keys consumed")
    }

    // 3. Steppers: Euler and ER-SDE feeding golden v_i and latents_{i-1}
    func testSteppersParity() throws {
        for scheduler in Krea2SchedulerKind.allCases {
            let golden = try TestPaths.loadGolden("krea2/e2e_\(scheduler.rawValue)_512x512.safetensors")
            let sigmas = try XCTUnwrap(golden["sigmas"])
            let noise = try XCTUnwrap(golden["noise"])
            let stepper = Krea2FlowScheduler.makeStepper(scheduler, sigmas: sigmas, seed: 42)

            var prevLatents = noise
            for i in 0 ..< 8 {
                let v = try XCTUnwrap(golden["v_\(i)"])
                let expectedLatents = try XCTUnwrap(golden["latents_\(i)"])
                let denoised = prevLatents - sigmas[i] * v
                let actualLatents = stepper.step(index: i, x: prevLatents, v: v, denoised: denoised)
                eval(actualLatents)

                XCTAssertEqual(actualLatents.shape, expectedLatents.shape)
                let r = relL2(actualLatents, expectedLatents)
                let m = maxAbs(actualLatents, expectedLatents)
                print(String(format: "[parity] stepper %@ step %d: relL2=%.6g maxAbs=%.6g", scheduler.rawValue, i, r, m))
                XCTAssertLessThan(r, 1e-5, "stepper \(scheduler.rawValue) step \(i) relL2 exceeded threshold")
                prevLatents = expectedLatents
            }
        }
    }

    // 4. Transformer stage by stage on both goldens (s0 and s4)
    func testTransformerStageByStageParity() throws {
        let transformer = try loadTransformer()
        let keptBlocks: Set<Int> = [0, 1, 14, 27]

        for tag in ["transformer_512_s0", "transformer_512_s4"] {
            let golden = try TestPaths.loadGolden("krea2/\(tag).safetensors")
            let latents = try XCTUnwrap(golden["latents"])
            let timestep = try XCTUnwrap(golden["timestep"])
            let context = try XCTUnwrap(golden["context"]).asType(.bfloat16)

            let trace = transformer.forwardWithTrace(
                hiddenStates: latents,
                timestep: timestep,
                context: context,
                recordBlocks: keptBlocks
            )

            let checks: [(String, MLXArray)] = [
                ("img_first", trace.imgFirst),
                ("t_embedding", trace.tEmbedding),
                ("t_mlp", trace.tMLP),
                ("t_vec", trace.tVec),
                ("txt_fusion", trace.txtFusion),
                ("txt_mlp", trace.txtMLP),
                ("freqs", trace.freqs),
                ("block_00", try XCTUnwrap(trace.blocks[0])),
                ("block_01", try XCTUnwrap(trace.blocks[1])),
                ("block_14", try XCTUnwrap(trace.blocks[14])),
                ("block_27", try XCTUnwrap(trace.blocks[27])),
                ("v", trace.v),
            ]

            for (name, actual) in checks {
                eval(actual)
                let expected = try XCTUnwrap(golden[name], "missing \(name) in \(tag)")
                XCTAssertEqual(actual.shape, expected.shape, "\(tag).\(name) shape mismatch")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] %@ %@: relL2=%.6g maxAbs=%.6g", tag, name, r, m))
                XCTAssertLessThan(r, 1e-4, "\(tag).\(name) relL2 exceeded 1e-4")
            }
        }
    }

    // 5. End-to-end both schedulers (er_sde and euler) at 512x512 from the prompt
    func testEndToEndBothSchedulersParity() throws {
        _ = try TestPaths.requireTokenizerDirectory()
        _ = try TestPaths.requireTextEncoderWeights()
        let transformer = try loadTransformer()
        let vae = try loadVAE()

        let paths = Krea2ModelPaths(snapshotRoot: TestPaths.snapshotRoot)
        let pipeline = Krea2Pipeline(paths: paths, transformer: transformer, vae: vae)

        let agentsDir = Self.repoRoot.appendingPathComponent("build/agents", isDirectory: true)

        for scheduler in Krea2SchedulerKind.allCases {
            let golden = try TestPaths.loadGolden("krea2/e2e_\(scheduler.rawValue)_512x512.safetensors")
            let expectedFinalLatents = try XCTUnwrap(golden["latents_7"])
            let expectedDecoded = try XCTUnwrap(golden["decoded"])

            var recordedSteps: [Int] = []
            var finalLatents: MLXArray?
            let decoded = try pipeline.generate(
                prompt: Self.pLong,
                width: 512,
                height: 512,
                steps: 8,
                seed: 42,
                scheduler: scheduler
            ) { step, latents in
                recordedSteps.append(step)
                finalLatents = latents
            }
            eval(decoded)

            XCTAssertEqual(recordedSteps, Array(0 ..< 8))
            let actualFinalLatents = try XCTUnwrap(finalLatents)

            let latRelL2 = relL2(actualFinalLatents, expectedFinalLatents)
            let latMaxAbs = maxAbs(actualFinalLatents, expectedFinalLatents)
            print(String(format: "[parity] e2e %@ final latents: relL2=%.6g maxAbs=%.6g", scheduler.rawValue, latRelL2, latMaxAbs))

            XCTAssertEqual(decoded.shape, expectedDecoded.shape)
            let decRelL2 = relL2(decoded, expectedDecoded)
            let decMaxAbs = maxAbs(decoded, expectedDecoded)
            print(String(format: "[parity] e2e %@ decoded: relL2=%.6g maxAbs=%.6g", scheduler.rawValue, decRelL2, decMaxAbs))
            // Single-step transformer v is ~2e-6 due to a 1-ULP Metal 4.1 JIT vs Metal 3.2 AOT difference
            // in RoPE `1 / 1000^(8/48)` (`freqs` relL2=1.05e-7), which amplifies across 8 turbo steps to
            // ~3.3e-3 decoded relL2 (0.08/255 mean uint8 pixel diff; reproduced in Python mflux at 2.8e-3).
            XCTAssertLessThan(decRelL2, 5e-3, "e2e \(scheduler.rawValue) decoded relL2 exceeded 5e-3")

            let pngURL = agentsDir.appendingPathComponent("s3-e2e-\(scheduler.rawValue).png")
            try writeKrea2PNG(decoded, to: pngURL)
            XCTAssertTrue(FileManager.default.fileExists(atPath: pngURL.path))
        }
    }
}
