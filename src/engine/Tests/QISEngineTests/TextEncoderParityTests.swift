import Foundation
import MLX
import XCTest
@testable import QISEngine

final class TextEncoderParityTests: XCTestCase {
    private static let prompts: [(name: String, prompt: String, golden: String)] = [
        (
            "p_long",
            "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes",
            "krea2/text_p_long.safetensors"
        ),
        (
            "p_short",
            "a red fox asleep in the snow",
            "krea2/text_p_short.safetensors"
        ),
    ]

    private static let checkedHiddenIndices = [0, 1, 2, 18, 35, 36]

    // Share one loaded conditioner across tests in this class to keep memory & runtime low.
    private static var cachedConditioner: Krea2TextConditioner?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        cachedConditioner = nil
        Memory.clearCache()
        super.tearDown()
    }

    private func loadConditioner() throws -> Krea2TextConditioner {
        if let cached = Self.cachedConditioner {
            return cached
        }
        let tokDir = try TestPaths.requireTokenizerDirectory()
        let teWeights = try TestPaths.requireTextEncoderWeights()
        let conditioner = try Krea2TextConditioner(
            tokenizerDirectory: tokDir,
            textEncoderSafetensors: teWeights
        )
        Self.cachedConditioner = conditioner
        return conditioner
    }

    func testTextEncoderWeightKeysConsumedOrSkipped() throws {
        let weightsURL = try TestPaths.requireTextEncoderWeights()
        let store = try WeightStore(safetensors: weightsURL)
        _ = try Qwen3TextEncoder(store: store, config: .krea2)
        try store.finish()

        XCTAssertEqual(store.count, 713, "expected 713 tensors in Krea 2 text_encoder checkpoint")
        XCTAssertEqual(store.consumedCount, store.count)
        XCTAssertEqual(Qwen3TextEncoder.skippedKeyPrefixes.map(\.prefix), ["visual.", "model.visual.", "lm_head."])
    }

    func testTokenizerMatchesGoldensExactly() throws {
        let conditioner = try loadConditioner()

        for entry in Self.prompts {
            let golden = try TestPaths.loadGolden(entry.golden)
            let expectedIds = try XCTUnwrap(golden["input_ids"]).asType(.int32)
            let expectedMask = try XCTUnwrap(golden["attention_mask"]).asType(.int32)
            eval(expectedIds, expectedMask)

            let (actualIds, actualMask) = conditioner.tokenize(entry.prompt)
            eval(actualIds, actualMask)

            XCTAssertEqual(actualIds.shape, expectedIds.shape, "\(entry.name) input_ids shape mismatch")
            XCTAssertEqual(actualMask.shape, expectedMask.shape, "\(entry.name) attention_mask shape mismatch")

            let actualIdArray = actualIds.reshaped(-1).asArray(Int32.self)
            let expectedIdArray = expectedIds.reshaped(-1).asArray(Int32.self)
            XCTAssertEqual(actualIdArray, expectedIdArray, "\(entry.name) token ids differ from golden")

            let actualMaskArray = actualMask.reshaped(-1).asArray(Int32.self)
            let expectedMaskArray = expectedMask.reshaped(-1).asArray(Int32.self)
            XCTAssertEqual(actualMaskArray, expectedMaskArray, "\(entry.name) attention_mask differs from golden")

            print("[parity] tokenizer \(entry.name): exact match (\(actualIdArray.count) tokens)")
        }
    }

    func testHiddenStatesAndEmbedsParity() throws {
        let conditioner = try loadConditioner()
        XCTAssertEqual(Krea2TextConditioner.tapLayers.count, 12)
        XCTAssertEqual(Krea2TextConditioner.maxLength, 1024)

        for entry in Self.prompts {
            let golden = try TestPaths.loadGolden(entry.golden)
            let (inputIds, attentionMask) = conditioner.tokenize(entry.prompt)

            let states = conditioner.encoder.hiddenStates(inputIds: inputIds, attentionMask: attentionMask)
            XCTAssertEqual(states.count, conditioner.encoder.config.numHiddenLayers + 1)

            for idx in Self.checkedHiddenIndices {
                let expected = try XCTUnwrap(golden["hidden_\(idx)"], "missing hidden_\(idx) in \(entry.golden)")
                let actual = states[idx]
                eval(actual)

                XCTAssertEqual(actual.shape, expected.shape, "\(entry.name) hidden_\(idx) shape mismatch")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] %@ hidden_%d: relL2=%.6g maxAbs=%.6g", entry.name, idx, r, m))
                // Goldens come from MLX core 0.32.4, the one mlx-swift 0.33.0 embeds: bit-exact.
                // (Goldens from 0.32.1 drifted 1-3 % here: its Sigmoid used `metal::exp`.)
                XCTAssertLessThan(r, 1e-3, "\(entry.name) hidden_\(idx) relL2 exceeded threshold")
            }

            let actualEmbeds = conditioner.encodePrompt(entry.prompt)
            let expectedEmbeds = try XCTUnwrap(golden["embeds"], "missing embeds in \(entry.golden)")
            eval(actualEmbeds)

            XCTAssertEqual(actualEmbeds.shape, expectedEmbeds.shape, "\(entry.name) embeds shape mismatch")
            let embRelL2 = relL2(actualEmbeds, expectedEmbeds)
            let embMaxAbs = maxAbs(actualEmbeds, expectedEmbeds)
            print(String(format: "[parity] %@ embeds: relL2=%.6g maxAbs=%.6g", entry.name, embRelL2, embMaxAbs))
            XCTAssertLessThan(embRelL2, 1e-3, "\(entry.name) embeds relL2 exceeded threshold")
        }
    }
}
