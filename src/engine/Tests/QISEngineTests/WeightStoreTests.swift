import Foundation
import MLX
import XCTest
@testable import QISEngine

final class WeightStoreTests: XCTestCase {
    override func invokeTest() {
        TestSupport.runOnConfiguredDevice { super.invokeTest() }
    }

    func testFinishPassesWhenAllKeysConsumed() throws {
        let store = WeightStore(tensors: [
            "a.weight": MLXArray.zeros([2, 3]),
            "a.bias": MLXArray.zeros([2]),
        ])
        XCTAssertEqual(store.count, 2)
        _ = try store.take("a.weight", shape: [2, 3])
        _ = try store.take("a.bias", shape: [2])
        XCTAssertEqual(store.consumedCount, 2)
        try store.finish()
    }

    func testFinishThrowsOnLeftoverKey() throws {
        let store = WeightStore(tensors: [
            "a.weight": MLXArray.zeros([2, 3]),
            "extra.key": MLXArray.zeros([1]),
        ])
        _ = try store.take("a.weight", shape: [2, 3])
        XCTAssertThrowsError(try store.finish()) { error in
            guard case WeightError.unused(let keys) = error else {
                return XCTFail("expected WeightError.unused, got \(error)")
            }
            XCTAssertEqual(keys, ["extra.key"])
            XCTAssertTrue(error.localizedDescription.contains("extra.key") || String(describing: error).contains("extra.key"))
        }
    }

    func testTakeThrowsOnShapeMismatch() throws {
        let store = WeightStore(tensors: [
            "w": MLXArray.zeros([4, 8]),
        ])
        XCTAssertThrowsError(try store.take("w", shape: [8, 4])) { error in
            guard case WeightError.shape(let key, let expected, let got) = error else {
                return XCTFail("expected WeightError.shape, got \(error)")
            }
            XCTAssertEqual(key, "w")
            XCTAssertEqual(expected, [8, 4])
            XCTAssertEqual(got, [4, 8])
            XCTAssertTrue(String(describing: error).contains("shape mismatch"))
        }
    }

    func testTakeThrowsOnMissingKey() throws {
        let store = WeightStore(tensors: [:])
        XCTAssertThrowsError(try store.take("nope")) { error in
            guard case WeightError.missing(let key) = error else {
                return XCTFail("expected WeightError.missing, got \(error)")
            }
            XCTAssertEqual(key, "nope")
            XCTAssertTrue(String(describing: error).contains("nope"))
        }
    }

    func testPrefixFilterAndMultiFileSafetensors() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-weightstore-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let f1 = tmp.appendingPathComponent("part1.safetensors")
        let f2 = tmp.appendingPathComponent("part2.safetensors")
        try save(arrays: ["vae.w": MLXArray.ones([2, 2]), "dit.w": MLXArray.zeros([3, 3])], url: f1)
        try save(arrays: ["vae.b": MLXArray.zeros([2]), "te.w": MLXArray.ones([4])], url: f2)

        let store = try WeightStore(safetensors: [f1, f2], prefix: "vae.")
        XCTAssertEqual(store.count, 2)
        XCTAssertEqual(Set(store.tensors.keys), ["vae.w", "vae.b"])
        _ = try store.take("vae.w", shape: [2, 2])
        _ = try store.take("vae.b", shape: [2])
        try store.finish()
    }

    func testSkipPrefixMarksMatchingKeys() throws {
        let store = WeightStore(tensors: [
            "language_model.w": MLXArray.zeros([2]),
            "visual.block.0": MLXArray.zeros([2]),
            "visual.block.1": MLXArray.zeros([2]),
        ])
        _ = try store.take("language_model.w", shape: [2])
        let skipped = store.skip(prefix: "visual.")
        XCTAssertEqual(skipped, 2)
        XCTAssertEqual(store.consumedCount, 3)
        try store.finish()
    }
}
