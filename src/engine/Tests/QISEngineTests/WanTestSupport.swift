import Foundation
import MLX
import XCTest
import QISTestSupport
@testable import QISEngine

/// Paths and helpers of the Wan 2.2 tests (goldens: `WanGoldens`, `$QUANTUM_DEV_DATA/QIS/goldens/wan/<case>/*.npy`).
enum WanTestPaths {
    /// Upstream checkpoints converted to safetensors by `tools/goldens/wan_pth_to_safetensors.py`: `$QIS_WAN_WEIGHTS` or `<QIS_WEIGHTS>/wan`.
    static let weights = RealWeights.originals(variable: "QIS_WAN_WEIGHTS", subpath: "wan")
    /// The converter's output (`qis-bench convert wan`): `$QIS_WAN_CONVERTED` or `$QUANTUM_DEV_DATA/QIS/converted/wan`.
    static var converted: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIS_WAN_CONVERTED"] ?? RealWeights.devData("QIS/converted/wan"), isDirectory: true)
    }
    static var umt5Original: URL { weights.appendingPathComponent("ti2v/umt5-xxl-enc-bf16.safetensors") }
    static var umt5Q8Dir: URL { converted.appendingPathComponent("umt5-q8/text_encoder", isDirectory: true) }

    static func require(_ url: URL, _ what: String) throws -> URL {
        try RealWeights.require("wan22", what, url, variable: "QIS_WAN_WEIGHTS / QIS_WAN_CONVERTED")
    }
    static func shards(_ dir: URL) throws -> [URL] {
        try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("model-") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

enum WanTestSupport {
    static func golden(_ case_: String, _ name: String) throws -> MLXArray {
        let u = WanGoldens.url(case_, name)
        try RealWeights.require("wan22", "golden \(case_)/\(name)", u, variable: "QIS_GOLDENS")
        return try WanGoldens.load(case_, name)
    }
}

/// Test base: the engine caps the MLX buffer cache, a test bundle does not (skill: MLXTestCase).
class WanTestCase: XCTestCase {
    override class func setUp() {
        TestSupport.configureMetalLib()
        Memory.cacheLimit = 2 << 30
    }
    override func tearDown() { Memory.clearCache() }
}

extension WanTestPaths {
    static var ti2vOriginalShards: [URL] {
        (1...3).map { weights.appendingPathComponent(String(format: "ti2v/diffusion_pytorch_model-%05d-of-00003.safetensors", $0)) }
    }
    static var ti25BQ8Dir: URL { converted.appendingPathComponent("ti2v-5b-q8/transformer", isDirectory: true) }
}

extension WanTestPaths {
    static var vae21: URL { weights.appendingPathComponent("t2v/Wan2.1_VAE.safetensors") }
    static var vae22: URL { weights.appendingPathComponent("ti2v/Wan2.2_VAE.safetensors") }
}
