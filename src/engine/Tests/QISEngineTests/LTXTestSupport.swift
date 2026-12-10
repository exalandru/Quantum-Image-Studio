import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Helpers of the LTX-2.5 tests (the shared `TestSupport` configures the metallib and the device; goldens are the LTX `.npy` files).
enum LTXTestSupport {
    static func golden(_ name: String) throws -> MLXArray {
        do { return try LTXGoldens.load(name) } catch GoldensError.missing(let u) { throw XCTSkip("golden missing: \(u.path)") }
    }

    /// The `weights` object of a store job for a directory of converted components (`transformer/`, `text_encoder/`, ...): the
    /// logical paths are the paths below the directory, the width is the one the shards were written at (their metadata).
    /// Test-only: the product path takes the job's file map.
    static func convertedJob(_ dir: URL, modelId: String = "ltx-2.5-distilled") throws -> [String: Any] {
        let files = try ModelFiles(directory: dir)
        let shard = try files.requiredURLs(under: "transformer/", suffix: ".safetensors")[0]
        let md = try SafetensorsReader(url: shard).metadata
        let bits = Int(md["qis_bits"] ?? md["qfm_bits"] ?? "") ?? 0
        return ["models": [[
            "modelId": modelId, "variant": "q\(bits)", "bits": bits, "groupSize": 64,
            "files": Dictionary(uniqueKeysWithValues: files.map.map { ($0.key, $0.value.path) }),
        ] as [String: Any]]]
    }
}

enum LTXTestPaths {
    static let ref = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIS_LTX25_REF"] ?? "$QUANTUM_DEV_DATA/QFM/ref/LTX-2.5")
    static var transformer: URL { ref.appendingPathComponent("diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors") }
    static var textEncoder: URL { ref.appendingPathComponent("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors") }
    static var videoVAEConv: URL { ref.appendingPathComponent("vae/ltx-2.5-video-vae-conv-bf16.safetensors") }
    static var audioVAE: URL { ref.appendingPathComponent("vae/ltx-2.5-audio-vae-bf16.safetensors") }
    static var spatialUpscaler: URL { ref.appendingPathComponent("latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors") }

    static func require(_ url: URL) throws -> URL {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "weights missing: \(url.path)")
        return url
    }
}

/// Prints a `[parity]` line and asserts the bounds. Returns (maxAbs, relL2).
@discardableResult
func parity(_ name: String, _ got: MLXArray, _ want: MLXArray, rel: Float, abs absBound: Float? = nil,
            file: StaticString = #filePath, line: UInt = #line) -> (Float, Float) {
    XCTAssertEqual(got.shape, want.shape, "\(name): shape", file: file, line: line)
    guard got.shape == want.shape else { return (.infinity, .infinity) }
    let m = maxAbs(got, want), r = relL2(got, want)
    print(String(format: "[parity] %-44@ maxAbs %.3e  relL2 %.3e  (bound rel %.1e%@)", name as NSString, m, r, rel,
                 (absBound.map { String(format: ", abs %.1e", $0) } ?? "") as NSString))
    XCTAssertLessThanOrEqual(r, rel, "\(name): relL2", file: file, line: line)
    if let absBound { XCTAssertLessThanOrEqual(m, absBound, "\(name): maxAbs", file: file, line: line) }
    return (m, r)
}
