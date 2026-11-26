import Foundation
import MLX
import XCTest
@testable import QISEngine

enum TestPaths {
    static let vaeWeightsURL = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_VAE_WEIGHTS"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7/vae/diffusion_pytorch_model.safetensors"
    )

    static func requireVAEWeights() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: vaeWeightsURL.path),
            "VAE weights missing: \(vaeWeightsURL.path)"
        )
        return vaeWeightsURL
    }

    static func loadGolden(_ relativePath: String) throws -> [String: MLXArray] {
        do {
            return try Goldens.load(relativePath)
        } catch GoldensError.missing(let url) {
            throw XCTSkip("golden missing: \(url.path)")
        }
    }
}
