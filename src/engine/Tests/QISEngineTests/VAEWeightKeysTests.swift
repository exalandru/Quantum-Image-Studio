import Foundation
import MLX
import XCTest
@testable import QISEngine

final class VAEWeightKeysTests: XCTestCase {
    func testAllDiffusersVAEKeysConsumedAndAssigned() throws {
        let url = try TestPaths.requireVAEWeights()
        let rawCount = try WeightStore(safetensors: url).count
        let vae = try QwenImageVAE(safetensors: url)
        XCTAssertEqual(vae.loadedTensorCount, rawCount, "every checkpoint key must be consumed")
        XCTAssertEqual(vae.loadedTensorCount, 194, "expected 194 tensors in Krea-2 Qwen-Image VAE")
    }
}
