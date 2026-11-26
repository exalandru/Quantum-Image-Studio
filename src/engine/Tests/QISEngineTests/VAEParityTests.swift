import Foundation
import MLX
import XCTest
@testable import QISEngine

final class VAEParityTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    func testUnitDecodeAndEncodeParity() throws {
        let weightsURL = try TestPaths.requireVAEWeights()
        let golden = try TestPaths.loadGolden("krea2/vae_unit.safetensors")
        let vae = try QwenImageVAE(safetensors: weightsURL)

        let z = try XCTUnwrap(golden["z"])
        let expectedDecoded = try XCTUnwrap(golden["decoded"])
        let actualDecoded = vae.decode(z)
        eval(actualDecoded)

        XCTAssertEqual(actualDecoded.shape, expectedDecoded.shape)
        let decRelL2 = relL2(actualDecoded, expectedDecoded)
        let decMaxAbs = maxAbs(actualDecoded, expectedDecoded)
        print(String(format: "[parity] vae_unit decode: relL2=%.6g maxAbs=%.6g", decRelL2, decMaxAbs))
        XCTAssertLessThan(decRelL2, 1e-3, "vae_unit decode relL2 exceeded threshold")

        let image = try XCTUnwrap(golden["image"])
        let expectedEncoded = try XCTUnwrap(golden["encoded"])
        let actualEncoded = vae.encode(image)
        eval(actualEncoded)

        XCTAssertEqual(actualEncoded.shape, expectedEncoded.shape)
        let encRelL2 = relL2(actualEncoded, expectedEncoded)
        let encMaxAbs = maxAbs(actualEncoded, expectedEncoded)
        print(String(format: "[parity] vae_unit encode: relL2=%.6g maxAbs=%.6g", encRelL2, encMaxAbs))
        XCTAssertLessThan(encRelL2, 1e-3, "vae_unit encode relL2 exceeded threshold")
    }

    func testE2EDecodeParity() throws {
        let weightsURL = try TestPaths.requireVAEWeights()
        let golden = try TestPaths.loadGolden("krea2/e2e_er_sde_512x512.safetensors")
        let vae = try QwenImageVAE(safetensors: weightsURL)

        let latents7 = try XCTUnwrap(golden["latents_7"])
        let expectedDecoded = try XCTUnwrap(golden["decoded"])
        let actualDecoded = vae.decode(latents7)
        eval(actualDecoded)

        XCTAssertEqual(actualDecoded.shape, expectedDecoded.shape)
        let decRelL2 = relL2(actualDecoded, expectedDecoded)
        let decMaxAbs = maxAbs(actualDecoded, expectedDecoded)
        print(String(format: "[parity] e2e_er_sde_512x512 decode: relL2=%.6g maxAbs=%.6g", decRelL2, decMaxAbs))
        XCTAssertLessThan(decRelL2, 1e-3, "e2e_er_sde_512x512 decode relL2 exceeded threshold")
    }

    func testMissingGoldenThrowsGoldensError() {
        let missing = "nonexistent-\(UUID().uuidString).safetensors"
        XCTAssertThrowsError(try Goldens.load(missing)) { error in
            guard case GoldensError.missing(let url) = error else {
                return XCTFail("expected GoldensError.missing, got \(error)")
            }
            XCTAssertTrue(url.path.hasSuffix(missing))
            XCTAssertTrue(String(describing: error).contains(missing))
        }
    }
}
