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
        print(String(format: "[parity] vae_unit decode (strips): relL2=%.6g maxAbs=%.6g", decRelL2, decMaxAbs))
        XCTAssertLessThan(decRelL2, 1e-4, "vae_unit decode relL2 exceeded 1e-4")

        vae.useStripDecode = false
        let fullDecoded = vae.decode(z)
        eval(fullDecoded)
        vae.useStripDecode = true
        let stripVsFull = relL2(actualDecoded, fullDecoded)
        print(String(format: "[parity] vae_unit decode strip vs full: relL2=%.6g maxAbs=%.6g", stripVsFull, maxAbs(actualDecoded, fullDecoded)))
        XCTAssertLessThan(stripVsFull, 1e-4, "vae_unit strip vs full relL2 exceeded 1e-4")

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
        print(String(format: "[parity] e2e_er_sde_512x512 decode (strips): relL2=%.6g maxAbs=%.6g", decRelL2, decMaxAbs))
        XCTAssertLessThan(decRelL2, 1e-4, "e2e_er_sde_512x512 decode relL2 exceeded 1e-4")
    }

    func testStripDecodeParityAcrossFamilies() throws {
        // 1. Flux2VAE (FLUX 3 & Ideogram 4): 512x512 (4 strips of 128)
        do {
            let paths = try TestPaths.requireFlux3Paths()
            let golden = try TestPaths.loadGolden("flux3/e2e_512x512.safetensors")
            let vae = try Flux2VAE(safetensors: paths.vaeURL)
            let tokens = try XCTUnwrap(golden["latents_15"])
            let expected = try XCTUnwrap(golden["decoded"])

            vae.useStripDecode = true
            let stripDecoded = try Flux3LatentCreator.decodeTokens(vae: vae, tokens: tokens, h: 32, w: 32)
            eval(stripDecoded)
            let vsGolden = relL2(stripDecoded, expected)
            print(String(format: "[parity] Flux2VAE 512x512 strip vs golden (mflux low_memory): relL2=%.6g maxAbs=%.6g", vsGolden, maxAbs(stripDecoded, expected)))
            XCTAssertLessThan(vsGolden, 1e-4, "Flux2VAE strip vs mflux low_memory golden exceeded 1e-4")
        }
        Memory.clearCache()

        // 2. QwenImage21VAE (Qwen-Image 2.1): 512x512 (4 strips of 128)
        do {
            let paths = try TestPaths.requireQwen21Paths()
            let golden = try TestPaths.loadGolden("qwen21/e2e_g1_512x512.safetensors")
            let vae = try QwenImage21VAE(safetensors: paths.vaeURL)
            let latents = try XCTUnwrap(golden["latents_7"])
            let expected = try XCTUnwrap(golden["decoded"])
            let unpacked = Qwen21LatentCreator.unpackLatents(latents, height: 512, width: 512)

            vae.useStripDecode = true
            var stripDecoded = vae.decode(unpacked)
            if stripDecoded.ndim == 5 { stripDecoded = stripDecoded.squeezed(axis: 2) }
            eval(stripDecoded)

            vae.useStripDecode = false
            var fullDecoded = vae.decode(unpacked)
            if fullDecoded.ndim == 5 { fullDecoded = fullDecoded.squeezed(axis: 2) }
            eval(fullDecoded)

            let vsGolden = relL2(stripDecoded, expected)
            let vsFull = relL2(stripDecoded, fullDecoded)
            print(String(format: "[parity] QwenImage21VAE 512x512 strip vs golden: relL2=%.6g maxAbs=%.6g", vsGolden, maxAbs(stripDecoded, expected)))
            print(String(format: "[parity] QwenImage21VAE 512x512 strip vs full:   relL2=%.6g maxAbs=%.6g", vsFull, maxAbs(stripDecoded, fullDecoded)))
            XCTAssertLessThan(vsGolden, 1e-4, "QwenImage21VAE strip vs golden exceeded 1e-4")
            XCTAssertLessThan(vsFull, 1e-4, "QwenImage21VAE strip vs full exceeded 1e-4")
        }
        Memory.clearCache()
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
