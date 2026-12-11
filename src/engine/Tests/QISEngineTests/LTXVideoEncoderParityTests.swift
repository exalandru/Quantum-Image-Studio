import MLX
import XCTest
@testable import QISEngine

/// Video VAE encoder against the official fp32 goldens (`venc/`).
final class LTXVideoEncoderParityTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }
    func g(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("venc/\(k)") }

    func testEncoderRandomVideo17Frames() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let enc = try VideoEncoder(vaeStore: vae)
        let out = enc(try g("in_17"))
        eval(out)
        parity("video encoder (fp32) 17 frames -> 3 latent frames", out, try g("out_17"), rel: 1e-5)
    }

    func testEncoderSingleImage() throws {
        let vae = try LTXWeights.load(url: LTXTestPaths.require(LTXTestPaths.videoVAEConv))
        let enc = try VideoEncoder(vaeStore: vae)
        let want = try g("enc_first_128x192")
        let out = enc(try g("img_first_128x192"))
        eval(out)
        parity("video encoder (fp32) one image frame", out, want, rel: 1e-5)
    }
}
