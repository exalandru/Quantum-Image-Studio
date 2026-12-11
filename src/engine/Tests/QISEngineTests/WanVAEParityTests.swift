import MLX
import XCTest
@testable import QISEngine

/// Wan 2.1 / 2.2 VAE (frame-by-frame cache, per-tap folded 2D convolutions) against the official wrappers `Wan2_1_VAE` / `Wan2_2_VAE` in fp32 (CPU).
/// Sensitivity: the same official code in float64 differs from its fp32 run by relL2 1.2e-6 .. 1.9e-6 (`capture-vae.log`); bound 5e-6 (2.5x the worst).
final class WanVAEParityTests: WanTestCase {
    static let relBound: Float = 5e-6

    private func check(_ kind: WanVAEKind, _ url: URL, _ case_: String) throws {
        try WanTestPaths.require(url, "VAE safetensors")
        let vae = try WanVAE(url: url, kind: kind, dtype: .float32)
        let video = try WanTestSupport.golden(case_, "video"), z = try WanTestSupport.golden(case_, "latents"), image = try WanTestSupport.golden(case_, "image")
        parity("\(case_) encode clip", vae.encode(video), try WanTestSupport.golden(case_, "encode_clip_f32"), rel: Self.relBound)
        parity("\(case_) encode image", vae.encode(image), try WanTestSupport.golden(case_, "encode_image_f32"), rel: Self.relBound)
        parity("\(case_) decode clip", vae.decode(z), try WanTestSupport.golden(case_, "decode_clip_f32"), rel: Self.relBound)
        parity("\(case_) decode image", vae.decode(z[0..., 0..<1]), try WanTestSupport.golden(case_, "decode_image_f32"), rel: Self.relBound)
    }

    func testVAE21() throws { try check(.v21, WanTestPaths.vae21, "vae21") }
    func testVAE22() throws { try check(.v22, WanTestPaths.vae22, "vae22") }
}
