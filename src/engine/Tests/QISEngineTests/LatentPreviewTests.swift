import Foundation
import ImageIO
import MLX
import XCTest
@testable import QISEngine

final class LatentPreviewTests: XCTestCase {
    /// Justified bound: a 3xC linear approximation to a nonlinear CNN/ViT VAE decoder captures global
    /// luminance/chroma structure with empirical RMSE in [0.036, 0.090] (9–23/255) and R^2 in [0.85, 0.97].
    /// Requiring RMSE < 0.12 and R^2 > 0.80 leaves headroom for small golden variations while tightly
    /// catching any channel-order, unpacking, or normalization bug.
    private let maxAllowedRMSE: Float = 0.12
    private let minAllowedR2: Float = 0.80

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override func tearDown() {
        Memory.clearCache()
        super.tearDown()
    }

    func testAllFamiliesFitErrorUnderBound() throws {
        // 1. krea2
        try verifyFamily(.krea2, goldenPath: "krea2/e2e_er_sde_512x512.safetensors") { g in
            let lat = g["latents_7"]!
            let rgb = Self.decodedM1To01(g["decoded"]!)
            return (lat, rgb)
        }

        // 2. anima
        try verifyFamily(.anima, goldenPath: "anima/e2e_turbo_512x512.safetensors") { g in
            let lat = g["latents_9"]!
            let rgb = Self.decodedM1To01(g["decoded"]!)
            return (lat, rgb)
        }

        // 3. qwen21
        try verifyFamily(.qwen21, goldenPath: "qwen21/e2e_g1_512x512.safetensors") { g in
            let unpacked = Qwen21LatentCreator.unpackLatents(g["latents_7"]!, height: 512, width: 512)
            let rgb = Self.decodedM1To01(g["decoded"]!)
            return (unpacked, rgb)
        }

        // 4. flux3
        try verifyFamily(.flux3, goldenPath: "flux3/e2e_512x512.safetensors") { g in
            let unpacked = try Flux3LatentCreator.unpackLatents(g["latents_15"]!, height: 512, width: 512)
            let unpatch = Flux3LatentCreator.unpatchifyLatents(unpacked)
            let rgb = Self.decodedM1To01(g["decoded"]!)
            return (unpatch, rgb)
        }

        // 5. ideogram4
        do {
            let steps = try TestPaths.loadGolden("ideogram4/ideogram4_steps.safetensors")
            let unit = try TestPaths.loadGolden("ideogram4/ideogram4_unit.safetensors")
            let unpacked = Ideogram4LatentCreator.unpackLatents(steps["z_19"]!, height: 512, width: 512)
            let rgb = clip(unit["image_u8_float"]!.asType(.float32), min: Float(0.0), max: Float(1.0))
            try assertProjectionAccuracy(family: .ideogram4, unpacked: unpacked, targetRGBHWC: rgb)
        }

        // 6. h3image (unpacked diffusion space, before VAE denormalize)
        try verifyFamily(.h3image, goldenPath: "h3image/h3image_vae.safetensors") { g in
            let denorm = g["latents"]!.asType(.float32)
            let cfg = H3ImageVAEConfig.default
            let mean = MLXArray(cfg.latentsMean).reshaped(1, 24, 1, 1)
            let std = MLXArray(cfg.latentsStd).reshaped(1, 24, 1, 1)
            let unpacked = (denorm - mean) / std
            let rgb = clip(g["image_u8"]!.asType(.float32) / Float(255.0), min: Float(0.0), max: Float(1.0))
            return (unpacked, rgb)
        }
    }

    func testWriteJPEGProducesValidLatentResolutionImage() throws {
        let g = try TestPaths.loadGolden("anima/e2e_turbo_512x512.safetensors")
        let lat = g["latents_9"]!
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-preview-unit-\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: tmp) }

        try LatentPreview.writeJPEG(lat, family: .anima, to: tmp)

        let data = try Data(contentsOf: tmp)
        XCTAssertGreaterThan(data.count, 100)
        // JPEG SOI marker 0xFF 0xD8
        XCTAssertEqual(data[0], 0xFF)
        XCTAssertEqual(data[1], 0xD8)

        guard let src = CGImageSourceCreateWithURL(tmp as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int
        else {
            XCTFail("Failed to read JPEG metadata")
            return
        }
        XCTAssertEqual(w, 64)
        XCTAssertEqual(h, 64)
    }

    // MARK: - Helpers

    private func verifyFamily(
        _ family: QISModelFamily,
        goldenPath: String,
        extract: ([String: MLXArray]) throws -> (MLXArray, MLXArray)
    ) throws {
        let g = try TestPaths.loadGolden(goldenPath)
        let (unpacked, rgb) = try extract(g)
        try assertProjectionAccuracy(family: family, unpacked: unpacked, targetRGBHWC: rgb)
    }

    private func assertProjectionAccuracy(
        family: QISModelFamily,
        unpacked: MLXArray,
        targetRGBHWC: MLXArray
    ) throws {
        let pred = try LatentPreview.projectToRGBFloat(unpacked, family: family)
        let targetH = pred.dim(0)
        let targetW = pred.dim(1)
        let pooled = Self.averagePoolRGB(targetRGBHWC, targetH: targetH, targetW: targetW)
        let diff = pred - pooled
        let mse = mean(diff * diff)
        let mae = mean(abs(diff))
        let centered = pooled - mean(pooled, axes: [0, 1], keepDims: true)
        let ssRes = sum(diff * diff)
        let ssTot = sum(centered * centered)
        eval(mse, mae, ssRes, ssTot)

        let rmseVal = sqrt(mse.item(Float.self))
        let maeVal = mae.item(Float.self)
        let r2Val = 1.0 - ssRes.item(Float.self) / max(ssTot.item(Float.self), 1e-12)
        print(String(
            format: "[LatentPreview] %-9@ RMSE=%.4f (%.1f/255) MAE=%.4f R2=%.4f",
            family.rawValue, rmseVal, rmseVal * 255.0, maeVal, r2Val
        ))
        XCTAssertLessThan(rmseVal, maxAllowedRMSE, "\(family.rawValue) preview RMSE \(rmseVal) exceeded \(maxAllowedRMSE)")
        XCTAssertGreaterThan(r2Val, minAllowedR2, "\(family.rawValue) preview R2 \(r2Val) below \(minAllowedR2)")
    }

    private static func decodedM1To01(_ decoded: MLXArray) -> MLXArray {
        let chw: MLXArray
        if decoded.ndim == 5 {
            chw = decoded[0, 0 ..< 3, 0, 0..., 0...]
        } else {
            chw = decoded[0, 0 ..< 3, 0..., 0...]
        }
        return clip((chw.asType(.float32).transposed(1, 2, 0) + Float(1.0)) * Float(0.5), min: Float(0.0), max: Float(1.0))
    }

    private static func averagePoolRGB(_ rgbHWC: MLXArray, targetH: Int, targetW: Int) -> MLXArray {
        let h = rgbHWC.dim(0)
        let w = rgbHWC.dim(1)
        let fh = h / targetH
        let fw = w / targetW
        return rgbHWC.reshaped(targetH, fh, targetW, fw, 3).mean(axes: [1, 3])
    }
}
