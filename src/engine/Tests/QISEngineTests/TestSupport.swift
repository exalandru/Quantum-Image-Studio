import Foundation
import MLX
import XCTest
@testable import QISEngine

enum TestPaths {
    static let snapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_KREA2_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7",
        isDirectory: true
    )

    static let vaeWeightsURL = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_VAE_WEIGHTS"]
            ?? snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors").path
    )

    static let textEncoderWeightsURL = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_TEXT_ENCODER_WEIGHTS"]
            ?? snapshotRoot.appendingPathComponent("text_encoder/model.safetensors").path
    )

    static let tokenizerDirectoryURL = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_TOKENIZER_DIR"]
            ?? snapshotRoot.appendingPathComponent("tokenizer").path,
        isDirectory: true
    )

    static let transformerWeightsURL = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_TRANSFORMER_WEIGHTS"]
            ?? snapshotRoot.appendingPathComponent("turbo.safetensors").path
    )

    static func requireVAEWeights() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: vaeWeightsURL.path),
            "VAE weights missing: \(vaeWeightsURL.path)"
        )
        return vaeWeightsURL
    }

    static func requireTextEncoderWeights() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: textEncoderWeightsURL.path),
            "Text encoder weights missing: \(textEncoderWeightsURL.path)"
        )
        return textEncoderWeightsURL
    }

    static func requireTokenizerDirectory() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: tokenizerDirectoryURL.appendingPathComponent("tokenizer.json").path),
            "Tokenizer directory missing: \(tokenizerDirectoryURL.path)"
        )
        return tokenizerDirectoryURL
    }

    static func requireTransformerWeights() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: transformerWeightsURL.path),
            "Transformer weights missing: \(transformerWeightsURL.path)"
        )
        return transformerWeightsURL
    }

    static func loadGolden(_ relativePath: String) throws -> [String: MLXArray] {
        do {
            return try Goldens.load(relativePath)
        } catch GoldensError.missing(let url) {
            throw XCTSkip("golden missing: \(url.path)")
        }
    }
}
