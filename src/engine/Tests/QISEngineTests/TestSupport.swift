import Foundation
import MLX
import XCTest
import QISTestSupport
@testable import QISEngine

enum TestSupport {
    /// `QIS_TEST_DEVICE=cpu` keeps a test off the GPU (the synthetic, weight-free tests are meant to run while the GPU is busy):
    /// a test class calls this from `invokeTest()` and its whole test runs on the CPU device.
    static func runOnConfiguredDevice(_ body: () -> Void) {
        if ProcessInfo.processInfo.environment["QIS_TEST_DEVICE"] == "cpu" {
            Device.withDefaultDevice(.cpu, body)
        } else {
            body()
        }
    }

    static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // QISEngineTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // engine
        .deletingLastPathComponent() // src
        .deletingLastPathComponent() // repo root

    /// Points `GPU.metallib` at upstream MLX's `-fno-fast-math` `mlx.metallib` when present.
    /// SwiftPM compiles mlx-swift's `default.metallib` with `-ffast-math` (`air.compile.fast_math_enable`),
    /// whereas upstream MLX CMake builds `mlx.metallib` with `-fno-fast-math`.
    static func configureMetalLib() {
        let path = ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"]
            ?? repoRoot.appendingPathComponent(
                "build/goldens-venv/lib/python3.12/site-packages/mlx/lib/mlx.metallib"
            ).path
        if FileManager.default.fileExists(atPath: path) {
            GPU.metallib = URL(fileURLWithPath: path)
        }
    }
}

enum TestPaths {
    static let snapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_KREA2_SNAPSHOT", subpath: "krea2").path,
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

    static let ideogram4SnapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_IDEOGRAM4_SNAPSHOT", subpath: "ideogram4").path,
        isDirectory: true
    )

    static var ideogram4Paths: Ideogram4ModelPaths {
        Ideogram4ModelPaths(snapshotRoot: ideogram4SnapshotRoot)
    }

    static let h3ImageSnapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_H3IMAGE_SNAPSHOT", subpath: "h3image").path,
        isDirectory: true
    )

    static var h3ImagePaths: H3ImageModelPaths {
        // Optional dev source for the text encoder; absent, the H3 tests skip (see requireH3ImagePaths).
        let te: URL? = ProcessInfo.processInfo.environment["QIS_H3_TEXT_ENCODER"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        return H3ImageModelPaths(snapshotRoot: h3ImageSnapshotRoot, textEncoderDirectory: te)
    }

    /// For tests that load the text-encoder shards themselves: the HF snapshot carries only the index, so
    /// without `QIS_H3_TEXT_ENCODER` pointing at a directory with the shards these tests skip.
    static func requireH3TextEncoderShards() throws -> H3ImageModelPaths {
        let p = try requireH3ImagePaths()
        let shard = p.textEncoderDirectory.appendingPathComponent("model-00001-of-00014.safetensors")
        try RealWeights.require("h3image", "H3-Image text encoder shards", shard, variable: "QIS_H3_TEXT_ENCODER")
        return p
    }

    static func requireVAEWeights() throws -> URL {
        try RealWeights.require("krea2", "VAE weights", vaeWeightsURL, variable: "QIS_VAE_WEIGHTS")
        return vaeWeightsURL
    }

    static func requireTextEncoderWeights() throws -> URL {
        try RealWeights.require("krea2", "Text encoder weights", textEncoderWeightsURL, variable: "QIS_TEXT_ENCODER_WEIGHTS")
        return textEncoderWeightsURL
    }

    static func requireTokenizerDirectory() throws -> URL {
        try RealWeights.require("krea2", "Tokenizer directory", tokenizerDirectoryURL.appendingPathComponent("tokenizer.json"), variable: "QIS_TOKENIZER_DIR")
        return tokenizerDirectoryURL
    }

    static func requireTransformerWeights() throws -> URL {
        try RealWeights.require("krea2", "Transformer weights", transformerWeightsURL, variable: "QIS_TRANSFORMER_WEIGHTS")
        return transformerWeightsURL
    }

    static func requireIdeogram4Paths() throws -> Ideogram4ModelPaths {
        let p = ideogram4Paths
        try RealWeights.require("ideogram4", "Ideogram 4 weights", p.conditionalTransformerURL, variable: "QIS_IDEOGRAM4_SNAPSHOT")
        return p
    }

    static func requireH3ImagePaths() throws -> H3ImageModelPaths {
        let p = h3ImagePaths
        try RealWeights.require("h3image", "H3-Image transformer weights", p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"), variable: "QIS_H3IMAGE_SNAPSHOT")
        try RealWeights.require("h3image", "H3-Image VAE weights", p.vaeURL, variable: "QIS_H3IMAGE_SNAPSHOT")
        try RealWeights.require("h3image", "H3-Image text encoder weights", p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json"), variable: "QIS_H3_TEXT_ENCODER")
        return p
    }

    static let qwen21SnapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_QWEN21_SNAPSHOT", subpath: "qwen21").path,
        isDirectory: true
    )

    static var qwen21Paths: Qwen21ModelPaths {
        Qwen21ModelPaths(snapshotRoot: qwen21SnapshotRoot)
    }

    static func requireQwen21Paths() throws -> Qwen21ModelPaths {
        let p = qwen21Paths
        try RealWeights.require("qwen21", "Qwen21 transformer weights", p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"), variable: "QIS_QWEN21_SNAPSHOT")
        try RealWeights.require("qwen21", "Qwen21 text encoder weights", p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json"), variable: "QIS_QWEN21_SNAPSHOT")
        try RealWeights.require("qwen21", "Qwen21 processor", p.processorDirectory.appendingPathComponent("tokenizer.json"), variable: "QIS_QWEN21_SNAPSHOT")
        try RealWeights.require("qwen21", "Qwen21 VAE weights", p.vaeURL, variable: "QIS_QWEN21_SNAPSHOT")
        return p
    }

    static let flux3SnapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_FLUX3_SNAPSHOT", subpath: "flux3").path,
        isDirectory: true
    )

    static var flux3Paths: Flux3ModelPaths {
        Flux3ModelPaths(snapshotRoot: flux3SnapshotRoot)
    }

    static func requireFlux3Paths() throws -> Flux3ModelPaths {
        let p = flux3Paths
        try RealWeights.require("flux3", "FLUX 3 transformer weights", p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"), variable: "QIS_FLUX3_SNAPSHOT")
        try RealWeights.require("flux3", "FLUX 3 text encoder weights", p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json"), variable: "QIS_FLUX3_SNAPSHOT")
        try RealWeights.require("flux3", "FLUX 3 tokenizer", p.textEncoderDirectory.appendingPathComponent("tokenizer.json"), variable: "QIS_FLUX3_SNAPSHOT")
        try RealWeights.require("flux3", "FLUX 3 VAE weights", p.vaeURL, variable: "QIS_FLUX3_SNAPSHOT")
        return p
    }

    static let animaSnapshotRoot = URL(
        fileURLWithPath: RealWeights.originals(variable: "QIS_ANIMA_SNAPSHOT", subpath: "anima").path,
        isDirectory: true
    )

    static var animaPaths: AnimaModelPaths {
        let comp = ProcessInfo.processInfo.environment["QIS_ANIMA_COMPANION_SNAPSHOT"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
        return AnimaModelPaths(snapshotRoot: animaSnapshotRoot, companionRoot: comp)
    }

    static func requireAnimaPaths() throws -> AnimaModelPaths {
        let p = animaPaths
        try RealWeights.require("anima", "Anima aesthetic weights", p.aestheticTransformerURL, variable: "QIS_ANIMA_SNAPSHOT")
        try RealWeights.require("anima", "Anima turbo weights", p.turboTransformerURL, variable: "QIS_ANIMA_SNAPSHOT")
        try RealWeights.require("anima", "Anima text encoder weights", p.textEncoderURL, variable: "QIS_ANIMA_SNAPSHOT")
        try RealWeights.require("anima", "Anima Qwen tokenizer", p.qwenTokenizerDirectory.appendingPathComponent("tokenizer.json"), variable: "QIS_ANIMA_SNAPSHOT")
        try RealWeights.require("anima", "Anima T5 tokenizer", p.t5TokenizerDirectory.appendingPathComponent("tokenizer.json"), variable: "QIS_ANIMA_SNAPSHOT")
        try RealWeights.require("anima", "Anima VAE weights", p.vaeURL, variable: "QIS_ANIMA_SNAPSHOT")
        return p
    }

    /// A safetensors golden below `QIS_GOLDENS` (the first path component is the family folder); a missing file is a
    /// skip, or a failure in strict mode.
    static func loadGolden(_ relativePath: String) throws -> [String: MLXArray] {
        let family = String(relativePath.split(separator: "/").first ?? "goldens")
        return try loadSafetensors(RealWeights.golden(family, relativePath))
    }
}

/// An installed model of the shared store as the app hands it to the engine: the manifest's logical paths and the width
/// of its variant (`q8` -> 8, group size 64). Skips (fails in strict mode) when the store does not hold it.
func storeModel(_ family: QISModelFamily, modelId: String, variant: String) throws -> QISStoreModel {
    let files = try QISDevStore.requireModel(family: family.rawValue, modelId: modelId, variant: variant)
    return QISStoreModel(family: family, files: ModelFiles(files), bits: Int(variant.dropFirst()) ?? 8, groupSize: 64, modelId: modelId)
}

/// Test helper: a directory the converter wrote (`qis-model.json` + component folders), seen as a job-shaped model. The engine itself
/// takes `weights.models[]` file maps; the directory form exists for tests that feed converter output to a pipeline.
///
/// D11: the store holds one `transformer/` per Fibo 2 model, while the converter writes `transformer_dev/` and `transformer_turbo/`;
/// `model(_:fibo2Variant:)` maps the chosen one to `transformer/` and drops the other.
struct ConvertedOutput {
    let directory: URL
    let record: QISModelManifest
    let files: ModelFiles

    init(directory: URL) throws {
        self.directory = directory
        record = try JSONDecoder().decode(
            QISModelManifest.self,
            from: Data(contentsOf: directory.appendingPathComponent(QISModelManifest.filename))
        )
        files = try ModelFiles(directory: directory)
    }

    func model(_ family: QISModelFamily, fibo2Variant: Fibo2Variant? = nil) throws -> QISStoreModel {
        guard record.family == family.rawValue else {
            throw QISWeightsError("converted model family mismatch: expected '\(family.rawValue)', got '\(record.family)'")
        }
        var map = files.map
        if family == .fibo2 {
            let chosen = (fibo2Variant ?? .dev) == .dev ? "transformer_dev/" : "transformer_turbo/"
            map = Dictionary(uniqueKeysWithValues: map.compactMap { key, url -> (String, URL)? in
                if key.hasPrefix(chosen) { return ("transformer/" + key.dropFirst(chosen.count), url) }
                if key.hasPrefix("transformer_") { return nil }
                return (key, url)
            })
        }
        return QISStoreModel(family: family, files: ModelFiles(map), bits: record.bits, groupSize: record.groupSize)
    }
}

/// Writes a safetensors file with explicit dtypes (header built by hand, so the file name and the writer do not matter).
func writeSyntheticSafetensors(to url: URL, entries: [(name: String, dtype: SafetensorsDType, array: MLXArray)]) throws {
    var headerDict: [String: Any] = [:]
    var offset: Int64 = 0
    for e in entries {
        let planned = PlannedOutputTensor(name: e.name, dtype: e.dtype, shape: e.array.shape)
        let end = offset + planned.byteCount
        headerDict[e.name] = ["dtype": e.dtype.rawValue, "shape": e.array.shape, "data_offsets": [offset, end]] as [String: Any]
        offset = end
    }
    var headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
    let rem = headerJSON.count % 8
    if rem != 0 { headerJSON.append(contentsOf: repeatElement(UInt8(0x20), count: 8 - rem)) }
    var fileData = Data()
    var lenLE = UInt64(headerJSON.count).littleEndian
    fileData.append(Data(bytes: &lenLE, count: 8))
    fileData.append(headerJSON)
    for e in entries {
        eval(e.array)
        fileData.append(e.array.asData(access: .copy).data)
    }
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fileData.write(to: url)
}
