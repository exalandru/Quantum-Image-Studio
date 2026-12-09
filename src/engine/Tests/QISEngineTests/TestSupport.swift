import Foundation
import MLX
import XCTest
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

    static let ideogram4SnapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_IDEOGRAM4_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--ideogram-ai--ideogram-4-fp8/snapshots/ee79a7237b519f1402ceacf952f30c8a31ec5073",
        isDirectory: true
    )

    static var ideogram4Paths: Ideogram4ModelPaths {
        Ideogram4ModelPaths(snapshotRoot: ideogram4SnapshotRoot)
    }

    static let h3ImageSnapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_H3IMAGE_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/8ced60068623def5b74b4d10558117cb61d6482d",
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
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: shard.path),
            "H3-Image text encoder shards missing in \(p.textEncoderDirectory.path); set QIS_H3_TEXT_ENCODER to a text_encoder directory"
        )
        return p
    }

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

    static func requireIdeogram4Paths() throws -> Ideogram4ModelPaths {
        let p = ideogram4Paths
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.conditionalTransformerURL.path),
            "Ideogram 4 weights missing: \(p.conditionalTransformerURL.path)"
        )
        return p
    }

    static func requireH3ImagePaths() throws -> H3ImageModelPaths {
        let p = h3ImagePaths
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path),
            "H3-Image transformer weights missing: \(p.transformerDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.vaeURL.path),
            "H3-Image VAE weights missing: \(p.vaeURL.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path),
            "H3-Image text encoder weights missing: \(p.textEncoderDirectory.path); set QIS_H3_TEXT_ENCODER to a text_encoder directory to run the H3 tests"
        )
        return p
    }

    static let qwen21SnapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_QWEN21_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3",
        isDirectory: true
    )

    static var qwen21Paths: Qwen21ModelPaths {
        Qwen21ModelPaths(snapshotRoot: qwen21SnapshotRoot)
    }

    static func requireQwen21Paths() throws -> Qwen21ModelPaths {
        let p = qwen21Paths
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path),
            "Qwen21 transformer weights missing: \(p.transformerDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path),
            "Qwen21 text encoder weights missing: \(p.textEncoderDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.processorDirectory.appendingPathComponent("tokenizer.json").path),
            "Qwen21 processor missing: \(p.processorDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.vaeURL.path),
            "Qwen21 VAE weights missing: \(p.vaeURL.path)"
        )
        return p
    }

    static let flux3SnapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_FLUX3_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9b5261d71645e2ec49d87d298d955238d",
        isDirectory: true
    )

    static var flux3Paths: Flux3ModelPaths {
        Flux3ModelPaths(snapshotRoot: flux3SnapshotRoot)
    }

    static func requireFlux3Paths() throws -> Flux3ModelPaths {
        let p = flux3Paths
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path),
            "FLUX 3 transformer weights missing: \(p.transformerDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path),
            "FLUX 3 text encoder weights missing: \(p.textEncoderDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.textEncoderDirectory.appendingPathComponent("tokenizer.json").path),
            "FLUX 3 tokenizer missing: \(p.textEncoderDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.vaeURL.path),
            "FLUX 3 VAE weights missing: \(p.vaeURL.path)"
        )
        return p
    }

    static let animaSnapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_ANIMA_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--circlestone-labs--Anima/snapshots/6e0b2da2112573380abfb6a1435a60a994b254f2",
        isDirectory: true
    )

    static var animaPaths: AnimaModelPaths {
        let comp = ProcessInfo.processInfo.environment["QIS_ANIMA_COMPANION_SNAPSHOT"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
        return AnimaModelPaths(snapshotRoot: animaSnapshotRoot, companionRoot: comp)
    }

    static func requireAnimaPaths() throws -> AnimaModelPaths {
        let p = animaPaths
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.aestheticTransformerURL.path),
            "Anima aesthetic weights missing: \(p.aestheticTransformerURL.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.turboTransformerURL.path),
            "Anima turbo weights missing: \(p.turboTransformerURL.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.textEncoderURL.path),
            "Anima text encoder weights missing: \(p.textEncoderURL.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.qwenTokenizerDirectory.appendingPathComponent("tokenizer.json").path),
            "Anima Qwen tokenizer missing: \(p.qwenTokenizerDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.t5TokenizerDirectory.appendingPathComponent("tokenizer.json").path),
            "Anima T5 tokenizer missing: \(p.t5TokenizerDirectory.path)"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.vaeURL.path),
            "Anima VAE weights missing: \(p.vaeURL.path)"
        )
        return p
    }

    static let esrganPhotoDir = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_ESRGAN_PHOTO_DIR"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus/snapshots/16c284e716eeec6a5634154c813b9148d35e8ea8",
        isDirectory: true
    )

    static let esrganIllustrationDir = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_ESRGAN_ILLUSTRATION_DIR"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus-anime-6B/snapshots/5fa0cb713afb4daa2c4146c615f10cec886a8759",
        isDirectory: true
    )

    static func requireEsrganDir(for model: UpscalerModel) throws -> URL {
        let dir = model == .photo ? esrganPhotoDir : esrganIllustrationDir
        let file = model.spec.weightsFileURL(in: dir)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: file.path),
            "Real-ESRGAN \(model.rawValue) weights missing: \(file.path)"
        )
        return dir
    }

    static func loadGolden(_ relativePath: String) throws -> [String: MLXArray] {
        do {
            return try Goldens.load(relativePath)
        } catch GoldensError.missing(let url) {
            throw XCTSkip("golden missing: \(url.path)")
        }
    }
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
