import Foundation
import MLX
import XCTest
@testable import QISEngine

/// The store-shaped job contract (D8, D10, D11), the extension-less loader (I4), the view directory (D9) and the quantization facts
/// check. Everything here is synthetic and runs on the CPU device: no weights, no GPU.
final class JobContractTests: XCTestCase {
    private var tempDir: URL!

    /// Synthetic and weight-free: always on the CPU device, whatever the environment.
    override func invokeTest() {
        Device.withDefaultDevice(.cpu) { super.invokeTest() }
    }

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-job-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
    }

    private func touch(_ name: String, _ text: String = "x") throws -> URL {
        let u = tempDir.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: u)
        return u
    }

    // MARK: - ModelFiles

    func testLookupByLogicalPathIgnoresNamesAndSidecars() throws {
        // The file behind a logical path has no extension and a hash for a name; nothing else is next to it.
        let blob = try touch("blobs/9f86d081884c7d659a2feaa0c55ad015")
        let files = ModelFiles(["transformer/diffusion_pytorch_model.safetensors": blob])
        XCTAssertEqual(try files.url("transformer/diffusion_pytorch_model.safetensors"), blob)
        XCTAssertTrue(files.has("transformer/diffusion_pytorch_model.safetensors"))
        XCTAssertFalse(files.has("transformer/other.safetensors"))
    }

    func testMissingFileErrorNamesTheLogicalPath() throws {
        let blob = try touch("blobs/present")
        let gone = tempDir.appendingPathComponent("blobs/gone")
        let files = ModelFiles(["vae/config.json": blob, "vae/diffusion_pytorch_model.safetensors": gone])

        XCTAssertThrowsError(try files.url("tokenizer/tokenizer.json")) { error in
            let message = "\(error)"
            XCTAssertTrue(error is QISWeightsError)
            XCTAssertTrue(message.contains("tokenizer/tokenizer.json"), message)
        }
        XCTAssertThrowsError(try files.url("vae/diffusion_pytorch_model.safetensors")) { error in
            let message = "\(error)"
            XCTAssertTrue(message.contains("vae/diffusion_pytorch_model.safetensors"), message)
            XCTAssertTrue(message.contains(gone.path), message)
        }
        XCTAssertThrowsError(try files.requiredURLs(under: "text_encoder/", suffix: ".safetensors")) { error in
            XCTAssertTrue("\(error)".contains("text_encoder/"), "\(error)")
        }
        // A listed file that is not on disk is an error too, never a silently shorter list.
        XCTAssertThrowsError(try files.requiredURLs(under: "vae/", suffix: ".safetensors"))
    }

    func testFilesUnderIsSortedByLogicalPathNotByFileName() throws {
        // Blob names sort the opposite way round on purpose.
        let c = try touch("blobs/a")
        let b = try touch("blobs/b")
        let a = try touch("blobs/c")
        let files = ModelFiles([
            "text_encoder/model-00003-of-00003.safetensors": c,
            "text_encoder/model-00001-of-00003.safetensors": a,
            "text_encoder/model-00002-of-00003.safetensors": b,
            "text_encoder/model.safetensors.index.json": try touch("blobs/idx"),
            "tokenizer/tokenizer.json": try touch("blobs/tok"),
        ])
        let listed = files.files(under: "text_encoder/", suffix: ".safetensors")
        XCTAssertEqual(listed.map(\.logical), [
            "text_encoder/model-00001-of-00003.safetensors",
            "text_encoder/model-00002-of-00003.safetensors",
            "text_encoder/model-00003-of-00003.safetensors",
        ])
        XCTAssertEqual(try files.requiredURLs(under: "text_encoder/", suffix: ".safetensors"), [a, b, c])
        XCTAssertEqual(files.files(under: "text_encoder/").count, 4)
        XCTAssertEqual(files.files(under: "nothing/").count, 0)
    }

    func testMergeOfSeveralModelsAndCollisionRefusal() throws {
        let tok = try touch("blobs/tok")
        let te1 = try touch("blobs/te1")
        let tr1 = try touch("blobs/tr1")
        let other = try touch("blobs/other-tok")
        let h3 = JobModel(modelId: "minimax-h3-image", variant: "q8", bits: 8, groupSize: 64, files: ModelFiles([
            "transformer/a.safetensors": tr1, "tokenizer/tokenizer.json": tok,
        ]))
        let encoder = JobModel(modelId: "qwen3-vl-32b-text-encoder", variant: "q6", bits: 6, groupSize: 64, files: ModelFiles([
            "text_encoder/a.safetensors": te1, "tokenizer/tokenizer.json": tok,
        ]))
        // Same logical path, same absolute path (one content-addressed blob): fine.
        let merged = try QISStoreModel(family: .h3image, weights: JobWeights(models: [h3, encoder]))
        XCTAssertEqual(merged.files.logicalPaths, ["text_encoder/a.safetensors", "tokenizer/tokenizer.json", "transformer/a.safetensors"])
        // Each component carries the facts of the model it came from.
        XCTAssertEqual(try merged.quantization(for: .transformer), QISQuantFacts(bits: 8, groupSize: 64))
        XCTAssertEqual(try merged.quantization(for: .textEncoder), QISQuantFacts(bits: 6, groupSize: 64))

        // Same logical path, different absolute paths: refused, naming the path.
        let clashing = JobModel(modelId: "qwen3-vl-32b-text-encoder", variant: "q6", bits: 6, groupSize: 64, files: ModelFiles([
            "text_encoder/a.safetensors": te1, "tokenizer/tokenizer.json": other,
        ]))
        XCTAssertThrowsError(try QISStoreModel(family: .h3image, weights: JobWeights(models: [h3, clashing]))) { error in
            XCTAssertTrue(error is QISWeightsError)
            XCTAssertTrue("\(error)".contains("tokenizer/tokenizer.json"), "\(error)")
        }
        XCTAssertThrowsError(try h3.files.merging(clashing.files))
    }

    func testOneComponentFromTwoModelsIsRefused() throws {
        let a = try touch("blobs/a"), b = try touch("blobs/b")
        let one = JobModel(modelId: "m1", variant: "q8", bits: 8, groupSize: 64, files: ModelFiles(["text_encoder/a.safetensors": a]))
        let two = JobModel(modelId: "m2", variant: "q6", bits: 6, groupSize: 64, files: ModelFiles(["text_encoder/b.safetensors": b]))
        let store = try QISStoreModel(family: .krea2, weights: JobWeights(models: [one, two]))
        XCTAssertThrowsError(try store.quantization(for: .textEncoder))
    }

    // MARK: - Golden request fixtures (one per family) and the old shape

    private static var fixturesDirectory: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures", isDirectory: true)
    }

    /// The fixture with `$STORE` replaced by a temp folder in which every file of every `files` object exists.
    private func loadFixture(_ name: String, materialize: Bool = true) throws -> [String: Any] {
        let text = try String(contentsOf: Self.fixturesDirectory.appendingPathComponent(name + ".json"), encoding: .utf8)
            .replacingOccurrences(of: "$STORE", with: tempDir.path)
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        if materialize {
            func walk(_ any: Any) throws {
                if let d = any as? [String: Any] {
                    if let files = d["files"] as? [String: String] {
                        for path in files.values {
                            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
                            if !FileManager.default.fileExists(atPath: path) { try Data("x".utf8).write(to: URL(fileURLWithPath: path)) }
                        }
                    }
                    for v in d.values { try walk(v) }
                } else if let a = any as? [Any] { for v in a { try walk(v) } }
            }
            try walk(obj)
        }
        return obj
    }

    func testGoldenGenerateFixturesDecodeAndValidatePerFamily() throws {
        let cases: [(fixture: String, family: QISModelFamily, anima: AnimaVariant?)] = [
            ("generate-krea2", .krea2, nil), ("generate-ideogram4", .ideogram4, nil), ("generate-ideogram46", .ideogram46, nil), ("generate-qwen21", .qwen21, nil),
            ("generate-flux3", .flux3, nil), ("generate-fibo2-dev", .fibo2, nil), ("generate-fibo2-edit-turbo", .fibo2, nil),
            ("generate-moss", .moss, nil), ("generate-h3image", .h3image, nil), ("generate-anima-turbo", .anima, .turbo),
            ("generate-ltx25", .ltx25, nil),
        ]
        var familiesSeen = Set<QISModelFamily>()
        for c in cases {
            let request = try loadFixture(c.fixture)
            XCTAssertEqual(request["family"] as? String, c.family.rawValue, c.fixture)
            let weights = try JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any]))
            let store = try QISStoreModel(family: c.family, weights: weights)
            XCTAssertNoThrow(try store.validate(animaVariant: c.anima), c.fixture)
            for component in QISStoreModel.requiredComponents(family: c.family, animaVariant: c.anima) {
                XCTAssertFalse(try store.safetensorsURLs(for: component).isEmpty, "\(c.fixture) \(component)")
            }
            familiesSeen.insert(c.family)
        }
        XCTAssertEqual(familiesSeen, Set(QISModelFamily.allCases), "a golden fixture per family")
    }

    func testGoldenH3JobCarriesTwoModelsWithTheirOwnFacts() throws {
        let request = try loadFixture("generate-h3image")
        let weights = try JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any]))
        XCTAssertEqual(weights.models.map(\.modelId), ["minimax-h3-image", "qwen3-vl-32b-text-encoder"])
        let store = try QISStoreModel(family: .h3image, weights: weights)
        XCTAssertEqual(try store.quantization(for: .transformer), QISQuantFacts(bits: 8, groupSize: 64))
        XCTAssertEqual(try store.quantization(for: .textEncoder), QISQuantFacts(bits: 6, groupSize: 64))
        XCTAssertEqual(try store.safetensorsURLs(for: .textEncoder).count, 2)
    }

    func testGoldenFibo2UsesTheSingleTransformerComponent() throws {
        for fixture in ["generate-fibo2-dev", "generate-fibo2-edit-turbo"] {
            let request = try loadFixture(fixture)
            let store = try QISStoreModel(
                family: .fibo2, weights: JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any]))
            )
            XCTAssertEqual(try store.safetensorsURLs(for: .transformer).count, 2, fixture)
            XCTAssertThrowsError(try store.safetensorsURLs(for: .transformerDev), fixture)
            XCTAssertThrowsError(try store.safetensorsURLs(for: .transformerTurbo), fixture)
        }
    }

    func testGoldenAnimaCarriesBothTransformersAndTheVariantPicksOne() throws {
        let request = try loadFixture("generate-anima-turbo")
        let store = try QISStoreModel(family: .anima, weights: JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any])))
        XCTAssertNoThrow(try store.validate(animaVariant: .aesthetic))
        XCTAssertNoThrow(try store.validate(animaVariant: .turbo))
        XCTAssertEqual(AnimaVariant.aesthetic.convertedComponent, .transformerAesthetic)
        XCTAssertEqual(AnimaVariant.turbo.convertedComponent, .transformerTurbo)
        // A job with only one DiT cannot run the other variant.
        var files = store.files.map
        for k in files.keys where k.hasPrefix("transformer_aesthetic/") { files[k] = nil }
        let onlyTurbo = QISStoreModel(family: .anima, files: ModelFiles(files), bits: 8, groupSize: 64)
        XCTAssertNoThrow(try onlyTurbo.validate(animaVariant: .turbo))
        XCTAssertThrowsError(try onlyTurbo.validate(animaVariant: .aesthetic))
    }

    func testUpscalerAndRewriterFixtures() throws {
        let up = try loadFixture("upscale-realesrgan")
        let upWeights = try JobWeights.parse(try XCTUnwrap(up["weights"] as? [String: Any]))
        XCTAssertEqual(upWeights.models.count, 1)
        XCTAssertEqual(upWeights.models[0].bits, 0)
        XCTAssertNoThrow(try upWeights.models[0].files.url(UpscalerSpec.storeLogicalPath))

        let rw = try loadFixture("rewrite-gemma")
        let rwWeights = try JobWeights.parse(try XCTUnwrap(rw["weights"] as? [String: Any]))
        XCTAssertNoThrow(try PromptRewriterSession.validate(rwWeights.models[0].files))
        let links = try PromptRewriterSession.viewLinks(rwWeights.models[0].files)
        XCTAssertEqual(links.keys.sorted(), [
            "chat_template.jinja", "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
            "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
        ])
    }

    func testOldConvertedDirectoryShapeAndOtherNonStoreShapesAreRefused() throws {
        func refusal(_ weights: [String: Any]) -> String? {
            do { _ = try JobWeights.parse(weights); return nil } catch let e as JobWeightsError { return e.message } catch { return "\(error)" }
        }
        let old = refusal(["converted": "$QUANTUM_DEV_DATA/QIS/converted/krea2/q8"])
        XCTAssertNotNil(old)
        XCTAssertTrue(old?.contains("converted") == true, old ?? "")
        XCTAssertNotNil(refusal([:]))
        XCTAssertNotNil(refusal(["root": "/x"]))
        XCTAssertNotNil(refusal(["models": []]))
        XCTAssertNotNil(refusal(["models": "x"]))
        XCTAssertNotNil(refusal(["models": [[String: Any]](), "converted": "/x"]))
        let good: [String: Any] = ["modelId": "m", "variant": "q8", "bits": 8, "groupSize": 64, "files": ["a/b": "/x"]]
        XCTAssertNil(refusal(["models": [good]]))
        XCTAssertNotNil(refusal(["models": [good], "root": "/x"]), "models cannot be combined with other keys")
        XCTAssertNotNil(refusal(["models": [good, good]]), "the same modelId twice")
        for (key, bad) in [("bits", 7), ("bits", -1), ("groupSize", 0), ("groupSize", 48)] as [(String, Int)] {
            var m = good; m[key] = bad
            XCTAssertNotNil(refusal(["models": [m]]), "\(key)=\(bad)")
        }
        var native = good; native["bits"] = 0; native["groupSize"] = 0
        XCTAssertNil(refusal(["models": [native]]), "native models carry 0/0")
        var relative = good; relative["files"] = ["a/b": "relative/path"]
        XCTAssertNotNil(refusal(["models": [relative]]))
        var escaping = good; escaping["files"] = ["../a": "/x"]
        XCTAssertNotNil(refusal(["models": [escaping]]))
        var boolBits = good; boolBits["bits"] = true
        XCTAssertNotNil(refusal(["models": [boolBits]]))
    }

    // MARK: - Krea 2 `loras`

    func testGoldenKrea2LoRAJobDecodes() throws {
        let request = try loadFixture("generate-krea2-loras")
        XCTAssertEqual(request["family"] as? String, "krea2")
        let weights = try JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any]))
        let loras = try JobLoRA.parse(try XCTUnwrap(request["loras"]), reservedModelIds: Set(weights.models.map(\.modelId)))
        XCTAssertEqual(loras.map(\.modelId), ["krea-2-lora-retroanime", "krea-2-lora-sunsetblur"])
        XCTAssertEqual(loras.map(\.weight), [1.0, 0.6])
        for lora in loras {
            // The engine asks for exactly this logical path; the blob behind it has no extension.
            let url = try lora.files.url(Krea2LoRASpec.weightsLogicalPath)
            XCTAssertEqual(url.pathExtension, "")
        }
        XCTAssertEqual(loras[0].files.logicalPaths, ["lora/LICENSE", "lora/model.safetensors"])
        // The base job itself is still a plain store job.
        XCTAssertNoThrow(try QISStoreModel(family: .krea2, weights: weights).validate())
    }

    func testLoRAJobValidation() throws {
        func refusal(_ raw: Any, reserved: Set<String> = []) -> String? {
            do { _ = try JobLoRA.parse(raw, reservedModelIds: reserved); return nil } catch let e as JobWeightsError { return e.message } catch { return "\(error)" }
        }
        let good: [String: Any] = ["modelId": "l1", "weight": 1.0, "files": ["lora/model.safetensors": "/x"]]
        XCTAssertNil(refusal([good]))
        XCTAssertEqual(try JobLoRA.parse([[String: Any]]()), [], "an empty list is no LoRA")
        // Boundaries of 0...2 are fine, outside is not.
        for w in [0, 0.0, 2, 2.0, 0.5] as [Double] { var e = good; e["weight"] = w; XCTAssertNil(refusal([e]), "\(w)") }
        for w in [-0.01, 2.01, 100, -1] as [Double] {
            var e = good; e["weight"] = w
            let m = refusal([e])
            XCTAssertNotNil(m, "\(w)")
            XCTAssertTrue(m?.contains("0...2") == true, m ?? "")
        }
        func with(_ key: String, _ value: Any?) -> [String: Any] { var e = good; e[key] = value; if value == nil { e.removeValue(forKey: key) }; return e }
        XCTAssertNotNil(refusal([with("weight", "1.0")]), "weight is a number, not a string")
        XCTAssertNotNil(refusal([with("weight", true)]), "weight is not a boolean")
        XCTAssertNotNil(refusal([with("weight", nil)]), "weight is required")
        XCTAssertNotNil(refusal([with("modelId", nil)]))
        XCTAssertNotNil(refusal([with("modelId", "")]))
        XCTAssertNotNil(refusal([with("files", nil)]))
        XCTAssertNotNil(refusal([with("files", [String: String]())]))
        XCTAssertNotNil(refusal([with("files", ["lora/model.safetensors": "relative/path"])]))
        XCTAssertNotNil(refusal([with("files", ["/lora/model.safetensors": "/x"])]))
        XCTAssertNotNil(refusal([with("files", ["../lora/model.safetensors": "/x"])]))
        XCTAssertNotNil(refusal([with("extra", 1)]), "unknown keys are refused")
        XCTAssertNotNil(refusal([good, good]), "the same modelId twice")
        XCTAssertNotNil(refusal([good], reserved: ["l1"]), "a LoRA cannot reuse a weights model id")
        XCTAssertNil(refusal([good], reserved: ["krea-2-turbo"]))
        XCTAssertNotNil(refusal("x"))
        XCTAssertNotNil(refusal(["l1"]))
        XCTAssertNotNil(refusal(["modelId": "l1"]), "an object is not a list")
    }

    // MARK: - Local-conversion input

    func testLocalConversionFamiliesAndFileMapRequirements() throws {
        for family in QISModelFamily.allCases {
            let onDevice = family == .h3image || family == .anima
            XCTAssertEqual(QISModelConverter.fileMapRequirements(for: family) != nil, onDevice, family.rawValue)
            if !onDevice {
                XCTAssertThrowsError(try QISModelConverter.validateFileMap(family: family, files: ModelFiles([:])), family.rawValue)
            }
        }
        // The upstream map is required, complete, and on disk.
        XCTAssertThrowsError(try QISModelConverter.validateFileMap(family: .h3image, files: ModelFiles([:])))
        for fixture in ["convert-h3image", "convert-anima"] {
            let request = try loadFixture(fixture)
            let map = try XCTUnwrap((request["weights"] as? [String: Any])?["files"] as? [String: String])
            let files = ModelFiles(map.mapValues { URL(fileURLWithPath: $0) })
            let family = try XCTUnwrap(QISModelFamily(rawValue: try XCTUnwrap(request["family"] as? String)))
            XCTAssertNoThrow(try QISModelConverter.validateFileMap(family: family, files: files), fixture)
            let required = try XCTUnwrap(QISModelConverter.fileMapRequirements(for: family)).required
            for path in required {
                var less = map; less[path] = nil
                XCTAssertThrowsError(
                    try QISModelConverter.validateFileMap(family: family, files: ModelFiles(less.mapValues { URL(fileURLWithPath: $0) })), path
                ) { XCTAssertTrue("\($0)".contains(path), "\($0)") }
            }
        }
    }

    /// The whole H3 conversion from a file map whose files carry hash names: the output is named by LOGICAL path, holds no text
    /// encoder, and the record lists every file with its bytes and sha256.
    func testH3ConversionFromFileMapWritesNoTextEncoderAndNamesByLogicalPath() throws {
        MLXRandom.seed(7)
        func blob(_ entries: [(String, SafetensorsDType, MLXArray)]) throws -> URL {
            let u = tempDir.appendingPathComponent("in/" + UUID().uuidString)
            try writeSyntheticSafetensors(to: u, entries: entries.map { (name: $0.0, dtype: $0.1, array: $0.2) })
            return u
        }
        let w = MLXRandom.normal([64, 128]).asType(.bfloat16)
        let proj = MLXRandom.normal([8, 4]).asType(.bfloat16)
        var map: [String: URL] = [:]
        map["transformer_diffusers/diffusion_pytorch_model-00001-of-00002.safetensors"] = try blob([("transformer_blocks.0.attn.wq.weight", .bf16, w)])
        map["transformer_diffusers/diffusion_pytorch_model-00002-of-00002.safetensors"] = try blob([("proj_in.weight", .bf16, proj)])
        map["vae_diffusers/diffusion_pytorch_model.safetensors"] = try blob([("conv.weight", .bf16, w)])
        map["transformer_diffusers/config.json"] = try touch("in/cfg-t", "{\"t\":1}")
        map["vae_diffusers/config.json"] = try touch("in/cfg-v", "{\"v\":1}")
        map["tokenizer/tokenizer.json"] = try touch("in/tok-a", "{}")
        map["tokenizer/tokenizer_config.json"] = try touch("in/tok-b", "{}")
        map["tokenizer/vocab.json"] = try touch("in/tok-c", "{}")

        let out = tempDir.appendingPathComponent("converted", isDirectory: true)
        var cancelPolls = 0
        let result = try QISModelConverter.convert(
            family: .h3image,
            source: QISConvertSource(files: ModelFiles(map), modelId: "minimax-h3-image", sourceRepo: "MiniMaxAI/MiniMax-H3-Image", sourceRevision: "rev"),
            bits: 8,
            out: out,
            shouldCancel: { cancelPolls += 1; return false }
        )
        XCTAssertGreaterThan(cancelPolls, 0)
        XCTAssertEqual(Set(result.manifest.components.keys), ["transformer", "vae", "tokenizer"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.appendingPathComponent("text_encoder").path))
        XCTAssertEqual(result.manifest.bits, 8)
        XCTAssertEqual(result.manifest.groupSize, 64)
        XCTAssertEqual(result.manifest.modelId, "minimax-h3-image")
        XCTAssertEqual(result.manifest.sourceRepo, "MiniMaxAI/MiniMax-H3-Image")

        let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: out.appendingPathComponent("qis-model.json")))
        let paths = Set(record.components.values.flatMap(\.files).map(\.path))
        XCTAssertTrue(paths.isSuperset(of: [
            "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
            "transformer/config.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        ]), "\(paths.sorted())")
        for file in record.components.values.flatMap(\.files) {
            let url = out.appendingPathComponent(file.path)
            let (bytes, sha) = try sha256OfFile(at: url)
            XCTAssertEqual(bytes, file.bytes, file.path)
            XCTAssertEqual(sha, file.sha256, file.path)
        }
        XCTAssertEqual(try Data(contentsOf: out.appendingPathComponent("transformer/config.json")), Data("{\"t\":1}".utf8))

        // The converted output loads back through the job contract with the facts the record states.
        let store = QISStoreModel(family: .h3image, files: try ModelFiles(directory: out), bits: record.bits, groupSize: record.groupSize)
        let shards = try store.safetensorsURLs(for: .transformer)
        XCTAssertNoThrow(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: shards, bits: record.bits, groupSize: record.groupSize))
    }

    // MARK: - Loader (I4)

    func testLoaderReadsASafetensorsFileWhateverItIsCalled() throws {
        let a = MLXArray([1, 2, 3, 4, 5, 6] as [Float], [2, 3])
        let b = MLXArray([10, 20] as [Float])
        let source = tempDir.appendingPathComponent("source.safetensors")
        try writeSyntheticSafetensors(to: source, entries: [("a", .f32, a), ("b", .f32, b)])

        for name in ["9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08", "weights.bin", "model.gguf", "weights.safetensors.part", "x.npz"] {
            let copy = tempDir.appendingPathComponent("copies/" + name)
            try FileManager.default.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: source, to: copy)
            let loaded = try loadSafetensors(copy)
            XCTAssertEqual(Set(loaded.keys), ["a", "b"], name)
            XCTAssertEqual(try XCTUnwrap(loaded["a"]).shape, [2, 3], name)
            XCTAssertEqual(try XCTUnwrap(loaded["a"]).asArray(Float.self), [1, 2, 3, 4, 5, 6], name)
            XCTAssertEqual(try XCTUnwrap(loaded["b"]).asArray(Float.self), [10, 20], name)
        }
    }

    func testLoaderRefusesMissingAndNonSafetensorsFilesWithAWeightsError() throws {
        XCTAssertThrowsError(try loadSafetensors(tempDir.appendingPathComponent("nope"))) { XCTAssertTrue($0 is QISWeightsError) }
        let notTensors = try touch("garbage", "this is not a safetensors file at all")
        XCTAssertThrowsError(try loadSafetensors(notTensors)) { XCTAssertTrue($0 is QISWeightsError, "\($0)") }
    }

    func testWeightStoreAndShardLoaderReadExtensionLessFiles() throws {
        let w = MLXRandom.normal([4, 8]).asType(.float32)
        let plain = tempDir.appendingPathComponent("blobs/0123abcd")
        try writeSyntheticSafetensors(to: plain, entries: [("layers.0.w", .f32, w)])
        let store = try WeightStore(safetensors: plain)
        XCTAssertEqual(try store.take("layers.0.w").shape, [4, 8])
        try store.finish()
    }

    /// I4: the MLX extension-dispatching loaders are named in exactly one engine source file.
    func testNoEngineSourceOutsideTheLoaderCallsTheMlxLoaders() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // QISEngineTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // engine
            .appendingPathComponent("Sources", isDirectory: true)
        let fm = FileManager.default
        let enumerator = try XCTUnwrap(fm.enumerator(at: sources, includingPropertiesForKeys: nil))
        var offenders: [String] = []
        var scanned = 0
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            scanned += 1
            let text = try String(contentsOf: url, encoding: .utf8)
            let isLoader = url.lastPathComponent == "Loader.swift"
            if text.contains("QISConvertedModel(directory") { offenders.append("\(url.lastPathComponent): QISConvertedModel(directory") }
            for (n, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                // Code only: drop everything from the first `//` (comments and doc comments may name the loaders).
                let code = line.range(of: "//").map { String(line[line.startIndex ..< $0.lowerBound]) } ?? String(line)
                if (code.contains("loadArrays(") || code.contains("loadArraysAndMetadata(")) && !isLoader {
                    offenders.append("\(url.lastPathComponent):\(n + 1)")
                }
            }
        }
        XCTAssertGreaterThan(scanned, 50, "the scan found the engine sources")
        XCTAssertEqual(Set(offenders), [], "MLX loaders / converted-directory handle outside the single loader")
        // The loader itself must not use them either (it goes to mlx_load_safetensors).
        let loader = try String(contentsOf: sources.appendingPathComponent("QISEngine/Core/Loader.swift"), encoding: .utf8)
        XCTAssertTrue(loader.contains("mlx_load_safetensors"))
        let loaderCode = loader.split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }.joined(separator: "\n")
        XCTAssertFalse(loaderCode.contains("loadArrays("))
    }

    // MARK: - bits / groupSize are facts about the tensors

    private func writeQuantizedShard(to url: URL, bits: Int, groupSize: Int) throws {
        let w = MLXRandom.normal([64, 128]).asType(.bfloat16)
        let q = QISQuantizationPredicate.quantizeWeight(w, bits: bits, groupSize: groupSize)
        try writeSyntheticSafetensors(to: url, entries: [
            ("layers.0.q_proj.weight", .u32, q.wq),
            ("layers.0.q_proj.scales", .bf16, q.scales),
            ("layers.0.q_proj.biases", .bf16, q.biases),
            ("norm.weight", .bf16, MLXRandom.normal([64]).asType(.bfloat16)),
        ])
    }

    func testQuantizationFactsAreCheckedAgainstTheScalesShape() throws {
        let shard = tempDir.appendingPathComponent("blobs/quantized-no-extension")
        try writeQuantizedShard(to: shard, bits: 8, groupSize: 64)

        let ok = try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [shard], bits: 8, groupSize: 64)
        XCTAssertEqual(ok.allKeys, ["layers.0.q_proj.weight", "norm.weight"])

        for (bits, group) in [(4, 64), (6, 64), (8, 32), (8, 128)] {
            XCTAssertThrowsError(
                try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [shard], bits: bits, groupSize: group), "\(bits)/\(group)"
            ) { error in
                XCTAssertTrue(error is QISWeightsError, "\(error)")
                XCTAssertTrue("\(error)".contains("\(bits)-bit, group \(group)"), "\(error)")
                XCTAssertTrue("\(error)".contains("layers.0.q_proj"), "\(error)")
            }
        }
        // Another valid combination is accepted when the tensors really are that: 4-bit, group 32.
        let shard4 = tempDir.appendingPathComponent("blobs/q4")
        try writeQuantizedShard(to: shard4, bits: 4, groupSize: 32)
        XCTAssertNoThrow(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [shard4], bits: 4, groupSize: 32))
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [shard4], bits: 4, groupSize: 64))
    }

    func testAJobThatSaysQuantizedButShipsDenseWeightsIsRefused() throws {
        let dense = tempDir.appendingPathComponent("blobs/dense")
        try writeSyntheticSafetensors(to: dense, entries: [("layers.0.q_proj.weight", .bf16, MLXRandom.normal([64, 128]).asType(.bfloat16))])
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [dense], bits: 8, groupSize: 64)) {
            XCTAssertTrue($0 is QISWeightsError)
            XCTAssertTrue("\($0)".contains("no quantized Linear"), "\($0)")
        }
    }

    func testRewriterChecksQuantizationFactsFromTheHeadersOnly() throws {
        let shard = tempDir.appendingPathComponent("blobs/gemma-shard")
        let w = MLXRandom.normal([64, 128]).asType(.bfloat16)
        let q = QISQuantizationPredicate.quantizeWeight(w, bits: 8, groupSize: 64)
        try writeSyntheticSafetensors(to: shard, entries: [
            ("model.language_model.layers.0.self_attn.q_proj.weight", .u32, q.wq),
            ("model.language_model.layers.0.self_attn.q_proj.scales", .bf16, q.scales),
            ("model.language_model.layers.0.self_attn.q_proj.biases", .bf16, q.biases),
        ])
        XCTAssertNoThrow(try PromptRewriterSession.verifyQuantizationHeaders([shard], bits: 8, groupSize: 64))
        XCTAssertThrowsError(try PromptRewriterSession.verifyQuantizationHeaders([shard], bits: 4, groupSize: 64)) {
            XCTAssertTrue($0 is QISWeightsError)
        }
        XCTAssertThrowsError(try PromptRewriterSession.verifyQuantizationHeaders([shard], bits: 8, groupSize: 32))
    }

    // MARK: - View directory (D9)

    func testViewDirectoryIsCreatedWithSymlinksAndRemoved() throws {
        let target = try touch("blobs/shard-blob", "payload")
        let root = tempDir.appendingPathComponent("engine-tmp", isDirectory: true)
        let view = try ViewDirectory(key: "rewriter", links: ["model-00001.safetensors": target, "sub/config.json": target], root: root)

        XCTAssertEqual(view.url, root.appendingPathComponent("views/rewriter", isDirectory: true))
        var isDir: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: view.url.path, isDirectory: &isDir))
        XCTAssertTrue(isDir.boolValue)
        let link = view.url.appendingPathComponent("model-00001.safetensors")
        XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: link.path), target.path)
        XCTAssertEqual(try String(contentsOf: link, encoding: .utf8), "payload")
        XCTAssertEqual(try String(contentsOf: view.url.appendingPathComponent("sub/config.json"), encoding: .utf8), "payload")

        view.remove()
        XCTAssertFalse(FileManager.default.fileExists(atPath: view.url.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: target.path), "removing the view never touches the blobs")
        view.remove() // idempotent
    }

    func testViewDirectoryRemovedOnReleaseAndByRemoveAll() throws {
        let target = try touch("blobs/t")
        let root = tempDir.appendingPathComponent("engine-tmp2", isDirectory: true)
        var path: String?
        do {
            let view = try ViewDirectory(key: "a", links: ["f": target], root: root)
            path = view.url.path
            XCTAssertTrue(FileManager.default.fileExists(atPath: view.url.path))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: try XCTUnwrap(path)), "released view is removed")

        let kept = try ViewDirectory(key: "b", links: ["f": target], root: root)
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.url.path))
        ViewDirectory.removeAll(root: root)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path), "engine exit removes every view")

        XCTAssertThrowsError(try ViewDirectory(key: "c", links: ["../escape": target], root: root))
        XCTAssertThrowsError(try ViewDirectory(key: "c", links: ["/abs": target], root: root))
    }

    func testRewriterViewFlattensModelAndTokenizerAndRefusesNameCollisions() throws {
        let b = try touch("blobs/b")
        let ok = ModelFiles([
            "model/config.json": b, "model/model-00001-of-00002.safetensors": b, "tokenizer/tokenizer.json": b,
            "tokenizer/tokenizer_config.json": b, "LICENSE": b,
        ])
        XCTAssertEqual(try PromptRewriterSession.viewLinks(ok).keys.sorted(), [
            "config.json", "model-00001-of-00002.safetensors", "tokenizer.json", "tokenizer_config.json",
        ])
        let clash = ModelFiles(["model/config.json": b, "tokenizer/config.json": b])
        XCTAssertThrowsError(try PromptRewriterSession.viewLinks(clash)) { XCTAssertTrue("\($0)".contains("config.json")) }
    }

    /// A header-only safetensors file holding one 1-element F32 tensor per name.
    private func shard(_ name: String, tensors: [String]) throws -> URL {
        var header: [String: Any] = [:]
        for (i, t) in tensors.enumerated() { header[t] = ["dtype": "F32", "shape": [1], "data_offsets": [i * 4, i * 4 + 4]] }
        let json = try JSONSerialization.data(withJSONObject: header)
        var data = Data(withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) })
        data.append(json)
        data.append(Data(count: tensors.count * 4))
        let u = tempDir.appendingPathComponent(name)
        try data.write(to: u)
        return u
    }

    func testRewriterDropsTheMTPDraftHeadShardAndItsIndex() throws {
        let b = try touch("blobs/b")
        let body = try shard("body.safetensors", tensors: ["language_model.model.layers.0.mlp.up_proj.weight"])
        let head = try shard("head.safetensors", tensors: ["language_model.mtp.pre_projection.weight", "language_model.mtp.model.norm.weight"])
        let links: [String: URL] = [
            "config.json": b, "model-00001-of-00001.safetensors": body, "model-mtp.safetensors": head,
            "model.safetensors.index.json": b, "tokenizer.json": b,
        ]
        XCTAssertEqual(try PromptRewriterSession.withoutDraftHead(links).keys.sorted(), [
            "config.json", "model-00001-of-00001.safetensors", "tokenizer.json",
        ])
        // no draft head: the index stays
        let plain = links.filter { $0.key != "model-mtp.safetensors" }
        XCTAssertEqual(try PromptRewriterSession.withoutDraftHead(plain).keys.sorted(), plain.keys.sorted())
        // a shard mixing head and backbone tensors is refused, not half-loaded
        let mixed = try shard("mixed.safetensors", tensors: ["language_model.mtp.model.norm.weight", "language_model.model.norm.weight"])
        XCTAssertThrowsError(try PromptRewriterSession.withoutDraftHead(["model-mtp.safetensors": mixed])) {
            XCTAssertTrue("\($0)".contains("mixes"))
        }
    }

    // MARK: - Tokenizers from data

    func testTokenizerBuiltFromFilesWithoutAFolder() throws {
        // A minimal BPE tokenizer (a, b, and the merge "a b"); the files have hash names and live in different folders.
        let tokenizerJSON = """
        {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
         "pre_tokenizer":null,"post_processor":null,"decoder":null,
         "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}
        """
        let files = ModelFiles([
            "tokenizer/tokenizer.json": try touch("blobs/aaaa", tokenizerJSON),
            "tokenizer/tokenizer_config.json": try touch("elsewhere/bbbb", "{\"tokenizer_class\":\"PreTrainedTokenizer\"}"),
        ])
        let tok = try TokenizerLoading.tokenizer(files, prefix: "tokenizer/")
        XCTAssertEqual(tok.encode(text: "abab", addSpecialTokens: false), [2, 2])
        XCTAssertEqual(tok.encode(text: "ba", addSpecialTokens: false), [1, 0])

        XCTAssertThrowsError(try TokenizerLoading.tokenizer(ModelFiles(["tokenizer/tokenizer.json": files.map["tokenizer/tokenizer.json"]!]), prefix: "tokenizer/")) {
            XCTAssertTrue("\($0)".contains("tokenizer/tokenizer_config.json"), "\($0)")
        }
    }
}
