import Foundation
import XCTest
@testable import QISCore
@testable import QISUI

/// The developer's custom rewriter folder (Settings → "Use custom rewriter"): the job it builds from a folder,
/// its errors on a bad folder, and the queue driving Enhance through it without the store Stylus.
@MainActor
final class CustomRewriterTests: XCTestCase {
    private var tempRoot: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-custom-rewriter-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempRoot {
            try? FileManager.default.removeItem(at: tempRoot)
        }
        try super.tearDownWithError()
    }

    private func fakeEngineURL() throws -> URL {
        let bundleDir = Bundle(for: type(of: self)).bundleURL.deletingLastPathComponent()
        let direct = bundleDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        let fallback = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/debug/FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: fallback.path) {
            return fallback
        }
        XCTFail("FakeQISEngine binary not found")
        throw NSError(domain: "CustomRewriterTests", code: 1)
    }

    /// A synthetic MLX folder: the files the job maps, named as the real Stylus quant has them.
    private func makeFolder(name: String = "model", withMarker: Bool = true, missing: [String] = []) throws -> URL {
        let folder = tempRoot.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var names = [
            "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
            "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
            "chat_template.jinja", "generation_config.json",
        ]
        if withMarker { names.append("stylus.json") }
        for fileName in names where !missing.contains(fileName) {
            let data: Data
            if fileName == "config.json" {
                data = Data(#"{"model_type":"gemma4","quantization":{"bits":8,"group_size":64,"mode":"affine"}}"#.utf8)
            } else if fileName == "stylus.json" {
                data = Data(#"{"model":"stylus-4b","version":"1.5","promptFormat":1}"#.utf8)
            } else {
                data = Data(repeating: 0x41, count: 64)
            }
            try data.write(to: folder.appendingPathComponent(fileName))
        }
        return folder
    }

    // MARK: - 1. The job built from a folder

    func testFolderBuildsTheStoreShapedJob() throws {
        let folder = try makeFolder()
        let weights = try CustomRewriterFolder.engineWeights(folder: folder)
        let model = try XCTUnwrap(weights.models.first)
        XCTAssertEqual(model.modelId, "custom-rewriter")
        XCTAssertEqual(model.variant, "q8")
        XCTAssertEqual(model.bits, 8)
        XCTAssertEqual(model.groupSize, 64)
        XCTAssertEqual(Set(model.files.keys), [
            "model/config.json",
            "model/model-00001-of-00002.safetensors",
            "model/model-00002-of-00002.safetensors",
            "model/model.safetensors.index.json",
            "model/stylus.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/chat_template.jinja",
            "tokenizer/generation_config.json",
        ])
        for (logical, path) in model.files {
            XCTAssertTrue(FileManager.default.fileExists(atPath: path), "\(logical) points at a missing file: \(path)")
        }
    }

    func testFolderWithoutMarkerAndOptionalFiles() throws {
        let folder = try makeFolder(
            name: "plain",
            withMarker: false,
            missing: ["chat_template.jinja", "generation_config.json", "model.safetensors.index.json"]
        )
        let weights = try CustomRewriterFolder.engineWeights(folder: folder)
        let model = try XCTUnwrap(weights.models.first)
        XCTAssertEqual(Set(model.files.keys), [
            "model/config.json",
            "model/model-00001-of-00002.safetensors",
            "model/model-00002-of-00002.safetensors",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ])
    }

    // MARK: - 2. Errors on a bad folder

    func testBadFoldersThrowClearErrors() throws {
        let missing = tempRoot.appendingPathComponent("nope", isDirectory: true)
        XCTAssertThrowsError(try CustomRewriterFolder.engineWeights(folder: missing)) { error in
            XCTAssertEqual(error as? CustomRewriterFolderError, .notAFolder(missing.path))
        }

        let empty = try makeFolder(name: "empty")
        try FileManager.default.removeItem(at: empty)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        XCTAssertThrowsError(try CustomRewriterFolder.engineWeights(folder: empty)) { error in
            XCTAssertEqual(error as? CustomRewriterFolderError, .missingFile("config.json", inFolder: empty.path))
        }

        let noTokenizer = try makeFolder(name: "no-tokenizer", missing: ["tokenizer.json"])
        XCTAssertThrowsError(try CustomRewriterFolder.engineWeights(folder: noTokenizer)) { error in
            XCTAssertEqual(error as? CustomRewriterFolderError, .missingFile("tokenizer.json", inFolder: noTokenizer.path))
        }

        let noWeights = try makeFolder(
            name: "no-weights",
            missing: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        )
        XCTAssertThrowsError(try CustomRewriterFolder.engineWeights(folder: noWeights)) { error in
            XCTAssertEqual(error as? CustomRewriterFolderError, .missingFile("*.safetensors", inFolder: noWeights.path))
        }
    }

    // MARK: - 3. The queue drives Enhance through the folder (no store Stylus installed)

    func testQueueRewritesThroughTheCustomFolder() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        // No stylus install: the custom folder is the only rewriter.

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let logFile = tempRoot.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_LOG_FILE": logFile.path]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        let folder = try makeFolder()
        queue.customRewriter = {
            do { return .success(try CustomRewriterFolder.engineWeights(folder: folder)) }
            catch let error as CustomRewriterFolderError { return .failure(error) }
            catch { return .failure(.notAFolder(folder.path)) }
        }
        try queue.start()

        let proj = try store.createProject(title: "Custom Rewriter")
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "a red ceramic mug",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 3,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed)
        XCTAssertNotNil(done.rewrittenPrompt)
        XCTAssertNil(done.rewriteError)

        // The engine received a rewrite whose model entry is the folder job.
        let lines = try String(contentsOf: logFile, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        let rewriteLine = try XCTUnwrap(lines.first { $0["cmd"] as? String == "rewrite" }, "no rewrite request logged")
        let weightsObj = try XCTUnwrap(rewriteLine["weights"] as? [String: Any])
        let modelsValue = try XCTUnwrap(weightsObj["models"] as? [[String: Any]])
        let entry = try XCTUnwrap(modelsValue.first)
        XCTAssertEqual(entry["modelId"] as? String, "custom-rewriter")
        XCTAssertEqual(entry["bits"] as? Int, 8)
        XCTAssertEqual(entry["groupSize"] as? Int, 64)

        await queue.shutdown()
    }

    // MARK: - 4. A bad folder fails the job with its message (krea2 keeps the original prompt)

    func testQueueFailsTheRewriteWhenTheCustomFolderIsBad() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_LOG_FILE": tempRoot.appendingPathComponent("requests.jsonl").path]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        let bad = tempRoot.appendingPathComponent("bad", isDirectory: true)
        queue.customRewriter = { .failure(.notAFolder(bad.path)) }
        try queue.start()

        let proj = try store.createProject(title: "Bad Custom Rewriter")
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "a red ceramic mug",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 3,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "a prose model keeps generating with the original prompt")
        let error = try XCTUnwrap(done.rewriteError)
        XCTAssertTrue(error.contains(bad.path), "the job must carry the folder's error: \(error)")

        await queue.shutdown()
    }
}