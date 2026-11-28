import Foundation
import XCTest
@testable import QISCore

/// Records every download request and writes fake files; the text-encoder index is a realistic
/// 14-shard Qwen3-VL layout (64 language-model layers, final norm, lm_head, vision tower in the last shard).
private final class RecordingH3Downloader: WeightsDownloading, @unchecked Sendable {
    struct Call: Equatable {
        var repoID: String
        var revision: String
        var files: [String]
    }

    private let lock = NSLock()
    private var _calls: [Call] = []
    var calls: [Call] { lock.withLock { _calls } }

    func cancel() {}

    func downloadFiles(
        repoID: String,
        revision: String,
        files: [String],
        into cacheDirectory: URL,
        modelID: String,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) async throws {
        lock.withLock { _calls.append(Call(repoID: repoID, revision: revision, files: files)) }
        let snapDir = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
        for rel in files {
            let url = snapDir.appendingPathComponent(rel, isDirectory: false)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            if rel.hasSuffix("model.safetensors.index.json") {
                try H3TextEncoderFixture.indexData().write(to: url)
            } else {
                try Data("fake-source-\(rel)".utf8).write(to: url)
            }
        }
    }
}

enum H3TextEncoderFixture {
    static let prefix = "FL2VA/text_encoder"

    static func shardName(_ n: Int) -> String { String(format: "model-%05d-of-00014.safetensors", n) }

    /// Layer L lives in shard L/5+1 (layers 0-4 -> 1 ... 50-54 -> 11, 55-59 -> 12, 60-62 -> 13); layer 63 + tail in 14.
    static func indexData() throws -> Data {
        var map: [String: String] = ["model.language_model.embed_tokens.weight": shardName(1)]
        for layer in 0..<64 {
            let shard = layer == 63 ? 14 : min(13, layer / 5 + 1)
            for part in ["self_attn.q_proj.weight", "mlp.up_proj.weight", "input_layernorm.weight"] {
                map["model.language_model.layers.\(layer).\(part)"] = shardName(shard)
            }
        }
        map["model.language_model.norm.weight"] = shardName(14)
        map["lm_head.weight"] = shardName(14)
        map["model.visual.blocks.0.attn.proj.weight"] = shardName(14)
        return try JSONSerialization.data(
            withJSONObject: ["metadata": ["total_size": 1], "weight_map": map],
            options: [.sortedKeys]
        )
    }

    static var expectedShards: [String] { (1...11).map(shardName) }
}

final class H3TextEncoderOwnershipTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-h1-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func fakeEngineURL() throws -> URL {
        let productsDir = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        let alt = productsDir.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) { return alt }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    // MARK: - Settings

    func testH3TextEncoderDirectoryIsNilByDefaultAndNotWritten() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("settings.json")

        let fresh = try Settings.load(from: url)
        XCTAssertNil(fresh.h3TextEncoderDirectory)
        XCTAssertNil(fresh.h3TextEncoderDirectoryURL)
        try fresh.save(to: url)
        let text = try String(contentsOf: url, encoding: .utf8)
        XCTAssertFalse(text.contains("h3TextEncoderDirectory"))
        XCTAssertFalse(text.contains("QuantumFilmMaker"))
    }

    func testExistingH3TextEncoderDirectoryValueIsKeptAsDevSource() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("settings.json")
        try Data(#"{"h3TextEncoderDirectory": "/some/dev/FL2VA/text_encoder"}"#.utf8).write(to: url)

        let loaded = try Settings.load(from: url)
        XCTAssertEqual(loaded.h3TextEncoderDirectory, "/some/dev/FL2VA/text_encoder")
        XCTAssertEqual(loaded.h3TextEncoderDirectoryURL?.path, "/some/dev/FL2VA/text_encoder")
        try loaded.save(to: url)
        XCTAssertEqual(try Settings.load(from: url).h3TextEncoderDirectory, "/some/dev/FL2VA/text_encoder")
    }

    // MARK: - Catalogue / shard derivation

    func testCatalogueIsPinnedAndListsNoHardCodedShards() throws {
        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let rev = try XCTUnwrap(h3.externalTextEncoderRevision)
        XCTAssertNotEqual(rev, "main")
        XCTAssertEqual(rev.count, 40)
        XCTAssertTrue(rev.allSatisfy { $0.isHexDigit })
        XCTAssertEqual(h3.externalTextEncoderFiles, ["config.json", "model.safetensors.index.json"])
        XCTAssertEqual(h3.externalTextEncoderKeptLayers, 51)
    }

    func testShardsAreDerivedFromIndexOnly() throws {
        let shards = try XCTUnwrap(ExternalTextEncoderShards.neededShardNames(
            indexData: try H3TextEncoderFixture.indexData(),
            keptLayers: 51
        ))
        XCTAssertEqual(shards, H3TextEncoderFixture.expectedShards)
        let all = try XCTUnwrap(ExternalTextEncoderShards.neededShardNames(
            indexData: try H3TextEncoderFixture.indexData(),
            keptLayers: nil
        ))
        XCTAssertEqual(all.count, 14)
    }

    // MARK: - Installer

    func testInstallDownloadsIndexDerivedShardsFromPinnedRevisionAndRemovesOriginals() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let settings = Settings(modelsDirectory: root.appendingPathComponent("models").path)
        XCTAssertNil(settings.h3TextEncoderDirectory)
        XCTAssertNil(settings.sourceCacheDirectory)

        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: root.appendingPathComponent("engine.log"),
            environment: ["FAKE_ENGINE_CONVERT_DELAY_MS": "1", "FAKE_ENGINE_CONVERT_TENSORS": "2"]
        ))
        let dl = RecordingH3Downloader()
        let installer = ModelInstaller(engine: host, downloader: dl)
        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let pinned = try XCTUnwrap(h3.externalTextEncoderRevision)

        // Disk check uses the real total: one byte short is refused, with the exact needed figure.
        let footprint = try XCTUnwrap(FootprintTable.shared.footprint(modelID: "h3-image", bits: 4)).convertedBytes
        let needed = h3.downloadSizeBytes + footprint
        do {
            _ = try await installer.install(model: h3, bits: 4, settings: settings, freeBytesOverride: needed - 1)
            XCTFail("expected insufficientDiskSpace")
        } catch ModelInstallError.insufficientDiskSpace(let neededBytes, _, _) {
            XCTAssertEqual(neededBytes, needed)
        }
        XCTAssertTrue(dl.calls.isEmpty)

        let installed = try await installer.install(model: h3, bits: 4, settings: settings, freeBytesOverride: needed)
        XCTAssertEqual(installed.modelID, "h3-image")

        let teCalls = dl.calls.filter { $0.repoID == "MiniMaxAI/MiniMax-H3" }
        XCTAssertFalse(teCalls.isEmpty)
        XCTAssertTrue(teCalls.allSatisfy { $0.revision == pinned })
        // The index (and config) are requested before any shard.
        XCTAssertEqual(
            Set(teCalls.first?.files ?? []),
            Set(["\(H3TextEncoderFixture.prefix)/config.json", "\(H3TextEncoderFixture.prefix)/model.safetensors.index.json"])
        )
        let requestedShards = teCalls.flatMap(\.files).filter { $0.hasSuffix(".safetensors") }
        XCTAssertEqual(
            requestedShards.sorted(),
            H3TextEncoderFixture.expectedShards.map { "\(H3TextEncoderFixture.prefix)/\($0)" }
        )
        XCTAssertFalse(requestedShards.contains { $0.contains("-00012-") || $0.contains("-00013-") || $0.contains("-00014-") })

        let mainCalls = dl.calls.filter { $0.repoID == "MiniMaxAI/MiniMax-H3-Image" }
        XCTAssertTrue(mainCalls.allSatisfy { $0.revision == h3.snapshotRevision })

        // Originals (transformer + text encoder) are gone after the verified conversion.
        let work = settings.downloadsDirectoryURL.appendingPathComponent("h3-image", isDirectory: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: work.path))
        XCTAssertTrue(WeightsResolver.resolve(model: h3, settings: settings).isInstalled)

        // Generate request carries only the converted directory.
        let params = GenerationParameters(requestID: "h1", prompt: "a lighthouse", width: 1024, height: 1024)
        let targets = [EngineGenerateImageTarget(seed: 1, out: root.appendingPathComponent("o.png").path)]
        let req = try Catalogue.buildGenerateRequest(
            model: h3,
            parameters: params,
            weights: ResolvedWeightPaths(converted: installed.directory),
            images: targets
        )
        let json = String(decoding: try req.toJSONData(), as: UTF8.self)
        XCTAssertEqual(req.weights.converted, installed.directory.path)
        XCTAssertFalse(json.contains("textEncoder"))
        XCTAssertFalse(json.contains("text_encoder"))
        XCTAssertFalse(json.contains("QuantumFilmMaker"))

        await host.stopAndWait()
    }

    // MARK: - Live (opt-in)

    func testLivePinnedShardsExistWithExpectedSizes() async throws {
        guard ProcessInfo.processInfo.environment["QIS_LIVE_HF"] == "1" else {
            throw XCTSkip("set QIS_LIVE_HF=1 to HEAD the pinned Hugging Face shards")
        }
        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let rev = try XCTUnwrap(h3.externalTextEncoderRevision)
        let expected: [Int: Int64] = [
            1: 4_932_328_944, 2: 4_875_990_528, 3: 4_875_990_552, 4: 4_875_990_584, 5: 4_875_990_584,
            6: 4_875_990_584, 7: 4_875_990_584, 8: 4_875_990_584, 9: 4_875_990_584, 10: 4_875_990_584,
            11: 4_875_990_584, 12: 4_875_990_584, 13: 4_875_990_584, 14: 3_270_697_008,
        ]
        var token = ProcessInfo.processInfo.environment["HF_TOKEN"]
        if token == nil {
            let home = FileManager.default.homeDirectoryForCurrentUser
            token = (try? String(contentsOf: home.appendingPathComponent(".cache/huggingface/token"), encoding: .utf8))?
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let session = URLSession(configuration: .ephemeral, delegate: StripAuthOnRedirect(), delegateQueue: nil)
        func head(_ file: String) async throws -> (Int, Int64) {
            var req = URLRequest(url: URL(string: "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/\(rev)/\(H3TextEncoderFixture.prefix)/\(file)")!)
            req.httpMethod = "HEAD"
            if let token, !token.isEmpty { req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
            let (_, resp) = try await session.data(for: req)
            let http = try XCTUnwrap(resp as? HTTPURLResponse)
            return (http.statusCode, http.expectedContentLength)
        }

        for n in 1...14 {
            let (status, size) = try await head(H3TextEncoderFixture.shardName(n))
            XCTAssertEqual(status, 200, "shard \(n)")
            XCTAssertEqual(size, expected[n], "shard \(n) size")
        }
        let (cs, _) = try await head("config.json")
        let (is_, _) = try await head("model.safetensors.index.json")
        XCTAssertEqual(cs, 200)
        XCTAssertEqual(is_, 200)

        // The catalogue total equals the old all-14-shard total minus the three unused shards.
        let unused = (12...14).reduce(Int64(0)) { $0 + (expected[$1] ?? 0) }
        XCTAssertEqual(h3.downloadSizeBytes, 135_357_504_685 - unused)
    }
}

private final class StripAuthOnRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var next = request
        if request.url?.host != task.originalRequest?.url?.host {
            next.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(next)
    }
}
