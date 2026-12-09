import CryptoKit
import Foundation
import QuantumModels
import QuantumStore
import XCTest
@testable import QISCore

/// Anima converted on this Mac, through the Models sheet's own controller (`AppModels`): licence → download → engine `convert`
/// → manifest → register → clean-up. FakeQISEngine + in-memory transport + temp store: no network, no weights, no GPU.
@MainActor
final class LocalConversionTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-localconv-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    // MARK: - Rig

    @MainActor private struct Rig {
        let env: TestStoreEnv
        let host: EngineHost
        let log: URL
        var models: AppModels { env.source.models }
        func requests() -> [[String: Any]] {
            guard let text = try? String(contentsOf: log, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        }
        /// Everything in the store's tmp (files and folders).
        func tmpEntries() -> [String] {
            ((try? FileManager.default.contentsOfDirectory(atPath: env.store.layout.tmpDir.path)) ?? []).sorted()
        }
        func blobFiles() -> [String] {
            var out: [String] = []
            if let e = FileManager.default.enumerator(at: env.store.layout.blobsDir, includingPropertiesForKeys: [.isRegularFileKey]) {
                for case let u as URL in e where (try? u.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true { out.append(u.lastPathComponent) }
            }
            return out
        }
    }

    private func fakeEngineURL() throws -> URL {
        let direct = Bundle(for: Self.self).bundleURL.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private func makeRig(engineEnv: [String: String] = [:], bindEngine: Bool = true) async throws -> Rig {
        let env = try await TestStoreEnv.make()
        let log = tmp.appendingPathComponent("requests-\(UUID().uuidString.prefix(6)).jsonl")
        var environment = ["FAKE_ENGINE_LOG_FILE": log.path, "FAKE_ENGINE_CONVERT_DELAY_MS": "5"]
        environment.merge(engineEnv) { _, new in new }
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: tmp.appendingPathComponent("engine.log"), environment: environment))
        if bindEngine { env.source.bind(engine: host) }
        return Rig(env: env, host: host, log: log)
    }

    private func rowId(_ rig: Rig) throws -> String { try XCTUnwrap(rig.models.rows.first { $0.modelIds.contains("anima") }).id }

    private func waitFor(_ what: String, seconds: Double = 20, file: StaticString = #filePath, line: UInt = #line, _ cond: @MainActor () -> Bool) async {
        let end = Date().addingTimeInterval(seconds)
        while !cond(), Date() < end { try? await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(cond(), "timed out waiting for \(what)", file: file, line: line)
    }

    /// Get → (licence step) → accept; returns when the install task has ended.
    private func getAndAccept(_ rig: Rig, wait: Bool = true) async throws {
        let m = rig.models
        m.get(try rowId(rig))
        await waitFor("the licence step") { m.licenseRequest != nil }
        m.acceptLicense()
        if wait { await m.waitForInstall() }
    }

    private func installedAnima(_ rig: Rig) async throws -> InstalledModel? {
        try await rig.env.store.installs().installed.first { $0.modelId == "anima" }
    }

    private func assertNothingInstalled(_ rig: Rig, file: StaticString = #filePath, line: UInt = #line) async throws {
        let installs = try await rig.env.store.installs()
        XCTAssertTrue(installs.installed.filter { $0.modelId == "anima" }.isEmpty, "anima must not be installed", file: file, line: line)
        XCTAssertTrue(installs.requirements.filter { $0.modelId == "anima" }.isEmpty, "no requirement recorded", file: file, line: line)
        XCTAssertEqual(rig.tmpEntries(), [], "tmp must be empty: originals, output and part files are gone", file: file, line: line)
        XCTAssertEqual(rig.blobFiles(), [], "no blob was published", file: file, line: line)
        XCTAssertNil(rig.models.rows.first { $0.modelIds.contains("anima") }?.installedVariant, file: file, line: line)
    }

    private func assertGolden(_ value: [String: Any], _ name: String, file: StaticString = #filePath, line: UInt = #line) throws {
        let url = URL(fileURLWithPath: "\(file)").deletingLastPathComponent().appendingPathComponent("Goldens/\(name).json")
        let expected = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? NSDictionary
        let actual = try JSONSerialization.jsonObject(with: JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])) as? NSDictionary
        XCTAssertEqual(expected, actual, "job differs from the A1b golden \(name)", file: file, line: line)
    }

    // MARK: - The row

    func testAnimaIsAConversionRowWithTheConverterFacts() async throws {
        let rig = try await makeRig(); defer { rig.env.cleanUp() }
        let row = try XCTUnwrap(rig.models.rows.first { $0.modelIds.contains("anima") })
        XCTAssertTrue(row.inCatalogue && row.isLocalConversion)
        XCTAssertEqual(row.title, "Anima")
        XCTAssertEqual(row.variants, [.q8, .q6], "the engine converts Anima at 8 or 6 bits only")
        XCTAssertEqual(row.sizes[.q8], 5_474_295_783, "produced bytes at 8 bits (footprints.json, measured)")
        XCTAssertEqual(row.sizes[.q6], 4_386_069_623)
        XCTAssertEqual(row.downloadSizes[.q8], TestStoreEnv.animaSource.downloadBytes)
        XCTAssertEqual(row.licenseNames, ["CircleStone Labs Non-Commercial License v1.2"])
        XCTAssertNil(row.installedVariant)
        XCTAssertEqual(rig.models.action(for: row), .get)
        XCTAssertEqual(row.section, "Image models")
    }

    func testProducedBytesFormulaAndTheRealPinnedDownload() throws {
        let table = FootprintTable.shared
        XCTAssertEqual(AnimaConverter.producedBytes(bits: 8, footprints: table), 5_474_295_783)
        XCTAssertEqual(AnimaConverter.producedBytes(bits: 6, footprints: table), 4_386_069_623)
        // A width the table lacks: linear through the 8- and 6-bit points, (5 474 295 783 − 4 386 069 623) / 2 = 544 113 080 per bit.
        XCTAssertEqual(AnimaConverter.producedBytes(bits: 4, footprints: table), 5_474_295_783 - 4 * 544_113_080)
        let real = UpstreamSource.anima
        XCTAssertEqual(real.downloadBytes, 9_824_274_666, "= the former catalogue's 9 824 256 407 + the 18 259 B licence text")
        XCTAssertEqual(real.files.count, 11)
        XCTAssertTrue(real.files.allSatisfy { $0.sha256.count == 64 && $0.sha256.allSatisfy { "0123456789abcdef".contains($0) } && $0.revision.count == 40 })
        XCTAssertEqual(real.engineFiles.map(\.path).sorted(), [
            "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors", "split_files/diffusion_models/anima-turbo-v1.0.safetensors",
            "split_files/text_encoders/qwen_3_06b_base.safetensors", "t5_tokenizer/tokenizer.json", "t5_tokenizer/tokenizer_config.json",
            "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
            "vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
        XCTAssertEqual(real.files.first { $0.path == "LICENSE.md" }?.repo, "circlestone-labs/Anima")
        XCTAssertEqual(try real.files[1].url().absoluteString,
                       "https://huggingface.co/circlestone-labs/Anima/resolve/6e0b2da2112573380abfb6a1435a60a994b254f2/split_files/diffusion_models/anima-aesthetic-v1.1.safetensors")
        XCTAssertEqual(real.pageURL.absoluteString, "https://huggingface.co/circlestone-labs/Anima")
    }

    // MARK: - End to end

    func testEndToEndInstallThenTheGoldenJobsForBothVariants() async throws {
        let rig = try await makeRig(engineEnv: ["FAKE_ENGINE_CONVERT_DELAY_MS": "30"]); defer { rig.env.cleanUp() }
        let m = rig.models
        let id = try rowId(rig)
        let phases = LockedBox<Set<String>>([])
        let watcher = Task { @MainActor in
            while !Task.isCancelled {
                if case .downloading(let p)? = m.activities[id] { phases.set(phases.get().union([p.phase == .converting ? "converting" : "downloading"])) }
                try? await Task.sleep(for: .milliseconds(2))
            }
        }
        // Licence first: nothing is downloaded, converted or recorded before the user accepts.
        m.get(id)
        await waitFor("the licence step") { m.licenseRequest != nil }
        let request = try XCTUnwrap(m.licenseRequest)
        XCTAssertEqual(request.content.licenseName, "CircleStone Labs Non-Commercial License v1.2")
        XCTAssertEqual(request.content.label, "Non-commercial")
        XCTAssertEqual(request.content.licenseURL?.absoluteString, "https://example.test/anima", "the link to the upstream licence page")
        XCTAssertEqual(request.content.acceptTitle, "Accept & Convert")
        XCTAssertTrue(request.content.converted)
        XCTAssertEqual(rig.host.starts, 0, "the engine is not started before the user accepts")
        for f in TestStoreEnv.animaSource.files { XCTAssertTrue(rig.env.transport.calls(to: try f.url().absoluteString).isEmpty, "\(f.path) fetched before the licence was accepted") }
        let before = try await rig.env.store.installs()
        XCTAssertTrue(before.installed.isEmpty && before.requirements.isEmpty)

        m.acceptLicense()
        await m.waitForInstall()
        watcher.cancel()
        await rig.env.source.reload()
        XCTAssertNil(m.activities[id], "no failure: \(String(describing: m.activities[id]))")
        XCTAssertEqual(phases.get(), ["downloading", "converting"], "progress names both phases")

        // What the engine was asked (A1a `convert` contract): upstream files by path, no variant, the pins as provenance.
        let convert = try XCTUnwrap(rig.requests().first { $0["cmd"] as? String == "convert" })
        XCTAssertEqual(convert["family"] as? String, "anima")
        XCTAssertEqual(convert["modelId"] as? String, "anima")
        XCTAssertEqual(convert["bits"] as? Int, 8)
        XCTAssertNil(convert["variant"])
        XCTAssertEqual(convert["sourceRepo"] as? String, TestStoreEnv.animaSource.repo)
        XCTAssertEqual(convert["sourceRevision"] as? String, TestStoreEnv.animaSource.revision)
        let sent = try XCTUnwrap((convert["weights"] as? [String: Any])?["files"] as? [String: String])
        XCTAssertEqual(Set(sent.keys), Set(TestStoreEnv.animaSource.engineFiles.map(\.path)), "the licence text is not an engine file")
        XCTAssertTrue(sent.values.allSatisfy { $0.hasPrefix(rig.env.store.layout.tmpDir.path) }, "originals live in the store's tmp")
        XCTAssertTrue((convert["out"] as? String ?? "").hasPrefix(rig.env.store.layout.tmpDir.path))

        // Installed like any model, under this app's requirement, licence acceptance recorded.
        let found = try await installedAnima(rig)
        let record = try XCTUnwrap(found)
        XCTAssertEqual(record.origin, .localConversion)
        XCTAssertEqual(record.variant, .q8)
        XCTAssertEqual(record.licenseId, "circlestone-labs-nc-1.2")
        XCTAssertNotNil(record.licenseAcceptedAt)
        let installs = try await rig.env.store.installs()
        XCTAssertTrue(installs.requirements.contains { $0.app == TestStoreEnv.bundle && $0.modelId == "anima" && $0.variant == .q8 })
        XCTAssertEqual(m.row(id)?.installedVariant, .q8)
        // Cleanup: originals and the converter's output are gone; only the published blobs remain.
        XCTAssertEqual(rig.tmpEntries(), [])

        // The produced manifest.
        let manifestURL = rig.env.store.layout.manifestURL(modelId: "anima", variant: .q8, release: 1)
        let manifestData = try Data(contentsOf: manifestURL)
        let manifest = try ModelManifest.decode(from: manifestData)
        try manifest.validate()
        XCTAssertEqual(manifest.origin, .localConversion)
        XCTAssertNil(manifest.source)
        XCTAssertEqual(manifest.engine, Engine(family: "anima", formatVersion: 2, predicateVersion: 1))
        XCTAssertEqual(manifest.quantization?.bits, 8)
        XCTAssertEqual(manifest.quantization?.groupSize, 64)
        XCTAssertEqual(manifest.provenance.sourceRepo, TestStoreEnv.animaSource.repo)
        XCTAssertEqual(manifest.provenance.sourceRevision, TestStoreEnv.animaSource.revision)
        XCTAssertEqual(Set(manifest.components.keys), ["text_encoder", "text_conditioner", "transformer_aesthetic", "transformer_turbo", "vae", "tokenizer", "t5_tokenizer"])
        XCTAssertTrue(manifest.components.values.allSatisfy { $0.from == nil }, "Anima has no `from` component (H3-Image's encoder would)")
        XCTAssertEqual(manifest.quantization?.componentPrecision, [
            "text_encoder": .q8, "text_conditioner": .bf16, "transformer_aesthetic": .q8, "transformer_turbo": .q8,
            "vae": .bf16, "tokenizer": Precision.none, "t5_tokenizer": Precision.none])
        XCTAssertEqual(Set(manifest.files.keys), ["LICENSE", "NOTICE"])
        XCTAssertEqual(manifest.files["LICENSE"]?.sha256, TestStoreEnv.animaSource.files.first { $0.path == "LICENSE.md" }?.sha256, "LICENSE is the pinned upstream text")
        XCTAssertEqual(manifest.license.id, "circlestone-labs-nc-1.2")
        XCTAssertEqual(manifest.license.acceptance, .clickThrough)
        XCTAssertEqual(manifest.license.file, "LICENSE"); XCTAssertEqual(manifest.license.notice, "NOTICE")
        XCTAssertEqual(manifest.requires.storeClient, 1)
        XCTAssertEqual(manifest.totalBytes, manifest.components.values.flatMap(\.files).reduce(0) { $0 + $1.bytes } + manifest.files.values.reduce(0) { $0 + $1.bytes })
        if let dir = ProcessInfo.processInfo.environment["QIS_A1C_MANIFEST_DIR"] {   // the report's copy of the produced manifest
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try manifestData.write(to: URL(fileURLWithPath: dir).appendingPathComponent("anima-q8.quantum-model.json"))
        }

        // The generate job for each toggle position = the A1b golden, modulo blob paths and the two licence files the golden's
        // hand-built manifest did not have.
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))
        for variant in ["aesthetic", "turbo"] {
            let need = try XCTUnwrap(ModelNeed.generation(anima, variant: variant))
            let lease = try await rig.env.source.acquire(need)
            let req = try Catalogue.buildGenerateRequest(
                model: anima, parameters: GenerationParameters(requestID: "a-\(variant)", prompt: "a red mug", width: 1024, height: 1024, variant: variant),
                weights: try lease.engineWeights(), images: [EngineGenerateImageTarget(seed: 7, out: "/tmp/a.png")])
            let json = try req.toJSONDictionary()
            var models = try XCTUnwrap((json["weights"] as? [String: Any])?["models"] as? [[String: Any]])
            XCTAssertEqual(models.count, 1)
            var files = try XCTUnwrap(models[0]["files"] as? [String: String])
            for (logical, path) in files {
                XCTAssertTrue(path.hasPrefix(rig.env.root.path), "\(logical) is a store blob")
                let bytes = try Data(contentsOf: URL(fileURLWithPath: path))
                if logical == "LICENSE" {
                    XCTAssertEqual(bytes, TestStoreEnv.upstreamData(try XCTUnwrap(TestStoreEnv.animaSource.files.first { $0.path == "LICENSE.md" })))
                } else if logical == "NOTICE" {
                    XCTAssertTrue(String(decoding: bytes, as: UTF8.self).contains("Built on NVIDIA Cosmos"))
                } else {
                    let component = String(logical.split(separator: "/")[0])
                    XCTAssertEqual(bytes, Data("fake-anima-q8-\(component)".utf8), "\(logical): the converter's output")
                }
            }
            files["LICENSE"] = nil; files["NOTICE"] = nil
            for k in files.keys { files[k] = "<blob>" }
            models[0]["files"] = files
            try assertGolden(["cmd": json["cmd"] as Any, "family": json["family"] as Any, "variant": json["variant"] as Any,
                              "steps": json["steps"] as Any, "weights": ["models": models]], "anima-\(variant)")
            await lease.release()
        }
        await rig.host.stopAndWait()
    }

    // MARK: - Cancel

    func testCancelDuringTheDownloadInstallsNothingAndLeavesNoFiles() async throws {
        let rig = try await makeRig(); defer { rig.env.cleanUp() }
        let source = TestStoreEnv.animaSource
        let dit = try XCTUnwrap(source.files.first { $0.path.hasSuffix("anima-aesthetic-v1.1.safetensors") })
        let url = try dit.url().absoluteString
        rig.env.transport.pauseOnce(url, afterBytes: 10_000)   // stalls mid-file until the consumer cancels
        try await getAndAccept(rig, wait: false)
        await waitFor("the DiT download to start") { !rig.env.transport.calls(to: url).isEmpty }
        try? await Task.sleep(for: .milliseconds(50))
        XCTAssertFalse(rig.tmpEntries().isEmpty, "originals are in tmp while downloading")
        rig.models.cancel()
        await rig.models.waitForInstall()
        try await assertNothingInstalled(rig)
        XCTAssertEqual(rig.host.starts, 0, "the engine never ran")
        XCTAssertTrue(rig.requests().isEmpty)
        XCTAssertNil(rig.models.activities[try rowId(rig)], "cancel is not a failure")
    }

    func testCancelDuringTheConversionIsForwardedToTheEngineAndLeavesNothing() async throws {
        let rig = try await makeRig(engineEnv: ["FAKE_ENGINE_CONVERT_DELAY_MS": "150"]); defer { rig.env.cleanUp() }
        let m = rig.models
        let id = try rowId(rig)
        try await getAndAccept(rig, wait: false)
        await waitFor("conversion progress") {
            if case .downloading(let p)? = m.activities[id] { return p.phase == .converting && p.doneBytes > 0 } else { return false }
        }
        XCTAssertTrue(rig.host.isConverting)
        XCTAssertFalse(rig.tmpEntries().isEmpty, "originals and the engine's partial output are in tmp")
        m.cancel()
        await m.waitForInstall()
        try await assertNothingInstalled(rig)
        let cmds = rig.requests().map { $0["cmd"] as? String ?? "?" }
        XCTAssertEqual(cmds.filter { $0 == "convert" }.count, 1)
        let convertID = try XCTUnwrap(rig.requests().first { $0["cmd"] as? String == "convert" }?["id"] as? String)
        XCTAssertTrue(rig.requests().contains { $0["cmd"] as? String == "cancel" && $0["id"] as? String == convertID }, "the engine received `cancel` for the convert id")
        XCTAssertNil(m.activities[id])
        XCTAssertFalse(rig.host.isConverting)
        await rig.host.stopAndWait()
    }

    // MARK: - Failures

    func testShaMismatchOnAnUpstreamFileFailsKeepsNothingAndRetrySucceeds() async throws {
        let rig = try await makeRig(); defer { rig.env.cleanUp() }
        let source = TestStoreEnv.animaSource
        let victim = try XCTUnwrap(source.files.first { $0.path == "tokenizer/tokenizer.json" })
        let url = try victim.url().absoluteString
        var bad = TestStoreEnv.upstreamData(victim); bad[bad.startIndex] ^= 0xFF   // same size, other bytes
        rig.env.transport.register(url, bad)
        try await getAndAccept(rig)
        let id = try rowId(rig)
        guard case .issue(.failed(let message))? = rig.models.activities[id] else { return XCTFail("expected a failure, got \(String(describing: rig.models.activities[id]))") }
        XCTAssertTrue(message.contains("tokenizer/tokenizer.json") && message.contains("SHA-256"), message)
        try await assertNothingInstalled(rig)
        XCTAssertEqual(rig.host.starts, 0, "no conversion starts on bad input")
        // Retry = Get again, with the right bytes now.
        rig.env.transport.register(url, TestStoreEnv.upstreamData(victim))
        try await getAndAccept(rig)
        XCTAssertEqual(rig.models.row(id)?.installedVariant, .q8)
        XCTAssertEqual(rig.tmpEntries(), [])
        await rig.host.stopAndWait()
    }

    func testAShortUpstreamFileFailsOnSize() async throws {
        let rig = try await makeRig(); defer { rig.env.cleanUp() }
        let victim = try XCTUnwrap(TestStoreEnv.animaSource.files.first { $0.path == "vae/config.json" })
        rig.env.transport.register(try victim.url().absoluteString, TestStoreEnv.upstreamData(victim).prefix(10))
        try await getAndAccept(rig)
        guard case .issue(.failed(let message))? = rig.models.activities[try rowId(rig)] else { return XCTFail("expected a failure") }
        XCTAssertTrue(message.contains("vae/config.json"), message)
        try await assertNothingInstalled(rig)
    }

    func testAConverterOutputWithAWrongSha256IsRefusedAndNothingIsKept() async throws {
        let rig = try await makeRig(engineEnv: ["FAKE_ENGINE_CONVERT_MODE": "corrupt_sha"]); defer { rig.env.cleanUp() }
        try await getAndAccept(rig)
        guard case .issue(.failed)? = rig.models.activities[try rowId(rig)] else { return XCTFail("expected a failure") }
        try await assertNothingInstalled(rig)
        XCTAssertFalse(rig.host.isConverting)
        await rig.host.stopAndWait()
    }

    func testAnEngineErrorIsTheFailureMessageAndTmpIsClean() async throws {
        let rig = try await makeRig(engineEnv: ["FAKE_ENGINE_CONVERT_MODE": "fail", "FAKE_ENGINE_ERROR_MESSAGE": "out of memory"]); defer { rig.env.cleanUp() }
        try await getAndAccept(rig)
        guard case .issue(.failed(let message))? = rig.models.activities[try rowId(rig)] else { return XCTFail("expected a failure") }
        XCTAssertTrue(message.contains("The conversion failed"), message)
        try await assertNothingInstalled(rig)
        await rig.host.stopAndWait()
    }

    func testNoEngineBoundIsAFailureNotACrash() async throws {
        let rig = try await makeRig(bindEngine: false); defer { rig.env.cleanUp() }
        try await getAndAccept(rig)
        guard case .issue(.failed(let message))? = rig.models.activities[try rowId(rig)] else { return XCTFail("expected a failure") }
        XCTAssertEqual(message, LocalConversionFailure.engineUnavailable.errorDescription)
        try await assertNothingInstalled(rig)
    }

    // MARK: - Removal

    func testRemovalFreesTheConvertedModelCompletely() async throws {
        let rig = try await makeRig(); defer { rig.env.cleanUp() }
        try await getAndAccept(rig)
        let m = rig.models
        let id = try rowId(rig)
        XCTAssertEqual(m.row(id)?.installedVariant, .q8)
        XCTAssertFalse(rig.blobFiles().isEmpty)
        m.requestRemoval(id)
        let prompt = try XCTUnwrap(m.removalPrompt)
        XCTAssertEqual(prompt.title, "Anima")
        let result = try await m.confirmRemoval()
        XCTAssertNotNil(result)
        await rig.env.source.reload()
        XCTAssertNil(m.row(id)?.installedVariant)
        let installs = try await rig.env.store.installs()
        XCTAssertTrue(installs.installed.filter { $0.modelId == "anima" }.isEmpty)
        XCTAssertTrue(installs.requirements.filter { $0.modelId == "anima" }.isEmpty)
        XCTAssertEqual(rig.blobFiles(), [], "garbage collection freed every blob of the model")
        XCTAssertFalse(FileManager.default.fileExists(atPath: rig.env.store.layout.manifestURL(modelId: "anima", variant: .q8, release: 1).path))
        XCTAssertEqual(rig.tmpEntries(), [])
        await rig.host.stopAndWait()
    }

    // MARK: - The converter's record

    func testConverterRecordChecks() throws {
        func record(family: String = "anima", bits: Int = 8, drop: String? = nil) -> ConverterRecord {
            var comps: [String: ConverterRecord.Component] = [:]
            for n in ["text_encoder", "text_conditioner", "transformer_aesthetic", "transformer_turbo", "vae", "tokenizer", "t5_tokenizer"] where n != drop {
                comps[n] = ConverterRecord.Component(quantized: false, bits: nil, groupSize: nil, files: [], totalBytes: 0)
            }
            return ConverterRecord(formatVersion: 2, family: family, modelId: "anima", sourceRepo: nil, sourceRevision: nil, bits: bits, groupSize: 64, predicateVersion: 1, components: comps)
        }
        XCTAssertNoThrow(try AnimaConverter.check(record(), bits: 8, modelId: "anima"))
        XCTAssertThrowsError(try AnimaConverter.check(record(family: "h3image"), bits: 8, modelId: "anima"))
        XCTAssertThrowsError(try AnimaConverter.check(record(bits: 6), bits: 8, modelId: "anima"))
        XCTAssertThrowsError(try AnimaConverter.check(record(drop: "t5_tokenizer"), bits: 8, modelId: "anima"))
        XCTAssertEqual(AnimaConverter.precision(component: "transformer_turbo", quantized: true, bits: 6), .q6)
        XCTAssertEqual(AnimaConverter.precision(component: "tokenizer", quantized: false, bits: 8), Precision.none)
        XCTAssertEqual(AnimaConverter.precision(component: "vae", quantized: false, bits: 8), .bf16)
    }
}
