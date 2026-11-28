import Foundation
import XCTest
@testable import QISCore

// MARK: - Fake Downloader for Unit Tests

private final class FakeDownloader: WeightsDownloading, @unchecked Sendable {
    private let lock = NSLock()
    var delayPerFileMs: Int = 5
    var shouldFailWithError: Error?
    var downloadCallCount = 0
    private var cancelled = false
    var onDownloadStarted: (@Sendable () -> Void)?

    func cancel() {
        lock.withLock { cancelled = true }
    }

    func downloadFiles(
        repoID: String,
        revision: String,
        files: [String],
        into cacheDirectory: URL,
        modelID: String,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) async throws {
        lock.withLock {
            downloadCallCount += 1
            cancelled = false
        }
        onDownloadStarted?()

        if let err = lock.withLock({ shouldFailWithError }) {
            throw err
        }

        let fm = FileManager.default
        let snapDir = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)

        var totalWritten: Int64 = 0
        for (idx, rel) in files.enumerated() {
            if lock.withLock({ cancelled }) || Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            if delayPerFileMs > 0 {
                try? await Task.sleep(nanoseconds: UInt64(delayPerFileMs) * 1_000_000)
            }
            if lock.withLock({ cancelled }) || Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            let fileURL = snapDir.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let payload = Data("fake-source-\(rel)".utf8)
            try payload.write(to: fileURL)
            totalWritten += Int64(payload.count)
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: rel,
                fileIndex: idx,
                fileCount: files.count,
                bytesDownloaded: totalWritten,
                totalBytes: Int64(files.count * 32),
                bytesPerSecond: 1000
            ))
        }
    }
}

// MARK: - ModelInstallerTests

final class ModelInstallerTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-inst") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func fakeEngineURL() throws -> URL {
        let bundleURL = Bundle(for: Self.self).bundleURL
        let productsDir = bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        let alt = productsDir.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) {
            return alt
        }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private func populateSourceCache(for model: ModelEntry, in cacheDir: URL) throws -> URL {
        let fm = FileManager.default
        let repoID = try XCTUnwrap(model.hfRepoID)
        let rev = model.snapshotRevision ?? "main"
        let snapDir = cacheDir
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(rev, isDirectory: true)
        for rel in model.requiredFiles {
            let url = snapDir.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("cached-\(rel)".utf8).write(to: url)
        }
        return snapDir
    }

    // MARK: - Footprint Table Loading

    func testFootprintTableLoadsBundledResourceAndHasAllAvailableModels() throws {
        let table = try FootprintTable.loadBundled()
        XCTAssertEqual(table.schemaVersion, 1)
        XCTAssertEqual(table.headroomGB, 8.0)

        let expectedModels = ["krea-2-turbo", "qwen-image-2.1", "flux-3-image-klein", "ideogram-4", "h3-image"]
        for id in expectedModels {
            let entry = try XCTUnwrap(table.models[id], "Missing footprint entry for \(id)")
            for bits in [8, 6, 4] {
                let fp = try XCTUnwrap(entry.footprint(forBits: bits), "Missing q\(bits) for \(id)")
                XCTAssertGreaterThan(fp.convertedBytes, 0)
                XCTAssertGreaterThan(fp.peakMemoryGB, 0)
            }
        }

        // Verify measured flags match q1-results.json
        XCTAssertTrue(table.footprint(modelID: "krea-2-turbo", bits: 8)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "flux-3-image-klein", bits: 4)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "ideogram-4", bits: 8)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "ideogram-4", bits: 6)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "ideogram-4", bits: 4)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "qwen-image-2.1", bits: 8)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "anima", bits: 6)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "h3-image", bits: 4)?.measured == true)
        XCTAssertTrue(table.footprint(modelID: "h3-image", bits: 6)?.measured == true)
        // H3 q8 (67 GB on disk) has not been run: the only estimate left.
        XCTAssertTrue(table.footprint(modelID: "h3-image", bits: 8)?.measured == false)
    }

    // MARK: - Recommendation Logic Table (16/24/32/48/64/96/128 GB x all models + Anima-like)

    func testRecommendationTableAcrossAllRAMTiersAndModels() throws {
        let table = try FootprintTable.loadBundled()
        let tiers: [Double] = [16, 24, 32, 48, 64, 96, 128]

        // Expected recommended bits (nil = does not fit / State E) given 8 GB headroom:
        // (measured overnight 2026-11-28, footprints.json):
        //   flux-3-image-klein: q8=10.50, q6=9.08, q4=7.72
        //   qwen-image-2.1:     q8=17.89, q6=16.32, q4=14.34
        //   krea-2-turbo:       q8=19.31, q6=16.04, q4=13.00
        //   ideogram-4:         q8=34.01, q6=29.40, q4=24.79
        //   h3-image:           q8=~38.41, q6=31.40, q4=23.15
        let expected: [String: [Double: Int?]] = [
            "flux-3-image-klein": [16: 4,   24: 8,   32: 8,   48: 8, 64: 8, 96: 8, 128: 8],
            "qwen-image-2.1":     [16: nil, 24: 4,   32: 8,   48: 8, 64: 8, 96: 8, 128: 8],
            "krea-2-turbo":       [16: nil, 24: 4,   32: 8,   48: 8, 64: 8, 96: 8, 128: 8],
            "ideogram-4":         [16: nil, 24: nil, 32: nil, 48: 8, 64: 8, 96: 8, 128: 8],
            "h3-image":           [16: nil, 24: nil, 32: 4,   48: 8, 64: 8, 96: 8, 128: 8],
        ]

        for (modelID, tierMap) in expected {
            let model = try XCTUnwrap(Catalogue.model(id: modelID))
            for ram in tiers {
                let rec = InstallRecommendation.evaluate(
                    model: model,
                    footprints: table,
                    physicalMemoryGB: ram
                )
                let expBits = tierMap[ram]!
                XCTAssertEqual(rec.recommendedBits, expBits, "Model \(modelID) @ \(Int(ram)) GB")

                if let exp = expBits {
                    XCTAssertTrue(rec.fits)
                    if exp == 4 {
                        // State B: 4-bit offered ONLY when 6-bit does not fit, with warning
                        XCTAssertTrue(rec.isFourBitFallback)
                        XCTAssertTrue(rec.options.contains { $0.bits == 4 && $0.isFallbackQualityWarning && $0.fits })
                        XCTAssertTrue(rec.options.contains { $0.bits == 6 && !$0.fits })
                        XCTAssertTrue(rec.options.contains { $0.bits == 8 && !$0.fits })
                    } else {
                        // 4-bit must NOT be listed when 8 or 6 fits
                        XCTAssertFalse(rec.isFourBitFallback)
                        XCTAssertFalse(rec.options.contains { $0.bits == 4 })
                    }
                } else {
                    // State E: nothing fits
                    XCTAssertFalse(rec.fits)
                    XCTAssertNotNil(rec.minimumMacMemoryGB)
                }
            }
        }
    }

    func testRecommendationAnimaLikeModelNeverOffersFourBits() {
        let animaModel = ModelEntry(
            id: "anima-test",
            label: "Anima Test",
            family: .anima,
            status: .available,
            hfRepoID: "circlestone-labs/Anima",
            snapshotRevision: nil,
            requiredFiles: [],
            allowedPrecisions: [8, 6],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                defaultSteps: 30,
                sizeRules: SizeRules(minDimension: 512, maxDimension: 1536, multiple: 16, defaultWidth: 1024, defaultHeight: 1024)
            ),
            qdsModelIDs: []
        )
        let customTable = FootprintTable(models: [
            "anima-test": ModelFootprints(
                family: "anima",
                defaultWidth: 1024,
                defaultHeight: 1024,
                precisions: [
                    "8": PrecisionFootprint(convertedBytes: 18_000_000_000, peakMemoryGB: 20.0, measured: false),
                    "6": PrecisionFootprint(convertedBytes: 14_000_000_000, peakMemoryGB: 16.0, measured: false),
                    "4": PrecisionFootprint(convertedBytes: 10_000_000_000, peakMemoryGB: 10.0, measured: false),
                ]
            ),
        ])

        // 16 GB: 6 bits needs 16+8=24 > 16 -> State E (must NOT offer 4 bits!)
        let rec16 = InstallRecommendation.evaluate(model: animaModel, footprints: customTable, physicalMemoryGB: 16)
        XCTAssertFalse(rec16.fits)
        XCTAssertNil(rec16.recommendedBits)
        XCTAssertEqual(rec16.minimumMacMemoryGB, 24)
        XCTAssertFalse(rec16.options.contains { $0.bits == 4 })

        // 24 GB: 6 bits fits (16+8=24 <= 24), 8 bits too heavy (20+8=28 > 24) -> recommends 6
        let rec24 = InstallRecommendation.evaluate(model: animaModel, footprints: customTable, physicalMemoryGB: 24)
        XCTAssertTrue(rec24.fits)
        XCTAssertEqual(rec24.recommendedBits, 6)
        XCTAssertFalse(rec24.options.contains { $0.bits == 4 })

        // 32 GB: 8 bits fits -> recommends 8
        let rec32 = InstallRecommendation.evaluate(model: animaModel, footprints: customTable, physicalMemoryGB: 32)
        XCTAssertEqual(rec32.recommendedBits, 8)
    }

    // MARK: - Disk Check

    func testDiskCheckWithAndWithoutSourceCache() throws {
        let root = try makeTempDir("disk")
        defer { try? FileManager.default.removeItem(at: root) }

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let table = try FootprintTable.loadBundled()

        let settingsNoCache = Settings(modelsDirectory: root.appendingPathComponent("models").path)
        let checkShort = InstallDiskCheck.evaluate(
            model: krea,
            bits: 8,
            settings: settingsNoCache,
            footprints: table,
            freeBytesOverride: 20_000_000_000,
            volumeNameOverride: "TestVol"
        )
        XCTAssertFalse(checkShort.fromSourceCache)
        XCTAssertFalse(checkShort.hasEnoughSpace)
        XCTAssertEqual(checkShort.downloadBytes, krea.downloadSizeBytes)
        XCTAssertGreaterThan(checkShort.shortfallBytes, 0)

        // With populated source cache -> downloadBytes == 0, 20 GB is enough for q8 (~19.57 GB)!
        let cacheDir = root.appendingPathComponent("cache", isDirectory: true)
        _ = try populateSourceCache(for: krea, in: cacheDir)
        let settingsWithCache = Settings(
            modelsDirectory: root.appendingPathComponent("models").path,
            sourceCacheDirectory: cacheDir.path
        )
        let checkCached = InstallDiskCheck.evaluate(
            model: krea,
            bits: 8,
            settings: settingsWithCache,
            footprints: table,
            freeBytesOverride: 20_000_000_000,
            volumeNameOverride: "TestVol"
        )
        XCTAssertTrue(checkCached.fromSourceCache)
        XCTAssertEqual(checkCached.downloadBytes, 0)
        XCTAssertTrue(checkCached.hasEnoughSpace)
    }

    // MARK: - Installer State Machine (Fake Downloader + Fake Engine)

    func testInstallerDownloadConvertVerifyAndDeleteOriginals() async throws {
        let root = try makeTempDir("inst-dl")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path)
        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: root.appendingPathComponent("engine.log"),
            environment: ["FAKE_ENGINE_CONVERT_DELAY_MS": "2", "FAKE_ENGINE_CONVERT_TENSORS": "3"]
        ))
        let fakeDL = FakeDownloader()
        let installer = ModelInstaller(engine: host, downloader: fakeDL)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))

        let progLock = NSLock()
        var phases: [InstallPhase] = []
        var sawConvertProgress = false

        let installed = try await installer.install(
            model: krea,
            bits: 8,
            settings: settings,
            freeBytesOverride: 500_000_000_000
        ) { p in
            progLock.lock()
            if phases.last != p.phase { phases.append(p.phase) }
            if p.phase == .converting && p.convertTensor > 0 { sawConvertProgress = true }
            progLock.unlock()
        }

        XCTAssertEqual(installed.modelID, "krea-2-turbo")
        XCTAssertEqual(installed.bits, 8)
        XCTAssertEqual(fakeDL.downloadCallCount, 1)
        XCTAssertTrue(sawConvertProgress)
        XCTAssertTrue(phases.contains(.downloading))
        XCTAssertTrue(phases.contains(.converting))
        XCTAssertTrue(phases.contains(.verifying))
        XCTAssertTrue(phases.contains(.completed))

        // Converted model is valid on disk
        let resolved = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertTrue(resolved.isInstalled)
        XCTAssertEqual(resolved.installedBits, 8)

        // Downloaded originals were deleted after verified conversion!
        let dlWorkDir = settings.downloadsDirectoryURL.appendingPathComponent(krea.id, isDirectory: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dlWorkDir.path))

        await host.stopAndWait()
    }

    func testInstallerFromSourceCacheNeverDeletesSourceCache() async throws {
        let root = try makeTempDir("inst-cache")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let cacheDir = root.appendingPathComponent("readonly-cache", isDirectory: true)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let snapDir = try populateSourceCache(for: krea, in: cacheDir)

        let settings = Settings(
            modelsDirectory: modelsDir.path,
            sourceCacheDirectory: cacheDir.path
        )
        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            environment: ["FAKE_ENGINE_CONVERT_DELAY_MS": "2", "FAKE_ENGINE_CONVERT_TENSORS": "2"]
        ))
        let fakeDL = FakeDownloader()
        let installer = ModelInstaller(engine: host, downloader: fakeDL)

        let installed = try await installer.install(
            model: krea,
            bits: 6,
            settings: settings,
            freeBytesOverride: 500_000_000_000
        )

        XCTAssertEqual(installed.bits, 6)
        XCTAssertEqual(fakeDL.downloadCallCount, 0, "Must not download when sourceCacheDirectory has all files")
        XCTAssertTrue(WeightsResolver.resolve(model: krea, settings: settings).isInstalled)

        // Every file in sourceCacheDirectory MUST remain untouched!
        for rel in krea.requiredFiles {
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: snapDir.appendingPathComponent(rel).path),
                "Source cache file was deleted: \(rel)"
            )
        }
        await host.stopAndWait()
    }

    func testInstallerCancelDuringDownloadAndDuringConvertLeavesNothing() async throws {
        let root = try makeTempDir("inst-cancel")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let fakeExe = try fakeEngineURL()

        // 1. Cancel during download
        let host1 = EngineHost(config: EngineHost.Config(executable: fakeExe))
        let slowDL = FakeDownloader()
        slowDL.delayPerFileMs = 80
        let installer1 = ModelInstaller(engine: host1, downloader: slowDL)

        let dlStarted = expectation(description: "download started")
        slowDL.onDownloadStarted = { dlStarted.fulfill() }

        let task1 = Task {
            try await installer1.install(model: krea, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000)
        }
        await fulfillment(of: [dlStarted], timeout: 3.0)
        try? await Task.sleep(nanoseconds: 50_000_000)
        installer1.cancel()

        do {
            _ = try await task1.value
            XCTFail("Expected cancellation")
        } catch let err as ModelInstallError {
            XCTAssertEqual(err, .cancelled)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: settings.downloadsDirectoryURL.appendingPathComponent(krea.id).path))
        XCTAssertFalse(WeightsResolver.resolve(model: krea, settings: settings).isInstalled)
        await host1.stopAndWait()

        // 2. Cancel during conversion
        let host2 = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            environment: ["FAKE_ENGINE_CONVERT_DELAY_MS": "50", "FAKE_ENGINE_CONVERT_TENSORS": "20"]
        ))
        let fastDL = FakeDownloader()
        fastDL.delayPerFileMs = 1
        let installer2 = ModelInstaller(engine: host2, downloader: fastDL)

        let convStarted = expectation(description: "convert started")
        convStarted.assertForOverFulfill = false

        let task2 = Task {
            try await installer2.install(model: krea, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000) { p in
                if p.phase == .converting && p.convertTensor >= 1 {
                    convStarted.fulfill()
                }
            }
        }
        await fulfillment(of: [convStarted], timeout: 5.0)
        installer2.cancel()

        do {
            _ = try await task2.value
            XCTFail("Expected cancellation during convert")
        } catch let err as ModelInstallError {
            XCTAssertEqual(err, .cancelled)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: settings.downloadsDirectoryURL.appendingPathComponent(krea.id).path))
        let targetDir = WeightsResolver.convertedDirectory(for: krea, bits: 8, in: modelsDir)
        XCTAssertFalse(FileManager.default.fileExists(atPath: targetDir.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: targetDir.path + ".partial"))
        await host2.stopAndWait()
    }

    func testInstallerFailureAndCorruptSHACleanup() async throws {
        let root = try makeTempDir("inst-fail")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let fakeExe = try fakeEngineURL()

        // 1. Engine conversion error
        let failHost = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            environment: ["FAKE_ENGINE_CONVERT_MODE": "fail", "FAKE_ENGINE_ERROR_MESSAGE": "disk full"]
        ))
        let installer1 = ModelInstaller(engine: failHost, downloader: FakeDownloader())
        do {
            _ = try await installer1.install(model: krea, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000)
            XCTFail("Expected conversionFailed")
        } catch let err as ModelInstallError {
            guard case .conversionFailed(let msg) = err else { return XCTFail("Unexpected \(err)") }
            XCTAssertTrue(msg.contains("disk full"))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: settings.downloadsDirectoryURL.appendingPathComponent(krea.id).path))
        await failHost.stopAndWait()

        // 2. Corrupted SHA-256 fails verification and deletes target directory
        let corruptHost = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            environment: ["FAKE_ENGINE_CONVERT_MODE": "corrupt_sha", "FAKE_ENGINE_CONVERT_DELAY_MS": "1", "FAKE_ENGINE_CONVERT_TENSORS": "1"]
        ))
        let installer2 = ModelInstaller(engine: corruptHost, downloader: FakeDownloader())
        do {
            _ = try await installer2.install(model: krea, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000)
            XCTFail("Expected verificationFailed")
        } catch let err as ModelInstallError {
            guard case .verificationFailed = err else { return XCTFail("Unexpected \(err)") }
        }
        XCTAssertFalse(WeightsResolver.resolve(model: krea, settings: settings).isInstalled)
        await corruptHost.stopAndWait()
    }

    func testQueueWaitsForConversionButRunsDuringDownload() async throws {
        let root = try makeTempDir("inst-gpu")
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path)
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_STEP_DELAY_MS": "10",
                "FAKE_ENGINE_CONVERT_DELAY_MS": "15",
                "FAKE_ENGINE_CONVERT_TENSORS": "4",
            ]
        ))

        // First install Krea 2 Turbo so we have a model to generate with
        let fastInstaller = ModelInstaller(engine: host, downloader: FakeDownloader())
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let flux = try XCTUnwrap(Catalogue.model(id: "flux-3-image-klein"))
        _ = try await fastInstaller.install(model: krea, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000)

        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)
        try queue.start()
        let project = try store.createProject(title: "GPU Coexist")

        // Start a slow download for FLUX 3, and run a Krea 2 generation WHILE the download runs
        let slowDL = FakeDownloader()
        slowDL.delayPerFileMs = 30
        let installer2 = ModelInstaller(engine: host, downloader: slowDL)

        let dlStarted = expectation(description: "flux download started")
        slowDL.onDownloadStarted = { dlStarted.fulfill() }

        let installTask = Task {
            try await installer2.install(model: flux, bits: 8, settings: settings, freeBytesOverride: 500_000_000_000)
        }
        await fulfillment(of: [dlStarted], timeout: 3.0)

        let g1 = try store.appendGeneration(
            projectID: project.id, prompt: "during download", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [1]
        )
        try queue.enqueue(g1)
        await queue.waitUntilIdle()
        XCTAssertEqual(try store.getGeneration(id: g1.id)?.status, .completed)

        // Wait for flux conversion to finish cleanly (no busy errors!)
        let fluxInstalled = try await installTask.value
        XCTAssertEqual(fluxInstalled.modelID, "flux-3-image-klein")

        await queue.shutdown()
    }
}
