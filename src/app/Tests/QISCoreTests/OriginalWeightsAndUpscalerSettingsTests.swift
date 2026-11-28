import CryptoKit
import Foundation
import XCTest
@testable import QISCore

private final class FakeSettingsUpscalerDownloader: WeightsDownloading, @unchecked Sendable {
    private let lock = NSLock()
    var downloadCount = 0
    var payloadSizeBytes: Int = 1024
    private var cancelled = false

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
            downloadCount += 1
            cancelled = false
        }
        let fm = FileManager.default
        let snapDir = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)

        let size = lock.withLock { payloadSizeBytes }
        for (idx, rel) in files.enumerated() {
            if lock.withLock({ cancelled }) || Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            let fileURL = snapDir.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let payload = Data(repeating: 0x42, count: size)
            try payload.write(to: fileURL)
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: rel,
                fileIndex: idx,
                fileCount: files.count,
                bytesDownloaded: Int64(size / 2),
                totalBytes: Int64(size),
                bytesPerSecond: 100_000
            ))
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: rel,
                fileIndex: idx,
                fileCount: files.count,
                bytesDownloaded: Int64(size),
                totalBytes: Int64(size),
                bytesPerSecond: 100_000
            ))
        }
    }
}

final class OriginalWeightsAndUpscalerSettingsTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-u2") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Creates a standard HF hub repo layout with `blobs/<hash>` regular files and
    /// `snapshots/<rev>/<relPath>` relative symlinks pointing into `../../blobs/<hash>`.
    @discardableResult
    private func createHFRepo(
        in cacheDir: URL,
        repoID: String,
        revision: String = "rev1",
        files: [(relPath: String, blobName: String, data: Data)]
    ) throws -> URL {
        let fm = FileManager.default
        let repoRoot = cacheDir
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
        let blobsDir = repoRoot.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoRoot
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)

        for entry in files {
            let blobURL = blobsDir.appendingPathComponent(entry.blobName, isDirectory: false)
            if !fm.fileExists(atPath: blobURL.path) {
                try entry.data.write(to: blobURL)
            }
            let linkURL = snapDir.appendingPathComponent(entry.relPath, isDirectory: false)
            try fm.createDirectory(at: linkURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let depth = entry.relPath.split(separator: "/").count - 1
            let upPrefix = String(repeating: "../", count: 2 + depth)
            try fm.createSymbolicLink(atPath: linkURL.path, withDestinationPath: "\(upPrefix)blobs/\(entry.blobName)")
        }
        return repoRoot
    }

    private func populateConvertedModel(_ model: ModelEntry, bits: Int = 8, in modelsDir: URL) throws {
        let dir = WeightsResolver.convertedDirectory(for: model, bits: bits, in: modelsDir)
        let payload = Data([0x01, 0x02, 0x03, 0x04])
        let weightURL = dir.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try FileManager.default.createDirectory(at: weightURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try payload.write(to: weightURL)
        let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manifest = QISModelManifest(
            formatVersion: QISModelManifest.currentFormatVersion,
            family: model.family.rawValue,
            modelId: model.id,
            bits: bits,
            components: [
                "transformer": QISComponentManifest(
                    quantized: true,
                    bits: bits,
                    groupSize: 64,
                    files: [
                        QISManifestFile(
                            path: "transformer/diffusion_pytorch_model.safetensors",
                            bytes: Int64(payload.count),
                            sha256: sha
                        ),
                    ],
                    totalBytes: Int64(payload.count)
                ),
            ]
        )
        try JSONEncoder().encode(manifest).write(to: dir.appendingPathComponent(QISModelManifest.filename))
    }

    // MARK: - 1. Catalogue Source List & Size Table

    func testDeletableSourceRepoListForAllAvailableModels() {
        let expected: [String: [String]] = [
            "krea-2-turbo": ["krea/Krea-2-Turbo"],
            "qwen-image-2.1": ["Qwen/Qwen-Image-2.1"],
            "flux-3-image-klein": ["black-forest-labs/flux-3-image-klein"],
            "ideogram-4": ["ideogram-ai/ideogram-4-fp8"],
            "h3-image": ["MiniMaxAI/MiniMax-H3-Image"],
            "anima": ["circlestone-labs/Anima", "circlestone-labs/Anima-Base-v1.0-Diffusers"],
            "fibo-2": ["briaai/Fibo-2.0-dev", "briaai/Fibo-2.0-edit-turbo"],
            "moss-image": ["OpenMOSS-Team/MOSS-Image-SFT"],
        ]

        let available = Catalogue.models.filter { $0.status == .available }
        XCTAssertEqual(Set(available.map(\.id)), Set(expected.keys))
        for model in available {
            XCTAssertEqual(
                SourceCacheCleaner.deletableSourceRepoIDs(for: model),
                expected[model.id],
                "Unexpected deletable source repos for \(model.id)"
            )
        }
    }

    func testSizeTableAndDeletionKeepsConvertedModelUsable() throws {
        let root = try makeTempDir("qis-u2-sizes")
        defer { try? FileManager.default.removeItem(at: root) }

        let cacheDir = root.appendingPathComponent("hf-cache", isDirectory: true)
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let fm = FileManager.default

        // Krea: single repo with 2 snapshots pointing to the same blob (must not double-count!)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        try populateConvertedModel(krea, bits: 8, in: modelsDir)
        try createHFRepo(in: cacheDir, repoID: "krea/Krea-2-Turbo", revision: "rev1", files: [
            ("turbo.safetensors", "blob_krea_1", Data(repeating: 1, count: 1000)),
            ("vae/model.safetensors", "blob_krea_2", Data(repeating: 2, count: 500)),
        ])
        // Second snapshot pointing to the exact same blob_krea_1
        let snap2 = cacheDir.appendingPathComponent("hub/models--krea--Krea-2-Turbo/snapshots/rev2", isDirectory: true)
        try fm.createDirectory(at: snap2, withIntermediateDirectories: true)
        try fm.createSymbolicLink(atPath: snap2.appendingPathComponent("turbo.safetensors").path, withDestinationPath: "../../blobs/blob_krea_1")

        let kreaPlan = try SourceCacheCleaner.planDeletion(for: krea, in: cacheDir)
        XCTAssertEqual(kreaPlan.presentRepoIDs, ["krea/Krea-2-Turbo"])
        XCTAssertEqual(kreaPlan.freedBytes, 1500)
        XCTAssertEqual(kreaPlan.sharedBlobsToRelocate, 0)

        // Anima: main + companion repo
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))
        try createHFRepo(in: cacheDir, repoID: "circlestone-labs/Anima", files: [
            ("split_files/anima.safetensors", "blob_anima_main", Data(repeating: 3, count: 2200)),
        ])
        try createHFRepo(in: cacheDir, repoID: "circlestone-labs/Anima-Base-v1.0-Diffusers", files: [
            ("vae/model.safetensors", "blob_anima_comp", Data(repeating: 4, count: 800)),
        ])
        let animaPlan = try SourceCacheCleaner.planDeletion(for: anima, in: cacheDir)
        XCTAssertEqual(animaPlan.presentRepoIDs, ["circlestone-labs/Anima", "circlestone-labs/Anima-Base-v1.0-Diffusers"])
        XCTAssertEqual(animaPlan.freedBytes, 3000)

        // Fibo: dev + edit-turbo
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        try createHFRepo(in: cacheDir, repoID: "briaai/Fibo-2.0-dev", files: [
            ("transformer/shard1.safetensors", "blob_fibo_dev", Data(repeating: 5, count: 4000)),
        ])
        try createHFRepo(in: cacheDir, repoID: "briaai/Fibo-2.0-edit-turbo", files: [
            ("transformer/shard1.safetensors", "blob_fibo_turbo", Data(repeating: 6, count: 2500)),
        ])
        let fiboPlan = try SourceCacheCleaner.planDeletion(for: fibo, in: cacheDir)
        XCTAssertEqual(fiboPlan.presentRepoIDs, ["briaai/Fibo-2.0-dev", "briaai/Fibo-2.0-edit-turbo"])
        XCTAssertEqual(fiboPlan.freedBytes, 6500)

        // Delete Krea originals: converted model stays installed, source repo disappears
        let deleted = try SourceCacheCleaner.deleteOriginalWeights(for: krea, in: cacheDir)
        XCTAssertEqual(deleted.freedBytes, 1500)
        XCTAssertFalse(SourceCacheCleaner.hasOriginalWeights(for: krea, in: cacheDir))
        let settings = Settings(modelsDirectory: modelsDir.path, sourceCacheDirectory: cacheDir.path)
        let resolvedAfter = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertTrue(resolvedAfter.isInstalled, "Converted model must remain installed and usable")
        XCTAssertTrue(SourceCacheCleaner.hasOriginalWeights(for: anima, in: cacheDir), "Unrelated repos must remain")
        XCTAssertTrue(SourceCacheCleaner.hasOriginalWeights(for: fibo, in: cacheDir), "Unrelated repos must remain")
    }

    // MARK: - 2. Shared-Blob Cases (Cross-Repo Symlinks + Global hub/blobs Store)

    func testSharedBlobCrossRepoSymlinkIsRelocatedAndNotCountedOrLost() throws {
        let root = try makeTempDir("qis-u2-shared-cross")
        defer { try? FileManager.default.removeItem(at: root) }

        let cacheDir = root.appendingPathComponent("hf-cache", isDirectory: true)
        let fm = FileManager.default

        let sharedPayload = Data("shared-tokenizer-bytes-500".utf8) + Data(repeating: 0x55, count: 474)
        XCTAssertEqual(sharedPayload.count, 500)

        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        try createHFRepo(in: cacheDir, repoID: "briaai/Fibo-2.0-dev", files: [
            ("transformer/weights.safetensors", "blob_fibo_only", Data(repeating: 0xAA, count: 1000)),
            ("processor/tokenizer.json", "blob_shared_tok", sharedPayload),
        ])

        // Another repo (Krea) directly symlinks into Fibo's blobs/blob_shared_tok
        let kreaRepo = try createHFRepo(in: cacheDir, repoID: "krea/Krea-2-Turbo", files: [
            ("turbo.safetensors", "blob_krea_only", Data(repeating: 0xBB, count: 700)),
        ])
        let kreaTokLink = kreaRepo.appendingPathComponent("snapshots/rev1/tokenizer.json")
        try fm.createSymbolicLink(
            atPath: kreaTokLink.path,
            withDestinationPath: "../../../models--briaai--Fibo-2.0-dev/blobs/blob_shared_tok"
        )

        // Plan must exclude the 500-byte shared blob from freedBytes and schedule 1 relocation
        let plan = try SourceCacheCleaner.planDeletion(for: fibo, in: cacheDir)
        XCTAssertEqual(plan.freedBytes, 1000)
        XCTAssertEqual(plan.sharedBlobsToRelocate, 1)

        // Execute deletion: Fibo repo removed, shared blob relocated to Krea, Krea link still readable
        _ = try SourceCacheCleaner.deleteOriginalWeights(for: fibo, in: cacheDir)
        XCTAssertFalse(SourceCacheCleaner.hasOriginalWeights(for: fibo, in: cacheDir))
        XCTAssertTrue(fm.fileExists(atPath: kreaTokLink.resolvingSymlinksInPath().path))
        let readBack = try Data(contentsOf: kreaTokLink)
        XCTAssertEqual(readBack, sharedPayload, "Relocated shared blob must remain readable from referencing repo")
    }

    func testSharedGlobalHubBlobsStoreCountsOnlyUnreferencedBlobs() throws {
        let root = try makeTempDir("qis-u2-shared-global")
        defer { try? FileManager.default.removeItem(at: root) }

        let cacheDir = root.appendingPathComponent("hf-cache", isDirectory: true)
        let fm = FileManager.default

        // Mirror the real .huggingface-shared-blobs layout under hub/blobs/<xx>/<hash>
        let globalShared = cacheDir.appendingPathComponent("hub/blobs/aa/shared_hash")
        let globalKreaOnly = cacheDir.appendingPathComponent("hub/blobs/bb/krea_only_hash")
        try fm.createDirectory(at: globalShared.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.createDirectory(at: globalKreaOnly.deletingLastPathComponent(), withIntermediateDirectories: true)

        let sharedData = Data(repeating: 0x11, count: 600)
        let kreaOnlyData = Data(repeating: 0x22, count: 1200)
        try sharedData.write(to: globalShared)
        try kreaOnlyData.write(to: globalKreaOnly)

        // Krea repo: blobs point to hub/blobs/aa/shared_hash and hub/blobs/bb/krea_only_hash
        let kreaRepo = cacheDir.appendingPathComponent("hub/models--krea--Krea-2-Turbo", isDirectory: true)
        try fm.createDirectory(at: kreaRepo.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        try fm.createDirectory(at: kreaRepo.appendingPathComponent("snapshots/rev1"), withIntermediateDirectories: true)
        try fm.createSymbolicLink(atPath: kreaRepo.appendingPathComponent("blobs/s1").path, withDestinationPath: "../../blobs/aa/shared_hash")
        try fm.createSymbolicLink(atPath: kreaRepo.appendingPathComponent("blobs/k1").path, withDestinationPath: "../../blobs/bb/krea_only_hash")
        try fm.createSymbolicLink(atPath: kreaRepo.appendingPathComponent("snapshots/rev1/tok.json").path, withDestinationPath: "../../blobs/s1")
        try fm.createSymbolicLink(atPath: kreaRepo.appendingPathComponent("snapshots/rev1/turbo.safetensors").path, withDestinationPath: "../../blobs/k1")

        // Fibo repo: also references hub/blobs/aa/shared_hash
        let fiboRepo = cacheDir.appendingPathComponent("hub/models--briaai--Fibo-2.0-dev", isDirectory: true)
        try fm.createDirectory(at: fiboRepo.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        try fm.createDirectory(at: fiboRepo.appendingPathComponent("snapshots/rev1"), withIntermediateDirectories: true)
        try fm.createSymbolicLink(atPath: fiboRepo.appendingPathComponent("blobs/s1").path, withDestinationPath: "../../blobs/aa/shared_hash")
        try fm.createSymbolicLink(atPath: fiboRepo.appendingPathComponent("snapshots/rev1/tok.json").path, withDestinationPath: "../../blobs/s1")

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let plan = try SourceCacheCleaner.planDeletion(for: krea, in: cacheDir)
        XCTAssertEqual(plan.freedBytes, 1200, "Shared global blob must not be counted")
        XCTAssertEqual(plan.unreferencedGlobalBlobs.map(\.lastPathComponent), ["krea_only_hash"])

        _ = try SourceCacheCleaner.deleteOriginalWeights(for: krea, in: cacheDir)
        XCTAssertFalse(fm.fileExists(atPath: kreaRepo.path))
        XCTAssertFalse(fm.fileExists(atPath: globalKreaOnly.path), "Unreferenced global blob must be deleted")
        XCTAssertTrue(fm.fileExists(atPath: globalShared.path), "Shared global blob must be kept")
        XCTAssertEqual(try Data(contentsOf: fiboRepo.appendingPathComponent("snapshots/rev1/tok.json")), sharedData)
    }

    // MARK: - 3. Path-Escape Refusal

    func testPathEscapeRefusalDeletesNothing() throws {
        let root = try makeTempDir("qis-u2-escape")
        defer { try? FileManager.default.removeItem(at: root) }

        let outsideFile = root.appendingPathComponent("outside-secret.bin")
        try Data("do-not-delete".utf8).write(to: outsideFile)

        let cacheDir = root.appendingPathComponent("hf-cache", isDirectory: true)
        let fm = FileManager.default
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))

        // Case A: symlink inside repo escapes sourceCacheDirectory
        let kreaRepo = try createHFRepo(in: cacheDir, repoID: "krea/Krea-2-Turbo", files: [
            ("turbo.safetensors", "blob1", Data(repeating: 1, count: 200)),
        ])
        let escapeLink = kreaRepo.appendingPathComponent("snapshots/rev1/escape.bin")
        try fm.createSymbolicLink(atPath: escapeLink.path, withDestinationPath: outsideFile.path)

        XCTAssertThrowsError(try SourceCacheCleaner.planDeletion(for: krea, in: cacheDir)) { err in
            guard case SourceCacheCleanError.pathEscapesSourceCache = err else {
                XCTFail("Expected pathEscapesSourceCache, got \(err)")
                return
            }
        }
        XCTAssertThrowsError(try SourceCacheCleaner.deleteOriginalWeights(for: krea, in: cacheDir)) { err in
            guard case SourceCacheCleanError.pathEscapesSourceCache = err else {
                XCTFail("Expected pathEscapesSourceCache, got \(err)")
                return
            }
        }
        XCTAssertTrue(fm.fileExists(atPath: outsideFile.path), "Outside file must never be touched")
        XCTAssertTrue(fm.fileExists(atPath: kreaRepo.path), "Repo must not be partially deleted on refusal")

        // Case B: repo folder itself is a symlink escaping sourceCacheDirectory
        let outsideDir = root.appendingPathComponent("outside-repo", isDirectory: true)
        try fm.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        try Data("keep".utf8).write(to: outsideDir.appendingPathComponent("file.bin"))
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))
        let mossLink = cacheDir.appendingPathComponent("hub/models--OpenMOSS-Team--MOSS-Image-SFT")
        try fm.createSymbolicLink(atPath: mossLink.path, withDestinationPath: outsideDir.path)

        XCTAssertThrowsError(try SourceCacheCleaner.deleteOriginalWeights(for: moss, in: cacheDir)) { err in
            guard case SourceCacheCleanError.pathEscapesSourceCache = err else {
                XCTFail("Expected pathEscapesSourceCache, got \(err)")
                return
            }
        }
        XCTAssertTrue(fm.fileExists(atPath: outsideDir.appendingPathComponent("file.bin").path))
    }

    // MARK: - 4. H3 Text-Encoder Directory Never Touched

    func testH3DeletionNeverTouchesExternalTextEncoderDirectoryOrRepo() throws {
        let root = try makeTempDir("qis-u2-h3")
        defer { try? FileManager.default.removeItem(at: root) }

        let cacheDir = root.appendingPathComponent("hf-cache", isDirectory: true)
        let externalTEDir = root.appendingPathComponent("other-project/FL2VA/text_encoder", isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: externalTEDir, withIntermediateDirectories: true)
        let teWeight = externalTEDir.appendingPathComponent("model-00001-of-00014.safetensors")
        try Data("valuable-h3-te".utf8).write(to: teWeight)

        // Both H3-Image main repo and MiniMax-H3 external text-encoder repo present in cache
        try createHFRepo(in: cacheDir, repoID: "MiniMaxAI/MiniMax-H3-Image", files: [
            ("transformer_diffusers/shard1.safetensors", "blob_h3_img", Data(repeating: 9, count: 3000)),
        ])
        let teCacheRepo = try createHFRepo(in: cacheDir, repoID: "MiniMaxAI/MiniMax-H3", files: [
            ("FL2VA/text_encoder/config.json", "blob_h3_te", Data(repeating: 8, count: 900)),
        ])

        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let plan = try SourceCacheCleaner.planDeletion(for: h3, in: cacheDir)
        XCTAssertEqual(plan.presentRepoIDs, ["MiniMaxAI/MiniMax-H3-Image"])
        XCTAssertEqual(plan.freedBytes, 3000)

        _ = try SourceCacheCleaner.deleteOriginalWeights(for: h3, in: cacheDir)
        XCTAssertFalse(SourceCacheCleaner.hasOriginalWeights(for: h3, in: cacheDir))
        XCTAssertTrue(fm.fileExists(atPath: teWeight.path), "h3TextEncoderDirectory must NEVER be touched")
        XCTAssertEqual(try Data(contentsOf: teWeight), Data("valuable-h3-te".utf8))
        XCTAssertTrue(fm.fileExists(atPath: teCacheRepo.path), "External text-encoder repo must NEVER be touched")
    }

    // MARK: - 5. Menu Visibility Table (installed × cache present)

    func testMenuVisibilityTableInstalledByCachePresent() throws {
        let root = try makeTempDir("qis-u2-vis")
        defer { try? FileManager.default.removeItem(at: root) }

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let cases: [(installed: Bool, cachePresent: Bool, expectedVisible: Bool)] = [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ]

        for (idx, c) in cases.enumerated() {
            let modelsDir = root.appendingPathComponent("models-\(idx)", isDirectory: true)
            let cacheDir = root.appendingPathComponent("cache-\(idx)", isDirectory: true)
            try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)

            if c.installed {
                try populateConvertedModel(krea, bits: 8, in: modelsDir)
            }
            if c.cachePresent {
                try createHFRepo(in: cacheDir, repoID: "krea/Krea-2-Turbo", files: [
                    ("turbo.safetensors", "blob1", Data(repeating: 1, count: 128)),
                ])
            }

            let settings = Settings(modelsDirectory: modelsDir.path, sourceCacheDirectory: cacheDir.path)
            let resolved = WeightsResolver.resolve(model: krea, settings: settings)
            let hasCache = SourceCacheCleaner.hasOriginalWeights(for: krea, settings: settings)
            let visible = SourceCacheCleaner.canShowDeleteMenuItem(
                isInstalled: resolved.isInstalled,
                hasSourceCacheRepos: hasCache
            )
            XCTAssertEqual(
                visible,
                c.expectedVisible,
                "Mismatch for installed=\(c.installed), cachePresent=\(c.cachePresent)"
            )
        }

        // Also nil sourceCacheDirectory -> always false
        let noCacheSettings = Settings(modelsDirectory: root.path, sourceCacheDirectory: nil)
        XCTAssertFalse(SourceCacheCleaner.hasOriginalWeights(for: krea, settings: noCacheSettings))
    }

    // MARK: - 6. Upscalers in Settings: State Table & Install/Remove with Fake Downloader

    func testUpscalersSettingsStateTable() {
        XCTAssertEqual(Upscalers.photo.licenceName, "BSD-3")
        XCTAssertEqual(Upscalers.illustration.licenceName, "BSD-3")

        // Not installed
        let photoNotInstalled = UpscalerSettingsState(entry: Upscalers.photo, isInstalled: false, installedBytes: 0)
        XCTAssertEqual(photoNotInstalled.statusSummary, "Not installed · 34 MB download · BSD-3")

        let illusNotInstalled = UpscalerSettingsState(entry: Upscalers.illustration, isInstalled: false, installedBytes: 0)
        XCTAssertEqual(illusNotInstalled.statusSummary, "Not installed · 9 MB download · BSD-3")

        // Installing (indeterminate and determinate)
        let photoIndet = UpscalerSettingsState(entry: Upscalers.photo, isInstalled: false, installedBytes: 0, isInstalling: true, progressFraction: nil)
        XCTAssertEqual(photoIndet.statusSummary, "Installing…")

        let photo42 = UpscalerSettingsState(entry: Upscalers.photo, isInstalled: false, installedBytes: 0, isInstalling: true, progressFraction: 0.42)
        XCTAssertEqual(photo42.statusSummary, "Installing… 42%")

        // Installed
        let photoInstalled = UpscalerSettingsState(entry: Upscalers.photo, isInstalled: true, installedBytes: Upscalers.photo.sizeBytes)
        XCTAssertEqual(photoInstalled.statusSummary, "34 MB on disk · BSD-3")

        let illusInstalled = UpscalerSettingsState(entry: Upscalers.illustration, isInstalled: true, installedBytes: Upscalers.illustration.sizeBytes)
        XCTAssertEqual(illusInstalled.statusSummary, "9 MB on disk · BSD-3")
    }

    func testUpscalersInstallAndRemoveWithFakeDownloader() async throws {
        let root = try makeTempDir("qis-u2-upscalers")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path, sourceCacheDirectory: nil)
        let fakeDL = FakeSettingsUpscalerDownloader()
        fakeDL.payloadSizeBytes = 2_400_000 // ~3 MB with ceil

        // Initially neither installed
        XCTAssertFalse(Upscalers.isInstalled(Upscalers.photo, in: modelsDir))
        XCTAssertFalse(Upscalers.isInstalled(Upscalers.illustration, in: modelsDir))
        XCTAssertEqual(Upscalers.installedSizeBytes(Upscalers.photo, in: modelsDir), 0)

        // Install Photo via existing ensureInstalled path with progress
        let progressLock = NSLock()
        var progressEvents: [Int64] = []
        _ = try await Upscalers.ensureInstalled(Upscalers.photo, settings: settings, downloader: fakeDL) { prog in
            progressLock.withLock { progressEvents.append(prog.bytesDownloaded) }
        }
        XCTAssertTrue(Upscalers.isInstalled(Upscalers.photo, in: modelsDir))
        XCTAssertEqual(Upscalers.installedSizeBytes(Upscalers.photo, in: modelsDir), 2_400_000)
        XCTAssertEqual(fakeDL.downloadCount, 1)
        XCTAssertFalse(progressLock.withLock { progressEvents.isEmpty })

        let installedPhotoState = Upscalers.settingsState(for: Upscalers.photo, in: modelsDir)
        XCTAssertTrue(installedPhotoState.isInstalled)
        XCTAssertEqual(installedPhotoState.statusSummary, "3 MB on disk · BSD-3")

        // Install Illustration too
        fakeDL.payloadSizeBytes = 8_953_050
        _ = try await Upscalers.ensureInstalled(Upscalers.illustration, settings: settings, downloader: fakeDL)
        XCTAssertTrue(Upscalers.isInstalled(Upscalers.illustration, in: modelsDir))
        XCTAssertEqual(Upscalers.settingsState(for: Upscalers.illustration, in: modelsDir).statusSummary, "9 MB on disk · BSD-3")

        // Remove Photo: frees bytes, leaves Illustration intact
        let freed = try Upscalers.remove(Upscalers.photo, in: modelsDir)
        XCTAssertEqual(freed, 2_400_000)
        XCTAssertFalse(Upscalers.isInstalled(Upscalers.photo, in: modelsDir))
        XCTAssertEqual(Upscalers.installedSizeBytes(Upscalers.photo, in: modelsDir), 0)
        XCTAssertEqual(
            Upscalers.settingsState(for: Upscalers.photo, in: modelsDir).statusSummary,
            "Not installed · 34 MB download · BSD-3"
        )
        XCTAssertTrue(Upscalers.isInstalled(Upscalers.illustration, in: modelsDir))

        // Removing an already-absent upscaler is a no-op returning 0
        let freedAgain = try Upscalers.remove(Upscalers.photo, in: modelsDir)
        XCTAssertEqual(freedAgain, 0)
    }
}
