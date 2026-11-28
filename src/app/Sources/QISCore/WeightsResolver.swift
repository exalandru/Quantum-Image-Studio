import CryptoKit
import Foundation

// MARK: - QIS Converted Model Manifest (MODEL-FORMAT.md v1)

public struct QISManifestFile: Codable, Equatable, Sendable {
    public var path: String
    public var bytes: Int64
    public var sha256: String

    public init(path: String, bytes: Int64, sha256: String) {
        self.path = path
        self.bytes = bytes
        self.sha256 = sha256
    }
}

public struct QISComponentManifest: Codable, Equatable, Sendable {
    public var quantized: Bool
    public var bits: Int?
    public var groupSize: Int?
    public var files: [QISManifestFile]
    public var totalBytes: Int64

    public init(
        quantized: Bool,
        bits: Int? = nil,
        groupSize: Int? = nil,
        files: [QISManifestFile],
        totalBytes: Int64
    ) {
        self.quantized = quantized
        self.bits = bits
        self.groupSize = groupSize
        self.files = files
        self.totalBytes = totalBytes
    }
}

public struct QISModelManifest: Codable, Equatable, Sendable {
    public static let filename = "qis-model.json"
    public static let currentFormatVersion = 2

    /// Minimum converted format version required per family.
    /// Qwen-Image 2.1 requires v2 (includes the Qwen3-VL vision tower for reference-image editing).
    /// Other families remain compatible with v1.
    public static func minimumFormatVersion(for family: ModelFamily) -> Int {
        switch family {
        case .qwen21, .fibo2: return 2
        default: return 1
        }
    }

    public static func isFormatVersionSupported(_ version: Int, for family: ModelFamily) -> Bool {
        let minVer = minimumFormatVersion(for: family)
        return version >= minVer && version <= currentFormatVersion
    }

    public var formatVersion: Int
    public var family: String
    public var modelId: String?
    public var sourceRepo: String?
    public var sourceRevision: String?
    public var bits: Int
    public var groupSize: Int
    public var predicateVersion: Int
    public var components: [String: QISComponentManifest]

    public var totalBytes: Int64 {
        components.values.reduce(0) { $0 + $1.totalBytes }
    }

    public init(
        formatVersion: Int = QISModelManifest.currentFormatVersion,
        family: String,
        modelId: String? = nil,
        sourceRepo: String? = nil,
        sourceRevision: String? = nil,
        bits: Int,
        groupSize: Int = 64,
        predicateVersion: Int = 1,
        components: [String: QISComponentManifest]
    ) {
        self.formatVersion = formatVersion
        self.family = family
        self.modelId = modelId
        self.sourceRepo = sourceRepo
        self.sourceRevision = sourceRevision
        self.bits = bits
        self.groupSize = groupSize
        self.predicateVersion = predicateVersion
        self.components = components
    }

    public static func load(from directory: URL) throws -> QISModelManifest {
        let url = directory.appendingPathComponent(Self.filename, isDirectory: false)
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(QISModelManifest.self, from: data)
    }
}

public enum ManifestVerificationError: Error, LocalizedError, Equatable {
    case missingManifest(URL)
    case invalidFormatVersion(Int)
    case familyMismatch(expected: String, actual: String)
    case bitsMismatch(expected: Int, actual: Int)
    case missingFile(String)
    case sizeMismatch(path: String, expected: Int64, actual: Int64)
    case sha256Mismatch(path: String, expected: String, actual: String)

    public var errorDescription: String? {
        switch self {
        case .missingManifest(let url):
            return "Missing qis-model.json at \(url.path)"
        case .invalidFormatVersion(let v):
            return "Unsupported converted model formatVersion \(v)"
        case .familyMismatch(let expected, let actual):
            return "Converted model family mismatch: expected \(expected), got \(actual)"
        case .bitsMismatch(let expected, let actual):
            return "Converted model bits mismatch: expected \(expected), got \(actual)"
        case .missingFile(let rel):
            return "Missing converted file '\(rel)'"
        case .sizeMismatch(let path, let expected, let actual):
            return "Size mismatch for '\(path)': expected \(expected) bytes, got \(actual)"
        case .sha256Mismatch(let path, let expected, let actual):
            return "SHA-256 mismatch for '\(path)': expected \(expected), got \(actual)"
        }
    }
}

// MARK: - Installed & Source Resolution Types

public struct InstalledModelInfo: Equatable, Sendable {
    public var modelID: String
    public var bits: Int
    public var directory: URL
    public var manifest: QISModelManifest
    public var totalBytes: Int64

    public init(
        modelID: String,
        bits: Int,
        directory: URL,
        manifest: QISModelManifest,
        totalBytes: Int64
    ) {
        self.modelID = modelID
        self.bits = bits
        self.directory = directory
        self.manifest = manifest
        self.totalBytes = totalBytes
    }
}

public struct WeightFileStatus: Equatable, Sendable {
    public var relativePath: String
    public var url: URL
    public var present: Bool
    /// File size in bytes (resolving symlinks into HF blobs), or `nil` when missing.
    public var sizeBytes: Int64?

    public init(relativePath: String, url: URL, present: Bool, sizeBytes: Int64?) {
        self.relativePath = relativePath
        self.url = url
        self.present = present
        self.sizeBytes = sizeBytes
    }
}

public struct SourceSnapshotResolution: Equatable, Sendable {
    public var snapshotDirectory: URL?
    public var snapshotExists: Bool
    public var textEncoderDirectory: URL?
    public var companionDirectory: URL?
    public var files: [WeightFileStatus]

    public var missingFiles: [WeightFileStatus] {
        files.filter { !$0.present }
    }

    public var isComplete: Bool {
        snapshotExists && !files.isEmpty && files.allSatisfy(\.present)
    }

    public var totalPresentBytes: Int64 {
        files.compactMap(\.sizeBytes).reduce(0, +)
    }
}

/// Resolution of a model's installed converted weights on disk (used by UI and GenerationQueue).
public struct ResolvedWeights: Equatable, Sendable {
    public var model: ModelEntry
    public var installed: InstalledModelInfo?
    /// Present when an older converted directory exists on disk (e.g. Qwen-Image 2.1 v1 without
    /// the vision tower) and must be reconverted from the install sheet.
    public var outdatedInstalled: InstalledModelInfo?

    public var isInstalled: Bool {
        installed != nil
    }

    public var needsUpdate: Bool {
        installed == nil && outdatedInstalled != nil
    }

    /// Backwards-compatible alias: true iff a valid converted model directory is on disk.
    public var allFilesPresent: Bool {
        installed != nil
    }

    /// A model is runnable iff its catalogue status is `.available` and a valid converted directory is on disk.
    public var isRunnable: Bool {
        model.status == .available && installed != nil
    }

    public var installedBits: Int? {
        installed?.bits ?? outdatedInstalled?.bits
    }

    public var totalPresentBytes: Int64 {
        installed?.totalBytes ?? outdatedInstalled?.totalBytes ?? 0
    }

    public var weightPaths: ResolvedWeightPaths? {
        guard let installed else { return nil }
        return ResolvedWeightPaths(converted: installed.directory)
    }

    public init(model: ModelEntry, installed: InstalledModelInfo?, outdatedInstalled: InstalledModelInfo? = nil) {
        self.model = model
        self.installed = installed
        self.outdatedInstalled = outdatedInstalled
    }
}

// MARK: - WeightsResolver

/// Resolves QIS's own converted models under `settings.modelsDirectory`, verifies `qis-model.json`
/// manifests, and resolves optional read-only HF source snapshots under `settings.sourceCacheDirectory`.
public enum WeightsResolver {
    /// Converts `"org/name"` to `"models--org--name"`.
    public static func hubFolderName(for hfRepoID: String) -> String {
        "models--" + hfRepoID.replacingOccurrences(of: "/", with: "--")
    }

    /// Canonical converted directory path: `<modelsDirectory>/<model.id>/q<bits>`.
    public static func convertedDirectory(for model: ModelEntry, bits: Int, in modelsDirectory: URL) -> URL {
        modelsDirectory
            .appendingPathComponent(model.id, isDirectory: true)
            .appendingPathComponent("q\(bits)", isDirectory: true)
    }

    /// Resolves whether a valid converted model exists for `model` in `settings.modelsDirectory`.
    public static func resolve(model: ModelEntry, settings: Settings) -> ResolvedWeights {
        let installed = resolveInstalled(model: model, modelsDirectory: settings.modelsDirectoryURL)
        let outdated = installed == nil ? resolveOutdated(model: model, modelsDirectory: settings.modelsDirectoryURL) : nil
        return ResolvedWeights(model: model, installed: installed, outdatedInstalled: outdated)
    }

    /// Returns the highest-precision valid converted installation for `model` under `modelsDirectory`, or `nil`.
    public static func resolveInstalled(model: ModelEntry, modelsDirectory: URL) -> InstalledModelInfo? {
        let precisions = model.allowedPrecisions.isEmpty ? [8, 6, 4] : model.allowedPrecisions.sorted(by: >)
        for bits in precisions {
            let dir = convertedDirectory(for: model, bits: bits, in: modelsDirectory)
            if let info = validateConvertedDirectory(dir, expectedModel: model, expectedBits: bits) {
                return info
            }
        }
        return nil
    }

    /// Returns the highest-precision outdated (older `formatVersion`) installation for `model`, or `nil`.
    public static func resolveOutdated(model: ModelEntry, modelsDirectory: URL) -> InstalledModelInfo? {
        let minVer = QISModelManifest.minimumFormatVersion(for: model.family)
        guard minVer > 1 else { return nil }
        let precisions = model.allowedPrecisions.isEmpty ? [8, 6, 4] : model.allowedPrecisions.sorted(by: >)
        for bits in precisions {
            let dir = convertedDirectory(for: model, bits: bits, in: modelsDirectory)
            if let info = validateConvertedDirectory(
                dir,
                expectedModel: model,
                expectedBits: bits,
                allowOutdatedFormatVersion: true
            ), info.manifest.formatVersion < minVer {
                return info
            }
        }
        return nil
    }

    /// Lists all valid converted precision installations for `model` under `modelsDirectory`.
    public static func listInstalledPrecisions(model: ModelEntry, modelsDirectory: URL) -> [InstalledModelInfo] {
        let precisions = model.allowedPrecisions.isEmpty ? [8, 6, 4] : model.allowedPrecisions.sorted(by: >)
        return precisions.compactMap { bits in
            let dir = convertedDirectory(for: model, bits: bits, in: modelsDirectory)
            return validateConvertedDirectory(dir, expectedModel: model, expectedBits: bits)
        }
    }

    /// Fast structural + file-size validation of a converted model directory (used for UI status and pre-generation check).
    public static func validateConvertedDirectory(
        _ directory: URL,
        expectedModel: ModelEntry,
        expectedBits: Int? = nil,
        allowOutdatedFormatVersion: Bool = false
    ) -> InstalledModelInfo? {
        let fm = FileManager.default
        let manifestURL = directory.appendingPathComponent(QISModelManifest.filename, isDirectory: false)
        guard fm.fileExists(atPath: manifestURL.path),
              let manifest = try? QISModelManifest.load(from: directory)
        else {
            return nil
        }
        let versionOK = allowOutdatedFormatVersion
            ? (manifest.formatVersion >= 1 && manifest.formatVersion <= QISModelManifest.currentFormatVersion)
            : QISModelManifest.isFormatVersionSupported(manifest.formatVersion, for: expectedModel.family)
        guard versionOK,
              manifest.family == expectedModel.family.rawValue,
              [8, 6, 4].contains(manifest.bits),
              !manifest.components.isEmpty
        else {
            return nil
        }
        if let expectedBits, manifest.bits != expectedBits {
            return nil
        }

        var sumBytes: Int64 = 0
        for comp in manifest.components.values {
            for file in comp.files {
                let fileURL = directory.appendingPathComponent(file.path, isDirectory: false)
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: fileURL.path, isDirectory: &isDir), !isDir.boolValue,
                      let attrs = try? fm.attributesOfItem(atPath: fileURL.path),
                      let size = (attrs[.size] as? NSNumber)?.int64Value,
                      size == file.bytes
                else {
                    return nil
                }
                sumBytes += size
            }
        }

        return InstalledModelInfo(
            modelID: expectedModel.id,
            bits: manifest.bits,
            directory: directory,
            manifest: manifest,
            totalBytes: sumBytes
        )
    }

    /// Full cryptographic SHA-256 verification of every file listed in `qis-model.json`.
    @discardableResult
    public static func verifyManifestSHA256(
        at directory: URL,
        expectedFamily: ModelFamily? = nil,
        expectedBits: Int? = nil
    ) throws -> QISModelManifest {
        let fm = FileManager.default
        let manifestURL = directory.appendingPathComponent(QISModelManifest.filename, isDirectory: false)
        guard fm.fileExists(atPath: manifestURL.path) else {
            throw ManifestVerificationError.missingManifest(manifestURL)
        }
        let manifest = try QISModelManifest.load(from: directory)
        let resolvedFamily = expectedFamily ?? ModelFamily(rawValue: manifest.family)
        let versionOK = resolvedFamily.map { QISModelManifest.isFormatVersionSupported(manifest.formatVersion, for: $0) }
            ?? (manifest.formatVersion == QISModelManifest.currentFormatVersion)
        guard versionOK else {
            throw ManifestVerificationError.invalidFormatVersion(manifest.formatVersion)
        }
        if let expectedFamily, manifest.family != expectedFamily.rawValue {
            throw ManifestVerificationError.familyMismatch(expected: expectedFamily.rawValue, actual: manifest.family)
        }
        if let expectedBits, manifest.bits != expectedBits {
            throw ManifestVerificationError.bitsMismatch(expected: expectedBits, actual: manifest.bits)
        }

        for comp in manifest.components.values {
            for file in comp.files {
                let fileURL = directory.appendingPathComponent(file.path, isDirectory: false)
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: fileURL.path, isDirectory: &isDir), !isDir.boolValue else {
                    throw ManifestVerificationError.missingFile(file.path)
                }
                let attrs = try fm.attributesOfItem(atPath: fileURL.path)
                let actualSize = (attrs[.size] as? NSNumber)?.int64Value ?? -1
                guard actualSize == file.bytes else {
                    throw ManifestVerificationError.sizeMismatch(path: file.path, expected: file.bytes, actual: actualSize)
                }
                let actualSHA = try WeightsDownloader.sha256OfFile(at: fileURL)
                guard actualSHA.lowercased() == file.sha256.lowercased() else {
                    throw ManifestVerificationError.sha256Mismatch(path: file.path, expected: file.sha256, actual: actualSHA)
                }
            }
        }
        return manifest
    }

    /// Removes all installed converted precision directories for `model` under `modelsDirectory`.
    /// Returns the total bytes freed.
    @discardableResult
    public static func removeInstalled(model: ModelEntry, modelsDirectory: URL) throws -> Int64 {
        let fm = FileManager.default
        let modelDir = modelsDirectory.appendingPathComponent(model.id, isDirectory: true)
        guard fm.fileExists(atPath: modelDir.path) else { return 0 }
        let freed = directorySizeBytes(at: modelDir)
        try fm.removeItem(at: modelDir)
        return freed
    }

    /// Removes a specific precision directory `<modelsDirectory>/<model.id>/q<bits>`.
    @discardableResult
    public static func removeInstalledPrecision(model: ModelEntry, bits: Int, modelsDirectory: URL) throws -> Int64 {
        let fm = FileManager.default
        let dir = convertedDirectory(for: model, bits: bits, in: modelsDirectory)
        guard fm.fileExists(atPath: dir.path) else { return 0 }
        let freed = directorySizeBytes(at: dir)
        try fm.removeItem(at: dir)
        return freed
    }

    public static func directorySizeBytes(at url: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return 0 }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  vals.isRegularFile == true,
                  let sz = vals.fileSize
            else { continue }
            total += Int64(sz)
        }
        return total
    }

    // MARK: - Read-Only HF Source Cache Resolution

    /// Checks whether a Hugging Face cache directory (such as `settings.sourceCacheDirectory` or
    /// `<modelsDirectory>/.downloads/<model.id>`) holds a complete source snapshot for `model`.
    public static func resolveSourceSnapshot(
        model: ModelEntry,
        cacheDirectory: URL,
        h3TextEncoderDirectory: URL? = nil
    ) -> SourceSnapshotResolution {
        let fm = FileManager.default
        guard let repoID = model.hfRepoID else {
            return SourceSnapshotResolution(
                snapshotDirectory: nil,
                snapshotExists: false,
                textEncoderDirectory: nil,
                companionDirectory: nil,
                files: []
            )
        }

        let repoRoot = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(hubFolderName(for: repoID), isDirectory: true)
        let snapshotsRoot = repoRoot.appendingPathComponent("snapshots", isDirectory: true)

        let snapshotDir = resolveSnapshotDirectory(
            repoRoot: repoRoot,
            snapshotsRoot: snapshotsRoot,
            preferredRevision: model.snapshotRevision,
            fm: fm
        )
        var isDir: ObjCBool = false
        let snapshotExists = snapshotDir.map { fm.fileExists(atPath: $0.path, isDirectory: &isDir) && isDir.boolValue } ?? false

        var statuses: [WeightFileStatus] = []
        if let snapshotDir {
            for rel in model.requiredFiles {
                let url = snapshotDir.appendingPathComponent(rel, isDirectory: false)
                statuses.append(inspectFile(relativePath: rel, url: url, fm: fm))
            }
        } else {
            let fallback = snapshotsRoot.appendingPathComponent(model.snapshotRevision ?? "main", isDirectory: true)
            for rel in model.requiredFiles {
                let url = fallback.appendingPathComponent(rel, isDirectory: false)
                statuses.append(WeightFileStatus(relativePath: rel, url: url, present: false, sizeBytes: nil))
            }
        }

        var externalTEDir: URL? = nil
        if model.requiresExternalTextEncoder {
            // 1. Prefer the optional dev h3TextEncoderDirectory (read-only) if set and present on disk.
            var teCandidate: URL? = nil
            if let explicit = h3TextEncoderDirectory {
                var teIsDir: ObjCBool = false
                if fm.fileExists(atPath: explicit.path, isDirectory: &teIsDir), teIsDir.boolValue {
                    teCandidate = explicit
                }
            }
            // 2. Fallback to externalTextEncoderRepoID inside cacheDirectory.
            if teCandidate == nil, let teRepo = model.externalTextEncoderRepoID {
                let teRepoRoot = cacheDirectory
                    .appendingPathComponent("hub", isDirectory: true)
                    .appendingPathComponent(hubFolderName(for: teRepo), isDirectory: true)
                let teSnaps = teRepoRoot.appendingPathComponent("snapshots", isDirectory: true)
                if let snap = resolveSnapshotDirectory(
                    repoRoot: teRepoRoot,
                    snapshotsRoot: teSnaps,
                    preferredRevision: model.externalTextEncoderRevision,
                    fm: fm
                ) {
                    if let prefix = model.externalTextEncoderPathPrefix, !prefix.isEmpty {
                        teCandidate = snap.appendingPathComponent(prefix, isDirectory: true)
                    } else {
                        teCandidate = snap
                    }
                }
            }
            let resolvedTE = teCandidate ?? h3TextEncoderDirectory
            externalTEDir = resolvedTE
            if let resolvedTE {
                var teFiles = model.externalTextEncoderFiles
                // Weight shards are derived from the index once it is on disk (an absent index is already
                // reported missing above, which keeps the snapshot incomplete).
                if let shards = ExternalTextEncoderShards.neededShardNames(
                    inDirectory: resolvedTE,
                    keptLayers: model.externalTextEncoderKeptLayers
                ) {
                    for shard in shards where !teFiles.contains(shard) { teFiles.append(shard) }
                }
                for rel in teFiles {
                    let url = resolvedTE.appendingPathComponent(rel, isDirectory: false)
                    statuses.append(inspectFile(relativePath: "text_encoder/\(rel)", url: url, fm: fm))
                }
            } else {
                for rel in model.externalTextEncoderFiles {
                    statuses.append(WeightFileStatus(
                        relativePath: "text_encoder/\(rel)",
                        url: cacheDirectory.appendingPathComponent(rel),
                        present: false,
                        sizeBytes: nil
                    ))
                }
            }
        }

        var companionDir: URL? = nil
        if model.requiresCompanion, let compRepo = model.companionRepoID {
            let compRepoRoot = cacheDirectory
                .appendingPathComponent("hub", isDirectory: true)
                .appendingPathComponent(hubFolderName(for: compRepo), isDirectory: true)
            let compSnaps = compRepoRoot.appendingPathComponent("snapshots", isDirectory: true)
            let resolvedComp = resolveSnapshotDirectory(
                repoRoot: compRepoRoot,
                snapshotsRoot: compSnaps,
                preferredRevision: model.companionRevision,
                fm: fm
            )
            companionDir = resolvedComp
            if let resolvedComp {
                for rel in model.companionFiles {
                    let url = resolvedComp.appendingPathComponent(rel, isDirectory: false)
                    statuses.append(inspectFile(relativePath: "companion/\(rel)", url: url, fm: fm))
                }
            } else {
                for rel in model.companionFiles {
                    statuses.append(WeightFileStatus(
                        relativePath: "companion/\(rel)",
                        url: compSnaps.appendingPathComponent(rel),
                        present: false,
                        sizeBytes: nil
                    ))
                }
            }
        }

        return SourceSnapshotResolution(
            snapshotDirectory: snapshotDir,
            snapshotExists: snapshotExists,
            textEncoderDirectory: externalTEDir,
            companionDirectory: companionDir,
            files: statuses
        )
    }

    /// Checks `settings.sourceCacheDirectory` (read-only) for a complete source snapshot.
    public static func resolveSourceCache(model: ModelEntry, settings: Settings) -> SourceSnapshotResolution? {
        guard let cacheDir = settings.sourceCacheDirectoryURL else { return nil }
        return resolveSourceSnapshot(
            model: model,
            cacheDirectory: cacheDir,
            h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
        )
    }

    private static func resolveSnapshotDirectory(
        repoRoot: URL,
        snapshotsRoot: URL,
        preferredRevision: String?,
        fm: FileManager
    ) -> URL? {
        var isDir: ObjCBool = false

        if let rev = preferredRevision, !rev.isEmpty {
            let candidate = snapshotsRoot.appendingPathComponent(rev, isDirectory: true)
            if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                return candidate
            }
        }

        let refMain = repoRoot.appendingPathComponent("refs/main", isDirectory: false)
        if let raw = try? String(contentsOf: refMain, encoding: .utf8) {
            let rev = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !rev.isEmpty {
                let candidate = snapshotsRoot.appendingPathComponent(rev, isDirectory: true)
                if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                    return candidate
                }
            }
        }

        if let entries = try? fm.contentsOfDirectory(atPath: snapshotsRoot.path) {
            for name in entries.sorted() where !name.hasPrefix(".") {
                let candidate = snapshotsRoot.appendingPathComponent(name, isDirectory: true)
                if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                    return candidate
                }
            }
        }

        if let rev = preferredRevision, !rev.isEmpty {
            return snapshotsRoot.appendingPathComponent(rev, isDirectory: true)
        }
        return nil
    }

    private static func inspectFile(relativePath: String, url: URL, fm: FileManager) -> WeightFileStatus {
        let resolved = url.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: resolved.path, isDirectory: &isDir), !isDir.boolValue else {
            return WeightFileStatus(relativePath: relativePath, url: url, present: false, sizeBytes: nil)
        }
        let attrs = try? fm.attributesOfItem(atPath: resolved.path)
        let size = (attrs?[.size] as? NSNumber)?.int64Value
        return WeightFileStatus(relativePath: relativePath, url: url, present: true, sizeBytes: size)
    }
}
