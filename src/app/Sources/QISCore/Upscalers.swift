import Foundation

/// Supported Real-ESRGAN upscaler models (image action, not a generation model).
public enum UpscalerID: String, Codable, CaseIterable, Hashable, Sendable {
    case photo = "photo"
    case illustration = "illustration"
}

/// Specification for one Real-ESRGAN upscaler checkpoint.
public struct UpscalerEntry: Codable, Equatable, Hashable, Sendable, Identifiable {
    public var id: String { upscalerID.rawValue }
    public var upscalerID: UpscalerID
    /// QDS / history model key (`"realesrgan-x4plus"` or `"realesrgan-x4plus-anime"`).
    public var qdsKey: String
    /// Short segmented-control label (`"Photo"` or `"Illustration"`).
    public var label: String
    /// Human-readable name for history / queue (`"Real-ESRGAN ×4"` / `"Real-ESRGAN ×4 anime"`).
    public var displayName: String
    /// Subtitle shown in the popover once weights are present on disk.
    public var detailSubtitle: String
    public var hfRepoID: String
    public var snapshotRevision: String
    public var filename: String
    public var sizeBytes: Int64
    public var sizeMB: Int
    public var supportedScales: [Int]
    public var nativeScale: Int
    public var licenceName: String

    public init(
        upscalerID: UpscalerID,
        qdsKey: String,
        label: String,
        displayName: String,
        detailSubtitle: String,
        hfRepoID: String,
        snapshotRevision: String,
        filename: String = "model.safetensors",
        sizeBytes: Int64,
        sizeMB: Int,
        supportedScales: [Int] = [2, 4],
        nativeScale: Int = 4,
        licenceName: String = "BSD-3"
    ) {
        self.upscalerID = upscalerID
        self.qdsKey = qdsKey
        self.label = label
        self.displayName = displayName
        self.detailSubtitle = detailSubtitle
        self.hfRepoID = hfRepoID
        self.snapshotRevision = snapshotRevision
        self.filename = filename
        self.sizeBytes = sizeBytes
        self.sizeMB = sizeMB
        self.supportedScales = supportedScales
        self.nativeScale = nativeScale
        self.licenceName = licenceName
    }
}

/// Presentation state for one upscaler row in Settings.
public struct UpscalerSettingsState: Equatable, Sendable {
    public var entry: UpscalerEntry
    public var isInstalled: Bool
    public var installedBytes: Int64
    public var isInstalling: Bool
    public var progressFraction: Double?

    public init(
        entry: UpscalerEntry,
        isInstalled: Bool,
        installedBytes: Int64,
        isInstalling: Bool = false,
        progressFraction: Double? = nil
    ) {
        self.entry = entry
        self.isInstalled = isInstalled
        self.installedBytes = installedBytes
        self.isInstalling = isInstalling
        self.progressFraction = progressFraction
    }

    public var statusSummary: String {
        if isInstalling {
            if let frac = progressFraction, frac > 0, frac < 1 {
                return "Installing… \(Int((frac * 100).rounded()))%"
            }
            return "Installing…"
        }
        if isInstalled {
            let sizeBytes = installedBytes > 0 ? installedBytes : entry.sizeBytes
            return "\(Upscalers.formatMB(sizeBytes)) on disk · \(entry.licenceName)"
        }
        return "Not installed · \(entry.sizeMB) MB download · \(entry.licenceName)"
    }
}

public enum UpscalerWeightsError: Error, LocalizedError, Equatable {
    case downloadedFileMissing(String)
    case installFailed(String)

    public var errorDescription: String? {
        switch self {
        case .downloadedFileMissing(let path):
            return "Downloaded upscaler weights file missing: \(path)"
        case .installFailed(let msg):
            return "Failed to install upscaler weights: \(msg)"
        }
    }
}

/// Catalogue, validation, default-choice table, and on-demand weights management for Real-ESRGAN upscalers.
public enum Upscalers {
    /// Maximum rendered pixels at native ×4 (`8192 × 8192 = 67,108,864`), matching `UpscalerSpec.maxRenderPixels`.
    public static let maxRenderPixels: Int64 = 8192 * 8192
    public static let nativeScale: Int = 4
    public static let supportedScales: [Int] = [2, 4]

    public static let photo = UpscalerEntry(
        upscalerID: .photo,
        qdsKey: "realesrgan-x4plus",
        label: "Photo",
        displayName: "Real-ESRGAN ×4",
        detailSubtitle: "Real-ESRGAN x4plus — for photos and renders",
        hfRepoID: "mlx-community/Real-ESRGAN-x4plus",
        snapshotRevision: "16c284e716eeec6a5634154c813b9148d35e8ea8",
        filename: "model.safetensors",
        sizeBytes: 33_461_689,
        sizeMB: 34
    )

    public static let illustration = UpscalerEntry(
        upscalerID: .illustration,
        qdsKey: "realesrgan-x4plus-anime",
        label: "Illustration",
        displayName: "Real-ESRGAN ×4 anime",
        detailSubtitle: "Real-ESRGAN x4plus anime 6B — for Anima and drawn styles",
        hfRepoID: "mlx-community/Real-ESRGAN-x4plus-anime-6B",
        snapshotRevision: "5fa0cb713afb4daa2c4146c615f10cec886a8759",
        filename: "model.safetensors",
        sizeBytes: 8_953_050,
        sizeMB: 9
    )

    public static let all: [UpscalerEntry] = [photo, illustration]

    public static func entry(for id: UpscalerID) -> UpscalerEntry {
        switch id {
        case .photo: return photo
        case .illustration: return illustration
        }
    }

    /// Resolves either a native upscaler id (`"photo"`, `"illustration"`) or a QDS key
    /// (`"realesrgan-x4plus"`, `"realesrgan-x4plus-anime"`).
    public static func entry(forAnyID raw: String) -> UpscalerEntry? {
        all.first { $0.id == raw || $0.qdsKey == raw }
    }

    /// Source kind key used to remember the user's last upscaler choice per kind.
    /// `"anima"` for images generated by Anima; `"other"` for all other models.
    public static func sourceKind(forSourceModelID modelID: String) -> String {
        if modelID == "anima" || modelID == "anima-turbo" {
            return "anima"
        }
        if let known = Catalogue.model(forQDSModelID: modelID), known.family == .anima {
            return "anima"
        }
        return "other"
    }

    /// Default upscaler model for a source image's model ID:
    /// Illustration when the source image came from Anima, otherwise Photo.
    public static func defaultModel(forSourceModelID modelID: String) -> UpscalerID {
        sourceKind(forSourceModelID: modelID) == "anima" ? .illustration : .photo
    }

    /// Resolves the initial upscaler model for a source image, honoring a remembered choice per kind.
    public static func initialModel(
        forSourceModelID modelID: String,
        rememberedByKind: [String: String]
    ) -> UpscalerID {
        let kind = sourceKind(forSourceModelID: modelID)
        if let saved = rememberedByKind[kind], let parsed = UpscalerID(rawValue: saved) {
            return parsed
        }
        return defaultModel(forSourceModelID: modelID)
    }

    /// Mirrors `UpscalerSpec.validateInputSize` in `src/engine/Sources/QISEngine/Upscale/UpscalerSpec.swift`.
    /// Returns `nil` if valid, or the exact engine refusal message if the native ×4 render exceeds `8192 × 8192`.
    public static func validateInputSize(width: Int, height: Int) -> String? {
        guard width > 0, height > 0 else {
            return "input image \(width)x\(height) exceeds max render budget of \(maxRenderPixels) pixels (at x4 native scale)"
        }
        let renderW = Int64(width) * Int64(nativeScale)
        let renderH = Int64(height) * Int64(nativeScale)
        let (renderPixels, overflow) = renderW.multipliedReportingOverflow(by: renderH)
        if overflow || renderPixels > maxRenderPixels {
            return "input image \(width)x\(height) exceeds max render budget of \(maxRenderPixels) pixels (at x4 native scale)"
        }
        return nil
    }

    /// Short badge label for an upscaled image, e.g. `"×4 · Photo"` or `"×2 · Illustration"`.
    public static func tagLabel(scale: Int, modelID: String) -> String {
        let modelLabel = entry(forAnyID: modelID)?.label ?? "Photo"
        return "×\(scale) · \(modelLabel)"
    }

    // MARK: - Weights Paths & On-Demand Install

    /// Target directory: `<modelsDirectory>/upscalers/<id>/`.
    public static func weightsDirectory(for entry: UpscalerEntry, in modelsDirectory: URL) -> URL {
        modelsDirectory
            .appendingPathComponent("upscalers", isDirectory: true)
            .appendingPathComponent(entry.id, isDirectory: true)
    }

    /// Target weights file: `<modelsDirectory>/upscalers/<id>/model.safetensors`.
    public static func weightsFileURL(for entry: UpscalerEntry, in modelsDirectory: URL) -> URL {
        weightsDirectory(for: entry, in: modelsDirectory)
            .appendingPathComponent(entry.filename, isDirectory: false)
    }

    /// Returns `true` iff `<modelsDirectory>/upscalers/<id>/model.safetensors` is present and non-empty.
    public static func isInstalled(_ entry: UpscalerEntry, in modelsDirectory: URL) -> Bool {
        let fileURL = weightsFileURL(for: entry, in: modelsDirectory)
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: fileURL.path, isDirectory: &isDir), !isDir.boolValue else {
            return false
        }
        let attrs = try? fm.attributesOfItem(atPath: fileURL.path)
        let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        return size > 0
    }

    /// Total bytes on disk occupied by the installed upscaler directory (0 if not installed).
    public static func installedSizeBytes(_ entry: UpscalerEntry, in modelsDirectory: URL) -> Int64 {
        guard isInstalled(entry, in: modelsDirectory) else { return 0 }
        return WeightsResolver.directorySizeBytes(at: weightsDirectory(for: entry, in: modelsDirectory))
    }

    /// Removes `<modelsDirectory>/upscalers/<id>/` and returns bytes freed (0 if not present).
    @discardableResult
    public static func remove(_ entry: UpscalerEntry, in modelsDirectory: URL) throws -> Int64 {
        let dir = weightsDirectory(for: entry, in: modelsDirectory)
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.path) else { return 0 }
        let freed = WeightsResolver.directorySizeBytes(at: dir)
        try fm.removeItem(at: dir)
        return freed
    }

    /// Formats a byte count in decimal MB (e.g. `8_953_050` -> `"9 MB"`, `33_461_689` -> `"34 MB"`).
    public static func formatMB(_ bytes: Int64) -> String {
        guard bytes > 0 else { return "0 MB" }
        let mb = max(1, Int(ceil(Double(bytes) / 1_000_000.0)))
        return "\(mb) MB"
    }

    /// Evaluates the Settings presentation state for one upscaler entry.
    public static func settingsState(
        for entry: UpscalerEntry,
        in modelsDirectory: URL,
        isInstalling: Bool = false,
        progressFraction: Double? = nil
    ) -> UpscalerSettingsState {
        let installed = isInstalled(entry, in: modelsDirectory)
        let bytes = installed ? installedSizeBytes(entry, in: modelsDirectory) : 0
        return UpscalerSettingsState(
            entry: entry,
            isInstalled: installed,
            installedBytes: bytes,
            isInstalling: isInstalling,
            progressFraction: progressFraction
        )
    }

    /// Looks up the upscaler's `model.safetensors` inside a read-only HF cache directory (resolving symlinks).
    public static func resolveSourceCacheFile(for entry: UpscalerEntry, in cacheDirectory: URL) -> URL? {
        let fm = FileManager.default
        let repoRoot = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: entry.hfRepoID), isDirectory: true)
        let snapshotsRoot = repoRoot.appendingPathComponent("snapshots", isDirectory: true)

        var candidates: [URL] = []
        candidates.append(snapshotsRoot.appendingPathComponent(entry.snapshotRevision, isDirectory: true))

        let refMain = repoRoot.appendingPathComponent("refs/main", isDirectory: false)
        if let raw = try? String(contentsOf: refMain, encoding: .utf8) {
            let rev = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !rev.isEmpty {
                candidates.append(snapshotsRoot.appendingPathComponent(rev, isDirectory: true))
            }
        }

        if let dirs = try? fm.contentsOfDirectory(atPath: snapshotsRoot.path) {
            for name in dirs.sorted() where !name.hasPrefix(".") {
                candidates.append(snapshotsRoot.appendingPathComponent(name, isDirectory: true))
            }
        }

        for snapDir in candidates {
            let fileURL = snapDir.appendingPathComponent(entry.filename, isDirectory: false)
            let resolved = fileURL.resolvingSymlinksInPath()
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: resolved.path, isDirectory: &isDir), !isDir.boolValue {
                let attrs = try? fm.attributesOfItem(atPath: resolved.path)
                let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
                if size > 0 {
                    return resolved
                }
            }
        }
        return nil
    }

    /// Ensures the upscaler weights are installed at `<modelsDirectory>/upscalers/<id>/model.safetensors`.
    ///
    /// Order:
    /// 1. Already installed -> returns immediately (no download).
    /// 2. Present in `settings.sourceCacheDirectory` (read-only) -> copies atomically into `upscalers/<id>/`.
    /// 3. Otherwise downloads via `downloader` into a temporary staging dir, installs atomically, and cleans up.
    ///
    /// On cancellation or failure, removes all temporary staging and `.part` files so no partial weights remain.
    @discardableResult
    public static func ensureInstalled(
        _ entry: UpscalerEntry,
        settings: Settings,
        downloader: any WeightsDownloading,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)? = nil
    ) async throws -> URL {
        let modelsDir = settings.modelsDirectoryURL
        let targetDir = weightsDirectory(for: entry, in: modelsDir)
        let targetFile = weightsFileURL(for: entry, in: modelsDir)

        if isInstalled(entry, in: modelsDir) {
            return targetDir
        }

        let fm = FileManager.default
        try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)

        // 1. Try read-only source cache first (zero network)
        if let cacheDir = settings.sourceCacheDirectoryURL,
           let cachedFile = resolveSourceCacheFile(for: entry, in: cacheDir) {
            if Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            try atomicCopyFile(from: cachedFile, to: targetFile)
            return targetDir
        }

        // 2. Download via WeightsDownloading into an isolated staging directory
        let stagingDir = modelsDir
            .appendingPathComponent("upscalers", isDirectory: true)
            .appendingPathComponent(".staging-\(entry.id)-\(UUID().uuidString.prefix(8))", isDirectory: true)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: stagingDir)
        }

        do {
            try await downloader.downloadFiles(
                repoID: entry.hfRepoID,
                revision: entry.snapshotRevision,
                files: [entry.filename],
                into: stagingDir,
                modelID: "upscaler-\(entry.id)",
                onProgress: onProgress
            )
            if Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            guard let downloadedFile = resolveSourceCacheFile(for: entry, in: stagingDir) else {
                throw UpscalerWeightsError.downloadedFileMissing(entry.filename)
            }
            try atomicCopyFile(from: downloadedFile, to: targetFile)
            return targetDir
        } catch {
            // Ensure no partial or stale file remains in targetDir on cancel/failure.
            let partFiles = (try? fm.contentsOfDirectory(at: targetDir, includingPropertiesForKeys: nil)) ?? []
            for url in partFiles where url.lastPathComponent.hasPrefix(".") || url.pathExtension == "part" {
                try? fm.removeItem(at: url)
            }
            throw error
        }
    }

    private static func atomicCopyFile(from src: URL, to dst: URL) throws {
        let fm = FileManager.default
        let dir = dst.deletingLastPathComponent()
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let partURL = dir.appendingPathComponent(".\(dst.lastPathComponent).\(UUID().uuidString.prefix(8)).part", isDirectory: false)
        try? fm.removeItem(at: partURL)
        do {
            try fm.copyItem(at: src, to: partURL)
            if rename(partURL.path, dst.path) != 0 {
                let err = errno
                try? fm.removeItem(at: partURL)
                throw UpscalerWeightsError.installFailed(String(cString: strerror(err)))
            }
        } catch {
            try? fm.removeItem(at: partURL)
            throw error
        }
    }
}
