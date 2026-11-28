import Foundation

/// Specification for the local prompt rewriter component (Gemma 4 E4B, Apache-2.0).
/// The rewriter is a component, not a model in the diffusion model picker.
public enum Rewriter {
    public static let id = "gemma-4-e4b-it-4bit"
    public static let displayName = "Gemma 4 E4B"
    public static let hfRepoID = "mlx-community/gemma-4-e4b-it-4bit"
    public static let snapshotRevision = "main"
    public static let licenceName = "Apache-2.0"
    public static let licenceURL = "https://huggingface.co/google/gemma-4-E4B-it"
    /// Measured total size on disk (~5.18 GB / 4.82 GiB, displayed as "4.9 GB download" per spec).
    public static let downloadSizeBytes: Int64 = 5_179_239_349
    public static let diskSafetyMarginBytes: Int64 = 512_000_000

    /// Plain local-folder dev source checked when present (never modified; read-only).
    /// Override with `QIS_REWRITER_SOURCE_DIR` env var or pass `devLocalSourceRoot: nil` in tests.
    public static let defaultDevLocalSourceRoot = "$QUANTUM_DEV_DATA/QIS/llm-eval"

    public static let requiredFiles: [String] = [
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        "model.safetensors",
    ]

    /// Target directory: `<modelsDirectory>/rewriter/gemma-4-e4b-it-4bit/`.
    public static func weightsDirectory(in modelsDirectory: URL) -> URL {
        modelsDirectory
            .appendingPathComponent("rewriter", isDirectory: true)
            .appendingPathComponent(id, isDirectory: true)
    }

    /// Returns `true` iff `<modelsDirectory>/rewriter/gemma-4-e4b-it-4bit/` has `config.json`,
    /// `tokenizer.json`, and at least one non-empty `.safetensors` file.
    public static func isInstalled(in modelsDirectory: URL) -> Bool {
        hasValidWeights(at: weightsDirectory(in: modelsDirectory))
    }

    public static func hasValidWeights(at directory: URL) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        let configURL = directory.appendingPathComponent("config.json", isDirectory: false)
        let tokenizerURL = directory.appendingPathComponent("tokenizer.json", isDirectory: false)
        guard fm.fileExists(atPath: configURL.path), fm.fileExists(atPath: tokenizerURL.path) else {
            return false
        }
        guard let entries = try? fm.contentsOfDirectory(atPath: directory.path) else {
            return false
        }
        for name in entries where name.hasSuffix(".safetensors") {
            let fileURL = directory.appendingPathComponent(name, isDirectory: false).resolvingSymlinksInPath()
            let attrs = try? fm.attributesOfItem(atPath: fileURL.path)
            let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            if size > 0 {
                return true
            }
        }
        return false
    }

    /// Total bytes on disk occupied by the installed rewriter directory (0 if not installed).
    public static func installedSizeBytes(in modelsDirectory: URL) -> Int64 {
        let dir = weightsDirectory(in: modelsDirectory)
        guard isInstalled(in: modelsDirectory) else { return 0 }
        return directorySizeBytes(dir)
    }

    /// Removes `<modelsDirectory>/rewriter/gemma-4-e4b-it-4bit/`.
    public static func remove(in modelsDirectory: URL) throws {
        let dir = weightsDirectory(in: modelsDirectory)
        let fm = FileManager.default
        if fm.fileExists(atPath: dir.path) {
            try fm.removeItem(at: dir)
        }
    }

    /// Resolves a read-only local source directory for the rewriter weights, checking in order:
    /// 1. `QIS_REWRITER_SOURCE_DIR` environment variable (plain local folder)
    /// 2. `settings.sourceCacheDirectory`:
    ///    - standard Hugging Face cache (`hub/models--mlx-community--gemma-4-e4b-it-4bit/snapshots/<rev>/`)
    ///    - plain local folder (`<dir>/mlx-community/gemma-4-e4b-it-4bit` or `<dir>/gemma-4-e4b-it-4bit`)
    /// 3. Dev local-folder source root (`devLocalSourceRoot`, default `$QUANTUM_DEV_DATA/QIS/llm-eval`):
    ///    - `<root>/mlx-community/gemma-4-e4b-it-4bit` or `<root>/gemma-4-e4b-it-4bit`
    public static func resolveLocalSource(
        settings: Settings,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        devLocalSourceRoot: String? = defaultDevLocalSourceRoot
    ) -> URL? {
        // 1. Explicit env var
        if let envRaw = environment["QIS_REWRITER_SOURCE_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envRaw.isEmpty
        {
            let envURL = URL(fileURLWithPath: envRaw, isDirectory: true)
            for cand in plainFolderCandidates(base: envURL) {
                if hasValidWeights(at: cand) { return cand }
            }
        }

        // 2. settings.sourceCacheDirectory (HF cache or plain local folder)
        if let cacheDir = settings.sourceCacheDirectoryURL {
            if let hfSnap = resolveHFCacheSnapshot(in: cacheDir) {
                return hfSnap
            }
            for cand in plainFolderCandidates(base: cacheDir) {
                if hasValidWeights(at: cand) { return cand }
            }
        }

        // 3. Dev local-folder source (e.g. $QUANTUM_DEV_DATA/QIS/llm-eval)
        if let devRoot = devLocalSourceRoot?.trimmingCharacters(in: .whitespacesAndNewlines),
           !devRoot.isEmpty
        {
            let devURL = URL(fileURLWithPath: devRoot, isDirectory: true)
            for cand in plainFolderCandidates(base: devURL) {
                if hasValidWeights(at: cand) { return cand }
            }
        }

        return nil
    }

    private static func plainFolderCandidates(base: URL) -> [URL] {
        [
            base,
            base.appendingPathComponent(hfRepoID, isDirectory: true),
            base.appendingPathComponent(id, isDirectory: true),
        ]
    }

    static func resolveHFCacheSnapshot(in cacheDirectory: URL) -> URL? {
        let fm = FileManager.default
        let repoRoot = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: hfRepoID), isDirectory: true)
        let snapshotsRoot = repoRoot.appendingPathComponent("snapshots", isDirectory: true)

        var candidates: [URL] = []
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
        for snap in candidates {
            if hasValidWeights(at: snap) {
                return snap
            }
        }
        return nil
    }

    static func directorySizeBytes(_ url: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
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
}

// MARK: - Disk Check & Installer

public struct RewriterDiskCheck: Equatable, Sendable {
    public let volumeName: String
    public let freeBytes: Int64
    public let neededBytes: Int64
    public let fromLocalSource: Bool
    public let hasEnoughSpace: Bool
    public let shortfallBytes: Int64

    public static func evaluate(
        settings: Settings,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        devLocalSourceRoot: String? = Rewriter.defaultDevLocalSourceRoot,
        freeBytesOverride: Int64? = nil
    ) -> RewriterDiskCheck {
        let modelsURL = settings.modelsDirectoryURL
        let localSource = Rewriter.resolveLocalSource(
            settings: settings,
            environment: environment,
            devLocalSourceRoot: devLocalSourceRoot
        )
        let needed = Rewriter.downloadSizeBytes + Rewriter.diskSafetyMarginBytes
        let free = freeBytesOverride ?? SystemHardware.freeDiskBytes(at: modelsURL)
        let vol = SystemHardware.volumeName(at: modelsURL)
        let ok = free >= needed
        return RewriterDiskCheck(
            volumeName: vol,
            freeBytes: free,
            neededBytes: needed,
            fromLocalSource: localSource != nil,
            hasEnoughSpace: ok,
            shortfallBytes: ok ? 0 : (needed - free)
        )
    }
}

public enum RewriterInstallPhase: String, Equatable, Sendable {
    case checkingDisk
    case copyingLocal
    case downloading
    case verifying
    case completed
    case cancelled
    case failed
}

public struct RewriterInstallProgress: Equatable, Sendable {
    public var phase: RewriterInstallPhase
    public var fromLocalSource: Bool
    public var currentFile: String
    public var bytesCompleted: Int64
    public var totalBytes: Int64

    public var fraction: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(bytesCompleted) / Double(totalBytes)))
    }

    public init(
        phase: RewriterInstallPhase,
        fromLocalSource: Bool,
        currentFile: String = "",
        bytesCompleted: Int64 = 0,
        totalBytes: Int64 = Rewriter.downloadSizeBytes
    ) {
        self.phase = phase
        self.fromLocalSource = fromLocalSource
        self.currentFile = currentFile
        self.bytesCompleted = bytesCompleted
        self.totalBytes = totalBytes
    }
}

public enum RewriterInstallError: Error, LocalizedError, Equatable {
    case insufficientDiskSpace(neededBytes: Int64, freeBytes: Int64, volumeName: String)
    case cancelled
    case incompleteInstall(String)

    public var errorDescription: String? {
        switch self {
        case .insufficientDiskSpace(let needed, let free, let vol):
            let nGB = String(format: "%.1f GB", Double(needed) / 1e9)
            let fGB = String(format: "%.1f GB", Double(free) / 1e9)
            return "Not enough space on \(vol): \(nGB) needed, \(fGB) free."
        case .cancelled:
            return "Rewriter installation cancelled"
        case .incompleteInstall(let msg):
            return "Rewriter installation incomplete: \(msg)"
        }
    }
}

/// Installs the Gemma 4 E4B prompt rewriter component into `<modelsDirectory>/rewriter/gemma-4-e4b-it-4bit/`.
public final class RewriterInstaller: @unchecked Sendable {
    public let downloader: any WeightsDownloading
    public var devLocalSourceRoot: String?
    public var environment: [String: String]

    private let lock = NSLock()
    private var cancelRequested = false

    public init(
        downloader: any WeightsDownloading = WeightsDownloader(),
        devLocalSourceRoot: String? = Rewriter.defaultDevLocalSourceRoot,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        self.downloader = downloader
        self.devLocalSourceRoot = devLocalSourceRoot
        self.environment = environment
    }

    public func cancel() {
        lock.withLock { cancelRequested = true }
        downloader.cancel()
    }

    private func isCancelled() -> Bool {
        Task.isCancelled || lock.withLock { cancelRequested }
    }

    @discardableResult
    public func install(
        settings: Settings,
        freeBytesOverride: Int64? = nil,
        onProgress: (@Sendable (RewriterInstallProgress) -> Void)? = nil
    ) async throws -> URL {
        lock.withLock { cancelRequested = false }

        let modelsDir = settings.modelsDirectoryURL
        let targetDir = Rewriter.weightsDirectory(in: modelsDir)
        if Rewriter.isInstalled(in: modelsDir) {
            onProgress?(RewriterInstallProgress(
                phase: .completed,
                fromLocalSource: true,
                bytesCompleted: Rewriter.installedSizeBytes(in: modelsDir),
                totalBytes: Rewriter.installedSizeBytes(in: modelsDir)
            ))
            return targetDir
        }

        let check = RewriterDiskCheck.evaluate(
            settings: settings,
            environment: environment,
            devLocalSourceRoot: devLocalSourceRoot,
            freeBytesOverride: freeBytesOverride
        )
        onProgress?(RewriterInstallProgress(phase: .checkingDisk, fromLocalSource: check.fromLocalSource))
        guard check.hasEnoughSpace else {
            throw RewriterInstallError.insufficientDiskSpace(
                neededBytes: check.neededBytes,
                freeBytes: check.freeBytes,
                volumeName: check.volumeName
            )
        }

        let fm = FileManager.default
        let rewriterParent = modelsDir.appendingPathComponent("rewriter", isDirectory: true)
        try fm.createDirectory(at: rewriterParent, withIntermediateDirectories: true)

        let stagingDir = rewriterParent.appendingPathComponent(".staging-\(UUID().uuidString.prefix(8))", isDirectory: true)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: stagingDir) }

        if let localSource = Rewriter.resolveLocalSource(
            settings: settings,
            environment: environment,
            devLocalSourceRoot: devLocalSourceRoot
        ) {
            try copyDirectoryContents(from: localSource, to: stagingDir, onProgress: onProgress)
        } else {
            let dlStaging = rewriterParent.appendingPathComponent(".dl-\(UUID().uuidString.prefix(8))", isDirectory: true)
            try fm.createDirectory(at: dlStaging, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: dlStaging) }

            do {
                try await downloader.downloadFiles(
                    repoID: Rewriter.hfRepoID,
                    revision: Rewriter.snapshotRevision,
                    files: Rewriter.requiredFiles,
                    into: dlStaging,
                    modelID: Rewriter.id
                ) { dlProg in
                    onProgress?(RewriterInstallProgress(
                        phase: .downloading,
                        fromLocalSource: false,
                        currentFile: dlProg.currentFile,
                        bytesCompleted: dlProg.bytesDownloaded,
                        totalBytes: dlProg.totalBytes ?? Rewriter.downloadSizeBytes
                    ))
                }
            } catch WeightsDownloadError.cancelled {
                throw RewriterInstallError.cancelled
            } catch is CancellationError {
                throw RewriterInstallError.cancelled
            }

            if isCancelled() {
                throw RewriterInstallError.cancelled
            }

            guard let snapDir = Rewriter.resolveHFCacheSnapshot(in: dlStaging) else {
                throw RewriterInstallError.incompleteInstall("Downloaded snapshot missing required files")
            }
            try copyDirectoryContents(from: snapDir, to: stagingDir, onProgress: nil)
        }

        if isCancelled() {
            throw RewriterInstallError.cancelled
        }

        onProgress?(RewriterInstallProgress(
            phase: .verifying,
            fromLocalSource: check.fromLocalSource,
            bytesCompleted: Rewriter.downloadSizeBytes,
            totalBytes: Rewriter.downloadSizeBytes
        ))

        guard Rewriter.hasValidWeights(at: stagingDir) else {
            throw RewriterInstallError.incompleteInstall("Missing config.json, tokenizer.json, or .safetensors")
        }

        if fm.fileExists(atPath: targetDir.path) {
            try? fm.removeItem(at: targetDir)
        }
        if rename(stagingDir.path, targetDir.path) != 0 {
            let err = errno
            throw RewriterInstallError.incompleteInstall("rename failed: \(String(cString: strerror(err)))")
        }

        let finalSize = Rewriter.installedSizeBytes(in: modelsDir)
        onProgress?(RewriterInstallProgress(
            phase: .completed,
            fromLocalSource: check.fromLocalSource,
            bytesCompleted: finalSize,
            totalBytes: finalSize
        ))
        return targetDir
    }

    private func copyDirectoryContents(
        from sourceDir: URL,
        to destDir: URL,
        onProgress: (@Sendable (RewriterInstallProgress) -> Void)?
    ) throws {
        let fm = FileManager.default
        let names = try fm.contentsOfDirectory(atPath: sourceDir.path).sorted()
        var filesToCopy: [(name: String, src: URL, size: Int64)] = []
        var totalBytes: Int64 = 0

        for name in names {
            if name.hasPrefix(".") { continue }
            let src = sourceDir.appendingPathComponent(name, isDirectory: false).resolvingSymlinksInPath()
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: src.path, isDirectory: &isDir), !isDir.boolValue else { continue }
            let attrs = try? fm.attributesOfItem(atPath: src.path)
            let sz = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            filesToCopy.append((name, src, sz))
            totalBytes += sz
        }

        var copiedBytes: Int64 = 0
        for item in filesToCopy {
            if isCancelled() {
                throw RewriterInstallError.cancelled
            }
            let dst = destDir.appendingPathComponent(item.name, isDirectory: false)
            onProgress?(RewriterInstallProgress(
                phase: .copyingLocal,
                fromLocalSource: true,
                currentFile: item.name,
                bytesCompleted: copiedBytes,
                totalBytes: max(1, totalBytes)
            ))
            try fm.copyItem(at: item.src, to: dst)
            copiedBytes += item.size
            onProgress?(RewriterInstallProgress(
                phase: .copyingLocal,
                fromLocalSource: true,
                currentFile: item.name,
                bytesCompleted: copiedBytes,
                totalBytes: max(1, totalBytes)
            ))
        }
    }
}

// MARK: - Ideogram 4 Caption Helpers (App-side detection & readable display)

public struct IdeogramCaptionElement: Equatable, Sendable {
    public let type: String
    public let text: String?
    public let desc: String
}

public struct IdeogramCaptionSummary: Equatable, Sendable {
    public let highLevelDescription: String?
    public let styleFields: [(label: String, value: String)]
    public let background: String
    public let elements: [IdeogramCaptionElement]
    public let prettyJSON: String

    public static func == (lhs: IdeogramCaptionSummary, rhs: IdeogramCaptionSummary) -> Bool {
        lhs.highLevelDescription == rhs.highLevelDescription
            && lhs.background == rhs.background
            && lhs.elements == rhs.elements
            && lhs.prettyJSON == rhs.prettyJSON
            && lhs.styleFields.count == rhs.styleFields.count
            && zip(lhs.styleFields, rhs.styleFields).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
    }
}

/// Lightweight Ideogram 4 JSON caption detection and display helper for `QISCore` / `QISUI`.
public enum IdeogramCaptionHelper {
    /// Returns `true` iff `prompt` is already a valid Ideogram 4 structured JSON caption
    /// (used to pass through JSON captions verbatim without re-running the rewriter).
    public static func isValidCaptionJSON(_ prompt: String) -> Bool {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("{"), trimmed.hasSuffix("}"),
              let data = trimmed.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any]
        else {
            return false
        }

        let knownTopKeys: Set<String> = [
            "high_level_description",
            "style_description",
            "compositional_deconstruction",
        ]
        if !Set(obj.keys).isSubset(of: knownTopKeys) {
            return false
        }
        if let hld = obj["high_level_description"], !(hld is String) {
            return false
        }
        if let styleRaw = obj["style_description"] {
            guard let style = styleRaw as? [String: Any] else { return false }
            let hasPhoto = style["photo"] is String
            let hasArt = style["art_style"] is String
            if hasPhoto == hasArt { return false }
        }
        guard let comp = obj["compositional_deconstruction"] as? [String: Any],
              comp["background"] is String,
              let elements = comp["elements"] as? [[String: Any]]
        else {
            return false
        }
        for el in elements {
            guard let type = el["type"] as? String,
                  (type == "obj" || type == "text"),
                  el["desc"] is String
            else {
                return false
            }
            if type == "text", !(el["text"] is String) {
                return false
            }
        }
        return true
    }

    /// Parses a valid Ideogram 4 JSON caption into readable summary fields plus formatted JSON.
    public static func parseSummary(from rawText: String) -> IdeogramCaptionSummary? {
        guard isValidCaptionJSON(rawText),
              let data = rawText.trimmingCharacters(in: .whitespacesAndNewlines).data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let comp = obj["compositional_deconstruction"] as? [String: Any],
              let background = comp["background"] as? String,
              let rawElements = comp["elements"] as? [[String: Any]]
        else {
            return nil
        }

        let hld = obj["high_level_description"] as? String
        var styleFields: [(String, String)] = []
        if let style = obj["style_description"] as? [String: Any] {
            let ordered: [(String, String)] = [
                ("aesthetics", "Aesthetics"),
                ("lighting", "Lighting"),
                ("medium", "Medium"),
                ("photo", "Photo"),
                ("art_style", "Art style"),
            ]
            for (key, label) in ordered {
                if let val = style[key] as? String, !val.isEmpty {
                    styleFields.append((label, val))
                }
            }
        }

        let elements = rawElements.compactMap { el -> IdeogramCaptionElement? in
            guard let type = el["type"] as? String, let desc = el["desc"] as? String else { return nil }
            return IdeogramCaptionElement(type: type, text: el["text"] as? String, desc: desc)
        }

        let pretty: String
        if let prettyData = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .withoutEscapingSlashes]),
           let s = String(data: prettyData, encoding: .utf8)
        {
            pretty = s
        } else {
            pretty = rawText
        }

        return IdeogramCaptionSummary(
            highLevelDescription: hld,
            styleFields: styleFields,
            background: background,
            elements: elements,
            prettyJSON: pretty
        )
    }
}
