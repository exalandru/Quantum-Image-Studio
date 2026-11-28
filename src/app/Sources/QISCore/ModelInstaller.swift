import Foundation

// MARK: - Footprint Table (Resources/footprints.json)

public struct PrecisionFootprint: Codable, Equatable, Sendable {
    public var convertedBytes: Int64
    public var peakMemoryGB: Double
    public var measured: Bool

    public var convertedGB: Double {
        Double(convertedBytes) / 1_000_000_000.0
    }

    public init(convertedBytes: Int64, peakMemoryGB: Double, measured: Bool) {
        self.convertedBytes = convertedBytes
        self.peakMemoryGB = peakMemoryGB
        self.measured = measured
    }
}

public struct ModelFootprints: Codable, Equatable, Sendable {
    public var family: String
    public var defaultWidth: Int
    public var defaultHeight: Int
    public var precisions: [String: PrecisionFootprint]

    public func footprint(forBits bits: Int) -> PrecisionFootprint? {
        precisions[String(bits)]
    }

    public init(
        family: String,
        defaultWidth: Int,
        defaultHeight: Int,
        precisions: [String: PrecisionFootprint]
    ) {
        self.family = family
        self.defaultWidth = defaultWidth
        self.defaultHeight = defaultHeight
        self.precisions = precisions
    }
}

public struct FootprintTable: Codable, Equatable, Sendable {
    public static let defaultHeadroomGB: Double = 8.0

    public var schemaVersion: Int
    public var headroomGB: Double
    public var formula: String
    public var models: [String: ModelFootprints]

    public init(
        schemaVersion: Int = 1,
        headroomGB: Double = FootprintTable.defaultHeadroomGB,
        formula: String = "",
        models: [String: ModelFootprints]
    ) {
        self.schemaVersion = schemaVersion
        self.headroomGB = headroomGB
        self.formula = formula
        self.models = models
    }

    public func footprint(modelID: String, bits: Int) -> PrecisionFootprint? {
        models[modelID]?.footprint(forBits: bits)
    }

    /// Loads the bundled `Resources/footprints.json` from the app bundle or SwiftPM resource bundle.
    public static func loadBundled() throws -> FootprintTable {
        if let url = Bundle.main.url(forResource: "footprints", withExtension: "json"),
           FileManager.default.fileExists(atPath: url.path) {
            return try load(from: url)
        }
        if let resURL = Bundle.main.resourceURL?
            .appendingPathComponent("QIS_QISCore.bundle/Contents/Resources/footprints.json", isDirectory: false),
           FileManager.default.fileExists(atPath: resURL.path) {
            return try load(from: resURL)
        }
        if let url = Bundle.module.url(forResource: "footprints", withExtension: "json") {
            return try load(from: url)
        }
        throw NSError(
            domain: "QISCore.FootprintTable",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "footprints.json resource not found"]
        )
    }

    public static func load(from url: URL) throws -> FootprintTable {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(FootprintTable.self, from: data)
    }

    public static let shared: FootprintTable = {
        (try? loadBundled()) ?? FootprintTable(models: [:])
    }()
}

// MARK: - System Hardware & Dev Overrides

public enum SystemHardware {
    public static let standardMacMemoryTiersGB: [Int] = [16, 24, 32, 48, 64, 96, 128, 192, 256, 512]

    /// Physical memory of this Mac in GB (rounded to nearest integer GB).
    /// In DEBUG builds, honours `QIS_FAKE_RAM_GB` for UI state testing (states B/E).
    public static func physicalMemoryGB(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        #if DEBUG
        if let raw = environment["QIS_FAKE_RAM_GB"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           let val = Double(raw), val > 0 {
            return val
        }
        #endif
        return Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }

    /// Free disk capacity in bytes on the volume containing `url`.
    /// In DEBUG builds, honours `QIS_FAKE_FREE_GB` for UI state testing (state D).
    public static func freeDiskBytes(
        at url: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int64 {
        #if DEBUG
        if let raw = environment["QIS_FAKE_FREE_GB"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           let val = Double(raw), val >= 0 {
            return Int64((val * 1_000_000_000.0).rounded())
        }
        #endif
        let target = existingAncestor(of: url)
        if let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = values.volumeAvailableCapacityForImportantUsage {
            return bytes
        }
        if let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let bytes = values.volumeAvailableCapacity {
            return Int64(bytes)
        }
        return 0
    }

    /// Volume display name for `url` (e.g. `"Assets"` or `"Macintosh HD"`).
    public static func volumeName(at url: URL) -> String {
        let target = existingAncestor(of: url)
        if let values = try? target.resourceValues(forKeys: [.volumeNameKey]),
           let name = values.volumeName, !name.isEmpty {
            return name
        }
        return target.lastPathComponent
    }

    private static func existingAncestor(of url: URL) -> URL {
        let fm = FileManager.default
        var current = url.standardizedFileURL
        while !fm.fileExists(atPath: current.path) {
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { break }
            current = parent
        }
        return current
    }
}

// MARK: - Precision Recommendation & Disk Check

public struct PrecisionOption: Equatable, Sendable, Identifiable {
    public var id: Int { bits }
    public var bits: Int
    public var footprint: PrecisionFootprint
    public var fits: Bool
    public var isRecommended: Bool
    public var isFallbackQualityWarning: Bool

    public init(
        bits: Int,
        footprint: PrecisionFootprint,
        fits: Bool,
        isRecommended: Bool,
        isFallbackQualityWarning: Bool
    ) {
        self.bits = bits
        self.footprint = footprint
        self.fits = fits
        self.isRecommended = isRecommended
        self.isFallbackQualityWarning = isFallbackQualityWarning
    }
}

public struct InstallRecommendation: Equatable, Sendable {
    public var modelID: String
    public var physicalMemoryGB: Double
    public var headroomGB: Double
    /// Highest allowed precision that fits `peakMemoryGB + headroomGB <= physicalMemoryGB`, or `nil` when nothing fits (State E).
    public var recommendedBits: Int?
    /// Options to display in the sheet: 8 & 6 always (when allowed); 4 ONLY when 6 does not fit and model allows 4.
    public var options: [PrecisionOption]
    /// Smallest standard Mac RAM tier (GB) that can run the model's lowest allowed precision, when `fits == false`.
    public var minimumMacMemoryGB: Int?
    /// Lowest allowed precision footprint (used for State E copy).
    public var lowestAllowedBits: Int?
    public var lowestAllowedFootprint: PrecisionFootprint?

    public var fits: Bool {
        recommendedBits != nil
    }

    public var isFourBitFallback: Bool {
        recommendedBits == 4
    }

    /// Evaluates which precision to recommend for `model` on a Mac with `physicalMemoryGB` RAM.
    public static func evaluate(
        model: ModelEntry,
        footprints: FootprintTable = .shared,
        physicalMemoryGB: Double,
        headroomGB: Double = FootprintTable.defaultHeadroomGB
    ) -> InstallRecommendation {
        let allowed = model.allowedPrecisions.sorted(by: >)
        var fpByBits: [Int: PrecisionFootprint] = [:]
        for bits in allowed {
            if let fp = footprints.footprint(modelID: model.id, bits: bits) {
                fpByBits[bits] = fp
            }
        }

        func precisionFits(_ bits: Int) -> Bool {
            guard let fp = fpByBits[bits] else { return false }
            return fp.peakMemoryGB + headroomGB <= physicalMemoryGB + 1e-9
        }

        let recommendedBits = allowed.first(where: { precisionFits($0) })
        let sixFits = allowed.contains(6) && precisionFits(6)
        let eightFits = allowed.contains(8) && precisionFits(8)
        let showFourBit = allowed.contains(4) && !eightFits && !sixFits && precisionFits(4)

        var options: [PrecisionOption] = []
        for bits in allowed {
            guard let fp = fpByBits[bits] else { continue }
            if bits == 4 && !showFourBit {
                continue
            }
            let fits = precisionFits(bits)
            options.append(PrecisionOption(
                bits: bits,
                footprint: fp,
                fits: fits,
                isRecommended: recommendedBits == bits && bits != 4,
                isFallbackQualityWarning: bits == 4
            ))
        }

        let lowestBits = allowed.last
        let lowestFP = lowestBits.flatMap { fpByBits[$0] }
        let minMacGB: Int?
        if recommendedBits == nil, let lowestFP {
            let required = lowestFP.peakMemoryGB + headroomGB
            minMacGB = SystemHardware.standardMacMemoryTiersGB.first(where: { Double($0) >= required })
                ?? Int(ceil(required))
        } else {
            minMacGB = nil
        }

        return InstallRecommendation(
            modelID: model.id,
            physicalMemoryGB: physicalMemoryGB,
            headroomGB: headroomGB,
            recommendedBits: recommendedBits,
            options: options,
            minimumMacMemoryGB: minMacGB,
            lowestAllowedBits: lowestBits,
            lowestAllowedFootprint: lowestFP
        )
    }
}

public struct InstallDiskCheck: Equatable, Sendable {
    public var volumeName: String
    public var freeBytes: Int64
    public var downloadBytes: Int64
    public var convertedBytes: Int64
    public var fromSourceCache: Bool

    public var neededDuringInstallBytes: Int64 {
        downloadBytes + convertedBytes
    }

    public var usedOnceInstalledBytes: Int64 {
        convertedBytes
    }

    public var hasEnoughSpace: Bool {
        freeBytes >= neededDuringInstallBytes
    }

    public var shortfallBytes: Int64 {
        max(0, neededDuringInstallBytes - freeBytes)
    }

    public static func evaluate(
        model: ModelEntry,
        bits: Int,
        settings: Settings,
        footprints: FootprintTable = .shared,
        freeBytesOverride: Int64? = nil,
        volumeNameOverride: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> InstallDiskCheck {
        let sourceRes = WeightsResolver.resolveSourceCache(model: model, settings: settings)
        let fromCache = sourceRes?.isComplete ?? false
        let downloadBytes: Int64 = fromCache ? 0 : model.downloadSizeBytes
        let convertedBytes: Int64 = footprints.footprint(modelID: model.id, bits: bits)?.convertedBytes ?? 0
        let free = freeBytesOverride ?? SystemHardware.freeDiskBytes(at: settings.modelsDirectoryURL, environment: environment)
        let volName = volumeNameOverride ?? SystemHardware.volumeName(at: settings.modelsDirectoryURL)

        return InstallDiskCheck(
            volumeName: volName,
            freeBytes: free,
            downloadBytes: downloadBytes,
            convertedBytes: convertedBytes,
            fromSourceCache: fromCache
        )
    }
}

// MARK: - ModelInstaller State & Errors

public enum InstallPhase: String, Equatable, Sendable {
    case checkingDisk
    case downloading
    case waitingForGPU
    case converting
    case verifying
    case cleaningUp
    case completed
    case cancelled
    case failed
}

public struct InstallProgress: Equatable, Sendable {
    public var modelID: String
    public var bits: Int
    public var phase: InstallPhase
    public var fromSourceCache: Bool

    // Step 1: Download
    public var downloadDone: Bool
    public var bytesDownloaded: Int64
    public var downloadTotalBytes: Int64
    public var downloadFileIndex: Int
    public var downloadFileCount: Int

    // Step 2: Convert
    public var convertDone: Bool
    public var convertComponent: String?
    public var convertTensor: Int
    public var convertTensors: Int
    public var convertComponentProgress: [String: (done: Int, total: Int)]
    public var convertBytesWritten: Int64
    public var etaSeconds: Double?

    // Step 3: Verify & cleanup
    public var verifyDone: Bool
    public var freedBytes: Int64

    public init(
        modelID: String,
        bits: Int,
        phase: InstallPhase,
        fromSourceCache: Bool,
        downloadDone: Bool,
        bytesDownloaded: Int64,
        downloadTotalBytes: Int64,
        downloadFileIndex: Int,
        downloadFileCount: Int,
        convertDone: Bool,
        convertComponent: String? = nil,
        convertTensor: Int,
        convertTensors: Int,
        convertComponentProgress: [String: (done: Int, total: Int)],
        convertBytesWritten: Int64,
        etaSeconds: Double? = nil,
        verifyDone: Bool,
        freedBytes: Int64
    ) {
        self.modelID = modelID
        self.bits = bits
        self.phase = phase
        self.fromSourceCache = fromSourceCache
        self.downloadDone = downloadDone
        self.bytesDownloaded = bytesDownloaded
        self.downloadTotalBytes = downloadTotalBytes
        self.downloadFileIndex = downloadFileIndex
        self.downloadFileCount = downloadFileCount
        self.convertDone = convertDone
        self.convertComponent = convertComponent
        self.convertTensor = convertTensor
        self.convertTensors = convertTensors
        self.convertComponentProgress = convertComponentProgress
        self.convertBytesWritten = convertBytesWritten
        self.etaSeconds = etaSeconds
        self.verifyDone = verifyDone
        self.freedBytes = freedBytes
    }

    /// Overall 0...1 progress for the sheet's progress bar.
    public var overallFraction: Double {
        switch phase {
        case .checkingDisk:
            return 0.0
        case .downloading:
            let dlFrac = downloadTotalBytes > 0
                ? min(1.0, Double(bytesDownloaded) / Double(downloadTotalBytes))
                : 0.0
            return dlFrac * 0.45
        case .waitingForGPU:
            return fromSourceCache ? 0.05 : 0.45
        case .converting:
            let base = fromSourceCache ? 0.05 : 0.45
            let span = fromSourceCache ? 0.85 : 0.45
            let convFrac: Double
            if convertTensors > 0 {
                // Approximate across 4 components (text_encoder, transformer, vae, tokenizer)
                let compWeight: Double
                switch convertComponent {
                case "text_encoder": compWeight = 0.0 + 0.35 * (Double(convertTensor) / Double(convertTensors))
                case "transformer": compWeight = 0.35 + 0.50 * (Double(convertTensor) / Double(convertTensors))
                case "unconditional_transformer": compWeight = 0.70 + 0.20 * (Double(convertTensor) / Double(convertTensors))
                case "vae": compWeight = 0.90 + 0.05 * (Double(convertTensor) / Double(convertTensors))
                case "tokenizer": compWeight = 0.95 + 0.05 * (Double(convertTensor) / Double(convertTensors))
                default: compWeight = Double(convertTensor) / Double(convertTensors)
                }
                convFrac = min(1.0, max(0.0, compWeight))
            } else {
                convFrac = 0.0
            }
            return base + span * convFrac
        case .verifying:
            return 0.92
        case .cleaningUp:
            return 0.97
        case .completed:
            return 1.0
        case .cancelled, .failed:
            return 0.0
        }
    }

    public static func == (lhs: InstallProgress, rhs: InstallProgress) -> Bool {
        lhs.modelID == rhs.modelID
            && lhs.bits == rhs.bits
            && lhs.phase == rhs.phase
            && lhs.fromSourceCache == rhs.fromSourceCache
            && lhs.downloadDone == rhs.downloadDone
            && lhs.bytesDownloaded == rhs.bytesDownloaded
            && lhs.downloadTotalBytes == rhs.downloadTotalBytes
            && lhs.downloadFileIndex == rhs.downloadFileIndex
            && lhs.downloadFileCount == rhs.downloadFileCount
            && lhs.convertDone == rhs.convertDone
            && lhs.convertComponent == rhs.convertComponent
            && lhs.convertTensor == rhs.convertTensor
            && lhs.convertTensors == rhs.convertTensors
            && lhs.convertBytesWritten == rhs.convertBytesWritten
            && lhs.etaSeconds == rhs.etaSeconds
            && lhs.verifyDone == rhs.verifyDone
            && lhs.freedBytes == rhs.freedBytes
    }
}

public enum ModelInstallError: Error, LocalizedError, Equatable {
    case alreadyInstalling(modelID: String)
    case modelNotAvailable(modelID: String)
    case precisionNotAllowed(modelID: String, bits: Int)
    case insufficientDiskSpace(neededBytes: Int64, freeBytes: Int64, volumeName: String)
    case missingHFRepo(modelID: String)
    case missingSourceSnapshot(String)
    case conversionFailed(String)
    case verificationFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .alreadyInstalling(let id):
            return "Another model installation is already in progress (\(id))"
        case .modelNotAvailable(let id):
            return "Model '\(id)' is not available for installation"
        case .precisionNotAllowed(let id, let bits):
            return "\(bits)-bit precision is not supported for '\(id)'"
        case .insufficientDiskSpace(let needed, let free, let vol):
            let neededGB = String(format: "%.1f", Double(needed) / 1e9)
            let freeGB = String(format: "%.1f", Double(free) / 1e9)
            return "Not enough space on \(vol): \(neededGB) GB needed, \(freeGB) GB free"
        case .missingHFRepo(let id):
            return "Model '\(id)' has no Hugging Face repository configured"
        case .missingSourceSnapshot(let msg):
            return "Source snapshot incomplete: \(msg)"
        case .conversionFailed(let msg):
            return "Conversion failed: \(msg)"
        case .verificationFailed(let msg):
            return "Converted model verification failed: \(msg)"
        case .cancelled:
            return "Installation cancelled"
        }
    }
}

// MARK: - ModelInstaller

/// Orchestrates on-device model installation (D14):
/// disk check -> source cache or download to `<modelsDirectory>/.downloads/<model-id>/` ->
/// `convert` via `EngineHost` (acquiring GPU slot) -> SHA-256 manifest verification ->
/// delete downloaded originals (never touching `sourceCacheDirectory`).
public final class ModelInstaller: @unchecked Sendable {
    public let engine: EngineHost
    public let downloader: WeightsDownloading
    public var footprints: FootprintTable

    private let lock = NSLock()
    private var activeModelID: String?
    private var activeConvertRequestID: String?
    private var cancelRequested = false

    public init(
        engine: EngineHost,
        downloader: WeightsDownloading = WeightsDownloader(),
        footprints: FootprintTable = .shared
    ) {
        self.engine = engine
        self.downloader = downloader
        self.footprints = footprints
    }

    public var isInstalling: Bool {
        lock.withLock { activeModelID != nil }
    }

    public var currentModelID: String? {
        lock.withLock { activeModelID }
    }

    /// Cancels the active installation at whichever step it is in (download or convert).
    public func cancel() {
        let convID: String? = lock.withLock {
            cancelRequested = true
            return activeConvertRequestID
        }
        downloader.cancel()
        if let convID {
            engine.cancel(id: convID)
        }
    }

    /// Installs `model` at `bits` precision into `settings.modelsDirectory`.
    /// When `replacingBits` is provided (e.g. "Change precision…"), the old precision directory
    /// is removed only after the new precision is verified.
    @discardableResult
    public func install(
        model: ModelEntry,
        bits: Int,
        settings: Settings,
        replacingBits: Int? = nil,
        freeBytesOverride: Int64? = nil,
        onProgress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> InstalledModelInfo {
        guard model.status == .available else {
            throw ModelInstallError.modelNotAvailable(modelID: model.id)
        }
        guard model.allowedPrecisions.contains(bits) else {
            throw ModelInstallError.precisionNotAllowed(modelID: model.id, bits: bits)
        }
        guard let repoID = model.hfRepoID, !repoID.isEmpty else {
            throw ModelInstallError.missingHFRepo(modelID: model.id)
        }

        try acquireInstallSlot(modelID: model.id)
        defer { releaseInstallSlot() }

        let fm = FileManager.default
        let modelsDir = settings.modelsDirectoryURL
        let downloadWorkDir = settings.downloadsDirectoryURL.appendingPathComponent(model.id, isDirectory: true)
        let targetDir = WeightsResolver.convertedDirectory(for: model, bits: bits, in: modelsDir)
        let partialTargetDir = URL(fileURLWithPath: targetDir.path + ".partial", isDirectory: true)

        var wroteDownloads = false

        func cleanupThisInstall(removeTarget: Bool) {
            if wroteDownloads {
                try? fm.removeItem(at: downloadWorkDir)
            }
            try? fm.removeItem(at: partialTargetDir)
            if removeTarget {
                try? fm.removeItem(at: targetDir)
            }
        }

        // Step 0: Disk check on models volume before doing anything.
        let diskCheck = InstallDiskCheck.evaluate(
            model: model,
            bits: bits,
            settings: settings,
            footprints: footprints,
            freeBytesOverride: freeBytesOverride
        )
        var prog = InstallProgress(
            modelID: model.id,
            bits: bits,
            phase: .checkingDisk,
            fromSourceCache: diskCheck.fromSourceCache,
            downloadDone: diskCheck.fromSourceCache,
            bytesDownloaded: diskCheck.fromSourceCache ? 0 : 0,
            downloadTotalBytes: diskCheck.downloadBytes,
            downloadFileIndex: 0,
            downloadFileCount: model.requiredFiles.count + model.externalTextEncoderFiles.count + model.companionFiles.count,
            convertDone: false,
            convertComponent: nil,
            convertTensor: 0,
            convertTensors: 0,
            convertComponentProgress: [:],
            convertBytesWritten: 0,
            etaSeconds: nil,
            verifyDone: false,
            freedBytes: diskCheck.downloadBytes
        )
        onProgress?(prog)

        guard diskCheck.hasEnoughSpace else {
            throw ModelInstallError.insufficientDiskSpace(
                neededBytes: diskCheck.neededDuringInstallBytes,
                freeBytes: diskCheck.freeBytes,
                volumeName: diskCheck.volumeName
            )
        }

        if isCancelRequested() {
            throw ModelInstallError.cancelled
        }

        // Step 1: Resolve source snapshot (read-only source cache OR download to <modelsDirectory>/.downloads/<model.id>).
        let sourceRoot: URL
        let sourceTextEncoder: URL?
        let sourceCompanion: URL?

        if diskCheck.fromSourceCache,
           let cached = WeightsResolver.resolveSourceCache(model: model, settings: settings),
           cached.isComplete,
           let snapDir = cached.snapshotDirectory {
            sourceRoot = snapDir
            sourceTextEncoder = cached.textEncoderDirectory
            sourceCompanion = cached.companionDirectory
            prog.downloadDone = true
            onProgress?(prog)
        } else {
            prog.phase = .downloading
            onProgress?(prog)
            wroteDownloads = true
            try fm.createDirectory(at: downloadWorkDir, withIntermediateDirectories: true)

            do {
                let existing = WeightsResolver.resolveSourceSnapshot(
                    model: model,
                    cacheDirectory: downloadWorkDir,
                    h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
                )
                let missingMain = existing.missingFiles
                    .map(\.relativePath)
                    .filter { model.requiredFiles.contains($0) }

                if !missingMain.isEmpty {
                    let dlTracker = DownloadProgressAccumulator()
                    let baseProg = prog
                    try await downloader.downloadFiles(
                        repoID: repoID,
                        revision: model.snapshotRevision ?? "main",
                        files: missingMain,
                        into: downloadWorkDir,
                        modelID: model.id
                    ) { dlProg in
                        let aggBytes = dlTracker.update(fileIndex: dlProg.fileIndex, bytesDownloaded: dlProg.bytesDownloaded)
                        var updated = baseProg
                        updated.phase = .downloading
                        updated.bytesDownloaded = aggBytes
                        updated.downloadFileIndex = dlProg.fileIndex
                        updated.downloadFileCount = dlProg.fileCount
                        if let tot = dlProg.totalBytes, updated.downloadTotalBytes == 0 {
                            updated.downloadTotalBytes = tot
                        }
                        onProgress?(updated)
                    }
                }

                // H3 external text encoder (QIS-owned copy, pinned revision): download config + shard index first,
                // derive the shards the engine actually uses from that index, then download the missing ones.
                // Skipped per file when the optional dev `h3TextEncoderDirectory` already holds them.
                if model.requiresExternalTextEncoder,
                   let teRepo = model.externalTextEncoderRepoID {
                    func missingTextEncoderFiles() -> [String] {
                        let current = WeightsResolver.resolveSourceSnapshot(
                            model: model,
                            cacheDirectory: downloadWorkDir,
                            h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
                        )
                        return current.missingFiles
                            .filter { $0.relativePath.hasPrefix("text_encoder/") }
                            .map { rel -> String in
                                let stripped = String(rel.relativePath.dropFirst("text_encoder/".count))
                                if let prefix = model.externalTextEncoderPathPrefix, !prefix.isEmpty {
                                    return "\(prefix)/\(stripped)"
                                }
                                return stripped
                            }
                    }
                    // Pass 1 fetches the fixed files (index, config); pass 2 the index-derived shards.
                    for _ in 0..<2 {
                        let missingTE = missingTextEncoderFiles()
                        if missingTE.isEmpty { break }
                        let baseProgTE = prog
                        try await downloader.downloadFiles(
                            repoID: teRepo,
                            revision: model.externalTextEncoderRevision ?? "main",
                            files: missingTE,
                            into: downloadWorkDir,
                            modelID: model.id
                        ) { dlProg in
                            var updated = baseProgTE
                            updated.phase = .downloading
                            updated.bytesDownloaded = dlProg.bytesDownloaded
                            updated.downloadFileIndex = dlProg.fileIndex
                            updated.downloadFileCount = dlProg.fileCount
                            onProgress?(updated)
                        }
                    }
                }

                // Companion repository (Anima: shared VAE + tokenizers from Anima-Base-v1.0-Diffusers).
                if model.requiresCompanion,
                   let compRepo = model.companionRepoID {
                    let afterMain = WeightsResolver.resolveSourceSnapshot(
                        model: model,
                        cacheDirectory: downloadWorkDir,
                        h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
                    )
                    let missingComp = afterMain.missingFiles
                        .filter { $0.relativePath.hasPrefix("companion/") }
                        .map { String($0.relativePath.dropFirst("companion/".count)) }
                    if !missingComp.isEmpty {
                        let baseProgComp = prog
                        try await downloader.downloadFiles(
                            repoID: compRepo,
                            revision: model.companionRevision ?? "main",
                            files: missingComp,
                            into: downloadWorkDir,
                            modelID: model.id
                        ) { dlProg in
                            var updated = baseProgComp
                            updated.phase = .downloading
                            updated.bytesDownloaded = dlProg.bytesDownloaded
                            updated.downloadFileIndex = dlProg.fileIndex
                            updated.downloadFileCount = dlProg.fileCount
                            onProgress?(updated)
                        }
                    }
                }
            } catch let err as WeightsDownloadError where err == .cancelled {
                cleanupThisInstall(removeTarget: false)
                prog.phase = .cancelled
                onProgress?(prog)
                throw ModelInstallError.cancelled
            } catch {
                if isCancelRequested() {
                    cleanupThisInstall(removeTarget: false)
                    prog.phase = .cancelled
                    onProgress?(prog)
                    throw ModelInstallError.cancelled
                }
                cleanupThisInstall(removeTarget: false)
                prog.phase = .failed
                onProgress?(prog)
                throw error
            }

            if isCancelRequested() {
                cleanupThisInstall(removeTarget: false)
                prog.phase = .cancelled
                onProgress?(prog)
                throw ModelInstallError.cancelled
            }

            let downloaded = WeightsResolver.resolveSourceSnapshot(
                model: model,
                cacheDirectory: downloadWorkDir,
                h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
            )
            guard downloaded.isComplete, let snapDir = downloaded.snapshotDirectory else {
                let missing = downloaded.missingFiles.map(\.relativePath).joined(separator: ", ")
                cleanupThisInstall(removeTarget: false)
                prog.phase = .failed
                onProgress?(prog)
                throw ModelInstallError.missingSourceSnapshot(missing.isEmpty ? "snapshot directory missing" : missing)
            }
            sourceRoot = snapDir
            sourceTextEncoder = downloaded.textEncoderDirectory
            sourceCompanion = downloaded.companionDirectory
            prog.downloadDone = true
            prog.bytesDownloaded = max(prog.downloadTotalBytes, downloaded.totalPresentBytes)
            prog.freedBytes = WeightsResolver.directorySizeBytes(at: downloadWorkDir)
            onProgress?(prog)
        }

        // Step 2: Convert via EngineHost (acquire exclusive GPU slot so queue waits).
        prog.phase = .waitingForGPU
        onProgress?(prog)

        await engine.acquireGPUSlot()
        let convertOutcome: EngineConvertOutcome
        do {
            defer {
                setActiveConvertRequestID(nil)
                engine.releaseGPUSlot()
            }

            if isCancelRequested() {
                cleanupThisInstall(removeTarget: false)
                prog.phase = .cancelled
                onProgress?(prog)
                throw ModelInstallError.cancelled
            }

            prog.phase = .converting
            onProgress?(prog)

            let convertID = "convert-\(model.id)-q\(bits)-\(UUID().uuidString.prefix(8))"
            setActiveConvertRequestID(convertID)

            let req = EngineConvertRequest(
                id: convertID,
                family: model.family.rawValue,
                variant: (model.family == .anima || model.family == .fibo2) ? model.capabilities.defaultVariant : nil,
                weights: EngineConvertWeights(
                    root: sourceRoot.path,
                    textEncoder: sourceTextEncoder?.path,
                    companion: sourceCompanion?.path
                ),
                bits: bits,
                out: targetDir.path
            )

            let convertStart = CFAbsoluteTimeGetCurrent()
            let compTracker = ConvertProgressAccumulator()
            let baseProg = prog

            convertOutcome = try await engine.convert(req) { event in
                guard case .convertProgress(_, let component, let tensor, let tensors, let bytesWritten) = event else {
                    return
                }
                let snapComp = compTracker.update(component: component, done: tensor, total: tensors)

                var updated = baseProg
                updated.phase = .converting
                updated.convertComponent = component
                updated.convertTensor = tensor
                updated.convertTensors = tensors
                updated.convertComponentProgress = snapComp
                updated.convertBytesWritten = bytesWritten

                let elapsed = CFAbsoluteTimeGetCurrent() - convertStart
                let frac = updated.overallFraction
                let convBase = updated.fromSourceCache ? 0.05 : 0.45
                let convSpan = updated.fromSourceCache ? 0.85 : 0.45
                let localFrac = (frac - convBase) / max(0.01, convSpan)
                if localFrac > 0.05 && elapsed > 0.5 {
                    updated.etaSeconds = max(0, elapsed * (1.0 - localFrac) / localFrac)
                }
                onProgress?(updated)
            }
        } catch let err as ModelInstallError {
            throw err
        } catch {
            cleanupThisInstall(removeTarget: true)
            prog.phase = .failed
            onProgress?(prog)
            throw ModelInstallError.conversionFailed(error.localizedDescription)
        }

        switch convertOutcome {
        case .converted:
            prog.convertDone = true
            onProgress?(prog)
        case .cancelled:
            cleanupThisInstall(removeTarget: true)
            prog.phase = .cancelled
            onProgress?(prog)
            throw ModelInstallError.cancelled
        case .error(let code, let message):
            cleanupThisInstall(removeTarget: true)
            prog.phase = .failed
            onProgress?(prog)
            throw ModelInstallError.conversionFailed("\(code.rawValue): \(message)")
        case .died(let message, _, _):
            cleanupThisInstall(removeTarget: true)
            prog.phase = .failed
            onProgress?(prog)
            throw ModelInstallError.conversionFailed(message)
        }

        if isCancelRequested() {
            cleanupThisInstall(removeTarget: true)
            prog.phase = .cancelled
            onProgress?(prog)
            throw ModelInstallError.cancelled
        }

        // Step 3: Verify manifest SHA-256s before deleting downloaded originals.
        prog.phase = .verifying
        onProgress?(prog)

        let verifiedManifest: QISModelManifest
        do {
            verifiedManifest = try WeightsResolver.verifyManifestSHA256(
                at: targetDir,
                expectedFamily: model.family,
                expectedBits: bits
            )
        } catch {
            cleanupThisInstall(removeTarget: true)
            prog.phase = .failed
            onProgress?(prog)
            throw ModelInstallError.verificationFailed(error.localizedDescription)
        }

        if isCancelRequested() {
            cleanupThisInstall(removeTarget: true)
            prog.phase = .cancelled
            onProgress?(prog)
            throw ModelInstallError.cancelled
        }

        // Step 4: Delete downloaded originals ONLY after verified conversion; NEVER delete from sourceCacheDirectory.
        prog.phase = .cleaningUp
        onProgress?(prog)

        if wroteDownloads {
            try? fm.removeItem(at: downloadWorkDir)
        }

        // If changing precision, remove the replaced precision directory now that the new one is verified.
        if let oldBits = replacingBits, oldBits != bits {
            _ = try? WeightsResolver.removeInstalledPrecision(model: model, bits: oldBits, modelsDirectory: modelsDir)
        }

        prog.verifyDone = true
        prog.phase = .completed
        onProgress?(prog)

        return InstalledModelInfo(
            modelID: model.id,
            bits: bits,
            directory: targetDir,
            manifest: verifiedManifest,
            totalBytes: verifiedManifest.totalBytes
        )
    }

    // MARK: - Slot & Cancel Helpers

    private func acquireInstallSlot(modelID: String) throws {
        try lock.withLock {
            if let active = activeModelID {
                throw ModelInstallError.alreadyInstalling(modelID: active)
            }
            activeModelID = modelID
            activeConvertRequestID = nil
            cancelRequested = false
        }
    }

    private func releaseInstallSlot() {
        lock.withLock {
            activeModelID = nil
            activeConvertRequestID = nil
            cancelRequested = false
        }
    }

    private func isCancelRequested() -> Bool {
        lock.withLock { cancelRequested }
    }

    private func setActiveConvertRequestID(_ id: String?) {
        lock.withLock {
            activeConvertRequestID = id
        }
    }
}

private final class DownloadProgressAccumulator: @unchecked Sendable {
    private let lock = NSLock()
    private var completedFilesBytes: Int64 = 0
    private var lastFileIdx = -1
    private var currentFileBytes: Int64 = 0

    func update(fileIndex: Int, bytesDownloaded: Int64) -> Int64 {
        lock.lock()
        defer { lock.unlock() }
        if fileIndex != lastFileIdx {
            if lastFileIdx >= 0 {
                completedFilesBytes += currentFileBytes
            }
            lastFileIdx = fileIndex
        }
        currentFileBytes = bytesDownloaded
        return completedFilesBytes + currentFileBytes
    }
}

private final class ConvertProgressAccumulator: @unchecked Sendable {
    private let lock = NSLock()
    private var progress: [String: (done: Int, total: Int)] = [:]

    func update(component: String, done: Int, total: Int) -> [String: (done: Int, total: Int)] {
        lock.lock()
        defer { lock.unlock() }
        progress[component] = (done, total)
        return progress
    }
}
