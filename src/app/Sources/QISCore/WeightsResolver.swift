import Foundation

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

public struct ResolvedWeights: Equatable, Sendable {
    public var model: ModelEntry
    public var snapshotDirectory: URL?
    public var snapshotExists: Bool
    public var textEncoderDirectory: URL?
    public var files: [WeightFileStatus]

    public var missingFiles: [WeightFileStatus] {
        files.filter { !$0.present }
    }

    public var presentFiles: [WeightFileStatus] {
        files.filter(\.present)
    }

    public var allFilesPresent: Bool {
        snapshotExists && !files.isEmpty && files.allSatisfy(\.present)
    }

    public var totalPresentBytes: Int64 {
        files.compactMap(\.sizeBytes).reduce(0, +)
    }

    /// A model is runnable iff its catalogue status is `.available` and every required weight file is present.
    public var isRunnable: Bool {
        model.status == .available && allFilesPresent
    }

    public var weightPaths: ResolvedWeightPaths? {
        guard let snapshotDirectory, snapshotExists else { return nil }
        if model.requiresExternalTextEncoder {
            guard let textEncoderDirectory else { return nil }
            return ResolvedWeightPaths(root: snapshotDirectory, textEncoder: textEncoderDirectory)
        }
        return ResolvedWeightPaths(root: snapshotDirectory)
    }
}

/// Resolves Hugging Face cache snapshots and verifies required weight files on disk (no downloading).
public enum WeightsResolver {
    /// Converts `"org/name"` to `"models--org--name"`.
    public static func hubFolderName(for hfRepoID: String) -> String {
        "models--" + hfRepoID.replacingOccurrences(of: "/", with: "--")
    }

    public static func resolve(model: ModelEntry, settings: Settings) -> ResolvedWeights {
        let fm = FileManager.default
        guard let repoID = model.hfRepoID else {
            return ResolvedWeights(
                model: model,
                snapshotDirectory: nil,
                snapshotExists: false,
                textEncoderDirectory: nil,
                files: []
            )
        }

        let repoRoot = settings.modelsDirectoryURL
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
            let teDir = settings.h3TextEncoderDirectoryURL
            externalTEDir = teDir
            for rel in model.externalTextEncoderFiles {
                let url = teDir.appendingPathComponent(rel, isDirectory: false)
                statuses.append(inspectFile(relativePath: "text_encoder/\(rel)", url: url, fm: fm))
            }
        }

        return ResolvedWeights(
            model: model,
            snapshotDirectory: snapshotDir,
            snapshotExists: snapshotExists,
            textEncoderDirectory: externalTEDir,
            files: statuses
        )
    }

    private static func resolveSnapshotDirectory(
        repoRoot: URL,
        snapshotsRoot: URL,
        preferredRevision: String?,
        fm: FileManager
    ) -> URL? {
        var isDir: ObjCBool = false

        // 1. Check preferred revision from catalogue if present on disk.
        if let rev = preferredRevision, !rev.isEmpty {
            let candidate = snapshotsRoot.appendingPathComponent(rev, isDirectory: true)
            if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                return candidate
            }
        }

        // 2. Check refs/main.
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

        // 3. Fallback to first existing directory under snapshots/.
        if let entries = try? fm.contentsOfDirectory(atPath: snapshotsRoot.path) {
            for name in entries.sorted() where !name.hasPrefix(".") {
                let candidate = snapshotsRoot.appendingPathComponent(name, isDirectory: true)
                if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                    return candidate
                }
            }
        }

        // 4. Not on disk; return expected path if we know a revision.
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
