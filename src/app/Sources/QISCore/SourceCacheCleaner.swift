import Foundation

/// Plan produced before deleting a model's original Hugging Face source repositories
/// from `settings.sourceCacheDirectory`.
public struct OriginalWeightsPlan: Equatable, Sendable {
    public var modelID: String
    public var modelLabel: String
    /// HF repo IDs present on disk under `<sourceCacheDirectory>/hub/` belonging to this model.
    public var presentRepoIDs: [String]
    /// Target repo directories under `<sourceCacheDirectory>/hub/` to delete.
    public var repoDirectories: [URL]
    /// Unreferenced files under `<sourceCacheDirectory>/hub/blobs/` (shared-blobs layout) to delete.
    public var unreferencedGlobalBlobs: [URL]
    /// Number of blobs inside `repoDirectories` that are referenced by other repos and will be
    /// moved to a referencing repo and relinked instead of deleted.
    public var sharedBlobsToRelocate: Int
    /// Exact bytes that will actually be freed on disk (excluding shared blobs that remain kept).
    public var freedBytes: Int64

    public var hasReposToDelete: Bool {
        !presentRepoIDs.isEmpty
    }

    public init(
        modelID: String,
        modelLabel: String,
        presentRepoIDs: [String],
        repoDirectories: [URL],
        unreferencedGlobalBlobs: [URL],
        sharedBlobsToRelocate: Int,
        freedBytes: Int64
    ) {
        self.modelID = modelID
        self.modelLabel = modelLabel
        self.presentRepoIDs = presentRepoIDs
        self.repoDirectories = repoDirectories
        self.unreferencedGlobalBlobs = unreferencedGlobalBlobs
        self.sharedBlobsToRelocate = sharedBlobsToRelocate
        self.freedBytes = freedBytes
    }
}

public enum SourceCacheCleanError: Error, LocalizedError, Equatable {
    case sourceCacheNotConfigured
    case sourceCacheMissing(String)
    case pathEscapesSourceCache(path: String, resolvedTarget: String)
    case relocationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .sourceCacheNotConfigured:
            return "No source cache directory is configured in Settings."
        case .sourceCacheMissing(let path):
            return "Source cache directory does not exist: \(path)"
        case .pathEscapesSourceCache(let path, let target):
            return "Refusing to follow path outside source cache: \(path) -> \(target)"
        case .relocationFailed(let detail):
            return "Could not relocate shared blob before deletion: \(detail)"
        }
    }
}

/// Inspects and safely deletes a model's original Hugging Face repositories from
/// `settings.sourceCacheDirectory`.
///
/// Safety invariants:
/// - Only targets a model's `hfRepoID` and `companionRepoID` under `<sourceCacheDirectory>/hub/`.
/// - Never touches `settings.h3TextEncoderDirectory` or `externalTextEncoderRepoID`.
/// - Never follows or deletes any path that resolves outside `sourceCacheDirectory` (refuses with
///   `SourceCacheCleanError.pathEscapesSourceCache`).
/// - Shared blobs referenced by any other repo still present in `hub/` are never counted in
///   `freedBytes` and never lost:
///   - Cross-repo symlinks pointing into a target repo's blobs are preserved by moving the blob
///     into the referencing repo's `blobs/` directory and updating symlinks.
///   - Shared global blobs under `hub/blobs/` (e.g. `.huggingface-shared-blobs` layout) are only
///     counted and deleted when no other repo references them.
public enum SourceCacheCleaner {
    /// Returns the HF repo IDs owned by `model` that may be deleted from `sourceCacheDirectory`.
    /// Deliberately excludes `externalTextEncoderRepoID` (H3's text encoder is downloaded into the install work directory, never into the source cache; `h3TextEncoderDirectory` is a separate read-only dev source).
    public static func deletableSourceRepoIDs(for model: ModelEntry) -> [String] {
        var repos: [String] = []
        if let main = model.hfRepoID, !main.isEmpty {
            repos.append(main)
        }
        if let comp = model.companionRepoID, !comp.isEmpty, !repos.contains(comp) {
            repos.append(comp)
        }
        return repos
    }

    /// Pure visibility predicate for the "Delete original weights…" menu item.
    public static func canShowDeleteMenuItem(isInstalled: Bool, hasSourceCacheRepos: Bool) -> Bool {
        isInstalled && hasSourceCacheRepos
    }

    /// Fast existence check used by `AppModel.refreshWeightsAndDisk()` to decide menu visibility.
    /// Does not scan blobs or follow symlinks outside the cache.
    public static func hasOriginalWeights(for model: ModelEntry, settings: Settings) -> Bool {
        guard let cacheDir = settings.sourceCacheDirectoryURL else { return false }
        return hasOriginalWeights(for: model, in: cacheDir)
    }

    /// Fast existence check for any of `model`'s deletable source repos inside `cacheDirectory`.
    public static func hasOriginalWeights(for model: ModelEntry, in cacheDirectory: URL) -> Bool {
        let repos = deletableSourceRepoIDs(for: model)
        guard !repos.isEmpty else { return false }
        let hubDir = cacheDirectory.appendingPathComponent("hub", isDirectory: true)
        for repoID in repos {
            let repoDir = hubDir.appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            if pathExistsWithoutFollowingSymlink(repoDir.path) {
                return true
            }
        }
        return false
    }

    /// Computes an exact deletion plan for `model` in `sourceCacheDirectory`, validating that no
    /// repo directory or symlink escapes `sourceCacheDirectory` and excluding shared blobs from `freedBytes`.
    public static func planDeletion(
        for model: ModelEntry,
        in sourceCacheDirectory: URL
    ) throws -> OriginalWeightsPlan {
        let analysis = try analyze(model: model, in: sourceCacheDirectory)
        return analysis.plan
    }

    /// Executes the deletion plan for `model` in `sourceCacheDirectory`:
    /// 1. Validates all paths stay inside `sourceCacheDirectory`.
    /// 2. Relocates any blobs inside the target repos that are still referenced by other repos.
    /// 3. Removes the target repo directories and any now-unreferenced global `hub/blobs/` files.
    @discardableResult
    public static func deleteOriginalWeights(
        for model: ModelEntry,
        in sourceCacheDirectory: URL
    ) throws -> OriginalWeightsPlan {
        let analysis = try analyze(model: model, in: sourceCacheDirectory)
        guard analysis.plan.hasReposToDelete else {
            return analysis.plan
        }

        let fm = FileManager.default

        // 1. Move & relink cross-repo shared blobs before removing target repo directories.
        for relocation in analysis.relocations {
            try relocateSharedBlob(relocation, fm: fm)
        }

        // 2. Remove target repo directories.
        for repoDir in analysis.plan.repoDirectories {
            if pathExistsWithoutFollowingSymlink(repoDir.path) {
                try fm.removeItem(at: repoDir)
            }
        }

        // 3. Remove unreferenced global blobs under hub/blobs/.
        for blobURL in analysis.plan.unreferencedGlobalBlobs {
            if pathExistsWithoutFollowingSymlink(blobURL.path) {
                try fm.removeItem(at: blobURL)
            }
        }

        return analysis.plan
    }

    // MARK: - Internal Analysis & Relocation

    private struct ExternalLinkRef {
        var repoRoot: URL
        var linkURL: URL
        var directTargetPath: String
    }

    private struct BlobRelocation {
        var sourceBlobURL: URL
        var externalRefs: [ExternalLinkRef]
    }

    private struct AnalysisResult {
        var plan: OriginalWeightsPlan
        var relocations: [BlobRelocation]
    }

    private static func analyze(
        model: ModelEntry,
        in sourceCacheDirectory: URL
    ) throws -> AnalysisResult {
        let fm = FileManager.default
        var rootIsDir: ObjCBool = false
        guard fm.fileExists(atPath: sourceCacheDirectory.path, isDirectory: &rootIsDir),
              rootIsDir.boolValue
        else {
            throw SourceCacheCleanError.sourceCacheMissing(sourceCacheDirectory.path)
        }

        let canonicalRoot = sourceCacheDirectory.resolvingSymlinksInPath().standardizedFileURL
        let hubDir = canonicalRoot.appendingPathComponent("hub", isDirectory: true)
        var hubIsDir: ObjCBool = false
        if !fm.fileExists(atPath: hubDir.path, isDirectory: &hubIsDir) || !hubIsDir.boolValue {
            return AnalysisResult(
                plan: OriginalWeightsPlan(
                    modelID: model.id,
                    modelLabel: model.label,
                    presentRepoIDs: [],
                    repoDirectories: [],
                    unreferencedGlobalBlobs: [],
                    sharedBlobsToRelocate: 0,
                    freedBytes: 0
                ),
                relocations: []
            )
        }

        let canonicalHub = hubDir.resolvingSymlinksInPath().standardizedFileURL
        guard isWithin(canonicalHub, root: canonicalRoot) else {
            throw SourceCacheCleanError.pathEscapesSourceCache(path: hubDir.path, resolvedTarget: canonicalHub.path)
        }

        let candidateRepoIDs = deletableSourceRepoIDs(for: model)
        var presentRepoIDs: [String] = []
        var targetRepoDirs: [URL] = []
        var targetRepoCanonicalPaths = Set<String>()

        for repoID in candidateRepoIDs {
            let folderName = WeightsResolver.hubFolderName(for: repoID)
            let repoDir = canonicalHub.appendingPathComponent(folderName, isDirectory: true)
            guard pathExistsWithoutFollowingSymlink(repoDir.path) else { continue }

            // Check if the repo directory itself is a symlink escaping canonicalRoot.
            if isSymbolicLink(at: repoDir.path) {
                let target = try validatedSymlinkTarget(for: repoDir, root: canonicalRoot, fm: fm)
                guard isWithin(target, root: canonicalRoot) else {
                    throw SourceCacheCleanError.pathEscapesSourceCache(path: repoDir.path, resolvedTarget: target.path)
                }
            }
            let canonicalRepo = repoDir.resolvingSymlinksInPath().standardizedFileURL
            guard isWithin(canonicalRepo, root: canonicalRoot) else {
                throw SourceCacheCleanError.pathEscapesSourceCache(path: repoDir.path, resolvedTarget: canonicalRepo.path)
            }

            presentRepoIDs.append(repoID)
            targetRepoDirs.append(repoDir)
            targetRepoCanonicalPaths.insert(canonicalRepo.path)
        }

        guard !targetRepoDirs.isEmpty else {
            return AnalysisResult(
                plan: OriginalWeightsPlan(
                    modelID: model.id,
                    modelLabel: model.label,
                    presentRepoIDs: [],
                    repoDirectories: [],
                    unreferencedGlobalBlobs: [],
                    sharedBlobsToRelocate: 0,
                    freedBytes: 0
                ),
                relocations: []
            )
        }

        let globalBlobsDir = canonicalHub.appendingPathComponent("blobs", isDirectory: true).standardizedFileURL

        // Collect all targets referenced by OTHER repos in hub/.
        var externalRefsByCanonicalTarget: [String: [ExternalLinkRef]] = [:]
        if let hubEntries = try? fm.contentsOfDirectory(atPath: canonicalHub.path) {
            for name in hubEntries.sorted() {
                if name.hasPrefix(".") || name == "blobs" { continue }
                let entryURL = canonicalHub.appendingPathComponent(name, isDirectory: true)
                if isSymbolicLink(at: entryURL.path) {
                    // Never follow symlinks escaping canonicalRoot when scanning other repos.
                    let resolved = entryURL.resolvingSymlinksInPath().standardizedFileURL
                    if !isWithin(resolved, root: canonicalRoot) { continue }
                }
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: entryURL.path, isDirectory: &isDir), isDir.boolValue else { continue }
                let canonicalOther = entryURL.resolvingSymlinksInPath().standardizedFileURL
                if targetRepoCanonicalPaths.contains(canonicalOther.path) { continue }
                if !isWithin(canonicalOther, root: canonicalRoot) { continue }

                walkEntriesWithoutFollowingSymlinks(in: canonicalOther, fm: fm) { itemURL, kind in
                    guard kind == .symlink else { return }
                    guard let dest = try? fm.destinationOfSymbolicLink(atPath: itemURL.path) else { return }
                    let lexical = lexicalTarget(of: dest, relativeTo: itemURL)
                    let directTargetPath: String
                    if isSymbolicLink(at: lexical.path) {
                        directTargetPath = lexical.path
                    } else {
                        directTargetPath = lexical.resolvingSymlinksInPath().standardizedFileURL.path
                    }
                    let finalTarget = itemURL.resolvingSymlinksInPath().standardizedFileURL
                    guard isWithin(finalTarget, root: canonicalRoot),
                          pathExistsWithoutFollowingSymlink(finalTarget.path)
                    else { return }
                    externalRefsByCanonicalTarget[finalTarget.path, default: []].append(
                        ExternalLinkRef(
                            repoRoot: canonicalOther,
                            linkURL: itemURL,
                            directTargetPath: directTargetPath
                        )
                    )
                }
            }
        }

        // Walk every target repo: validate all symlinks stay inside canonicalRoot,
        // identify shared blobs to relocate, and sum exact freedBytes.
        var countedPaths = Set<String>()
        var relocatedPaths = Set<String>()
        var relocations: [BlobRelocation] = []
        var unreferencedGlobalBlobs: [URL] = []
        var freedBytes: Int64 = 0

        for repoDir in targetRepoDirs {
            var escapeError: Error?
            walkEntriesWithoutFollowingSymlinks(in: repoDir, fm: fm) { itemURL, kind in
                if escapeError != nil { return }
                switch kind {
                case .symlink:
                    do {
                        let resolved = try validatedSymlinkTarget(for: itemURL, root: canonicalRoot, fm: fm)
                        if isWithin(resolved, root: globalBlobsDir),
                           isRegularFileWithoutFollowingSymlink(resolved.path),
                           externalRefsByCanonicalTarget[resolved.path] == nil {
                            if countedPaths.insert(resolved.path).inserted {
                                freedBytes += regularFileSize(at: resolved.path)
                                unreferencedGlobalBlobs.append(resolved)
                            }
                        }
                    } catch {
                        escapeError = error
                    }
                case .regularFile:
                    let canonicalFile = itemURL.resolvingSymlinksInPath().standardizedFileURL
                    if !isWithin(canonicalFile, root: canonicalRoot) {
                        escapeError = SourceCacheCleanError.pathEscapesSourceCache(
                            path: itemURL.path,
                            resolvedTarget: canonicalFile.path
                        )
                        return
                    }
                    if let refs = externalRefsByCanonicalTarget[canonicalFile.path], !refs.isEmpty {
                        if relocatedPaths.insert(canonicalFile.path).inserted {
                            relocations.append(BlobRelocation(sourceBlobURL: canonicalFile, externalRefs: refs))
                        }
                    } else if countedPaths.insert(canonicalFile.path).inserted {
                        freedBytes += regularFileSize(at: canonicalFile.path)
                    }
                case .directory, .other:
                    break
                }
            }
            if let err = escapeError {
                throw err
            }
        }

        let plan = OriginalWeightsPlan(
            modelID: model.id,
            modelLabel: model.label,
            presentRepoIDs: presentRepoIDs,
            repoDirectories: targetRepoDirs,
            unreferencedGlobalBlobs: unreferencedGlobalBlobs.sorted(by: { $0.path < $1.path }),
            sharedBlobsToRelocate: relocations.count,
            freedBytes: freedBytes
        )
        return AnalysisResult(plan: plan, relocations: relocations)
    }

    private static func relocateSharedBlob(_ relocation: BlobRelocation, fm: FileManager) throws {
        guard let firstRef = relocation.externalRefs.first else { return }
        let srcPath = relocation.sourceBlobURL.path
        guard isRegularFileWithoutFollowingSymlink(srcPath) else { return }

        // Prefer moving directly onto an external symlink that lives inside a referencing repo's `blobs/` dir
        // and directly targets `srcPath` (so that repo's `snapshots/` links automatically resolve).
        let destBlobURL: URL
        if let blobSymlinkRef = relocation.externalRefs.first(where: {
            $0.directTargetPath == srcPath &&
            $0.linkURL.deletingLastPathComponent().lastPathComponent == "blobs"
        }) {
            destBlobURL = blobSymlinkRef.linkURL
            try fm.removeItem(at: destBlobURL)
            try fm.moveItem(at: relocation.sourceBlobURL, to: destBlobURL)
        } else {
            let destBlobsDir = firstRef.repoRoot.appendingPathComponent("blobs", isDirectory: true)
            try fm.createDirectory(at: destBlobsDir, withIntermediateDirectories: true)
            let baseName = relocation.sourceBlobURL.lastPathComponent
            var candidate = destBlobsDir.appendingPathComponent(baseName, isDirectory: false)
            if pathExistsWithoutFollowingSymlink(candidate.path) {
                if isSymbolicLink(at: candidate.path),
                   candidate.resolvingSymlinksInPath().standardizedFileURL.path == srcPath {
                    try fm.removeItem(at: candidate)
                } else {
                    candidate = destBlobsDir.appendingPathComponent("\(baseName)-\(UUID().uuidString.prefix(8))", isDirectory: false)
                }
            }
            destBlobURL = candidate
            try fm.moveItem(at: relocation.sourceBlobURL, to: destBlobURL)
        }

        // Update every external symlink whose direct target was `srcPath` (excluding the one we replaced in-place).
        for ref in relocation.externalRefs {
            if ref.linkURL.standardizedFileURL.path == destBlobURL.standardizedFileURL.path {
                continue
            }
            if ref.directTargetPath == srcPath ||
                ref.linkURL.resolvingSymlinksInPath().standardizedFileURL.path == srcPath {
                let relPath = relativePath(from: ref.linkURL.deletingLastPathComponent(), to: destBlobURL)
                do {
                    try fm.removeItem(at: ref.linkURL)
                    try fm.createSymbolicLink(atPath: ref.linkURL.path, withDestinationPath: relPath)
                } catch {
                    throw SourceCacheCleanError.relocationFailed(
                        "relink \(ref.linkURL.path) -> \(relPath): \(error.localizedDescription)"
                    )
                }
            }
        }
    }

    // MARK: - Filesystem Helpers (No Symlink Following)

    private enum EntryKind {
        case regularFile
        case directory
        case symlink
        case other
    }

    private static func entryKind(atPath path: String) -> EntryKind? {
        var st = stat()
        guard lstat(path, &st) == 0 else { return nil }
        let mode = st.st_mode & S_IFMT
        if mode == S_IFLNK { return .symlink }
        if mode == S_IFREG { return .regularFile }
        if mode == S_IFDIR { return .directory }
        return .other
    }

    private static func pathExistsWithoutFollowingSymlink(_ path: String) -> Bool {
        var st = stat()
        return lstat(path, &st) == 0
    }

    private static func isSymbolicLink(at path: String) -> Bool {
        entryKind(atPath: path) == .symlink
    }

    private static func isRegularFileWithoutFollowingSymlink(_ path: String) -> Bool {
        entryKind(atPath: path) == .regularFile
    }

    private static func regularFileSize(at path: String) -> Int64 {
        var st = stat()
        guard lstat(path, &st) == 0 else { return 0 }
        return Int64(st.st_size)
    }

    private static func walkEntriesWithoutFollowingSymlinks(
        in directory: URL,
        fm: FileManager,
        visitor: (URL, EntryKind) -> Void
    ) {
        guard let names = try? fm.contentsOfDirectory(atPath: directory.path) else { return }
        for name in names.sorted() {
            let child = directory.appendingPathComponent(name)
            guard let kind = entryKind(atPath: child.path) else { continue }
            visitor(child, kind)
            if kind == .directory {
                walkEntriesWithoutFollowingSymlinks(in: child, fm: fm, visitor: visitor)
            }
        }
    }

    private static func lexicalTarget(of destination: String, relativeTo linkURL: URL) -> URL {
        if destination.hasPrefix("/") {
            return URL(fileURLWithPath: destination).standardizedFileURL
        }
        return linkURL.deletingLastPathComponent().appendingPathComponent(destination).standardizedFileURL
    }

    private static func validatedSymlinkTarget(
        for linkURL: URL,
        root: URL,
        fm: FileManager
    ) throws -> URL {
        let dest = try fm.destinationOfSymbolicLink(atPath: linkURL.path)
        let lexical = lexicalTarget(of: dest, relativeTo: linkURL)
        if !isWithin(lexical, root: root) {
            throw SourceCacheCleanError.pathEscapesSourceCache(path: linkURL.path, resolvedTarget: lexical.path)
        }
        let resolved = linkURL.resolvingSymlinksInPath().standardizedFileURL
        if !isWithin(resolved, root: root) {
            throw SourceCacheCleanError.pathEscapesSourceCache(path: linkURL.path, resolvedTarget: resolved.path)
        }
        return resolved
    }

    private static func isWithin(_ url: URL, root: URL) -> Bool {
        let rootPath = root.standardizedFileURL.path
        let candidate = url.standardizedFileURL.path
        if candidate == rootPath { return true }
        let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
        return candidate.hasPrefix(prefix)
    }

    private static func relativePath(from baseDir: URL, to target: URL) -> String {
        let baseComponents = baseDir.standardizedFileURL.pathComponents
        let targetComponents = target.standardizedFileURL.pathComponents
        var common = 0
        while common < baseComponents.count &&
              common < targetComponents.count &&
              baseComponents[common] == targetComponents[common] {
            common += 1
        }
        let upCount = baseComponents.count - common
        var parts = Array(repeating: "..", count: max(0, upCount))
        parts.append(contentsOf: targetComponents.dropFirst(common))
        return parts.joined(separator: "/")
    }
}
