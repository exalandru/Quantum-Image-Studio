import CryptoKit
import Darwin
import Foundation

// MARK: - Types

public struct WeightsDownloadProgress: Equatable, Sendable {
    public var modelID: String
    public var currentFile: String
    public var fileIndex: Int
    public var fileCount: Int
    public var bytesDownloaded: Int64
    public var totalBytes: Int64?
    public var bytesPerSecond: Double

    public init(
        modelID: String,
        currentFile: String,
        fileIndex: Int,
        fileCount: Int,
        bytesDownloaded: Int64,
        totalBytes: Int64?,
        bytesPerSecond: Double
    ) {
        self.modelID = modelID
        self.currentFile = currentFile
        self.fileIndex = fileIndex
        self.fileCount = fileCount
        self.bytesDownloaded = bytesDownloaded
        self.totalBytes = totalBytes
        self.bytesPerSecond = bytesPerSecond
    }
}

public enum WeightsDownloadError: Error, LocalizedError, Equatable {
    case alreadyDownloading(activeModelID: String)
    case missingHFRepo(modelID: String)
    case gatedRepository(repoID: String, licenceURL: URL, statusCode: Int)
    case httpError(file: String, statusCode: Int, message: String)
    case checksumMismatch(file: String, expected: String, actual: String)
    case cancelled
    case networkError(String)
    case invalidResponse(String)

    public var errorDescription: String? {
        switch self {
        case .alreadyDownloading(let active):
            return "A weight download is already in progress (\(active))"
        case .missingHFRepo(let modelID):
            return "Model '\(modelID)' has no Hugging Face repository configured"
        case .gatedRepository(let repoID, let licenceURL, let status):
            return "Access to '\(repoID)' is restricted (HTTP \(status)). Accept the licence at \(licenceURL.absoluteString), then add a Hugging Face access token in Settings › Access token."
        case .httpError(let file, let status, let msg):
            return "Failed to download '\(file)' (HTTP \(status)): \(msg)"
        case .checksumMismatch(let file, let expected, let actual):
            return "SHA-256 mismatch for '\(file)': expected \(expected), got \(actual)"
        case .cancelled:
            return "Download cancelled"
        case .networkError(let msg):
            return "Network error during download: \(msg)"
        case .invalidResponse(let msg):
            return "Invalid HTTP response: \(msg)"
        }
    }
}

// MARK: - Protocol

public protocol WeightsDownloading: AnyObject, Sendable {
    func downloadFiles(
        repoID: String,
        revision: String,
        files: [String],
        into cacheDirectory: URL,
        modelID: String,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) async throws
    func cancel()
}

// MARK: - WeightsDownloader

/// Resumable Hugging Face Hub downloader writing the standard `huggingface_hub` cache layout:
/// `<modelsDirectory>/hub/models--<org>--<name>/{blobs/<etag>, snapshots/<rev>/<rel> -> ../../blobs/<etag>, refs/main}`.
///
/// Supports `Range` resume from `.incomplete`, read-only token lookup (Keychain, `HF_TOKEN` or `$HF_HOME/token`),
/// gated-repo licence errors, SHA-256 verification for LFS files, progress, and cancellation.
/// Runs one download at a time, independently of `EngineHost`/`GenerationQueue`.
public final class WeightsDownloader: WeightsDownloading, @unchecked Sendable {
    public var baseURL: URL
    public var environment: [String: String]
    public var homeDirectory: URL
    /// Consulted first by `resolveToken()` (the Keychain token the user saved in Settings or the install sheet). `nil`: env/files only.
    public var tokenStore: TokenStore?

    private let lock = NSLock()
    private var activeModelID: String?
    private var cancelRequested = false
    private var activeTask: URLSessionTask?

    public init(
        baseURL: URL = URL(string: "https://huggingface.co")!,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        tokenStore: TokenStore? = KeychainTokenStore()
    ) {
        self.tokenStore = tokenStore
        self.baseURL = baseURL
        self.environment = environment
        self.homeDirectory = homeDirectory
    }

    public var isDownloading: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeModelID != nil
    }

    public var currentModelID: String? {
        lock.lock()
        defer { lock.unlock() }
        return activeModelID
    }

    /// Reads the Hugging Face token (read-only; never logged or persisted).
    /// Priority: Keychain token -> `HF_TOKEN` env var -> `$HF_HOME/token` -> `~/.cache/huggingface/token`.
    public func resolveToken() -> String? {
        if let stored = tokenStore?.read()?.trimmingCharacters(in: .whitespacesAndNewlines), !stored.isEmpty {
            return stored
        }
        if let envToken = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envToken.isEmpty {
            return envToken
        }
        let tokenURL: URL
        if let hfHome = environment["HF_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !hfHome.isEmpty {
            tokenURL = URL(fileURLWithPath: hfHome, isDirectory: true).appendingPathComponent("token", isDirectory: false)
        } else {
            tokenURL = homeDirectory
                .appendingPathComponent(".cache/huggingface/token", isDirectory: false)
        }
        guard let raw = try? String(contentsOf: tokenURL, encoding: .utf8) else {
            return nil
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Cancels the active download (leaving `.incomplete` on disk so a future run resumes via `Range`).
    public func cancel() {
        lock.lock()
        cancelRequested = true
        let task = activeTask
        lock.unlock()
        task?.cancel()
    }

    /// Downloads all missing snapshot files for a catalogue model into `cacheDirectory` (default: `settings.downloadsDirectoryURL`).
    @discardableResult
    public func downloadMissingFiles(
        for model: ModelEntry,
        settings: Settings,
        into cacheDirectory: URL? = nil,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)? = nil
    ) async throws -> SourceSnapshotResolution {
        guard let repoID = model.hfRepoID, !repoID.isEmpty else {
            throw WeightsDownloadError.missingHFRepo(modelID: model.id)
        }
        let targetDir = cacheDirectory ?? settings.downloadsDirectoryURL
        let resolvedBefore = WeightsResolver.resolveSourceSnapshot(
            model: model,
            cacheDirectory: targetDir,
            h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
        )
        let snapshotMissing = resolvedBefore.missingFiles
            .map(\.relativePath)
            .filter { model.requiredFiles.contains($0) }

        if snapshotMissing.isEmpty {
            return resolvedBefore
        }

        let revision = model.snapshotRevision ?? "main"
        try await downloadFiles(
            repoID: repoID,
            revision: revision,
            files: snapshotMissing,
            into: targetDir,
            modelID: model.id,
            onProgress: onProgress
        )

        return WeightsResolver.resolveSourceSnapshot(
            model: model,
            cacheDirectory: targetDir,
            h3TextEncoderDirectory: settings.h3TextEncoderDirectoryURL
        )
    }

    /// Downloads explicit relative file paths from `repoID` at `revision` into `modelsDirectory`
    /// using the `huggingface_hub` cache layout.
    public func downloadFiles(
        repoID: String,
        revision: String,
        files: [String],
        into modelsDirectory: URL,
        modelID: String = "",
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)? = nil
    ) async throws {
        let label = modelID.isEmpty ? repoID : modelID
        try acquireSlot(modelID: label)
        defer { releaseSlot() }

        let token = resolveToken()
        let fm = FileManager.default
        let repoRoot = modelsDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
        let blobsDir = repoRoot.appendingPathComponent("blobs", isDirectory: true)
        let refsDir = repoRoot.appendingPathComponent("refs", isDirectory: true)
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: refsDir, withIntermediateDirectories: true)

        var resolvedCommit = revision

        for (index, relativePath) in files.enumerated() {
            if isCancelRequested() {
                throw WeightsDownloadError.cancelled
            }

            let fileURL = makeResolveURL(repoID: repoID, revision: revision, relativePath: relativePath)
            let meta = try await fetchMetadata(
                url: fileURL,
                repoID: repoID,
                relativePath: relativePath,
                token: token
            )

            if let commit = meta.repoCommit, !commit.isEmpty {
                resolvedCommit = commit
            }

            let blobName = meta.etag ?? Self.sha256Hex(Data(relativePath.utf8))
            let blobURL = blobsDir.appendingPathComponent(blobName, isDirectory: false)
            let incompleteURL = blobsDir.appendingPathComponent("\(blobName).incomplete", isDirectory: false)

            if !fm.fileExists(atPath: blobURL.path) {
                try await downloadBlob(
                    from: meta.downloadURL,
                    toIncomplete: incompleteURL,
                    expectedSize: meta.expectedSize,
                    token: token,
                    baseHost: baseURL.host,
                    repoID: repoID,
                    modelID: label,
                    relativePath: relativePath,
                    fileIndex: index,
                    fileCount: files.count,
                    onProgress: onProgress
                )

                if let expectedSHA = meta.lfsSHA256 {
                    let actualSHA = try Self.sha256OfFile(at: incompleteURL)
                    guard actualSHA == expectedSHA else {
                        try? fm.removeItem(at: incompleteURL)
                        throw WeightsDownloadError.checksumMismatch(
                            file: relativePath,
                            expected: expectedSHA,
                            actual: actualSHA
                        )
                    }
                }

                if rename(incompleteURL.path, blobURL.path) != 0 {
                    let err = errno
                    throw WeightsDownloadError.networkError(
                        "Failed to finalize blob '\(blobName)': \(String(cString: strerror(err)))"
                    )
                }
            }

            let snapshotDir = repoRoot
                .appendingPathComponent("snapshots", isDirectory: true)
                .appendingPathComponent(resolvedCommit, isDirectory: true)
            try linkSnapshotFile(
                snapshotDir: snapshotDir,
                relativePath: relativePath,
                blobName: blobName
            )
        }

        // Write refs/main so huggingface_hub and WeightsResolver agree on the revision.
        let refMain = refsDir.appendingPathComponent("main", isDirectory: false)
        try Settings.atomicWrite(Data(resolvedCommit.utf8), to: refMain)
    }

    // MARK: - Internals

    private struct FileMetadata {
        var downloadURL: URL
        var etag: String?
        var expectedSize: Int64?
        var repoCommit: String?
        var lfsSHA256: String?
    }

    private func acquireSlot(modelID: String) throws {
        lock.lock()
        defer { lock.unlock() }
        if let existing = activeModelID {
            throw WeightsDownloadError.alreadyDownloading(activeModelID: existing)
        }
        activeModelID = modelID
        cancelRequested = false
        activeTask = nil
    }

    private func releaseSlot() {
        lock.lock()
        activeModelID = nil
        cancelRequested = false
        activeTask = nil
        lock.unlock()
    }

    private func isCancelRequested() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelRequested
    }

    private func setActiveTask(_ task: URLSessionTask?) {
        lock.lock()
        activeTask = task
        let cancelled = cancelRequested
        lock.unlock()
        if cancelled {
            task?.cancel()
        }
    }

    private func makeResolveURL(repoID: String, revision: String, relativePath: String) -> URL {
        var url = baseURL
        for part in repoID.split(separator: "/") {
            url.appendPathComponent(String(part), isDirectory: false)
        }
        url.appendPathComponent("resolve", isDirectory: false)
        url.appendPathComponent(revision, isDirectory: false)
        for part in relativePath.split(separator: "/") {
            url.appendPathComponent(String(part), isDirectory: false)
        }
        return url
    }

    private func licencePageURL(for repoID: String) -> URL {
        var url = baseURL
        for part in repoID.split(separator: "/") {
            url.appendPathComponent(String(part), isDirectory: false)
        }
        return url
    }

    private func fetchMetadata(
        url: URL,
        repoID: String,
        relativePath: String,
        token: String?
    ) async throws -> FileMetadata {
        let delegate = HeadDelegate()
        let config = URLSessionConfiguration.ephemeral
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        if let token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        let response: HTTPURLResponse
        do {
            let (_, rawResponse) = try await withTaskCancellationHandler {
                let task = session.dataTask(with: request)
                self.setActiveTask(task)
                return try await withCheckedThrowingContinuation { (cont: CheckedContinuation<(Data, URLResponse), Error>) in
                    delegate.completion = { result in
                        cont.resume(with: result)
                    }
                    task.resume()
                }
            } onCancel: {
                self.cancel()
            }
            guard let http = rawResponse as? HTTPURLResponse else {
                throw WeightsDownloadError.invalidResponse("Expected HTTP response for HEAD \(relativePath)")
            }
            response = http
        } catch let err as WeightsDownloadError {
            throw err
        } catch let err as URLError where err.code == .cancelled {
            throw WeightsDownloadError.cancelled
        } catch {
            if isCancelRequested() { throw WeightsDownloadError.cancelled }
            throw WeightsDownloadError.networkError(error.localizedDescription)
        }
        setActiveTask(nil)

        let status = response.statusCode
        if status == 401 || status == 403 {
            throw WeightsDownloadError.gatedRepository(
                repoID: repoID,
                licenceURL: licencePageURL(for: repoID),
                statusCode: status
            )
        }

        guard (200..<400).contains(status) else {
            throw WeightsDownloadError.httpError(
                file: relativePath,
                statusCode: status,
                message: HTTPURLResponse.localizedString(forStatusCode: status)
            )
        }

        let linkedEtag = Self.normalizeEtag(response.value(forHTTPHeaderField: "X-Linked-Etag"))
        let plainEtag = Self.normalizeEtag(response.value(forHTTPHeaderField: "ETag"))
        let etag = linkedEtag ?? plainEtag
        let lfsSHA = etag.flatMap { Self.isSHA256Hex($0) ? $0 : nil }

        let linkedSize = response.value(forHTTPHeaderField: "X-Linked-Size").flatMap { Int64($0) }
        let contentLength = response.value(forHTTPHeaderField: "Content-Length").flatMap { Int64($0) }
        let expectedSize = linkedSize ?? (status == 200 ? contentLength : nil)

        let commit = response.value(forHTTPHeaderField: "X-Repo-Commit")?
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let downloadURL: URL
        if (300..<400).contains(status),
           let location = response.value(forHTTPHeaderField: "Location"),
           let redirected = URL(string: location, relativeTo: url)?.absoluteURL {
            downloadURL = redirected
        } else {
            downloadURL = url
        }

        return FileMetadata(
            downloadURL: downloadURL,
            etag: etag,
            expectedSize: expectedSize,
            repoCommit: commit,
            lfsSHA256: lfsSHA
        )
    }

    private func downloadBlob(
        from url: URL,
        toIncomplete incompleteURL: URL,
        expectedSize: Int64?,
        token: String?,
        baseHost: String?,
        repoID: String,
        modelID: String,
        relativePath: String,
        fileIndex: Int,
        fileCount: Int,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) async throws {
        let fm = FileManager.default
        var existingBytes: Int64 = 0
        if fm.fileExists(atPath: incompleteURL.path),
           let attrs = try? fm.attributesOfItem(atPath: incompleteURL.path),
           let size = (attrs[.size] as? NSNumber)?.int64Value {
            existingBytes = size
        }

        if let expected = expectedSize, existingBytes == expected, expected > 0 {
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: relativePath,
                fileIndex: fileIndex,
                fileCount: fileCount,
                bytesDownloaded: existingBytes,
                totalBytes: expected,
                bytesPerSecond: 0
            ))
            return
        }

        if let expected = expectedSize, existingBytes > expected {
            try? fm.removeItem(at: incompleteURL)
            existingBytes = 0
        }

        var attempt = 0
        while attempt < 2 {
            attempt += 1
            if isCancelRequested() { throw WeightsDownloadError.cancelled }

            var request = URLRequest(url: url)
            request.httpMethod = "GET"
            if let token, url.host == baseHost {
                request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            if existingBytes > 0 {
                request.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
            }

            let delegate = StreamingDownloadDelegate(
                incompleteURL: incompleteURL,
                initialOffset: existingBytes,
                expectedSize: expectedSize,
                baseHost: baseHost,
                repoID: repoID,
                licenceURL: licencePageURL(for: repoID),
                modelID: modelID,
                relativePath: relativePath,
                fileIndex: fileIndex,
                fileCount: fileCount,
                onProgress: onProgress
            )
            let config = URLSessionConfiguration.ephemeral
            let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
            defer { session.finishTasksAndInvalidate() }

            do {
                let outcome = try await withTaskCancellationHandler {
                    let task = session.dataTask(with: request)
                    self.setActiveTask(task)
                    return try await withCheckedThrowingContinuation { (cont: CheckedContinuation<StreamingOutcome, Error>) in
                        delegate.completion = { result in
                            cont.resume(with: result)
                        }
                        task.resume()
                    }
                } onCancel: {
                    self.cancel()
                }
                setActiveTask(nil)

                switch outcome {
                case .finished:
                    return
                case .retryFromZero:
                    try? fm.removeItem(at: incompleteURL)
                    existingBytes = 0
                    continue
                }
            } catch let err as WeightsDownloadError {
                setActiveTask(nil)
                throw err
            } catch let err as URLError where err.code == .cancelled {
                setActiveTask(nil)
                throw WeightsDownloadError.cancelled
            } catch {
                setActiveTask(nil)
                if isCancelRequested() { throw WeightsDownloadError.cancelled }
                throw WeightsDownloadError.networkError(error.localizedDescription)
            }
        }
    }

    private func linkSnapshotFile(snapshotDir: URL, relativePath: String, blobName: String) throws {
        let fm = FileManager.default
        let targetURL = snapshotDir.appendingPathComponent(relativePath, isDirectory: false)
        try fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)

        // Compute relative path from target's parent directory to `../../blobs/<blobName>`.
        let components = relativePath.split(separator: "/")
        let subdirDepth = max(0, components.count - 1)
        let ups = Array(repeating: "..", count: 2 + subdirDepth).joined(separator: "/")
        let relativeDestination = "\(ups)/blobs/\(blobName)"

        if fm.fileExists(atPath: targetURL.path) || (try? fm.destinationOfSymbolicLink(atPath: targetURL.path)) != nil {
            try? fm.removeItem(at: targetURL)
        }
        try fm.createSymbolicLink(atPath: targetURL.path, withDestinationPath: relativeDestination)
    }

    static func normalizeEtag(_ raw: String?) -> String? {
        guard var s = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else {
            return nil
        }
        if s.hasPrefix("W/") {
            s = String(s.dropFirst(2))
        }
        s = s.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
        return s.isEmpty ? nil : s
    }

    static func isSHA256Hex(_ value: String) -> Bool {
        guard value.count == 64 else { return false }
        return value.unicodeScalars.allSatisfy { scalar in
            (scalar >= "0" && scalar <= "9") || (scalar >= "a" && scalar <= "f")
        }
    }

    static func sha256Hex(_ data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    static func sha256OfFile(at url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1_048_576)
            guard let chunk, !chunk.isEmpty else { break }
            hasher.update(data: chunk)
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - URLSession Delegates

private final class HeadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    var completion: ((Result<(Data, URLResponse), Error>) -> Void)?
    private var response: URLResponse?

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        // Do not follow redirects on HEAD so we capture HF's X-Linked-Etag / X-Linked-Size / Location headers.
        self.response = response
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        self.response = response
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let cb = completion
        completion = nil
        if let error {
            cb?(.failure(error))
        } else if let response = self.response ?? task.response {
            cb?(.success((Data(), response)))
        } else {
            cb?(.failure(WeightsDownloadError.invalidResponse("No response received")))
        }
    }
}

private enum StreamingOutcome {
    case finished
    case retryFromZero
}

private final class StreamingDownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let incompleteURL: URL
    let initialOffset: Int64
    let expectedSize: Int64?
    let baseHost: String?
    let repoID: String
    let licenceURL: URL
    let modelID: String
    let relativePath: String
    let fileIndex: Int
    let fileCount: Int
    let onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?

    var completion: ((Result<StreamingOutcome, Error>) -> Void)?

    private var fileHandle: FileHandle?
    private var bytesDownloaded: Int64
    private var totalBytes: Int64?
    private var sessionBytes: Int64 = 0
    private let startTime = CFAbsoluteTimeGetCurrent()
    private var retryFromZero = false
    private var terminalError: Error?

    init(
        incompleteURL: URL,
        initialOffset: Int64,
        expectedSize: Int64?,
        baseHost: String?,
        repoID: String,
        licenceURL: URL,
        modelID: String,
        relativePath: String,
        fileIndex: Int,
        fileCount: Int,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) {
        self.incompleteURL = incompleteURL
        self.initialOffset = initialOffset
        self.expectedSize = expectedSize
        self.baseHost = baseHost
        self.repoID = repoID
        self.licenceURL = licenceURL
        self.modelID = modelID
        self.relativePath = relativePath
        self.fileIndex = fileIndex
        self.fileCount = fileCount
        self.onProgress = onProgress
        self.bytesDownloaded = initialOffset
        self.totalBytes = expectedSize
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var next = request
        if next.url?.host != baseHost {
            next.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(next)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            terminalError = WeightsDownloadError.invalidResponse("Expected HTTP response")
            completionHandler(.cancel)
            return
        }

        let status = http.statusCode
        if status == 401 || status == 403 {
            terminalError = WeightsDownloadError.gatedRepository(
                repoID: repoID,
                licenceURL: licenceURL,
                statusCode: status
            )
            completionHandler(.cancel)
            return
        }

        if status == 416 {
            retryFromZero = true
            completionHandler(.cancel)
            return
        }

        guard status == 200 || status == 206 else {
            terminalError = WeightsDownloadError.httpError(
                file: relativePath,
                statusCode: status,
                message: HTTPURLResponse.localizedString(forStatusCode: status)
            )
            completionHandler(.cancel)
            return
        }

        let fm = FileManager.default
        do {
            if status == 200 {
                // Server ignored Range or starting fresh: truncate and write from 0.
                bytesDownloaded = 0
                if let cl = http.value(forHTTPHeaderField: "Content-Length").flatMap({ Int64($0) }) {
                    totalBytes = cl
                }
                fm.createFile(atPath: incompleteURL.path, contents: nil)
                let fh = try FileHandle(forWritingTo: incompleteURL)
                try fh.truncate(atOffset: 0)
                fileHandle = fh
            } else {
                // 206 Partial Content: append from initialOffset.
                if totalBytes == nil,
                   let cr = http.value(forHTTPHeaderField: "Content-Range"),
                   let slash = cr.lastIndex(of: "/") {
                    let totalStr = String(cr[cr.index(after: slash)...])
                    totalBytes = Int64(totalStr)
                }
                if !fm.fileExists(atPath: incompleteURL.path) {
                    fm.createFile(atPath: incompleteURL.path, contents: nil)
                }
                let fh = try FileHandle(forWritingTo: incompleteURL)
                try fh.seekToEnd()
                fileHandle = fh
            }
            completionHandler(.allow)
        } catch {
            terminalError = WeightsDownloadError.networkError("Cannot open '\(incompleteURL.lastPathComponent)': \(error.localizedDescription)")
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard let fh = fileHandle else { return }
        do {
            try fh.write(contentsOf: data)
            bytesDownloaded += Int64(data.count)
            sessionBytes += Int64(data.count)
            let elapsed = max(0.001, CFAbsoluteTimeGetCurrent() - startTime)
            let speed = Double(sessionBytes) / elapsed
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: relativePath,
                fileIndex: fileIndex,
                fileCount: fileCount,
                bytesDownloaded: bytesDownloaded,
                totalBytes: totalBytes,
                bytesPerSecond: speed
            ))
        } catch {
            terminalError = WeightsDownloadError.networkError("Write failed: \(error.localizedDescription)")
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? fileHandle?.close()
        fileHandle = nil

        let cb = completion
        completion = nil

        if retryFromZero {
            cb?(.success(.retryFromZero))
            return
        }
        if let terminalError {
            cb?(.failure(terminalError))
            return
        }
        if let error {
            if let urlErr = error as? URLError, urlErr.code == .cancelled {
                cb?(.failure(WeightsDownloadError.cancelled))
            } else {
                cb?(.failure(error))
            }
            return
        }
        cb?(.success(.finished))
    }
}
