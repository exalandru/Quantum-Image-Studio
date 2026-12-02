import CryptoKit
import Darwin
import Foundation
import XCTest
@testable import QISCore

// MARK: - Minimal Local HTTP Fixture Server (POSIX sockets, loopback only)

final class LocalHTTPFixtureServer: @unchecked Sendable {
    struct FixtureFile {
        var data: Data
        var etag: String
        var isLFS: Bool
        var redirectToCDN: Bool = false
        var chunkDelayMs: Int = 0
    }

    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var running = false
    private(set) var port: UInt16 = 0

    var files: [String: FixtureFile] = [:]
    var gatedPrefixes: Set<String> = []
    var requiredToken: String?
    var repoCommit: String = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
    var receivedRangeHeaders: [String] = []
    var receivedAuthHeaders: [String] = []
    /// `METHOD path` of every request the server saw (for "nothing was downloaded" assertions).
    var receivedRequests: [String] = []

    var baseURL: URL {
        URL(string: "http://127.0.0.1:\(port)")!
    }

    func start() throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }

        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRC = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRC == 0, listen(fd, 16) == 0 else {
            let err = errno
            close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        var bound = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &len)
            }
        }
        self.port = UInt16(bigEndian: bound.sin_port)
        self.listenFD = fd
        self.running = true

        Thread.detachNewThread { [weak self] in
            self?.acceptLoop()
        }
    }

    func stop() {
        lock.lock()
        running = false
        let fd = listenFD
        listenFD = -1
        lock.unlock()
        if fd >= 0 {
            Darwin.shutdown(fd, SHUT_RDWR)
            Darwin.close(fd)
        }
    }

    deinit {
        stop()
    }

    private func acceptLoop() {
        while true {
            lock.lock()
            let active = running
            let fd = listenFD
            lock.unlock()
            guard active, fd >= 0 else { break }

            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let clientFD = withUnsafeMutablePointer(to: &clientAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    accept(fd, $0, &clientLen)
                }
            }
            if clientFD < 0 { continue }

            Thread.detachNewThread { [weak self] in
                self?.handleClient(clientFD)
            }
        }
    }

    private func handleClient(_ fd: Int32) {
        defer { Darwin.close(fd) }
        var nosigpipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, socklen_t(MemoryLayout<Int32>.size))

        var buf = [UInt8](repeating: 0, count: 16384)
        var raw = Data()
        while raw.count < 65536 {
            let n = recv(fd, &buf, buf.count, 0)
            if n <= 0 { break }
            raw.append(buf, count: n)
            if raw.range(of: Data("\r\n\r\n".utf8)) != nil { break }
        }
        guard let reqText = String(data: raw, encoding: .utf8) else { return }
        let lines = reqText.components(separatedBy: "\r\n")
        guard let firstLine = lines.first else { return }
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else { return }
        let method = String(parts[0])
        let path = String(parts[1])

        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[k] = v
            }
        }

        lock.lock()
        receivedRequests.append("\(method) \(path)")
        if let r = headers["range"] { receivedRangeHeaders.append(r) }
        if let a = headers["authorization"] { receivedAuthHeaders.append(a) }
        let gated = gatedPrefixes.contains { path.hasPrefix($0) }
        let reqToken = requiredToken
        let commit = repoCommit
        let fixture = files[path]
        lock.unlock()

        if gated {
            let expected = reqToken.map { "Bearer \($0)" }
            if expected == nil || headers["authorization"] != expected {
                sendResponse(fd, status: "403 Forbidden", headers: ["Content-Length": "0"], body: Data())
                return
            }
        }

        guard let file = fixture else {
            sendResponse(fd, status: "404 Not Found", headers: ["Content-Length": "0"], body: Data())
            return
        }

        if method == "HEAD" {
            if file.redirectToCDN {
                let cdnPath = "/cdn" + path
                sendResponse(fd, status: "302 Found", headers: [
                    "Location": cdnPath,
                    "X-Linked-Etag": "\"\(file.etag)\"",
                    "X-Linked-Size": "\(file.data.count)",
                    "X-Repo-Commit": commit,
                    "Content-Length": "0",
                ], body: Data())
            } else {
                sendResponse(fd, status: "200 OK", headers: [
                    "ETag": "\"\(file.etag)\"",
                    "X-Repo-Commit": commit,
                    "Content-Length": "\(file.data.count)",
                ], body: Data())
            }
            return
        }

        // GET
        var slice = file.data
        var status = "200 OK"
        var respHeaders: [String: String] = [
            "ETag": "\"\(file.etag)\"",
            "Accept-Ranges": "bytes",
        ]

        if let rangeHeader = headers["range"], rangeHeader.hasPrefix("bytes=") {
            let spec = rangeHeader.dropFirst("bytes=".count)
            let bounds = spec.split(separator: "-", omittingEmptySubsequences: false)
            if let start = Int(bounds[0]), start >= 0 {
                if start >= file.data.count {
                    sendResponse(fd, status: "416 Range Not Satisfiable", headers: [
                        "Content-Range": "bytes */\(file.data.count)",
                        "Content-Length": "0",
                    ], body: Data())
                    return
                }
                slice = file.data.subdata(in: start..<file.data.count)
                status = "206 Partial Content"
                respHeaders["Content-Range"] = "bytes \(start)-\(file.data.count - 1)/\(file.data.count)"
            }
        }

        respHeaders["Content-Length"] = "\(slice.count)"
        sendResponse(fd, status: status, headers: respHeaders, body: slice, chunkDelayMs: file.chunkDelayMs)
    }

    private func sendResponse(_ fd: Int32, status: String, headers: [String: String], body: Data, chunkDelayMs: Int = 0) {
        var headerText = "HTTP/1.1 \(status)\r\nConnection: close\r\n"
        for (k, v) in headers {
            headerText += "\(k): \(v)\r\n"
        }
        headerText += "\r\n"
        let headerData = Data(headerText.utf8)
        _ = writeAll(fd, headerData)

        if chunkDelayMs > 0 && !body.isEmpty {
            let step = max(1, body.count / 10)
            var offset = 0
            while offset < body.count {
                let end = min(body.count, offset + step)
                let chunk = body.subdata(in: offset..<end)
                if !writeAll(fd, chunk) { break }
                offset = end
                usleep(useconds_t(chunkDelayMs * 1000))
            }
        } else if !body.isEmpty {
            _ = writeAll(fd, body)
        }
    }

    private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            var sent = 0
            while sent < data.count {
                let n = Darwin.send(fd, base.advanced(by: sent), data.count - sent, 0)
                if n <= 0 { return false }
                sent += n
            }
            return true
        }
    }
}

// MARK: - Tests

final class WeightsDownloaderTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-dl") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    func testDownloadMissingFilesWritesHFCacheLayoutAndResolvesRunnable() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let rev = try XCTUnwrap(krea.snapshotRevision)

        let server = LocalHTTPFixtureServer()
        server.repoCommit = rev

        for (idx, rel) in krea.requiredFiles.enumerated() {
            let payload = Data(repeating: UInt8((idx + 1) * 19), count: 1024 * (idx + 1))
            let isLFS = rel.hasSuffix(".safetensors")
            let etag = isLFS ? sha256(payload) : "gitsha1-\(idx)"
            let path = "/krea/Krea-2-Turbo/resolve/\(rev)/\(rel)"
            server.files[path] = .init(data: payload, etag: etag, isLFS: isLFS, redirectToCDN: isLFS)
            if isLFS {
                server.files["/cdn" + path] = .init(data: payload, etag: etag, isLFS: true)
            }
        }
        try server.start()
        defer { server.stop() }

        let settings = Settings(modelsDirectory: root.path)
        let downloader = WeightsDownloader(baseURL: server.baseURL, environment: [:], tokenStore: nil)

        let progressLock = NSLock()
        var progressEvents: [WeightsDownloadProgress] = []

        let resolved = try await downloader.downloadMissingFiles(for: krea, settings: settings) { prog in
            progressLock.lock()
            progressEvents.append(prog)
            progressLock.unlock()
        }

        XCTAssertTrue(resolved.isComplete)
        XCTAssertTrue(resolved.missingFiles.isEmpty)

        // Verify exact HF cache symlink layout: snapshots/<rev>/<rel> -> ../../blobs/<sha> (or ../../../blobs/<sha>)
        let snapDir = try XCTUnwrap(resolved.snapshotDirectory)
        let turboDest = try FileManager.default.destinationOfSymbolicLink(
            atPath: snapDir.appendingPathComponent("turbo.safetensors").path
        )
        XCTAssertTrue(turboDest.hasPrefix("../../blobs/"), "Got: \(turboDest)")

        let teDest = try FileManager.default.destinationOfSymbolicLink(
            atPath: snapDir.appendingPathComponent("text_encoder/model.safetensors").path
        )
        XCTAssertTrue(teDest.hasPrefix("../../../blobs/"), "Got: \(teDest)")

        // Verify refs/main written under .downloads/
        let refMain = settings.downloadsDirectoryURL.appendingPathComponent("hub/models--krea--Krea-2-Turbo/refs/main")
        XCTAssertEqual(try String(contentsOf: refMain, encoding: .utf8), rev)

        XCTAssertFalse(progressLock.withLock { progressEvents.isEmpty })
    }

    func testRangeResumeFromIncompleteAndCancelPreservesPartial() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let payload = Data((0..<65536).map { UInt8($0 & 0xFF) })
        let digest = sha256(payload)
        let rev = "abcdef1234567890"
        let path = "/org/repo/resolve/\(rev)/weights.safetensors"

        let server = LocalHTTPFixtureServer()
        server.repoCommit = rev
        server.files[path] = .init(data: payload, etag: digest, isLFS: true, chunkDelayMs: 30)
        try server.start()
        defer { server.stop() }

        let downloader = WeightsDownloader(baseURL: server.baseURL, environment: [:], tokenStore: nil)

        // Cancel after receiving first chunk
        let task = Task {
            try await downloader.downloadFiles(
                repoID: "org/repo",
                revision: rev,
                files: ["weights.safetensors"],
                into: root
            ) { prog in
                if prog.bytesDownloaded > 0 {
                    downloader.cancel()
                }
            }
        }

        do {
            try await task.value
            XCTFail("Expected cancellation")
        } catch let err as WeightsDownloadError {
            XCTAssertEqual(err, .cancelled)
        }

        // .incomplete exists with partial bytes
        let incompleteURL = root.appendingPathComponent("hub/models--org--repo/blobs/\(digest).incomplete")
        XCTAssertTrue(FileManager.default.fileExists(atPath: incompleteURL.path))
        let partialSize = (try FileManager.default.attributesOfItem(atPath: incompleteURL.path)[.size] as? NSNumber)?.intValue ?? 0
        XCTAssertGreaterThan(partialSize, 0)
        XCTAssertLessThan(partialSize, payload.count)

        // Speed up server and resume
        server.files[path]?.chunkDelayMs = 0
        try await downloader.downloadFiles(
            repoID: "org/repo",
            revision: rev,
            files: ["weights.safetensors"],
            into: root
        )

        // Verify Range header was sent and final blob matches full payload
        XCTAssertTrue(server.receivedRangeHeaders.contains("bytes=\(partialSize)-"))
        let finalBlob = root.appendingPathComponent("hub/models--org--repo/blobs/\(digest)")
        XCTAssertEqual(try Data(contentsOf: finalBlob), payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: incompleteURL.path))
    }

    func testSHA256MismatchRejectsCorruptedLFSBlob() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let payload = Data("corrupted-bytes".utf8)
        let wrongDigest = String(repeating: "a", count: 64)
        let rev = "111111"
        let path = "/org/bad/resolve/\(rev)/model.safetensors"

        let server = LocalHTTPFixtureServer()
        server.repoCommit = rev
        server.files[path] = .init(data: payload, etag: wrongDigest, isLFS: true)
        try server.start()
        defer { server.stop() }

        let downloader = WeightsDownloader(baseURL: server.baseURL, environment: [:], tokenStore: nil)
        do {
            try await downloader.downloadFiles(repoID: "org/bad", revision: rev, files: ["model.safetensors"], into: root)
            XCTFail("Expected checksumMismatch")
        } catch let err as WeightsDownloadError {
            guard case .checksumMismatch(let file, let expected, _) = err else {
                return XCTFail("Unexpected error: \(err)")
            }
            XCTAssertEqual(file, "model.safetensors")
            XCTAssertEqual(expected, wrongDigest)
        }
    }

    func testGatedRepoErrorNamesLicencePageAndTokenGrantsAccess() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let payload = Data("secret-weights".utf8)
        let digest = sha256(payload)
        let rev = "222222"
        let path = "/ideogram-ai/ideogram-4-fp8/resolve/\(rev)/model.safetensors"

        let server = LocalHTTPFixtureServer()
        server.repoCommit = rev
        server.gatedPrefixes = ["/ideogram-ai/ideogram-4-fp8/"]
        server.requiredToken = "hf_secret_test_token"
        server.files[path] = .init(data: payload, etag: digest, isLFS: true)
        try server.start()
        defer { server.stop() }

        // 1. Without token -> gatedRepository error naming licence page
        let noAuth = WeightsDownloader(baseURL: server.baseURL, environment: [:], homeDirectory: root, tokenStore: nil)
        do {
            try await noAuth.downloadFiles(
                repoID: "ideogram-ai/ideogram-4-fp8",
                revision: rev,
                files: ["model.safetensors"],
                into: root
            )
            XCTFail("Expected gatedRepository")
        } catch let err as WeightsDownloadError {
            guard case .gatedRepository(let repo, let url, let status) = err else {
                return XCTFail("Unexpected error: \(err)")
            }
            XCTAssertEqual(repo, "ideogram-ai/ideogram-4-fp8")
            XCTAssertEqual(status, 403)
            XCTAssertTrue(url.absoluteString.hasSuffix("/ideogram-ai/ideogram-4-fp8"))
            XCTAssertTrue(err.localizedDescription.contains("ideogram-ai/ideogram-4-fp8"))
        }

        // 2. Token from $HF_HOME/token grants access
        let hfHome = root.appendingPathComponent("hf-home", isDirectory: true)
        try FileManager.default.createDirectory(at: hfHome, withIntermediateDirectories: true)
        try "hf_secret_test_token\n".write(to: hfHome.appendingPathComponent("token"), atomically: true, encoding: .utf8)

        let withFileToken = WeightsDownloader(baseURL: server.baseURL, environment: ["HF_HOME": hfHome.path], homeDirectory: root, tokenStore: nil)
        XCTAssertEqual(withFileToken.resolveToken(), "hf_secret_test_token")
        try await withFileToken.downloadFiles(
            repoID: "ideogram-ai/ideogram-4-fp8",
            revision: rev,
            files: ["model.safetensors"],
            into: root
        )
        XCTAssertTrue(server.receivedAuthHeaders.contains("Bearer hf_secret_test_token"))
    }

    func testOneDownloadAtATimeRefusesConcurrentDownload() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let payload = Data(repeating: 0x55, count: 32768)
        let rev = "333333"
        let path = "/org/slow/resolve/\(rev)/big.bin"

        let server = LocalHTTPFixtureServer()
        server.repoCommit = rev
        server.files[path] = .init(data: payload, etag: sha256(payload), isLFS: true, chunkDelayMs: 40)
        try server.start()
        defer { server.stop() }

        let downloader = WeightsDownloader(baseURL: server.baseURL, environment: [:], tokenStore: nil)
        let started = expectation(description: "first download started")
        started.assertForOverFulfill = false

        let firstTask = Task {
            try await downloader.downloadFiles(
                repoID: "org/slow",
                revision: rev,
                files: ["big.bin"],
                into: root,
                modelID: "slow-model"
            ) { _ in
                started.fulfill()
            }
        }

        await fulfillment(of: [started], timeout: 5.0)

        do {
            try await downloader.downloadFiles(
                repoID: "org/slow",
                revision: rev,
                files: ["big.bin"],
                into: root,
                modelID: "second-model"
            )
            XCTFail("Expected alreadyDownloading")
        } catch let err as WeightsDownloadError {
            XCTAssertEqual(err, .alreadyDownloading(activeModelID: "slow-model"))
        }

        try await firstTask.value
    }

    func testOptInLiveHuggingFaceSmallPublicFile() async throws {
        guard ProcessInfo.processInfo.environment["QIS_LIVE_HF"] == "1" else {
            throw XCTSkip("Opt-in live HF test disabled (set QIS_LIVE_HF=1 to run)")
        }

        let root = try makeTempDir("qis-live-hf")
        defer { try? FileManager.default.removeItem(at: root) }

        let downloader = WeightsDownloader(tokenStore: nil)
        try await downloader.downloadFiles(
            repoID: "hf-internal-testing/tiny-random-gpt2",
            revision: "main",
            files: ["config.json"],
            into: root
        )

        let refMain = root.appendingPathComponent("hub/models--hf-internal-testing--tiny-random-gpt2/refs/main")
        let rev = try String(contentsOf: refMain, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let configURL = root.appendingPathComponent("hub/models--hf-internal-testing--tiny-random-gpt2/snapshots/\(rev)/config.json")
        let data = try Data(contentsOf: configURL.resolvingSymlinksInPath())
        XCTAssertGreaterThan(data.count, 10)
    }
}
