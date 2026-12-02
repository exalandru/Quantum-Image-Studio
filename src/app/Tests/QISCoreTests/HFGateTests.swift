import Foundation
import XCTest
@testable import QISCore
@testable import QISUI

// MARK: - URLProtocol stand-in for huggingface.co (the access probe is HTTPS, so it cannot use the loopback fixture server)

final class StubHF: URLProtocol, @unchecked Sendable {
    struct Seen: Equatable { var method: String; var url: String; var authorization: String? }
    struct Reply { var status: Int; var headers: [String: String] = [:] }

    nonisolated(unsafe) static var handler: (URLRequest) -> Reply = { _ in Reply(status: 200) }
    nonisolated(unsafe) private static var _seen: [Seen] = []
    private static let lock = NSLock()
    static var seen: [Seen] { lock.withLock { _seen } }

    static func reset(_ h: @escaping (URLRequest) -> Reply) {
        lock.withLock { _seen = [] }
        handler = h
    }

    static var configuration: URLSessionConfiguration {
        let c = URLSessionConfiguration.ephemeral
        c.protocolClasses = [StubHF.self]
        return c
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let req = request
        Self.lock.withLock {
            Self._seen.append(Seen(method: req.httpMethod ?? "GET", url: req.url!.absoluteString,
                                   authorization: req.value(forHTTPHeaderField: "Authorization")))
        }
        let reply = Self.handler(req)
        if let loc = reply.headers["Location"], (300..<400).contains(reply.status) {
            var next = URLRequest(url: URL(string: loc)!)
            next.httpMethod = req.httpMethod
            next.allHTTPHeaderFields = req.allHTTPHeaderFields
            let resp = HTTPURLResponse(url: req.url!, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: reply.headers)!
            client?.urlProtocol(self, wasRedirectedTo: next, redirectResponse: resp)
            return
        }
        let resp = HTTPURLResponse(url: req.url!, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: reply.headers)!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }
}

final class HFGateTests: XCTestCase {
    static let secret = "hf_SECRETsecretSECRETsecret"

    private func gate(_ id: String = "krea/Krea-2-Turbo") -> Gate {
        Gate(repoID: id, revision: String(repeating: "a", count: 40), probeFile: "transformer/x.safetensors")
    }

    // MARK: Catalogue

    func testExactlyTheGatedModelsCarryGatesAndProbeFilesAreDownloadedWeights() throws {
        let gated = Catalogue.models.filter { $0.status == .available && !$0.gates.isEmpty }
        XCTAssertEqual(Set(gated.map(\.id)), ["krea-2-turbo", "flux-3-image-klein", "ideogram-4", "fibo-2"])
        for m in Catalogue.models where m.status == .available && !gated.contains(where: { $0.id == m.id }) {
            XCTAssertTrue(m.gates.isEmpty, "\(m.id) is not gated")
        }
        for m in gated {
            let repos = [m.hfRepoID] + (m.companionRepoID.map { [$0] } ?? [])
            XCTAssertEqual(m.gates.map(\.repoID), repos.compactMap { $0 }, m.id)
            for g in m.gates {
                let isMain = g.repoID == m.hfRepoID
                XCTAssertEqual(g.revision, isMain ? m.snapshotRevision : m.companionRevision, "\(g.repoID) pinned revision")
                XCTAssertTrue((isMain ? m.requiredFiles : m.companionFiles).contains(g.probeFile), "\(g.repoID) probe \(g.probeFile)")
                XCTAssertTrue(g.probeFile.hasSuffix(".safetensors"), "a weight file, not the README")
                XCTAssertEqual(g.modelPage.absoluteString, "https://huggingface.co/\(g.repoID)")
            }
        }
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        XCTAssertEqual(fibo.gates.map(\.repoID), ["briaai/Fibo-2.0-dev", "briaai/Fibo-2.0-edit-turbo"])
    }

    // MARK: HFAccess

    func testClassifyMapsStatusToState() {
        XCTAssertEqual(HFAccess.classify(status: 200, host: "huggingface.co"), .ok)
        XCTAssertEqual(HFAccess.classify(status: 401, host: "huggingface.co"), .tokenInvalid)
        XCTAssertEqual(HFAccess.classify(status: 403, host: "huggingface.co"), .licenceNotAccepted)
        XCTAssertEqual(HFAccess.classify(status: 403, host: "cdn-lfs.hf.co"), .unexpected(status: 403, host: "cdn-lfs.hf.co"))
        XCTAssertEqual(HFAccess.classify(status: 404, host: "huggingface.co"), .unexpected(status: 404, host: "huggingface.co"))
    }

    func testCheckProbesTheWeightFileOfThePinnedRevisionAndMapsAnswers() async {
        let g = gate()
        for (status, expected) in [(200, AccessState.ok), (401, .tokenInvalid), (403, .licenceNotAccepted)] {
            StubHF.reset { _ in .init(status: status) }
            let state = await HFAccess.check(gate: g, token: Self.secret, sessionConfiguration: StubHF.configuration)
            XCTAssertEqual(state, expected, "HTTP \(status)")
            XCTAssertEqual(StubHF.seen.map(\.method), ["HEAD"])
            XCTAssertEqual(StubHF.seen.first?.url, "https://huggingface.co/krea/Krea-2-Turbo/resolve/\(g.revision)/transformer/x.safetensors")
        }
        StubHF.reset { _ in .init(status: 200) }
        let none = await HFAccess.check(gate: g, token: nil, sessionConfiguration: StubHF.configuration)
        XCTAssertEqual(none, .noToken)
        XCTAssertTrue(StubHF.seen.isEmpty, "no token, no request")
    }

    func testAuthorizationOnlyOnHuggingFaceAndDroppedOnCrossHostRedirect() async {
        StubHF.reset { req in
            if req.url?.host == "huggingface.co" {
                return .init(status: 302, headers: ["Location": "https://cdn-lfs.hf.co/signed/blob"])
            }
            return .init(status: 200)
        }
        let r = await HFAccess.checkDetailed(gate: gate(), token: Self.secret, sessionConfiguration: StubHF.configuration)
        XCTAssertEqual(r.state, .ok)
        let seen = StubHF.seen
        XCTAssertEqual(seen.count, 2)
        XCTAssertEqual(seen[0].authorization, "Bearer \(Self.secret)")
        XCTAssertEqual(seen[1].url, "https://cdn-lfs.hf.co/signed/blob")
        XCTAssertNil(seen[1].authorization, "the token must not leave huggingface.co")

        XCTAssertNotNil(HFHosts.authorization(token: "t", for: URL(string: "https://huggingface.co/x")))
        XCTAssertNotNil(HFHosts.authorization(token: "t", for: URL(string: "https://cdn.huggingface.co/x")))
        XCTAssertNil(HFHosts.authorization(token: "t", for: URL(string: "https://cdn-lfs.hf.co/x")))
        XCTAssertNil(HFHosts.authorization(token: "t", for: URL(string: "http://huggingface.co/x")), "https only")
        XCTAssertNil(HFHosts.authorization(token: "t", for: URL(string: "https://evilhuggingface.co/x")))
    }

    func testCheckAllStopsAtTheFirstGateThatIsNotOk() async {
        let a = gate("briaai/Fibo-2.0-dev"), b = gate("briaai/Fibo-2.0-edit-turbo")
        StubHF.reset { req in .init(status: req.url!.path.contains("edit-turbo") ? 403 : 200) }
        let r = await HFAccess.checkAll(gates: [a, b], token: Self.secret, sessionConfiguration: StubHF.configuration)
        XCTAssertEqual(r.state, .licenceNotAccepted)
        XCTAssertEqual(r.gate?.repoID, "briaai/Fibo-2.0-edit-turbo")
        XCTAssertEqual(StubHF.seen.count, 2)

        StubHF.reset { _ in .init(status: 403) }
        let first = await HFAccess.checkAll(gates: [a, b], token: Self.secret, sessionConfiguration: StubHF.configuration)
        XCTAssertEqual(first.gate?.repoID, "briaai/Fibo-2.0-dev")
        XCTAssertEqual(StubHF.seen.count, 1, "the second repository is not probed once the first blocks")
    }

    // MARK: Token store and precedence

    func testTokenPrecedenceStoreBeatsEnvBeatsFile() throws {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("qis-tok-\(UUID().uuidString)")
        let hf = home.appendingPathComponent("hf")
        try FileManager.default.createDirectory(at: hf, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: home) }
        try "file-token\n".write(to: hf.appendingPathComponent("token"), atomically: true, encoding: .utf8)
        let store = MemoryTokenStore()
        let env = ["HF_TOKEN": "env-token", "HF_HOME": hf.path]

        let d = WeightsDownloader(environment: env, homeDirectory: home, tokenStore: store)
        XCTAssertEqual(d.resolveToken(), "env-token", "empty store: env first")
        store.token = "keychain-token"
        XCTAssertEqual(d.resolveToken(), "keychain-token", "store beats env")
        store.token = "  "
        XCTAssertEqual(d.resolveToken(), "env-token", "a blank store entry counts as none")
        store.clear()
        XCTAssertEqual(WeightsDownloader(environment: ["HF_HOME": hf.path], homeDirectory: home, tokenStore: store).resolveToken(), "file-token")
        XCTAssertNil(WeightsDownloader(environment: [:], homeDirectory: home, tokenStore: nil).resolveToken())
    }

    func testGatedErrorPointsToSettings() {
        let e = WeightsDownloadError.gatedRepository(repoID: "krea/Krea-2-Turbo", licenceURL: URL(string: "https://huggingface.co/krea/Krea-2-Turbo")!, statusCode: 403)
        let text = e.errorDescription ?? ""
        XCTAssertTrue(text.contains("Settings"), text)
        XCTAssertFalse(text.contains("HF_TOKEN"), text)
    }

    // MARK: AppModel

    @MainActor
    private func makeApp(token: String? = nil, server: LocalHTTPFixtureServer) throws -> (AppModel, MemoryTokenStore, URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-gate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let paths = Paths(root: root)
        try paths.ensureDirectories()
        let store = MemoryTokenStore(token: token)
        let downloader = WeightsDownloader(baseURL: server.baseURL, environment: [:], homeDirectory: root, tokenStore: store)
        let app = AppModel(paths: paths, tokens: store, downloader: downloader)
        app.accessSessionConfiguration = StubHF.configuration
        return (app, store, root)
    }

    @MainActor
    func testInstallOfGatedModelWithoutTokenIsBlockedAndDownloadsNothing() async throws {
        let server = LocalHTTPFixtureServer()
        try server.start()
        defer { server.stop() }
        let (app, store, root) = try makeApp(server: server)
        defer { try? FileManager.default.removeItem(at: root) }
        StubHF.reset { _ in .init(status: 200) }

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        app.openInstallSheet(for: krea)
        XCTAssertEqual(app.accessState, .unchecked)
        app.startInstall(model: krea, bits: 8)
        await app.waitForInstall()

        XCTAssertEqual(app.accessState, .noToken)
        XCTAssertTrue(app.tokenOutlined)
        XCTAssertNil(app.installProgress)
        XCTAssertTrue(StubHF.seen.isEmpty, "no token: not even a probe")
        XCTAssertTrue(server.receivedRequests.isEmpty, "nothing downloaded: \(server.receivedRequests)")
        XCTAssertNil(store.token)

        app.closeInstallSheet()
        XCTAssertEqual(app.accessState, .unchecked)
        XCTAssertFalse(app.tokenOutlined)
    }

    @MainActor
    func testInstallWithTypedTokenButLicenceRefusedIsBlockedAndDownloadsNothing() async throws {
        let server = LocalHTTPFixtureServer()
        try server.start()
        defer { server.stop() }
        let (app, store, root) = try makeApp(server: server)
        defer { try? FileManager.default.removeItem(at: root) }
        StubHF.reset { req in .init(status: req.url!.path.contains("edit-turbo") ? 403 : 200) }

        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        app.openInstallSheet(for: fibo)
        app.tokenField = "  \(Self.secret)  "
        app.startInstall(model: fibo, bits: 8)
        await app.waitForInstall()

        XCTAssertEqual(store.token, Self.secret, "the typed token is saved (trimmed)")
        XCTAssertTrue(app.tokenIsSet)
        XCTAssertEqual(app.tokenField, "")
        XCTAssertEqual(app.accessState, .licenceNotAccepted)
        XCTAssertEqual(app.accessGate?.repoID, "briaai/Fibo-2.0-edit-turbo", "names the repository whose licence is missing")
        XCTAssertNil(app.installProgress)
        XCTAssertEqual(StubHF.seen.count, 2)
        XCTAssertTrue(StubHF.seen.allSatisfy { $0.method == "HEAD" && $0.authorization == "Bearer \(Self.secret)" })
        XCTAssertTrue(server.receivedRequests.isEmpty, "nothing downloaded: \(server.receivedRequests)")
    }

    @MainActor
    func testCheckAccessOkPathAndSettingsTokenState() async throws {
        let server = LocalHTTPFixtureServer()
        try server.start()
        defer { server.stop() }
        let (app, store, root) = try makeApp(token: Self.secret, server: server)
        defer { try? FileManager.default.removeItem(at: root) }
        StubHF.reset { _ in .init(status: 200) }

        app.refreshTokenState()
        XCTAssertTrue(app.tokenIsSet)
        XCTAssertEqual(app.tokenAccess, .unchecked)

        let ideogram = try XCTUnwrap(Catalogue.model(id: "ideogram-4"))
        app.openInstallSheet(for: ideogram)
        await app.checkAccess()
        XCTAssertEqual(app.accessState, .ok)
        XCTAssertEqual(app.tokenAccess, .ok)
        XCTAssertTrue(server.receivedRequests.isEmpty, "a check downloads nothing")

        // Settings: changing the token resets the verdict; an empty save clears the Keychain entry.
        app.saveToken("hf_new")
        XCTAssertEqual(store.token, "hf_new")
        XCTAssertEqual(app.tokenAccess, .unchecked)
        app.saveToken("   ")
        XCTAssertNil(store.token)
        XCTAssertFalse(app.tokenIsSet)
    }
}
