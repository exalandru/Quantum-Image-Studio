import Foundation

/// Which hosts may receive the Hugging Face token. Only `huggingface.co` and its subdomains: the signed CDN URLs the hub redirects
/// to (`cdn-lfs*.hf.co`, `cas-bridge.xethub.hf.co`, …) carry their own authorisation and are fetched WITHOUT the header.
public enum HFHosts {
    public static func mayReceiveToken(_ url: URL?) -> Bool {
        guard let url, url.scheme == "https", let host = url.host?.lowercased() else { return false }
        return host == "huggingface.co" || host.hasSuffix(".huggingface.co")
    }

    /// The `Authorization` header for a request to `url`, or `nil` when there is no token or the host may not get it.
    public static func authorization(token: String?, for url: URL?) -> String? {
        guard let token, !token.isEmpty, mayReceiveToken(url) else { return nil }
        return "Bearer \(token)"
    }

    /// The request a redirect continues with: the token is dropped when the new host may not get it.
    public static func redirected(_ request: URLRequest) -> URLRequest {
        var r = request
        if !mayReceiveToken(r.url) { r.setValue(nil, forHTTPHeaderField: "Authorization") }
        return r
    }
}

/// Session delegate whose only job is to keep the token off other hosts across redirects.
final class RedirectGuard: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var _hops: [AccessResult.Hop] = []
    /// What each request of the chain looked like on the wire: host, status, and whether it carried `Authorization`.
    var hops: [AccessResult.Hop] { lock.withLock { _hops } }

    func urlSession(_ session: URLSession, task: URLSessionTask, didFinishCollecting metrics: URLSessionTaskMetrics) {
        let h = metrics.transactionMetrics.map {
            AccessResult.Hop(host: $0.request.url?.host ?? "", status: ($0.response as? HTTPURLResponse)?.statusCode,
                             authorization: $0.request.value(forHTTPHeaderField: "Authorization") != nil)
        }
        lock.withLock { _hops = h }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(HFHosts.redirected(request))
    }
}

/// What "Check access" found out.
public enum AccessState: Equatable, Sendable {
    case unchecked
    case checking
    /// A weight file of the pinned revision resolves with this token.
    case ok
    /// There is no token to try.
    case noToken
    /// HTTP 401: Hugging Face does not know the token.
    case tokenInvalid
    /// HTTP 403: the token is valid, the licence is not accepted on the model page (yet).
    case licenceNotAccepted
    /// The request did not reach Hugging Face (offline, timeout, TLS…): the system's words.
    case network(String)
    /// Any other answer (404, 5xx…) and the host that gave it.
    case unexpected(status: Int, host: String)
}

/// The state plus what produced it: the HTTP status and the host that answered (the final one, after redirects).
public struct AccessResult: Equatable, Sendable {
    public var state: AccessState
    public var status: Int?
    public var host: String?
    /// The requests that made up the answer, in order (a redirect adds one).
    public var hops: [Hop] = []
    public struct Hop: Equatable, Sendable { public var host: String; public var status: Int?; public var authorization: Bool }
}

public enum HFAccess {
    /// Resolves a WEIGHT file of the gate's pinned revision (`HEAD <base>/<repo>/resolve/<revision>/<file>`, redirects followed,
    /// the token sent only to Hugging Face's own hosts) and says what the answer means. The README is no probe: it answers 200
    /// before the licence is accepted. Nothing is downloaded (HEAD) and the token is never logged.
    public static func check(gate: Gate, token: String?, baseURL: URL = URL(string: "https://huggingface.co")!,
                             sessionConfiguration: URLSessionConfiguration = .ephemeral) async -> AccessState {
        await checkDetailed(gate: gate, token: token, baseURL: baseURL, sessionConfiguration: sessionConfiguration).state
    }

    /// `check` with the HTTP status and the answering host (for the end-to-end run's report).
    public static func checkDetailed(gate: Gate, token: String?, baseURL: URL = URL(string: "https://huggingface.co")!,
                                     sessionConfiguration: URLSessionConfiguration = .ephemeral) async -> AccessResult {
        guard let token, !token.isEmpty else { return AccessResult(state: .noToken, status: nil, host: nil) }
        var url = baseURL
        for c in gate.repoID.split(separator: "/") { url.appendPathComponent(String(c)) }
        url.appendPathComponent("resolve")
        url.appendPathComponent(gate.revision)
        for c in gate.probeFile.split(separator: "/") { url.appendPathComponent(String(c)) }
        var req = URLRequest(url: url)
        req.httpMethod = "HEAD"
        req.timeoutInterval = 30
        if let auth = HFHosts.authorization(token: token, for: url) { req.setValue(auth, forHTTPHeaderField: "Authorization") }
        let guardian = RedirectGuard()
        let session = URLSession(configuration: sessionConfiguration, delegate: guardian, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        do {
            let (_, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse else { return AccessResult(state: .network("no HTTP response"), status: nil, host: nil) }
            let host = http.url?.host ?? url.host ?? ""
            return AccessResult(state: classify(status: http.statusCode, host: host), status: http.statusCode, host: host, hops: guardian.hops)
        } catch {
            return AccessResult(state: .network((error as? URLError)?.localizedDescription ?? error.localizedDescription), status: nil, host: nil)
        }
    }

    /// 200 → ok; 401 → token invalid; 403 → licence not accepted. An answer from a host that is not Hugging Face's own (the CDN
    /// behind the redirect) says nothing about the licence: it is reported as such.
    static func classify(status: Int, host: String) -> AccessState {
        let own = host == "huggingface.co" || host.hasSuffix(".huggingface.co")
        switch status {
        case 200..<300: return .ok
        case 401 where own: return .tokenInvalid
        case 403 where own: return .licenceNotAccepted
        default: return .unexpected(status: status, host: host)
        }
    }

    /// Probes every gate in order and stops at the first one that is not `.ok`; that gate is returned with its state, so the UI can
    /// say WHICH repository's licence is missing. An empty list is `.ok`.
    public static func checkAll(gates: [Gate], token: String?, baseURL: URL = URL(string: "https://huggingface.co")!,
                                sessionConfiguration: URLSessionConfiguration = .ephemeral) async -> (state: AccessState, gate: Gate?) {
        for gate in gates {
            let state = await check(gate: gate, token: token, baseURL: baseURL, sessionConfiguration: sessionConfiguration)
            if state != .ok { return (state, gate) }
        }
        return (.ok, nil)
    }
}
