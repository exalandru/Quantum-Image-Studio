import Foundation
import Security

/// Where the user's Hugging Face access token lives. The downloader and the UI share one store, so a token saved in Settings or
/// in the install sheet is the one every download uses.
public protocol TokenStore: AnyObject, Sendable {
    func read() -> String?
    func write(_ token: String) -> Bool
    func clear()
}

/// The login Keychain, generic password `com.exalandru.qis.hf` / `huggingface-token`. Tests pass their own service name.
public final class KeychainTokenStore: TokenStore {
    public static let defaultService = "com.exalandru.qis.hf"
    private let service: String
    private let account = "huggingface-token"
    public init(service: String = KeychainTokenStore.defaultService) { self.service = service }

    private var base: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service, kSecAttrAccount as String: account]
    }
    public func read() -> String? {
        var q = base
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }
    public func write(_ token: String) -> Bool {
        clear()
        var q = base
        q[kSecValueData as String] = Data(token.utf8)
        return SecItemAdd(q as CFDictionary, nil) == errSecSuccess
    }
    public func clear() { SecItemDelete(base as CFDictionary) }
}

/// In-memory store for tests and the QISVerify renders: never touches the Keychain.
public final class MemoryTokenStore: TokenStore, @unchecked Sendable {
    private let lock = NSLock()
    private var _token: String?
    public var token: String? {
        get { lock.withLock { _token } }
        set { lock.withLock { _token = newValue } }
    }
    public init(token: String? = nil) { _token = token }
    public func read() -> String? { token }
    public func write(_ t: String) -> Bool { token = t; return true }
    public func clear() { token = nil }
}
