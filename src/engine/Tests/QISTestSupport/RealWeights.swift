import Foundation
import XCTest

// Test support shared by the engine test targets: where the real-weight data lives, and what a missing piece does.
//
// DATA LAYOUT (one root, `$QUANTUM_DEV_DATA/QIS`; every default has one variable; with QUANTUM_DEV_DATA unset the tests skip):
//   goldens    `$QIS_GOLDENS`  (default $QUANTUM_DEV_DATA/QIS/goldens) one folder per family: <root>/<family>/...
//   originals  `$QIS_WEIGHTS`  (default $QUANTUM_DEV_DATA/QIS/weights) upstream checkpoints, one folder per family
//              (a family's own variable, e.g. QIS_KREA2_SNAPSHOT, replaces `<root>/<family>`)
//   references `$QIS_REF`      (default $QUANTUM_DEV_DATA/QIS/ref) upstream code clones (capture tools only)
//   converted models of the families the catalogue publishes come from the shared model store (`QISDevStore`);
//   a family that is not published (Ideogram 4.6) has a local-folder variable (QIS_IDEOGRAM46_CONVERTED).
//
// SKIPS THAT CANNOT LIE: a test that needs real data asks `RealWeights` for it. A missing piece throws a skip whose
// message names the family, the path and the variable that sets it; with `QIS_REQUIRE_WEIGHTS=1` (every family) or
// `QIS_REQUIRE_WEIGHTS=ltx25,krea2` (a list of families) the same condition throws a failure instead.

/// The failure a missing prerequisite becomes in strict mode (`QIS_REQUIRE_WEIGHTS`).
public struct RealWeightsMissing: Error, CustomStringConvertible, LocalizedError {
    public let message: String
    public var description: String { message }
    public var errorDescription: String? { message }
}

public enum RealWeights {
    /// Families whose missing prerequisites fail: all of them for `1`/`all`/`true`, none for unset/`0`, else the comma list.
    static func strictFamilies(_ value: String?) -> Set<String>? {
        guard let raw = value?.trimmingCharacters(in: .whitespaces).lowercased(), !raw.isEmpty, raw != "0", raw != "false" else {
            return []
        }
        if raw == "1" || raw == "all" || raw == "true" { return nil }   // nil = every family
        return Set(raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
    }

    public static func isStrict(_ family: String, environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        guard let list = strictFamilies(environment["QIS_REQUIRE_WEIGHTS"]) else { return true }
        return list.contains(family.lowercased())
    }

    /// The message of a missing prerequisite: `<family>: <what> missing at <path>; set <variable> (...)`.
    public static func message(family: String, what: String, path: String, variable: String, strict: Bool = false) -> String {
        "\(family): \(what) missing at \(path); set \(variable) to where it is"
            + (strict ? "" : " (QIS_REQUIRE_WEIGHTS=1 makes this a failure)")
    }

    /// Throws a skip, or in strict mode a failure, for a missing prerequisite.
    public static func missing(family: String, what: String, path: String, variable: String) throws -> Never {
        let strict = isStrict(family)
        let text = message(family: family, what: what, path: path, variable: variable, strict: strict)
        if strict { throw RealWeightsMissing(message: text) }
        throw XCTSkip(text)
    }

    /// `url` when it exists (a file, or a directory), else `missing(...)`.
    @discardableResult
    public static func require(_ family: String, _ what: String, _ url: URL, variable: String) throws -> URL {
        if !FileManager.default.fileExists(atPath: url.path) {
            try missing(family: family, what: what, path: url.path, variable: variable)
        }
        return url
    }

    // MARK: layout

    private static func env(_ name: String) -> String? {
        guard let v = ProcessInfo.processInfo.environment[name], !v.isEmpty else { return nil }
        return v
    }

    /// `<QUANTUM_DEV_DATA>/<subpath>`: the root of the developer data (goldens, upstream checkpoints, converted models, bench
    /// outputs). With the variable unset the result is a relative path that does not exist, so the tests that need it skip.
    public static func devData(_ subpath: String) -> String {
        (env("QUANTUM_DEV_DATA") ?? "QUANTUM_DEV_DATA-unset") + "/" + subpath
    }

    /// `$QIS_GOLDENS`, else `<QUANTUM_DEV_DATA>/QIS/goldens` (the engine's `Goldens.directory` reads the same variables).
    public static var goldensRoot: URL {
        URL(fileURLWithPath: env("QIS_GOLDENS") ?? devData("QIS/goldens"), isDirectory: true)
    }

    /// `$QIS_WEIGHTS`, else `<QUANTUM_DEV_DATA>/QIS/weights`.
    static var weightsRoot: URL {
        URL(fileURLWithPath: env("QIS_WEIGHTS") ?? devData("QIS/weights"), isDirectory: true)
    }

    /// The folder of a family's upstream checkpoint: `$<variable>`, else `<QIS_WEIGHTS>/<subpath>`.
    public static func originals(variable: String, subpath: String) -> URL {
        URL(fileURLWithPath: env(variable) ?? weightsRoot.appendingPathComponent(subpath).path, isDirectory: true)
    }

    /// A golden file of a family (`<QIS_GOLDENS>/<relativePath>`, the path starting with the family folder), or `missing`.
    public static func golden(_ family: String, _ relativePath: String) throws -> URL {
        try require(family, "golden", goldensRoot.appendingPathComponent(relativePath), variable: "QIS_GOLDENS")
    }
}

/// Read-only access to the development model store (QuantumKit's store layout; normative spec:
/// QuantumPortal/docs/specs/model-store-format.md). The root is `$QP_STORE_ROOT`, else
/// `~/Library/Application Support/com.exalandru.common` (the rule of `StoreLocation.resolve()` in QuantumKit, which the
/// app uses; this package has no QuantumKit dependency, so the rule is mirrored here). The blobs live under the folder
/// `store.json` records as `blobRootBookmark` (set by the Portal's Move Store), else under the root.
///
/// A model is installed when `installs.json` lists (modelId, variant, release) and its manifest
/// `manifests/<modelId>/<variant>/<release>.json` is on disk; the manifest names every file by logical path and sha256, and
/// the blob of sha256 `s` is `blobs/sha256/<s[0..2]>/<s>`. A file whose blob is missing is reported as not there.
public enum QISDevStore {
    static var root: URL {
        if let r = ProcessInfo.processInfo.environment["QP_STORE_ROOT"], !r.isEmpty {
            return URL(fileURLWithPath: r, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/com.exalandru.common", isDirectory: true)
    }

    static var blobRoot: URL {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("store.json")),
              let info = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let b64 = info["blobRootBookmark"] as? String, let bookmark = Data(base64Encoded: b64) else { return root }
        var stale = false
        return (try? URL(resolvingBookmarkData: bookmark, options: [.withoutUI, .withoutMounting], relativeTo: nil,
                         bookmarkDataIsStale: &stale)) ?? root
    }

    private struct Installed: Decodable { let modelId: String; let variant: String; let release: Int }
    private struct Installs: Decodable { let installed: [Installed] }

    private static func manifest(modelId: String, variant: String, release: Int) -> URL {
        root.appendingPathComponent("manifests").appendingPathComponent(modelId)
            .appendingPathComponent(variant).appendingPathComponent("\(release).json")
    }

    /// The highest installed release of (modelId, variant) whose manifest exists, or nil.
    static func installedRelease(modelId: String, variant: String) -> Int? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("installs.json")),
              let j = try? JSONDecoder().decode(Installs.self, from: data) else { return nil }
        return j.installed
            .filter { $0.modelId == modelId && $0.variant == variant }
            .map(\.release)
            .filter { FileManager.default.fileExists(atPath: manifest(modelId: modelId, variant: variant, release: $0).path) }
            .max()
    }

    /// Every logical path of the installed (modelId, variant) whose blob is on disk: the component files and the top-level
    /// files. Empty when the model is not installed.
    public static func files(modelId: String, variant: String) -> [String: URL] {
        guard let release = installedRelease(modelId: modelId, variant: variant),
              let data = try? Data(contentsOf: manifest(modelId: modelId, variant: variant, release: release)),
              let m = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return [:] }
        var out: [String: URL] = [:]
        func add(_ path: Any?, _ sha: Any?) {
            guard let p = path as? String, let s = sha as? String, !s.isEmpty else { return }
            let blob = blobRoot.appendingPathComponent("blobs/sha256").appendingPathComponent(String(s.prefix(2)))
                .appendingPathComponent(s)
            if FileManager.default.fileExists(atPath: blob.path) { out[p] = blob }
        }
        if let components = m["components"] as? [String: Any] {
            for (_, component) in components {
                guard let files = (component as? [String: Any])?["files"] as? [[String: Any]] else { continue }
                for f in files { add(f["path"], f["sha256"]) }
            }
        }
        if let files = m["files"] as? [String: Any] {
            for (path, entry) in files { add(path, (entry as? [String: Any])?["sha256"]) }
        }
        return out
    }

    /// The files of an installed store model (`modelId` at `variant`, e.g. `krea-2-turbo` at `q8`), or a skip / strict
    /// failure naming the family, the store root and `QP_STORE_ROOT`.
    public static func requireModel(family: String, modelId: String, variant: String) throws -> [String: URL] {
        let f = files(modelId: modelId, variant: variant)
        if f.isEmpty {
            try RealWeights.missing(family: family, what: "store model \(modelId) \(variant) (not installed)",
                                    path: root.path, variable: "QP_STORE_ROOT")
        }
        return f
    }
}
