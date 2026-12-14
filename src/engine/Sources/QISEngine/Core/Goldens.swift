import Foundation
import MLX

public enum GoldensError: Error, CustomStringConvertible {
    case missing(URL)

    public var description: String {
        switch self {
        case .missing(let url):
            return "golden file missing: \(url.path)"
        }
    }
}

/// Developer data root (tests, `qis-bench`, capture tools only; no shipped code path reads it): `$QUANTUM_DEV_DATA/<subpath>`.
/// With the variable unset the result is a relative path that does not exist, so what needs it reports the file as missing.
public enum DevData {
    public static func path(_ subpath: String) -> String {
        let root = ProcessInfo.processInfo.environment["QUANTUM_DEV_DATA"].flatMap { $0.isEmpty ? nil : $0 } ?? "QUANTUM_DEV_DATA-unset"
        return root + "/" + subpath
    }
}

/// Locates and loads golden `.safetensors` files for parity tests.
public enum Goldens {
    /// `$QIS_GOLDENS`, else `$QUANTUM_DEV_DATA/QIS/goldens`.
    public static var directory: URL {
        let path = ProcessInfo.processInfo.environment["QIS_GOLDENS"] ?? DevData.path("QIS/goldens")
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    public static func url(for relativePath: String) -> URL {
        directory.appendingPathComponent(relativePath)
    }

    public static func load(_ relativePath: String) throws -> [String: MLXArray] {
        let fileURL = url(for: relativePath)
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw GoldensError.missing(fileURL)
        }
        return try loadSafetensors(fileURL)
    }
}
