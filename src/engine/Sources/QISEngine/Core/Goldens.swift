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

/// Locates and loads golden `.safetensors` files for parity tests.
public enum Goldens {
    public static var directory: URL {
        let path = ProcessInfo.processInfo.environment["QIS_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QIS/goldens"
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
