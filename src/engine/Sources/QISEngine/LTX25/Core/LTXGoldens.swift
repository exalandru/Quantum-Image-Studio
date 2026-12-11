import Foundation
import MLX

/// The LTX-2.5 goldens: plain `.npy` files captured from the official PyTorch pipeline (`tools/goldens/ltx25_capture.py`)
/// in `<QIS_GOLDENS>/ltx25` (default `$QUANTUM_DEV_DATA/QIS/goldens/ltx25`).
///
/// The shared `Goldens` / `GoldensError` of the engine hold the safetensors goldens of the other families
/// (`QIS_GOLDENS`); this is only the per-family directory and the `.npy` reader. Missing files throw `GoldensError.missing`, which
/// the tests turn into a skip.
public enum LTXGoldens {
    public static var directory: URL {
        Goldens.directory.appendingPathComponent("ltx25", isDirectory: true)
    }
    public static func url(for name: String) -> URL {
        directory.appendingPathComponent(name.hasSuffix(".npy") ? name : name + ".npy")
    }
    public static func exists(_ name: String) -> Bool { FileManager.default.fileExists(atPath: url(for: name).path) }
    public static func load(_ name: String) throws -> MLXArray {
        let u = url(for: name)
        guard FileManager.default.fileExists(atPath: u.path) else { throw GoldensError.missing(u) }
        return try loadArray(url: u)
    }
}
