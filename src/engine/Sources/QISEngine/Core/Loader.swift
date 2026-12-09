import Cmlx
import Foundation
import MLX
import Tokenizers

// The one weights loader of the engine (invariant I4).
//
// `MLX.loadArrays(url:)` picks the format from the file's extension and refuses anything but `.safetensors`. The store keeps its blobs
// under their sha256 (no extension), so every weight read goes through `loadSafetensors(_:)`, which hands the path to
// `mlx_load_safetensors` whatever the name is. A test greps the sources: this is the only file allowed to name the MLX loaders.

/// Loads every tensor of one safetensors file (lazily, on the CPU stream as `loadArrays` does). The name of the file does not matter.
public func loadSafetensors(_ url: URL) throws -> [String: MLXArray] {
    let path = url.path(percentEncoded: false)
    guard FileManager.default.isReadableFile(atPath: path) else { throw QISWeightsError("weights file missing or unreadable: \(path)") }
    var arrays = mlx_map_string_to_array_new()
    var metadata = mlx_map_string_to_string_new()
    defer {
        mlx_map_string_to_array_free(arrays)
        mlx_map_string_to_string_free(metadata)
    }
    let stream = mlx_default_cpu_stream_new()
    defer { mlx_stream_free(stream) }
    do {
        _ = try withError { mlx_load_safetensors(&arrays, &metadata, path.cString(using: .utf8), stream) }
    } catch {
        throw QISWeightsError("weights file is not a readable safetensors file (\(error)): \(path)")
    }
    var result: [String: MLXArray] = [:]
    let iterator = mlx_map_string_to_array_iterator_new(arrays)
    defer { mlx_map_string_to_array_iterator_free(iterator) }
    var key: UnsafePointer<CChar>?
    var value = mlx_array_new()
    defer { mlx_array_free(value) }
    while mlx_map_string_to_array_iterator_next(&key, &value, iterator) == 0 {
        guard let key else { continue }
        var copy = mlx_array_new()
        mlx_array_set(&copy, value)
        result[String(cString: key)] = MLXArray(copy)
    }
    return result
}
