import Foundation
import MLX

/// Error of the LTX-2.5 code (request validation of the pipeline, file problems that are not the job's `weights`).
public enum LTXError: Error, CustomStringConvertible {
    case missingWeight(String)
    case message(String)
    public var description: String {
        switch self {
        case .missingWeight(let k): return "missing weight: \(k)"
        case .message(let m): return m
        }
    }
}

/// A prefix view over the shared `WeightStore` (ADR 0004: one `WeightStore`). The LTX modules read their tensors by key
/// (`store["transformer_blocks.3.attn1.to_q.weight"]`) and narrow the view with `sub("transformer_blocks.3.")`; every key a
/// module asks for is `take`n from the underlying store, so the typed `take`/`skip`/`finish` accounting stays available.
///
/// Arrays stay lazy until evaluated, so a 42 GB checkpoint can be opened and only the tensors a module touches are read.
public final class LTXWeights {
    public let store: WeightStore
    public let prefix: String

    public init(store: WeightStore, prefix: String = "") {
        self.store = store
        self.prefix = prefix
    }

    public convenience init(tensors: [String: MLXArray], prefix: String = "") {
        self.init(store: WeightStore(tensors: tensors), prefix: prefix)
    }

    /// All tensors of `files` (lazy arrays, read through the one extension-less loader), filtered by `keep`; `prefix` is the view
    /// prefix applied to later lookups.
    public static func load(files: [URL], prefix: String = "", keep: ((String) -> Bool)? = nil) throws -> LTXWeights {
        var all: [String: MLXArray] = [:]
        for f in files {
            for (k, v) in try loadSafetensors(f) where keep?(k) ?? true { all[k] = v }
        }
        return LTXWeights(tensors: all, prefix: prefix)
    }

    public static func load(url: URL, prefix: String = "", keep: ((String) -> Bool)? = nil) throws -> LTXWeights {
        try load(files: [url], prefix: prefix, keep: keep)
    }

    /// Every tensor of the underlying store (not narrowed by the view prefix).
    public var tensors: [String: MLXArray] { store.tensors }

    /// The tensor `prefix + key`. A missing tensor (a truncated or wrong checkpoint) throws `LTXError.missingWeight` naming the
    /// full key; the job fails with the `weights` error code instead of the engine process stopping.
    public subscript(_ key: String) -> MLXArray {
        get throws {
            do { return try store.take(prefix + key) } catch { throw LTXError.missingWeight(prefix + key) }
        }
    }

    public func has(_ key: String) -> Bool { store.tensors[prefix + key] != nil }

    public func optional(_ key: String) -> MLXArray? { try? store.take(prefix + key) }

    /// Same tensors, narrower prefix (`store.sub("transformer_blocks.3.")`).
    public func sub(_ p: String) -> LTXWeights { LTXWeights(store: store, prefix: prefix + p) }
}
