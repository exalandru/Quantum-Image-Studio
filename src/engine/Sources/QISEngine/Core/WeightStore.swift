import Foundation
import MLX

public enum WeightError: Error, CustomStringConvertible, Equatable {
    case missing(String)
    case unused([String])
    case shape(key: String, expected: [Int], got: [Int])

    public var description: String {
        switch self {
        case .missing(let k):
            return "weight key missing in checkpoint: \(k)"
        case .unused(let ks):
            return "\(ks.count) checkpoint keys not consumed by the model, first: \(ks.prefix(5))"
        case .shape(let k, let e, let g):
            return "shape mismatch for \(k): expected \(e), got \(g)"
        }
    }
}

/// A checkpoint held as name -> MLXArray, where every consumer must `take` its keys.
/// `finish()` fails if any loaded key was not consumed, preventing silently ignored weights.
public final class WeightStore {
    public private(set) var tensors: [String: MLXArray]
    private var used = Set<String>()
    /// The dtype the consumers of this store compute in (and cast their weights to). bfloat16 is the production dtype.
    public let computeDType: DType

    public init(tensors: [String: MLXArray], prefix: String? = nil, computeDType: DType = .bfloat16) {
        self.computeDType = computeDType
        if let prefix {
            self.tensors = tensors.filter { $0.key.hasPrefix(prefix) }
        } else {
            self.tensors = tensors
        }
    }

    public convenience init(safetensors urls: [URL], prefix: String? = nil, computeDType: DType = .bfloat16) throws {
        var combined: [String: MLXArray] = [:]
        for url in urls {
            let loaded = try loadSafetensors(url)
            for (k, v) in loaded {
                if let prefix, !k.hasPrefix(prefix) { continue }
                combined[k] = v
            }
        }
        self.init(tensors: combined, computeDType: computeDType)
    }

    public convenience init(safetensors url: URL, prefix: String? = nil, computeDType: DType = .bfloat16) throws {
        try self.init(safetensors: [url], prefix: prefix, computeDType: computeDType)
    }

    public var count: Int { tensors.count }

    public var consumedCount: Int { used.count }

    public func take(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
        guard let array = tensors[key] else { throw WeightError.missing(key) }
        if let expected = shape, array.shape != expected {
            throw WeightError.shape(key: key, expected: expected, got: array.shape)
        }
        used.insert(key)
        return array
    }

    /// Explicitly marks all keys with the given prefix as intentionally skipped so `finish()` passes.
    @discardableResult
    public func skip(prefix: String) -> Int {
        var count = 0
        for key in tensors.keys where key.hasPrefix(prefix) {
            if used.insert(key).inserted {
                count += 1
            }
        }
        return count
    }

    public func finish() throws {
        let left = tensors.keys.filter { !used.contains($0) }.sorted()
        if !left.isEmpty { throw WeightError.unused(left) }
    }
}
