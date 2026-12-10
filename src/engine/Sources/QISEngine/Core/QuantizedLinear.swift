import Foundation
import MLX

/// Linear layer supporting dense (`bfloat16`/`float32`) and MLX affine quantized (8-bit, group 64)
/// storage, with an optional additive bias.
///
/// Shared by `H3ImageTransformer`, `Qwen21Transformer`, and `Flux3Transformer`.
public final class QuantizedLinear {
    private enum Storage {
        case dense(weight: MLXArray, bias: MLXArray?)
        case quantized(
            wq: MLXArray,
            scales: MLXArray,
            qBiases: MLXArray?,
            linearBias: MLXArray?,
            groupSize: Int,
            bits: Int
        )
    }

    private let storage: Storage
    public let dtype: DType

    public init(weight: MLXArray, bias: MLXArray? = nil) {
        self.storage = .dense(weight: weight, bias: bias)
        self.dtype = weight.dtype
    }

    public init(
        wq: MLXArray,
        scales: MLXArray,
        qBiases: MLXArray?,
        linearBias: MLXArray? = nil,
        groupSize: Int = 64,
        bits: Int = 8,
        dtype: DType = .bfloat16
    ) {
        self.storage = .quantized(
            wq: wq,
            scales: scales,
            qBiases: qBiases,
            linearBias: linearBias,
            groupSize: groupSize,
            bits: bits
        )
        self.dtype = dtype
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight, let bias):
            if let bias {
                return addMM(bias, x, weight.transposed())
            }
            return matmul(x, weight.transposed())
        case .quantized(let wq, let scales, let qBiases, let linearBias, let groupSize, let bits):
            let xIn = x.dtype == scales.dtype ? x : x.asType(scales.dtype)
            let out = quantizedMM(
                xIn,
                wq,
                scales: scales,
                biases: qBiases,
                transpose: true,
                groupSize: groupSize,
                bits: bits,
                mode: .affine
            )
            if let linearBias {
                return out + linearBias
            }
            return out
        }
    }
}

/// Shard-by-shard weight store that quantizes eligible 2D linear weights to MLX affine 8-bit
/// (group 64) as each shard is loaded, keeping peak memory low while still verifying that every
/// loaded key is consumed.
public final class QuantizedWeightStore {
    public struct QuantizedWeight {
        public let wq: MLXArray
        public let scales: MLXArray
        public let biases: MLXArray?
        public let originalShape: [Int]
        /// This Linear's own width when it differs from the store's (mixed precision: a model below 8 bits keeps some
        /// Linears at 8, read from the stored shapes); nil = the store's `bits`.
        public let bits: Int?

        public init(wq: MLXArray, scales: MLXArray, biases: MLXArray?, originalShape: [Int], bits: Int? = nil) {
            self.wq = wq
            self.scales = scales
            self.biases = biases
            self.originalShape = originalShape
            self.bits = bits
        }
    }

    public static let defaultGroupSize = 64
    public static let defaultBits = 8

    private let dense: [String: MLXArray]
    private let quant: [String: QuantizedWeight]
    private let groupSize: Int
    private let bits: Int
    private var usedKeys: Set<String> = []

    public let totalLoadedKeys: Int
    /// The dtype the consumers of this store compute in. A quantized Linear computes in the dtype of its scales, so the loader
    /// stores the scales and quantization biases in this dtype. bfloat16 is the production dtype.
    public let computeDType: DType

    public init(
        dense: [String: MLXArray],
        quant: [String: QuantizedWeight],
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        bits: Int = QuantizedWeightStore.defaultBits,
        computeDType: DType = .bfloat16
    ) {
        self.computeDType = computeDType
        self.dense = dense
        self.quant = quant
        self.groupSize = groupSize
        self.bits = bits
        self.totalLoadedKeys = dense.count + quant.count
    }

    public static func resolveShardURLs(
        directory: URL,
        indexFilename: String = "diffusion_pytorch_model.safetensors.index.json",
        singleFilename: String = "diffusion_pytorch_model.safetensors"
    ) throws -> [URL] {
        let indexURL = directory.appendingPathComponent(indexFilename)
        if FileManager.default.fileExists(atPath: indexURL.path) {
            struct ShardIndex: Decodable {
                let weight_map: [String: String]
            }
            let data = try Data(contentsOf: indexURL)
            let map = try JSONDecoder().decode(ShardIndex.self, from: data).weight_map
            return Set(map.values).sorted().map { directory.appendingPathComponent($0) }
        }
        return [directory.appendingPathComponent(singleFilename)]
    }

    /// Loads one or more prequantized safetensors shards produced by `QISModelConverter`.
    ///
    /// Quantized triplets (`<prefix>.weight` packed uint32, `<prefix>.scales` bf16, and
    /// `<prefix>.biases` bf16) are detected automatically and loaded directly without
    /// re-quantizing. Remaining keys are kept dense (cast to `denseDType(key)` if needed).
    public static func loadPrequantizedShards(
        shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        isKeyNeeded: ((String) -> Bool)? = nil,
        denseDType: ((String) -> DType)? = nil,
        mixedWidth8: Bool = false,
        computeDType requestedComputeDType: DType? = nil
    ) throws -> QuantizedWeightStore {
        // nil (every production caller): the scales and quantization biases keep the dtype they are stored in (bfloat16 in the published
        // format) and consumers compute in bfloat16, exactly as before. A dtype: the scales and biases are cast to it.
        let computeDType = requestedComputeDType ?? .bfloat16
        var dense: [String: MLXArray] = [:]
        var quant: [String: QuantizedWeight] = [:]
        var checkedFacts = false
        // Mixed precision (Anima q4): a model below 8 bits may hold some Linears at 8 bits. Every Linear's width is then derived
        // from its own shapes and must be the job's `bits` or 8; without the flag the first Linear is the check, as before.
        let allowedWidths: Set<Int> = bits < 8 ? [bits, 8] : [bits]

        for shardURL in shardURLs {
            let shardTensors = try loadSafetensors(shardURL)

            // Identify quantized prefixes in this shard (triplets are never split across shards).
            var quantPrefixes = Set<String>()
            for key in shardTensors.keys where key.hasSuffix(".scales") {
                let prefix = String(key.dropLast(".scales".count))
                let wKey = "\(prefix).weight"
                if let isKeyNeeded, !isKeyNeeded(wKey) { continue }
                quantPrefixes.insert(prefix)
            }

            for prefix in quantPrefixes {
                let wKey = "\(prefix).weight"
                let sKey = "\(prefix).scales"
                let bKey = "\(prefix).biases"
                guard let wq = shardTensors[wKey], let scales = shardTensors[sKey] else {
                    throw WeightError.missing(wKey)
                }
                let qBiases = shardTensors[bKey]
                var ownBits: Int? = nil
                if mixedWidth8 {
                    guard wq.ndim == 2, scales.ndim == 2, wq.dim(0) == scales.dim(0), scales.dim(-1) > 0, groupSize > 0,
                          (wq.dim(-1) * 32) % (scales.dim(-1) * groupSize) == 0,
                          allowedWidths.contains(wq.dim(-1) * 32 / (scales.dim(-1) * groupSize))
                    else {
                        throw QISWeightsError(
                            "the job says \(bits)-bit, group \(groupSize), but \(prefix) has packed \(wq.shape) and scales \(scales.shape)"
                        )
                    }
                    let own = wq.dim(-1) * 32 / (scales.dim(-1) * groupSize)
                    ownBits = own == bits ? nil : own
                    checkedFacts = true
                } else if !checkedFacts {
                    // The job's bits / groupSize are facts about these tensors; one quantized Linear is enough to check them
                    // (every Linear of a model is quantized with the same facts).
                    try Self.verifyQuantization(prefix: prefix, packed: wq, scales: scales, bits: bits, groupSize: groupSize)
                    checkedFacts = true
                }
                let scalesOut = requestedComputeDType.map { scales.asType($0) } ?? scales
                let qBiasesOut = requestedComputeDType.flatMap { dt in qBiases.map { $0.asType(dt) } } ?? qBiases
                eval(wq, scalesOut)
                if let qBiasesOut { eval(qBiasesOut) }
                let origShape = [wq.dim(0), scales.dim(1) * groupSize]
                quant[wKey] = QuantizedWeight(
                    wq: wq,
                    scales: scalesOut,
                    biases: qBiasesOut,
                    originalShape: origShape,
                    bits: ownBits
                )
            }

            for (key, tensor) in shardTensors {
                if key.hasSuffix(".scales") {
                    let prefix = String(key.dropLast(".scales".count))
                    if quantPrefixes.contains(prefix) { continue }
                }
                if key.hasSuffix(".biases") {
                    let prefix = String(key.dropLast(".biases".count))
                    if quantPrefixes.contains(prefix) { continue }
                }
                if key.hasSuffix(".weight") {
                    let prefix = String(key.dropLast(".weight".count))
                    if quantPrefixes.contains(prefix) { continue }
                }
                if let isKeyNeeded, !isKeyNeeded(key) {
                    continue
                }
                let out: MLXArray
                if let denseDType {
                    let targetDType = denseDType(key)
                    out = tensor.dtype == targetDType ? tensor : tensor.asType(targetDType)
                } else {
                    out = tensor
                }
                eval(out)
                dense[key] = out
            }
            Memory.clearCache()
        }

        if !checkedFacts {
            throw QISWeightsError("the job says \(bits)-bit, group \(groupSize), but the weights hold no quantized Linear")
        }

        return QuantizedWeightStore(
            dense: dense,
            quant: quant,
            groupSize: groupSize,
            bits: bits,
            computeDType: computeDType
        )
    }

    /// Refuses `bits` / `groupSize` that do not describe one quantized Linear: `packed` is `[out, in * bits / 32]`,
    /// `scales` is `[out, in / groupSize]`.
    public static func verifyQuantization(
        prefix: String,
        packed: MLXArray,
        scales: MLXArray,
        bits: Int,
        groupSize: Int
    ) throws {
        guard bits > 0, groupSize > 0, packed.ndim == 2, scales.ndim == 2,
              (packed.dim(-1) * 32) % bits == 0,
              scales.dim(-1) * groupSize == packed.dim(-1) * 32 / bits
        else {
            throw QISWeightsError(
                "the job says \(bits)-bit, group \(groupSize), but \(prefix) has packed \(packed.shape) and scales \(scales.shape)"
            )
        }
    }

    /// Loads one or more safetensors shards sequentially, quantizing any weight selected by
    /// `shouldQuantize` to MLX affine `bits`-bit (`groupSize`) immediately per shard.
    ///
    /// Uses `QISQuantizationPredicate.quantizeWeight` (the exact same function as `QISModelConverter`).
    /// Retained for parity tests and unquantized `--original` loading; production code loads
    /// prequantized directories via `loadPrequantizedShards`.
    public static func loadShards(
        shardURLs: [URL],
        quantize8Bit: Bool,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        bits: Int = QuantizedWeightStore.defaultBits,
        isKeyNeeded: ((String) -> Bool)? = nil,
        shouldQuantize: (String, [Int]) -> Bool,
        denseDType: (String) -> DType = { _ in .bfloat16 }
    ) throws -> QuantizedWeightStore {
        var dense: [String: MLXArray] = [:]
        var quant: [String: QuantizedWeight] = [:]

        for shardURL in shardURLs {
            let shardTensors = try loadSafetensors(shardURL)
            for (key, tensor) in shardTensors {
                if let isKeyNeeded, !isKeyNeeded(key) {
                    continue
                }
                if quantize8Bit && shouldQuantize(key, tensor.shape) {
                    let (wq, scales, qBiases) = QISQuantizationPredicate.quantizeWeight(
                        tensor,
                        bits: bits,
                        groupSize: groupSize
                    )
                    eval(wq, scales, qBiases)
                    quant[key] = QuantizedWeight(
                        wq: wq,
                        scales: scales,
                        biases: qBiases,
                        originalShape: tensor.shape
                    )
                } else {
                    let targetDType = denseDType(key)
                    let cast = tensor.dtype == targetDType ? tensor : tensor.asType(targetDType)
                    eval(cast)
                    dense[key] = cast
                }
            }
            Memory.clearCache()
        }

        return QuantizedWeightStore(
            dense: dense,
            quant: quant,
            groupSize: groupSize,
            bits: bits
        )
    }

    public var allKeys: Set<String> {
        Set(dense.keys).union(quant.keys)
    }

    @discardableResult
    public func skip(prefix: String) -> Int {
        var count = 0
        for key in allKeys where key.hasPrefix(prefix) {
            if usedKeys.insert(key).inserted {
                count += 1
            }
        }
        return count
    }

    /// Default predicate matching mflux / QDS 8-bit transformer quantization:
    /// every 2D `.weight` tensor whose input dimension (`shape[1]`) is divisible by `groupSize`.
    public static func defaultLinearPredicate(
        key: String,
        shape: [Int],
        groupSize: Int = QuantizedWeightStore.defaultGroupSize
    ) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2 else { return false }
        return shape[1] % groupSize == 0
    }

    public func takeDense(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
        guard let t = dense[key] else { throw WeightError.missing(key) }
        if let expected = shape, t.shape != expected {
            throw WeightError.shape(key: key, expected: expected, got: t.shape)
        }
        usedKeys.insert(key)
        return t
    }

    public func takeLinear(
        _ prefix: String,
        inFeatures: Int,
        outFeatures: Int,
        hasBias: Bool = false
    ) throws -> QuantizedLinear {
        let wKey = "\(prefix).weight"
        let expectedShape = [outFeatures, inFeatures]
        let bias: MLXArray? = hasBias ? try takeDense("\(prefix).bias", shape: [outFeatures]) : nil
        if let q = quant[wKey] {
            if q.originalShape != expectedShape {
                throw WeightError.shape(key: wKey, expected: expectedShape, got: q.originalShape)
            }
            usedKeys.insert(wKey)
            return QuantizedLinear(
                wq: q.wq,
                scales: q.scales,
                qBiases: q.biases,
                linearBias: bias,
                groupSize: groupSize,
                bits: q.bits ?? bits,
                dtype: computeDType
            )
        }
        let w = try takeDense(wKey, shape: expectedShape)
        return QuantizedLinear(weight: w, bias: bias)
    }

    @discardableResult
    public func finish() throws -> Int {
        let allKeys = Set(dense.keys).union(quant.keys)
        let unused = allKeys.subtracting(usedKeys)
        if !unused.isEmpty {
            throw WeightError.unused(unused.sorted())
        }
        return usedKeys.count
    }
}
