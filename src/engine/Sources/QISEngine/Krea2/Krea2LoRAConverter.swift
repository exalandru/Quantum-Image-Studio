import Foundation
import MLX

/// Converts a PEFT/diffusers Krea 2 LoRA (`transformer.<module>.lora_A.weight` / `.lora_B.weight`, F32) into the store form of a LoRA:
/// one component `lora/` with `lora/model.safetensors` (bf16, keys in ENGINE module names) plus the converter record `qis-model.json`
/// (bytes, sha256). Plain byte work: no MLX operation runs, so it needs no GPU.
public enum Krea2LoRAConverter {
    public struct Result: Sendable {
        public let out: URL
        public let modelURL: URL
        public let modules: Int
        public let tensors: Int
        /// The largest rank among the modules (a PEFT file normally has one rank everywhere).
        public let rank: Int
        public let bytes: Int64
        public let sha256: String
        public let manifest: QISModelManifest
        /// `(PEFT module, engine module)` for every module, sorted by engine module.
        public let mapping: [(peft: String, engine: String)]
    }

    /// The keys of the PEFT file are `transformer.<module>.lora_{A,B}.weight`.
    static let peftPrefix = "transformer."

    /// Maps the tensor names of a PEFT file to engine modules. Throws one `QISWeightsError` listing EVERY key that has no engine
    /// counterpart (or is not a `lora_A`/`lora_B` weight at all).
    public static func mapKeys(_ names: [String]) throws -> [(peft: String, engine: String, isA: Bool, key: String)] {
        var mapped: [(peft: String, engine: String, isA: Bool, key: String)] = []
        var unmapped: [String] = []
        for name in names.sorted() {
            var rest = name
            guard rest.hasPrefix(peftPrefix) else { unmapped.append(name); continue }
            rest.removeFirst(peftPrefix.count)
            guard let (module, isA) = Krea2LoRAModules.splitEngineKey(rest),
                  let engine = Krea2LoRAModules.engineName(forPEFTModule: module)
            else { unmapped.append(name); continue }
            mapped.append((module, engine, isA, name))
        }
        guard unmapped.isEmpty else {
            throw QISWeightsError("\(unmapped.count) LoRA key(s) have no Krea 2 engine counterpart: \(unmapped.joined(separator: ", "))")
        }
        return mapped
    }

    public static func convert(
        input: URL,
        out: URL,
        modelId: String,
        sourceRepo: String = "",
        sourceRevision: String = "",
        config: Krea2TransformerConfig = .krea2
    ) throws -> Result {
        let reader = try SafetensorsReader(url: input)
        let infos = reader.tensors
        let mapped = try mapKeys(Array(infos.keys))

        // Two PEFT keys must not land on one engine key.
        var byEngineKey: [String: String] = [:]
        for m in mapped {
            let key = "\(m.engine).\(m.isA ? "lora_A" : "lora_B").weight"
            if let other = byEngineKey[key] { throw QISWeightsError("LoRA keys \(other) and \(m.key) both map to \(key)") }
            byEngineKey[key] = m.key
        }

        // Same header checks the engine applies at load time (names, shapes, rank agreement).
        let table = Krea2LoRAModules.table(config: config)
        let engineModules = try Krea2LoRAAdapter.validate(
            modelId: modelId,
            tensors: byEngineKey.map { engineKey, peftKey in
                let info = infos[peftKey]!
                return (engineKey, info.dtype, info.shape)
            },
            table: table
        )

        let planned: [PlannedOutputTensor] = engineModules.sorted().flatMap { module -> [PlannedOutputTensor] in
            ["lora_A", "lora_B"].map { which in
                let key = "\(module).\(which).weight"
                return PlannedOutputTensor(name: key, dtype: .bf16, shape: infos[byEngineKey[key]!]!.shape)
            }
        }

        let componentDir = out.appendingPathComponent("lora", isDirectory: true)
        let modelURL = componentDir.appendingPathComponent("model.safetensors")
        try FileManager.default.createDirectory(at: componentDir, withIntermediateDirectories: true)
        let writer = try SafetensorsSingleShardWriter(url: modelURL, plannedTensors: planned)
        let written: WrittenShardInfo
        do {
            for entry in planned {
                let source = try reader.readTensor(byEngineKey[entry.name]!)
                try writer.append(name: entry.name, array: try toBFloat16(source))
            }
            written = try writer.finalize()
        } catch {
            try? FileManager.default.removeItem(at: modelURL)
            throw error
        }

        let rank = planned.filter { $0.name.hasSuffix("lora_A.weight") }.map { $0.shape[0] }.max() ?? 0
        let manifest = QISModelManifest(
            family: .krea2,
            modelId: modelId,
            sourceRepo: sourceRepo,
            sourceRevision: sourceRevision,
            bits: 0,
            groupSize: 0,
            components: [
                "lora": QISComponentManifest(
                    quantized: false,
                    files: [QISManifestFile(path: "lora/model.safetensors", bytes: written.bytes, sha256: written.sha256)],
                    totalBytes: written.bytes
                )
            ]
        )
        try manifest.write(to: out)

        let mapping = mapped.filter { $0.isA }.map { (peft: $0.peft, engine: $0.engine) }.sorted { $0.engine < $1.engine }
        return Result(
            out: out,
            modelURL: modelURL,
            modules: engineModules.count,
            tensors: planned.count,
            rank: rank,
            bytes: written.bytes,
            sha256: written.sha256,
            manifest: manifest,
            mapping: mapping
        )
    }

    // MARK: - bf16 by bytes

    /// F32 / F16 / BF16 `array` as a BF16 array, by bit manipulation (round to nearest even, NaN kept NaN).
    static func toBFloat16(_ array: MLXArray) throws -> MLXArray {
        let shape = array.shape
        switch array.dtype {
        case .bfloat16:
            return array
        case .float32:
            let raw = array.asData(access: .noCopyIfContiguous).data
            let count = raw.count / 4
            var out = [UInt16](repeating: 0, count: count)
            raw.withUnsafeBytes { buf in
                for i in 0 ..< count { out[i] = bf16Bits(fromFloatBits: buf.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)) }
            }
            return MLXArray(out.withUnsafeBytes { Data($0) }, shape, dtype: .bfloat16)
        case .float16:
            let raw = array.asData(access: .noCopyIfContiguous).data
            let count = raw.count / 2
            var out = [UInt16](repeating: 0, count: count)
            raw.withUnsafeBytes { buf in
                for i in 0 ..< count {
                    let h = Float16(bitPattern: buf.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
                    out[i] = bf16Bits(fromFloatBits: Float(h).bitPattern)
                }
            }
            return MLXArray(out.withUnsafeBytes { Data($0) }, shape, dtype: .bfloat16)
        default:
            throw QISWeightsError("LoRA tensor has dtype \(array.dtype), expected F32, F16 or BF16")
        }
    }

    static func bf16Bits(fromFloatBits bits: UInt32) -> UInt16 {
        if bits & 0x7FFF_FFFF > 0x7F80_0000 { return UInt16(truncatingIfNeeded: (bits >> 16) | 0x0040) }  // NaN
        let rounding = 0x7FFF + ((bits >> 16) & 1)
        return UInt16(truncatingIfNeeded: (bits &+ rounding) >> 16)
    }
}
