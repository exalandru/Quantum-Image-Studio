import Foundation
import MLX

/// Which tensors of the official Wan 2.2 checkpoints are quantized (`predicateVersion` 1): MLX affine q8, group 64, from bf16.
///   - `transformer` (DiT, both generations and every expert): the Linear weights of the blocks (self/cross attention q k v o, ffn.0, ffn.2)
///     and `text_embedding.{0,2}`. `time_embedding`, `time_projection`, `patch_embedding`, `head`, norms, biases and the per-block
///     `modulation` stay as shipped (F32): the official model evaluates the time MLP and the modulation in fp32.
///   - `text_encoder` (umT5): the Linear weights of the blocks (attn q k o v, ffn gate/fc1/fc2). Embedding, norms and the relative bias tables stay bf16.
public enum WanQuantPredicate {
    public static let version = 1
    public static let groupSize = 64

    public static func shouldQuantize(component: String, key: String, shape: [Int]) -> Bool {
        guard shape.count == 2, shape[1] % groupSize == 0, key.hasSuffix(".weight") else { return false }
        let parts = key.split(separator: ".").map(String.init)
        switch component {
        case "transformer":
            if parts.count == 3, parts[0] == "text_embedding", parts[1] == "0" || parts[1] == "2" { return true }
            guard parts.count >= 5, parts[0] == "blocks", Int(parts[1]) != nil else { return false }
            if parts[2] == "self_attn" || parts[2] == "cross_attn" { return parts.count == 5 && ["q", "k", "v", "o"].contains(parts[3]) }
            if parts[2] == "ffn" { return parts.count == 5 && (parts[3] == "0" || parts[3] == "2") }
            return false
        case "text_encoder":
            guard parts.count >= 5, parts[0] == "blocks", Int(parts[1]) != nil else { return false }
            if parts[2] == "attn" { return parts.count == 5 && ["q", "k", "v", "o"].contains(parts[3]) }
            if parts[2] == "ffn" {
                if parts.count == 5 { return parts[3] == "fc1" || parts[3] == "fc2" }
                return parts.count == 6 && parts[3] == "gate" && parts[4] == "0"
            }
            return false
        default: return false
        }
    }
}

/// SkyReels V3 R2V ships the Wan 2.1 14B denoiser in the diffusers layout (`condition_embedder.*`, `blocks.N.attn1.to_q`, ...); the engine reads the original
/// Wan names. The converter renames while it converts (the map is a bijection on the tensors of the file; unknown names are refused, never passed through).
public enum WanKeyMap {
    /// `true` when the file uses the diffusers names of `WanTransformer3DModel`.
    public static func isDiffusers(_ keys: some Collection<String>) -> Bool { keys.contains { $0.hasPrefix("condition_embedder.") } }

    private static let top: [(String, String)] = [
        ("condition_embedder.text_embedder.linear_1.", "text_embedding.0."), ("condition_embedder.text_embedder.linear_2.", "text_embedding.2."),
        ("condition_embedder.time_embedder.linear_1.", "time_embedding.0."), ("condition_embedder.time_embedder.linear_2.", "time_embedding.2."),
        ("condition_embedder.time_proj.", "time_projection.1."), ("proj_out.", "head.head."), ("patch_embedding.", "patch_embedding."),
    ]
    private static let block: [(String, String)] = [
        ("attn1.to_q.", "self_attn.q."), ("attn1.to_k.", "self_attn.k."), ("attn1.to_v.", "self_attn.v."), ("attn1.to_out.0.", "self_attn.o."),
        ("attn1.norm_q.", "self_attn.norm_q."), ("attn1.norm_k.", "self_attn.norm_k."),
        ("attn2.to_q.", "cross_attn.q."), ("attn2.to_k.", "cross_attn.k."), ("attn2.to_v.", "cross_attn.v."), ("attn2.to_out.0.", "cross_attn.o."),
        ("attn2.norm_q.", "cross_attn.norm_q."), ("attn2.norm_k.", "cross_attn.norm_k."),
        ("ffn.net.0.proj.", "ffn.0."), ("ffn.net.2.", "ffn.2."), ("norm2.", "norm3."),
    ]

    /// The original Wan name of a diffusers tensor name, or nil when the name is not one of the Wan denoiser's.
    public static func originalName(_ k: String) -> String? {
        for (a, b) in top where k.hasPrefix(a) { return b + k.dropFirst(a.count) }
        if k == "scale_shift_table" { return "head.modulation" }
        guard k.hasPrefix("blocks.") else { return nil }
        let parts = k.split(separator: ".", maxSplits: 2).map(String.init)
        guard parts.count == 3, Int(parts[1]) != nil else { return nil }
        if parts[2] == "scale_shift_table" { return "blocks.\(parts[1]).modulation" }
        for (a, b) in block where parts[2].hasPrefix(a) { return "blocks.\(parts[1])." + b + parts[2].dropFirst(a.count) }
        return nil
    }
}

public struct WanConvertedFile: Codable, Sendable, Equatable {
    public var source: String
    public var sourceSHA256: String
    public var sourceBytes: Int64
    public var outputs: [QISManifestFile]
    public var tensors: Int
    public var quantized: Int
}

/// Streaming converter for the Wan 2.2 checkpoints: ONE source file at a time (a DiT shard of 10 GB F32, the umT5 or a VAE as safetensors) into
/// q8 shards of one component directory. The caller deletes the source after the call returns (the A14B F32 sources are 57 GB per expert and
/// are never all on disk). Output shard numbers continue across calls (`firstShard`), so the component directory is the concatenation of the
/// source shards in order; the ledger (`<component>/ledger.jsonl`, one `WanConvertedFile` per line) records each finished source with its
/// sha256 and its outputs, which makes the stream resumable and gives the publication facts.
public enum WanConverter {
    static let shardBytes = 2 << 30
    /// MLX affine widths written (group 64 for all): q8, q6, q4. Same predicate for every width (the same tensors are quantized).
    public static let supportedBits = [8, 6, 4]

    public struct Options {
        public var source: URL
        public var component: String       // "transformer" | "text_encoder" | "vae" | "lora"
        public var outDir: URL             // the component directory
        public var bits = 8
        public var firstShard = 1
        /// Rename the tensors of a diffusers-layout denoiser (SkyReels V3) to the original Wan names. nil = detect from the keys.
        public var diffusersLayout: Bool?
        public init(source: URL, component: String, outDir: URL) { self.source = source; self.component = component; self.outDir = outDir }
    }

    /// Converts one file. Writes `<outDir>/model-%05d.safetensors` and appends the ledger line; returns it.
    @discardableResult
    public static func convertFile(_ o: Options, log: (String) -> Void = { _ in }, isCancelled: () -> Bool = { false }) throws -> WanConvertedFile {
        guard WanConverter.supportedBits.contains(o.bits) else { throw WanError.message("Wan converter supports \(WanConverter.supportedBits) bits, got \(o.bits)") }
        let fm = FileManager.default
        try fm.createDirectory(at: o.outDir, withIntermediateDirectories: true)
        let file = try LTXConverter.open(o.source)
        let (srcBytes, srcSHA) = try sha256OfFile(at: o.source.resolvingSymlinksInPath())
        let cacheBefore = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = cacheBefore }

        let quantizeComponent = o.component == "transformer" || o.component == "text_encoder"
        let keys = file.tensors.keys.sorted { file.tensors[$0]!.dataOffsetStart < file.tensors[$1]!.dataOffsetStart }
        var shard: [String: MLXArray] = [:]
        var shardSize = 0, shardIndex = o.firstShard - 1, quantizedCount = 0
        var written: [QISManifestFile] = []
        func flush() throws {
            guard !shard.isEmpty else { return }
            shardIndex += 1
            let fname = String(format: "model-%05d.safetensors", shardIndex)
            let url = o.outDir.appendingPathComponent(fname)
            let md = ["qis_bits": "\(o.bits)", "qis_group_size": "\(WanQuantPredicate.groupSize)", "qis_predicate_version": "\(WanQuantPredicate.version)", "format": "mlx", "qis_family": "wan22"]
            eval(Array(shard.values))
            let planned = try shard.keys.sorted().map { try PlannedOutputTensor(name: $0, dtype: SafetensorsDType.from(mlxDType: shard[$0]!.dtype), shape: shard[$0]!.shape) }
            let writer = try SafetensorsSingleShardWriter(url: url, plannedTensors: planned, metadata: md)
            for p in planned { try writer.append(name: p.name, array: shard[p.name]!) }
            let info = try writer.finalize()
            written.append(QISManifestFile(path: "\(o.component)/\(fname)", bytes: info.bytes, sha256: info.sha256))
            shard.removeAll(keepingCapacity: true)
            shardSize = 0
            Memory.clearCache()
        }
        let renameDiffusers = o.component == "transformer" && (o.diffusersLayout ?? WanKeyMap.isDiffusers(keys))
        var seenNames = Set<String>()
        for srcKey in keys {
            if isCancelled() { throw QISCancelled() }
            let e = file.tensors[srcKey]!
            var k = srcKey
            if renameDiffusers {
                guard let n = WanKeyMap.originalName(srcKey) else { throw WanError.message("\(o.source.lastPathComponent): tensor \(srcKey) is not a Wan denoiser tensor (diffusers layout)") }
                k = n
            }
            guard seenNames.insert(k).inserted else { throw WanError.message("\(o.source.lastPathComponent): two tensors map to \(k)") }
            let w = try file.readTensor(srcKey)
            var parts: [(String, MLXArray)]
            if quantizeComponent, WanQuantPredicate.shouldQuantize(component: o.component, key: k, shape: e.shape) {
                let wb = w.dtype == .bfloat16 ? w : w.asType(.bfloat16)
                let (wq, scales, biases) = quantized(wb, groupSize: WanQuantPredicate.groupSize, bits: o.bits, mode: .affine)
                let base = String(k.dropLast(".weight".count))
                parts = [(k, wq), ("\(base).scales", scales), ("\(base).biases", biases!)]
                quantizedCount += 1
            } else {
                parts = [(k, w)]
            }
            eval(parts.map(\.1))
            for (pk, pv) in parts { shard[pk] = pv; shardSize += pv.nbytes }
            if shardSize >= shardBytes { try flush() }  // a quantized triplet is never split
        }
        try flush()
        let rec = WanConvertedFile(source: o.source.lastPathComponent, sourceSHA256: srcSHA, sourceBytes: srcBytes, outputs: written, tensors: keys.count, quantized: quantizedCount)
        var line = try JSONEncoder.ledger.encode(rec)
        line.append(0x0A)
        let ledger = o.outDir.appendingPathComponent("ledger.jsonl")
        if let h = try? FileHandle(forWritingTo: ledger) { defer { try? h.close() }; _ = try? h.seekToEnd(); try h.write(contentsOf: line) } else { try line.write(to: ledger) }
        log("[convert] \(o.component) \(o.source.lastPathComponent): \(keys.count) tensors, \(quantizedCount) quantized, \(written.count) shards, \(String(format: "%.2f", Double(written.reduce(0) { $0 + $1.bytes }) / 1e9)) GB")
        return rec
    }
}

extension JSONEncoder {
    static var ledger: JSONEncoder { let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]; return e }
}

extension WanConverter {
    /// Writes `qis-model.json` for an assembled model directory (components `text_encoder`, `transformer` (5B) or `transformer_high_noise` +
    /// `transformer_low_noise` (A14B), `vae`, `tokenizer`, optional `lora_*`): sizes and sha256 of every file, the quantization facts from the shards'
    /// own metadata. The directory is the product of `convertFile` calls plus the copied VAE / tokenizer files.
    @discardableResult
    public static func writeManifest(modelDir: URL, modelId: String, sourceRepo: String, sourceRevision: String) throws -> QISModelManifest {
        let fm = FileManager.default
        var modelBits = 8
        var components: [String: QISComponentManifest] = [:]
        for name in try fm.contentsOfDirectory(atPath: modelDir.path).sorted() {
            let dir = modelDir.appendingPathComponent(name, isDirectory: true)
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else { continue }
            var files: [QISManifestFile] = []
            var quantized = false
            var compBits = 8
            for f in try fm.contentsOfDirectory(atPath: dir.path).sorted() where !f.hasPrefix(".") && f != "ledger.jsonl" {
                let u = dir.appendingPathComponent(f)
                let (bytes, sha) = try sha256OfFile(at: u)
                files.append(QISManifestFile(path: "\(name)/\(f)", bytes: bytes, sha256: sha))
                if u.pathExtension == "safetensors", let b = (try SafetensorsReader(url: u)).metadata["qis_bits"] {
                    guard let n = Int(b), supportedBits.contains(n) else { throw WanError.message("\(name)/\(f): qis_bits \(b) is not one of \(supportedBits)") }
                    if quantized, n != compBits { throw WanError.message("\(name): shards of different widths (\(compBits) and \(n))") }
                    quantized = true; compBits = n; modelBits = n
                }
            }
            components[name] = QISComponentManifest(quantized: quantized, bits: quantized ? compBits : nil, groupSize: quantized ? WanQuantPredicate.groupSize : nil,
                                                    files: files, totalBytes: files.reduce(0) { $0 + $1.bytes })
        }
        let manifest = QISModelManifest(family: .wan22, modelId: modelId, sourceRepo: sourceRepo, sourceRevision: sourceRevision, bits: modelBits,
                                        groupSize: WanQuantPredicate.groupSize, predicateVersion: WanQuantPredicate.version, components: components)
        try manifest.write(to: modelDir)
        return manifest
    }
}
