import Foundation
import MLX

/// Which tensors of the official LTX-2.5 snapshot are quantized (`predicateVersion` 1; the measured table behind the
/// exclusions is `QUANT-TABLE.md`, generated into `LTXQuantTable`). Rule: 2D `.weight` with `shape[1] % 64 == 0` inside a
/// measured Linear family, unless that family's kind is in the keep-bf16 set of the requested bit width. Embeddings, norms,
/// tables, timestep embedders / AdaLN heads, patchify / proj_out and `text_embedding_projection.*` are never candidates.
public enum LTXQuantPredicate {
    public static let version = 1
    public static let groupSize = 64

    /// Kind name of a quantizable weight key (`attn1.to_q`, `self_attn.o_proj`, `connectors`), nil when it is not a candidate.
    static func kind(component: String, key: String) -> String? {
        guard key.hasSuffix(".weight") else { return nil }
        let base = String(key.dropLast(".weight".count))
        switch component {
        case "transformer":
            if base.contains("_embeddings_connector.transformer_1d_blocks.") { return "connectors" }
            guard let r = base.range(of: "transformer_blocks.") else { return nil }
            let rest = base[r.upperBound...]  // "12.attn1.to_q"
            guard let dot = rest.firstIndex(of: ".") else { return nil }
            return "transformer:" + String(rest[rest.index(after: dot)...])
        case "text_encoder":
            guard base.hasPrefix("model.layers.") else { return nil }
            let rest = base.dropFirst("model.layers.".count)
            guard let dot = rest.firstIndex(of: ".") else { return nil }
            let k = String(rest[rest.index(after: dot)...])
            let kinds = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
            return kinds.contains(k) ? "text_encoder:" + k : nil
        default: return nil
        }
    }

    /// Bits this tensor is stored at, nil = stays bf16. A kind that exceeds the bf16 reference distance at the requested
    /// width (6) but not at 8 is stored at 8 bits (mixed precision; the loader derives each Linear's width from its
    /// stored shapes), so the 6-bit directory is never larger than the 8-bit one. At 4 bits the same rule applies with the
    /// q6 kinds as the protected set (`LTXQuantTable`): the DiT block Linears and the Gemma `q_proj` / `gate_proj` are stored
    /// at 4 bits, the four Gemma kinds of the q6 table at 8, the connectors and `o_proj` stay bf16.
    public static func storedBits(component: String, key: String, shape: [Int], requested bits: Int) -> Int? {
        guard shape.count == 2, shape[1] % groupSize == 0, let k = kind(component: component, key: key) else { return nil }
        if !(LTXQuantTable.keepBF16[bits]?.contains(k) ?? true) { return bits }
        if bits < 8, !(LTXQuantTable.keepBF16[8]?.contains(k) ?? true) { return 8 }
        return nil
    }
    public static func shouldQuantize(component: String, key: String, shape: [Int], bits: Int) -> Bool {
        storedBits(component: component, key: key, shape: shape, requested: bits) != nil
    }

    /// Kinds stored at 8 bits inside a 6-bit directory.
    public static func upgradedKinds(bits: Int) -> [String] {
        guard bits < 8 else { return [] }
        return (LTXQuantTable.keepBF16[bits] ?? []).filter { !(LTXQuantTable.keepBF16[8]?.contains($0) ?? true) }.sorted()
    }

    public static func keptKinds(bits: Int) -> [String] { (LTXQuantTable.keepBF16[bits] ?? []).sorted() }
}

public struct ConvertOptions {
    public var root: URL            // official snapshot (`LTX-2.5`)
    public var tokenizerDir: URL    // licensed tokenizer files (`LTX-2.5-Diffusers/tokenizer`)
    public var bits: Int            // 8, 6 or 4 (mixed: `LTXQuantTable`)
    public var out: URL
    public var modelId = "ltx-2.5-distilled"
    public var sourceRepo = "Lightricks/LTX-2.5"
    /// Overrides the revision read from the HF downloader's metadata next to the snapshot.
    public var sourceRevision: String?
    public init(root: URL, tokenizerDir: URL, bits: Int, out: URL) { self.root = root; self.tokenizerDir = tokenizerDir; self.bits = bits; self.out = out }
}

public struct ConvertProgress { public var component: String; public var tensor: Int; public var tensors: Int; public var bytesWritten: Int64 }

public struct ConvertResult {
    public var out: URL
    public var bytes: Int64
    public var seconds: Double
    /// The record written as `qis-model.json` (the store manifest is made from it).
    public var manifest: QISModelManifest
    /// Linear kinds that stayed bf16 at this width / kinds stored at 8 bits inside a 6- or 4-bit model (publication notes; the engine
    /// does not need them: it reads each Linear's width from its stored shapes).
    public var keepBF16Kinds: [String]
    public var storedAt8Kinds: [String]
}

/// Official snapshot -> MLX affine (8, 6 or 4 bit, group 64) components. Tensor by tensor (read one tensor, cast, `quantized`, eval,
/// park in a bounded dict, stream a shard out with the shared `SafetensorsSingleShardWriter`); writes `<out>.partial` and renames
/// it on success. The quantization table is LTX's own (per Linear kind, `QUANT-TABLE.md`); the readers/writers are the shared ones.
public enum LTXConverter {
    static let shardBytes = 2 << 30

    /// Reads the revision the HF downloader recorded next to a snapshot (`.cache/huggingface/download/*.metadata`
    /// first line of any file under it), else "unknown".
    static func sourceRevision(root: URL) -> String {
        let dl = root.appendingPathComponent(".cache/huggingface/download")
        if let e = FileManager.default.enumerator(at: dl, includingPropertiesForKeys: nil) {
            for case let u as URL in e where u.pathExtension == "metadata" {
                if let s = try? String(contentsOf: u, encoding: .utf8), let first = s.split(separator: "\n").first, first.count == 40 { return String(first) }
            }
        }
        return "unknown"
    }

    /// Opens a file and checks every promised byte range lies inside it, naming the file and the tensor otherwise.
    static func open(_ url: URL) throws -> SafetensorsReader {
        let r = try SafetensorsReader(url: url.resolvingSymlinksInPath())
        if let k = r.tensorsBeyondEndOfFile.first {
            throw LTXError.message("\(url.path): tensor '\(k)' ends beyond the \(r.fileSize) bytes of the file (truncated download?)")
        }
        return r
    }

    public static func convert(
        _ o: ConvertOptions, progress: (ConvertProgress) -> Void = { _ in }, isCancelled: () -> Bool = { false }, log: (String) -> Void = { _ in }
    ) throws -> ConvertResult {
        guard o.bits == 8 || o.bits == 6 || o.bits == 4 else { throw LTXError.message("bits must be 8, 6 or 4, got \(o.bits)") }
        let t0 = Date()
        let paths = LTXModelPaths(root: o.root, tokenizerDir: o.tokenizerDir)
        let fm = FileManager.default
        for u in [paths.transformer, paths.textEncoder, paths.videoVAE, paths.audioVAE, paths.spatialUpscaler] {
            guard fm.fileExists(atPath: u.path) else { throw LTXError.message("missing weights: \(u.path)") }
        }
        for n in ["tokenizer.json", "tokenizer_config.json"] {
            guard fm.fileExists(atPath: o.tokenizerDir.appendingPathComponent(n).path) else { throw LTXError.message("missing tokenizer file: \(o.tokenizerDir.appendingPathComponent(n).path)") }
        }
        // open (and validate against the file size) every input BEFORE writing anything
        let transformer = try open(paths.transformer), textEncoder = try open(paths.textEncoder)
        for u in [paths.videoVAE, paths.audioVAE, paths.spatialUpscaler] { _ = try open(u) }
        let partial = o.out.deletingLastPathComponent().appendingPathComponent(o.out.lastPathComponent + ".partial")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        var ok = false
        defer { if !ok { try? fm.removeItem(at: partial) } }

        let cacheBefore = Memory.cacheLimit
        Memory.cacheLimit = 256 << 20
        defer { Memory.cacheLimit = cacheBefore }

        var components: [String: QISComponentManifest] = [:]
        var total: Int64 = 0

        func convertComponent(_ name: String, _ file: SafetensorsReader, keep: (String) -> Bool, prefixMeta: [String: String]) throws {
            let dir = partial.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let keys = file.tensors.keys.filter(keep).sorted { file.tensors[$0]!.dataOffsetStart < file.tensors[$1]!.dataOffsetStart }
            var shard: [String: MLXArray] = [:]
            var shardSize = 0, shardIndex = 0
            var written: [QISManifestFile] = []
            var quantizedCount = 0
            var bytes: Int64 = 0
            func flush() throws {
                guard !shard.isEmpty else { return }
                shardIndex += 1
                let fname = String(format: "model-%05d.safetensors", shardIndex)
                let url = dir.appendingPathComponent(fname)
                var md: [String: String] = ["qis_bits": "\(o.bits)", "qis_group_size": "\(LTXQuantPredicate.groupSize)",
                                            "qis_predicate_version": "\(LTXQuantPredicate.version)", "format": "mlx"]
                for (k, v) in prefixMeta { md[k] = v }
                eval(Array(shard.values))
                let planned = try shard.keys.sorted().map { try PlannedOutputTensor(name: $0, dtype: SafetensorsDType.from(mlxDType: shard[$0]!.dtype), shape: shard[$0]!.shape) }
                let writer = try SafetensorsSingleShardWriter(url: url, plannedTensors: planned, metadata: md)
                for p in planned { try writer.append(name: p.name, array: shard[p.name]!) }
                let info = try writer.finalize()
                written.append(QISManifestFile(path: "\(name)/\(fname)", bytes: info.bytes, sha256: info.sha256))
                bytes += info.bytes
                shard.removeAll(keepingCapacity: true)
                shardSize = 0
                Memory.clearCache()
            }
            for (i, k) in keys.enumerated() {
                if isCancelled() { throw QISCancelled() }
                let e = file.tensors[k]!
                let w = try file.readTensor(k)
                var parts: [(String, MLXArray)] = []
                if let sb = LTXQuantPredicate.storedBits(component: name, key: k, shape: e.shape, requested: o.bits) {
                    let wb = w.dtype == .bfloat16 ? w : w.asType(.bfloat16)
                    let (wq, scales, biases) = quantized(wb, groupSize: LTXQuantPredicate.groupSize, bits: sb, mode: .affine)
                    let base = String(k.dropLast(".weight".count))
                    parts = [(k, wq), ("\(base).scales", scales), ("\(base).biases", biases!)]
                    quantizedCount += 1
                } else {
                    parts = [(k, w)]
                }
                eval(parts.map(\.1))
                var partBytes = 0
                for (pk, pv) in parts { shard[pk] = pv; partBytes += pv.nbytes }
                shardSize += partBytes  // a quantized triplet is never split across shards
                if shardSize >= shardBytes { try flush() }
                progress(ConvertProgress(component: name, tensor: i + 1, tensors: keys.count, bytesWritten: total + bytes))
            }
            try flush()
            components[name] = QISComponentManifest(
                quantized: quantizedCount > 0, bits: quantizedCount > 0 ? o.bits : nil, groupSize: quantizedCount > 0 ? LTXQuantPredicate.groupSize : nil,
                files: written, totalBytes: written.reduce(0) { $0 + $1.bytes })
            total += bytes
            log("[convert] \(name): \(keys.count) tensors, \(quantizedCount) quantized, \(String(format: "%.2f", Double(bytes) / 1e9)) GB")
        }

        // transformer: everything except nothing is dropped (connectors included, kept bf16 by the predicate)
        try convertComponent("transformer", transformer, keep: { _ in true }, prefixMeta: [:])
        // text encoder: drop the vision tower / multimodal + audio projectors and the embedded asset blobs except what is needed
        try convertComponent("text_encoder", textEncoder, keep: { k in
            !(k.hasPrefix("vision_model.") || k.hasPrefix("multi_modal_projector.") || k.hasPrefix("audio_projector.") || k.hasPrefix("hf_asset__") || k == "tokenizer_json")
        }, prefixMeta: ["gemma_config": textEncoder.metadata["gemma_config"] ?? ""])
        // small parts that several precisions share: copied byte for byte, not quantized
        for (name, src) in [("video_vae", paths.videoVAE), ("audio_vae", paths.audioVAE), ("upscaler", paths.spatialUpscaler)] {
            if isCancelled() { throw QISCancelled() }
            let dir = partial.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let dst = dir.appendingPathComponent(src.lastPathComponent)
            let (size, h) = try copyFileWithSHA256(from: src.resolvingSymlinksInPath(), to: dst)
            components[name] = QISComponentManifest(quantized: false, files: [QISManifestFile(path: "\(name)/\(src.lastPathComponent)", bytes: size, sha256: h)], totalBytes: size)
            total += size
        }
        // tokenizer
        let tdir = partial.appendingPathComponent("tokenizer", isDirectory: true)
        try fm.createDirectory(at: tdir, withIntermediateDirectories: true)
        var tfiles: [QISManifestFile] = []
        for n in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            let s = o.tokenizerDir.appendingPathComponent(n)
            guard fm.fileExists(atPath: s.path) else { continue }
            let d = tdir.appendingPathComponent(n)
            let (size, h) = try copyFileWithSHA256(from: s.resolvingSymlinksInPath(), to: d)
            tfiles.append(QISManifestFile(path: "tokenizer/\(n)", bytes: size, sha256: h))
            total += size
        }
        components["tokenizer"] = QISComponentManifest(quantized: false, files: tfiles, totalBytes: tfiles.reduce(0) { $0 + $1.bytes })

        let manifest = QISModelManifest(
            family: .ltx25, modelId: o.modelId, sourceRepo: o.sourceRepo, sourceRevision: o.sourceRevision ?? sourceRevision(root: o.root),
            bits: o.bits, groupSize: LTXQuantPredicate.groupSize, predicateVersion: LTXQuantPredicate.version, components: components)
        try manifest.write(to: partial)
        try? fm.removeItem(at: o.out)
        try fm.moveItem(at: partial, to: o.out)
        ok = true
        let upgraded = LTXQuantPredicate.upgradedKinds(bits: o.bits)
        return ConvertResult(out: o.out, bytes: total, seconds: Date().timeIntervalSince(t0), manifest: manifest,
                             keepBF16Kinds: LTXQuantPredicate.keptKinds(bits: o.bits).filter { !upgraded.contains($0) }, storedAt8Kinds: upgraded)
    }
}
