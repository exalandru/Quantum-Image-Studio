import Foundation
import MLX

/// The official `Lightricks/LTX-2.5` snapshot layout (bf16 parity tests and the converter's input; never the product path).
public struct LTXModelPaths {
    public var transformer: URL, textEncoder: URL, videoVAE: URL, audioVAE: URL, spatialUpscaler: URL, tokenizerDir: URL
    public init(root: URL, tokenizerDir: URL) {
        transformer = root.appendingPathComponent("diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors")
        textEncoder = root.appendingPathComponent("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors")
        videoVAE = root.appendingPathComponent("vae/ltx-2.5-video-vae-conv-bf16.safetensors")
        audioVAE = root.appendingPathComponent("vae/ltx-2.5-audio-vae-bf16.safetensors")
        spatialUpscaler = root.appendingPathComponent("latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")
        self.tokenizerDir = tokenizerDir
    }
}

/// Facts about the stored Linear weights of one LTX component, taken from the tensors themselves. A job's `bits` is the width the
/// store model was published at; LTX stores some kinds at 8 bits inside a 6-bit model (mixed precision, `QUANT-TABLE.md`), so every
/// Linear's own width is derived from its shapes (`packed.cols * 32 / (scales.cols * groupSize)`) and must be the job's `bits`, or 8
/// inside a model below 8 bits. Nothing else is needed to run a model: the per-kind table is the converter's business.
public enum LTXQuantFacts {
    /// Width of one Linear from its stored shapes, nil when they do not describe an affine layout of `groupSize`.
    public static func bits(packed: [Int], scales: [Int], groupSize: Int) -> Int? {
        guard packed.count == 2, scales.count == 2, scales[1] > 0, groupSize > 0, packed[0] == scales[0] else { return nil }
        let num = packed[1] * 32, den = scales[1] * groupSize
        guard num % den == 0 else { return nil }
        return num / den
    }

    /// Checks the quantized Linears among `tensors` (`<p>.weight` uint32 next to `<p>.scales`) against the job. `bits` 0 means "not
    /// quantized": no `.scales` may be present. A quantized job with no quantized Linear, a Linear whose width is not an allowed one,
    /// or a triplet without its packed weight is a `weights` error naming the tensor.
    public static func verify(_ tensors: [String: MLXArray], component: String, bits: Int, groupSize: Int) throws {
        let scaleKeys = tensors.keys.filter { $0.hasSuffix(".scales") }.sorted()
        if bits == 0 {
            if let k = scaleKeys.first { throw QISWeightsError("the job says the \(component) is not quantized, but \(k) is quantized") }
            return
        }
        guard !scaleKeys.isEmpty else {
            throw QISWeightsError("the job says \(bits)-bit, group \(groupSize), but the \(component) has no quantized Linear")
        }
        let allowed: Set<Int> = bits < 8 ? [bits, 8] : [bits]
        for sk in scaleKeys {
            let base = String(sk.dropLast(".scales".count))
            guard let w = tensors[base + ".weight"], let s = tensors[sk] else {
                throw QISWeightsError("\(component): \(sk) has no packed \(base).weight")
            }
            guard let b = Self.bits(packed: w.shape, scales: s.shape, groupSize: groupSize), allowed.contains(b) else {
                throw QISWeightsError("the job says \(bits)-bit, group \(groupSize), but \(base) has packed \(w.shape) and scales \(s.shape)")
            }
        }
    }
}

/// Where the weights of one LTX-2.5 model come from, as the job names them: a logical-path file map (`ModelFiles`) with the
/// quantization facts of the job. There is no directory, no manifest and no file-name convention: components are found by logical
/// prefix (`transformer/`, `text_encoder/`, `video_vae/`, `audio_vae/`, `upscaler/`, `tokenizer/`), every `.safetensors` file below
/// a prefix belongs to it (the converted weights are sharded, the VAEs and the upscaler are one file each).
public final class LTXSource {
    public let model: QISStoreModel
    /// The job's `bits` for the transformer (0 for the bf16 official form).
    public let bits: Int
    public let groupSize: Int
    /// True for the official bf16 snapshot (parity tests): never resident.
    public let official: Bool
    public let transformerFiles: [URL], textEncoderFiles: [URL]
    public let videoVAE: URL, audioVAE: URL, spatialUpscaler: URL

    public var files: ModelFiles { model.files }

    /// A store job.
    public init(job: JobWeights) throws {
        let m = try QISStoreModel(family: .ltx25, weights: job)
        try m.validate()
        let q = try m.quantization(for: .transformer)
        let te = try m.quantization(for: .textEncoder)
        guard te == q else {
            throw QISWeightsError("the LTX transformer (\(q.bits)-bit) and text encoder (\(te.bits)-bit) of one job must share the quantization facts")
        }
        model = m
        bits = q.bits; groupSize = q.groupSize; official = false
        transformerFiles = try m.safetensorsURLs(for: .transformer)
        textEncoderFiles = try m.safetensorsURLs(for: .textEncoder)
        videoVAE = try m.safetensorsURLs(for: .videoVae)[0]
        audioVAE = try m.safetensorsURLs(for: .audioVae)[0]
        spatialUpscaler = try m.safetensorsURLs(for: .upscaler)[0]
    }

    /// The official bf16 snapshot, expressed as the same logical layout (parity tests, converter input).
    public convenience init(paths: LTXModelPaths) {
        self.init(officialRoot: paths.transformer.deletingLastPathComponent().deletingLastPathComponent(), tokenizerDir: paths.tokenizerDir)
    }

    public init(officialRoot r: URL, tokenizerDir: URL) {
        let p = LTXModelPaths(root: r, tokenizerDir: tokenizerDir)
        var map: [String: URL] = [
            "transformer/\(p.transformer.lastPathComponent)": p.transformer,
            "text_encoder/\(p.textEncoder.lastPathComponent)": p.textEncoder,
            "video_vae/\(p.videoVAE.lastPathComponent)": p.videoVAE,
            "audio_vae/\(p.audioVAE.lastPathComponent)": p.audioVAE,
            "upscaler/\(p.spatialUpscaler.lastPathComponent)": p.spatialUpscaler,
        ]
        for n in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            let u = tokenizerDir.appendingPathComponent(n)
            if FileManager.default.fileExists(atPath: u.path) { map["tokenizer/\(n)"] = u }
        }
        model = QISStoreModel(family: .ltx25, files: ModelFiles(map), bits: 0, groupSize: 0, modelId: "ltx25-official")
        bits = 0; groupSize = 0; official = true
        transformerFiles = [p.transformer]; textEncoderFiles = [p.textEncoder]
        videoVAE = p.videoVAE; audioVAE = p.audioVAE; spatialUpscaler = p.spatialUpscaler
    }

    /// The tokenizer from the job's `tokenizer/tokenizer.json` + `tokenizer_config.json`.
    public func tokenizer() throws -> LTXTokenizer { try LTXTokenizer(files: files) }

    /// All tensors of `files` (lazy arrays), filtered by `keep`, keys with `prefix` stripped on lookup.
    public static func store(files: [URL], prefix: String = "", keep: ((String) -> Bool)? = nil) throws -> LTXWeights {
        try LTXWeights.load(files: files, prefix: prefix, keep: keep)
    }

    public func transformerStore(keep: ((String) -> Bool)? = nil) throws -> LTXWeights {
        let s = try Self.store(files: transformerFiles, prefix: "model.diffusion_model.", keep: keep)
        // the connectors are bf16 whatever the width of the model: only the blocks are checked (a connectors-only load has none)
        let blocks = s.tensors.filter { !$0.key.contains("_embeddings_connector.") }
        if !blocks.isEmpty { try LTXQuantFacts.verify(blocks, component: "transformer", bits: bits, groupSize: groupSize) }
        return s
    }

    public func textProjectionStore() throws -> LTXWeights {
        try Self.store(files: textEncoderFiles, keep: { $0.hasPrefix("text_embedding_projection.") })
    }
}
