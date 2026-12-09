import Foundation

/// Upstream snapshot layout of `ideogram-ai/Ideogram-4.6-dev` (the converter's source).
public struct Ideogram46ModelPaths: Sendable {
    public let transformerDirectory: URL
    public let textEncoderDirectory: URL
    public let tokenizerDirectory: URL
    public let vaeURL: URL

    public init(snapshotRoot: URL) {
        self.transformerDirectory = snapshotRoot.appendingPathComponent("transformer", isDirectory: true)
        self.textEncoderDirectory = snapshotRoot.appendingPathComponent("text_encoder", isDirectory: true)
        self.tokenizerDirectory = snapshotRoot.appendingPathComponent("tokenizer", isDirectory: true)
        self.vaeURL = snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}

/// Conversion rules from the upstream diffusers checkpoint to the logical layout the engine reads.
///
/// Upstream (`Ideogram46Transformer2DModel`, bf16, 529 tensors): `layers.N.attention.{to_q,to_k,to_v}.weight` (4608 x 4608 each, no
/// bias), `layers.N.attention.to_out.0.weight`. The engine layout fuses and renames them exactly as the reference does in memory
/// (`pipeline_ideogram4_6.py:174-213`, `_fuse_diffusers_attention_keys`):
/// `layers.N.attention.qkv.weight` = rows [q; k; v] (13 824 x 4608) and `layers.N.attention.o.weight`. Every other key is unchanged.
///
/// Logical output paths of a converted model (the keys of the store manifest):
/// ```
/// text_encoder/model-0000N-of-0000M.safetensors  (+ model.safetensors.index.json, config.json)   language_model.* only
/// transformer/diffusion_pytorch_model-0000N-of-0000M.safetensors (+ .index.json, config.json)
/// vae/diffusion_pytorch_model.safetensors (+ config.json)                                          copied bf16
/// tokenizer/{tokenizer.json, tokenizer_config.json, chat_template.jinja}
/// ```
public enum Ideogram46Weights {
    /// `layers.N.attention.to_out.0.weight` -> `layers.N.attention.o.weight`.
    // ref: pipeline_ideogram4_6.py:202-203
    @Sendable public static func keyTransform(_ key: String) -> String? {
        let suffix = ".attention.to_out.0.weight"
        if key.hasSuffix(suffix) {
            return String(key.dropLast(suffix.count)) + ".attention.o.weight"
        }
        return key
    }

    /// `to_q` / `to_k` / `to_v` -> `attention.qkv` (part 0 / 1 / 2: rows [q; k; v]).
    // ref: pipeline_ideogram4_6.py:195-200, :206-212
    public static let fuseRule = QISFuseRule(parts: 3) { key in
        for (part, name) in ["to_q", "to_k", "to_v"].enumerated() {
            let suffix = ".attention.\(name).weight"
            if key.hasSuffix(suffix) {
                return (String(key.dropLast(suffix.count)) + ".attention.qkv.weight", part)
            }
        }
        return nil
    }
}
