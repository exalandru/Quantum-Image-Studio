import Foundation
import Tokenizers

/// Gemma-4 tokenizer of LTX-2.5 (`LTXGemmaTokenizer`): strip, encode, truncate to the FRONT 1024 tokens, prepend
/// `<bos>` when absent, left-pad with `<pad>` (id 0). tokenizer.json is byte-identical to the one embedded in the
/// text-encoder safetensors; the licensed `LTX-2.5-Diffusers/tokenizer` files are the shipped source (logical `tokenizer/`).
public final class LTXTokenizer {
    let tk: any Tokenizers.Tokenizer
    public let bosId = 2, padId = 0
    public static let maxLength = 1024

    /// Built from the job's `tokenizer/tokenizer.json` + `tokenizer_config.json` (no folder: the store keeps blobs under their hash).
    public init(files: ModelFiles) throws {
        tk = try TokenizerLoading.tokenizer(files, prefix: "tokenizer/")
    }

    public func encode(_ text: String) -> (ids: [Int32], mask: [Int32]) {
        var t = tk.encode(text: text.trimmingCharacters(in: .whitespacesAndNewlines))
        if t.count > Self.maxLength { t = Array(t.prefix(Self.maxLength)) }
        if t.first != bosId { t = Array(([bosId] + t).prefix(Self.maxLength)) }
        let pad = Self.maxLength - t.count
        return ((Array(repeating: padId, count: pad) + t).map(Int32.init),
                (Array(repeating: 0, count: pad) + Array(repeating: 1, count: t.count)).map(Int32.init))
    }
}
