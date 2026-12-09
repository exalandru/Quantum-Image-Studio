import Foundation
import Hub
import Tokenizers

/// Tokenizers built from the job's files with swift-transformers' data-based initializer
/// (`AutoTokenizer.from(tokenizerConfig:tokenizerData:strict:)`): `tokenizer.json` and `tokenizer_config.json` are read through the
/// file map, so no tokenizer needs a model folder (D9).
public enum TokenizerLoading {
    /// `prefix` is the logical prefix of the part that holds the tokenizer (`"tokenizer/"`, `"t5_tokenizer/"`, or `""`).
    public static func tokenizer(_ files: ModelFiles, prefix: String = "") throws -> any Tokenizer {
        func object(_ name: String) throws -> [NSString: Any] {
            let u = try files.url(prefix + name)
            guard let d = try? Data(contentsOf: u),
                  let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any]
            else {
                throw QISWeightsError("\(prefix + name) is not a JSON object: \(u.path)")
            }
            return Dictionary(uniqueKeysWithValues: o.map { (NSString(string: $0.key), $0.value) })
        }
        let config = try object("tokenizer_config.json")
        let data = try object("tokenizer.json")
        return try AutoTokenizer.from(tokenizerConfig: Config(config), tokenizerData: Config(data), strict: true)
    }
}
