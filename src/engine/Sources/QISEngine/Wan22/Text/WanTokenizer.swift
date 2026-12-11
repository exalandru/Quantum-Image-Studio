import Foundation
import Hub
import QuantumRewriting
import Tokenizers

/// The text cleaning of `wan/modules/tokenizers.py` (`clean="whitespace"`): `ftfy.fix_text`, `html.unescape` twice, `strip`, then runs of
/// whitespace collapsed to one space. `fix_text` is ported for the steps that act on ordinary prompts: HTML entities (only when the text has no
/// `<`, ftfy's "auto"), terminal escapes, Latin ligatures, full/half-width forms, curly quotes, line breaks, control characters, NFC. NOT ported:
/// mojibake repair (`fix_encoding`, `fix_c1_controls`) and the long tail of the 2,231 HTML5 named entities (the common ones are in the table).
public enum WanTextCleaner {
    static let namedEntities: [String: String] = [
        "amp": "&", "lt": "<", "gt": ">", "quot": "\"", "apos": "'", "nbsp": "\u{a0}", "copy": "©", "reg": "®", "trade": "™", "hellip": "…",
        "mdash": "—", "ndash": "–", "lsquo": "‘", "rsquo": "’", "ldquo": "“", "rdquo": "”", "laquo": "«", "raquo": "»", "deg": "°", "plusmn": "±",
        "times": "×", "divide": "÷", "middot": "·", "bull": "•", "euro": "€", "pound": "£", "yen": "¥", "cent": "¢", "sect": "§", "para": "¶",
        "eacute": "é", "egrave": "è", "ecirc": "ê", "agrave": "à", "aacute": "á", "acirc": "â", "auml": "ä", "ouml": "ö", "uuml": "ü", "szlig": "ß",
        "ccedil": "ç", "ntilde": "ñ", "iacute": "í", "oacute": "ó", "uacute": "ú", "Eacute": "É", "Agrave": "À", "Auml": "Ä", "Ouml": "Ö", "Uuml": "Ü",
    ]

    /// `html.unescape` for numeric references and the named table above (a reference without `;` is left as is except for the four basic names).
    static func htmlUnescape(_ s: String) -> String {
        guard s.contains("&") else { return s }
        var out = "", i = s.startIndex
        while i < s.endIndex {
            let c = s[i]
            if c == "&", let semi = s[i...].prefix(40).firstIndex(of: ";") {
                let name = String(s[s.index(after: i)..<semi])
                var rep: String?
                if name.hasPrefix("#x") || name.hasPrefix("#X"), let v = UInt32(name.dropFirst(2), radix: 16), let u = Unicode.Scalar(v) { rep = String(Character(u)) }
                else if name.hasPrefix("#"), let v = UInt32(name.dropFirst(1)), let u = Unicode.Scalar(v) { rep = String(Character(u)) }
                else if let e = namedEntities[name] { rep = e }
                if let rep { out += rep; i = s.index(after: semi); continue }
            }
            out.append(c)
            i = s.index(after: i)
        }
        return out
    }

    static func fixText(_ text: String) -> String {
        var t = text
        if !t.contains("<") { t = htmlUnescape(t) }
        // remove_terminal_escapes: ESC [ ... letter
        if t.contains("\u{1b}") {
            var o = String.UnicodeScalarView(), it = t.unicodeScalars.makeIterator(), pending: Unicode.Scalar? = it.next()
            while let u = pending {
                if u == "\u{1b}" {
                    var n = it.next()
                    if n == "[" { n = it.next(); while let m = n, !(m.value >= 0x40 && m.value <= 0x7e) { n = it.next() }; pending = it.next(); continue }
                    pending = n; continue
                }
                o.append(u); pending = it.next()
            }
            t = String(o)
        }
        // fix_latin_ligatures
        for (a, b) in [("\u{fb00}", "ff"), ("\u{fb01}", "fi"), ("\u{fb02}", "fl"), ("\u{fb03}", "ffi"), ("\u{fb04}", "ffl"), ("\u{fb05}", "st"), ("\u{fb06}", "st")] {
            t = t.replacingOccurrences(of: a, with: b)
        }
        // fix_character_width: U+3000 and the full/half-width block through NFKC
        var w = String.UnicodeScalarView()
        for u in t.unicodeScalars {
            if u.value == 0x3000 { w.append(" ") }
            else if u.value >= 0xff01 && u.value <= 0xffee { w.append(contentsOf: String(Character(u)).precomposedStringWithCompatibilityMapping.unicodeScalars) }
            else { w.append(u) }
        }
        t = String(w)
        // uncurl_quotes
        for (a, b) in [("\u{2018}", "'"), ("\u{2019}", "'"), ("\u{201a}", "'"), ("\u{201b}", "'"), ("\u{201c}", "\""), ("\u{201d}", "\""), ("\u{201e}", "\""), ("\u{201f}", "\"")] {
            t = t.replacingOccurrences(of: a, with: b)
        }
        // fix_line_breaks (operate on scalars: "\r\n" is ONE Character in Swift)
        var lb = String.UnicodeScalarView(), prevCR = false
        for u in t.unicodeScalars {
            if u == "\r" { lb.append("\n"); prevCR = true; continue }
            if u == "\n" && prevCR { prevCR = false; continue }
            prevCR = false
            if u.value == 0x2028 || u.value == 0x2029 || u.value == 0x85 { lb.append("\n") } else { lb.append(u) }
        }
        t = String(lb)
        // remove_control_chars
        var cc = String.UnicodeScalarView()
        for u in t.unicodeScalars {
            let v = u.value
            if v <= 0x08 || v == 0x0b || (v >= 0x0e && v <= 0x1f) || v == 0x7f || (v >= 0x206a && v <= 0x206f) || (v >= 0xfff9 && v <= 0xfffb)
                || (v >= 0x1d173 && v <= 0x1d17a) || (v >= 0xe0000 && v <= 0xe007f) { continue }
            cc.append(u)
        }
        return String(cc).precomposedStringWithCanonicalMapping
    }

    /// `whitespace_clean(basic_clean(text))`.
    public static func clean(_ text: String) -> String {
        let basic = htmlUnescape(htmlUnescape(fixText(text))).trimmingCharacters(in: .whitespacesAndNewlines)
        var out = "", pendingSpace = false
        for u in basic.unicodeScalars {
            if u.properties.isWhitespace { pendingSpace = !out.isEmpty; continue }
            if pendingSpace { out += " "; pendingSpace = false }
            out.unicodeScalars.append(u)
        }
        return out
    }
}

/// umT5 tokenizer of the Wan models (`google/umt5-xxl`, `tokenizer.json` in the model's `tokenizer/` folder): clean, encode with special tokens
/// (`</s>` appended), truncate to 512 ids (the official call pads to 512 and keeps `seq_len` real ids; only real ids are returned here).
public struct WanTokenizer {
    let tokenizer: any Tokenizer
    public static let maxLength = 512

    /// `swift-transformers` builds the Unigram id table with `Dictionary(uniqueKeysWithValues:)`, and the vocabulary of `google/umt5-xxl` holds the piece
    /// U+FEFF + "[" (id 39274) next to "[" (id 946): the parser drops the byte-order mark, the two keys collide and the load traps. The BOM
    /// (bytes EF BB BF) is replaced by the private-use character U+F8FE (absent from the vocabulary; U+E000 is a piece of it) in the `tokenizer.json` bytes before parsing, which keeps the pieces distinct;
    /// only a prompt containing a literal U+FEFF immediately before "[" could tell (it would segment as two pieces instead of one).
    public init(files: ModelFiles, prefix: String = "tokenizer/") throws {
        func object(_ name: String, sanitize: Bool) throws -> [String: Any] {
            var data = try Data(contentsOf: try files.url(prefix + name))
            if sanitize, let r = data.range(of: Data([0xEF, 0xBB, 0xBF])) {
                var d = data
                var from = r.lowerBound
                while let rr = d.range(of: Data([0xEF, 0xBB, 0xBF]), in: from..<d.endIndex) { d.replaceSubrange(rr, with: Data([0xEF, 0xA3, 0xBE])); from = rr.lowerBound + 3 }
                data = d
            }
            guard let o = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw QISWeightsError("\(prefix + name) is not a JSON object") }
            return o
        }
        func config(_ o: [String: Any]) -> Config { Config(Dictionary(uniqueKeysWithValues: o.map { (NSString(string: $0.key), $0.value) })) }
        let tokenizerConfig = try object("tokenizer_config.json", sanitize: false)
        do { try TokenizerPolicy.requireTokenizerClass(in: tokenizerConfig, named: prefix + "tokenizer_config.json") } catch let e as RewriterError { throw QISWeightsError(e.message) }
        tokenizer = try AutoTokenizer.from(tokenizerConfig: config(tokenizerConfig), tokenizerData: config(try object("tokenizer.json", sanitize: true)), strict: TokenizerPolicy.strict)
    }

    public func encode(_ prompt: String) -> [Int32] {
        let ids = tokenizer.encode(text: WanTextCleaner.clean(prompt), addSpecialTokens: true)
        // HF truncation counts the special tokens: 511 text ids and the closing `</s>`
        let cut = ids.count > Self.maxLength ? Array(ids.prefix(Self.maxLength - 1)) + [ids[ids.count - 1]] : ids
        return cut.map { Int32($0) }
    }
}
