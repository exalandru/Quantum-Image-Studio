import Foundation

/// Order-preserving JSON value used so Fibo 2.0 caption cleaning and compact serialization match
/// Python `json.loads` / `json.dumps(..., separators=(",", ":"), ensure_ascii=False)` key-for-key.
public enum Fibo2JSONValue: Sendable {
    case object([(String, Fibo2JSONValue)])
    case array([Fibo2JSONValue])
    case string(String)
    case number(String, isInteger: Bool)
    case bool(Bool)
    case null

    public static func parse(_ text: String) throws -> Fibo2JSONValue {
        var parser = Parser(text)
        let value = try parser.parseValue()
        parser.skipWhitespace()
        if !parser.isAtEnd {
            throw ParseError.trailingCharacters
        }
        return value
    }

    public func serializeCompact() -> String {
        var out = ""
        appendCompact(to: &out)
        return out
    }

    private func appendCompact(to out: inout String) {
        switch self {
        case .null:
            out.append("null")
        case .bool(let b):
            out.append(b ? "true" : "false")
        case .number(let raw, _):
            out.append(raw)
        case .string(let s):
            Self.appendEscapedString(s, to: &out)
        case .array(let items):
            out.append("[")
            for (i, item) in items.enumerated() {
                if i > 0 { out.append(",") }
                item.appendCompact(to: &out)
            }
            out.append("]")
        case .object(let pairs):
            out.append("{")
            for (i, (k, v)) in pairs.enumerated() {
                if i > 0 { out.append(",") }
                Self.appendEscapedString(k, to: &out)
                out.append(":")
                v.appendCompact(to: &out)
            }
            out.append("}")
        }
    }

    private static func appendEscapedString(_ s: String, to out: inout String) {
        out.append("\"")
        for scalar in s.unicodeScalars {
            switch scalar {
            case "\"": out.append("\\\"")
            case "\\": out.append("\\\\")
            case "\u{08}": out.append("\\b")
            case "\u{0C}": out.append("\\f")
            case "\n": out.append("\\n")
            case "\r": out.append("\\r")
            case "\t": out.append("\\t")
            default:
                if scalar.value < 0x20 {
                    out.append(String(format: "\\u%04x", scalar.value))
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out.append("\"")
    }

    public enum ParseError: Error, LocalizedError {
        case unexpectedEnd
        case unexpectedCharacter(Character)
        case invalidEscape
        case invalidNumber
        case trailingCharacters

        public var errorDescription: String? {
            switch self {
            case .unexpectedEnd: return "unexpected end of JSON"
            case .unexpectedCharacter(let c): return "unexpected character '\(c)' in JSON"
            case .invalidEscape: return "invalid escape sequence in JSON string"
            case .invalidNumber: return "invalid number in JSON"
            case .trailingCharacters: return "trailing characters after JSON value"
            }
        }
    }

    private struct Parser {
        private let scalars: [UnicodeScalar]
        private var index: Int = 0

        init(_ text: String) {
            self.scalars = Array(text.unicodeScalars)
        }

        var isAtEnd: Bool { index >= scalars.count }

        mutating func skipWhitespace() {
            while index < scalars.count {
                switch scalars[index] {
                case " ", "\t", "\n", "\r":
                    index += 1
                default:
                    return
                }
            }
        }

        mutating func parseValue() throws -> Fibo2JSONValue {
            skipWhitespace()
            guard index < scalars.count else { throw ParseError.unexpectedEnd }
            switch scalars[index] {
            case "{": return try parseObject()
            case "[": return try parseArray()
            case "\"": return .string(try parseString())
            case "t":
                try expect("true")
                return .bool(true)
            case "f":
                try expect("false")
                return .bool(false)
            case "n":
                try expect("null")
                return .null
            case "-", "0" ... "9":
                return try parseNumber()
            default:
                throw ParseError.unexpectedCharacter(Character(scalars[index]))
            }
        }

        private mutating func expect(_ literal: String) throws {
            for expected in literal.unicodeScalars {
                guard index < scalars.count, scalars[index] == expected else {
                    throw ParseError.unexpectedEnd
                }
                index += 1
            }
        }

        private mutating func parseObject() throws -> Fibo2JSONValue {
            index += 1 // '{'
            skipWhitespace()
            var pairs: [(String, Fibo2JSONValue)] = []
            if index < scalars.count, scalars[index] == "}" {
                index += 1
                return .object(pairs)
            }
            while true {
                skipWhitespace()
                guard index < scalars.count, scalars[index] == "\"" else {
                    throw index < scalars.count
                        ? ParseError.unexpectedCharacter(Character(scalars[index]))
                        : ParseError.unexpectedEnd
                }
                let key = try parseString()
                skipWhitespace()
                guard index < scalars.count, scalars[index] == ":" else {
                    throw ParseError.unexpectedEnd
                }
                index += 1
                let val = try parseValue()
                // Python dict preserves first-seen key order and overwrites duplicate keys in place
                if let existing = pairs.firstIndex(where: { $0.0 == key }) {
                    pairs[existing] = (key, val)
                } else {
                    pairs.append((key, val))
                }
                skipWhitespace()
                guard index < scalars.count else { throw ParseError.unexpectedEnd }
                if scalars[index] == "}" {
                    index += 1
                    return .object(pairs)
                }
                guard scalars[index] == "," else {
                    throw ParseError.unexpectedCharacter(Character(scalars[index]))
                }
                index += 1
            }
        }

        private mutating func parseArray() throws -> Fibo2JSONValue {
            index += 1 // '['
            skipWhitespace()
            var items: [Fibo2JSONValue] = []
            if index < scalars.count, scalars[index] == "]" {
                index += 1
                return .array(items)
            }
            while true {
                items.append(try parseValue())
                skipWhitespace()
                guard index < scalars.count else { throw ParseError.unexpectedEnd }
                if scalars[index] == "]" {
                    index += 1
                    return .array(items)
                }
                guard scalars[index] == "," else {
                    throw ParseError.unexpectedCharacter(Character(scalars[index]))
                }
                index += 1
            }
        }

        private mutating func parseString() throws -> String {
            index += 1 // '"'
            var result = ""
            while index < scalars.count {
                let s = scalars[index]
                index += 1
                if s == "\"" {
                    return result
                }
                if s == "\\" {
                    guard index < scalars.count else { throw ParseError.invalidEscape }
                    let esc = scalars[index]
                    index += 1
                    switch esc {
                    case "\"": result.append("\"")
                    case "\\": result.append("\\")
                    case "/": result.append("/")
                    case "b": result.append("\u{08}")
                    case "f": result.append("\u{0C}")
                    case "n": result.append("\n")
                    case "r": result.append("\r")
                    case "t": result.append("\t")
                    case "u":
                        let code = try parseHex4()
                        if (0xD800 ... 0xDBFF).contains(code) {
                            guard index + 1 < scalars.count,
                                  scalars[index] == "\\",
                                  scalars[index + 1] == "u"
                            else { throw ParseError.invalidEscape }
                            index += 2
                            let low = try parseHex4()
                            guard (0xDC00 ... 0xDFFF).contains(low) else { throw ParseError.invalidEscape }
                            let combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            guard let uni = UnicodeScalar(combined) else { throw ParseError.invalidEscape }
                            result.unicodeScalars.append(uni)
                        } else {
                            guard let uni = UnicodeScalar(code) else { throw ParseError.invalidEscape }
                            result.unicodeScalars.append(uni)
                        }
                    default:
                        throw ParseError.invalidEscape
                    }
                } else {
                    result.unicodeScalars.append(s)
                }
            }
            throw ParseError.unexpectedEnd
        }

        private mutating func parseHex4() throws -> UInt32 {
            guard index + 4 <= scalars.count else { throw ParseError.invalidEscape }
            var value: UInt32 = 0
            for _ in 0 ..< 4 {
                let c = scalars[index].value
                index += 1
                value <<= 4
                if c >= 48 && c <= 57 {
                    value |= c - 48
                } else if c >= 65 && c <= 70 {
                    value |= c - 55
                } else if c >= 97 && c <= 102 {
                    value |= c - 87
                } else {
                    throw ParseError.invalidEscape
                }
            }
            return value
        }

        private mutating func parseNumber() throws -> Fibo2JSONValue {
            let start = index
            if scalars[index] == "-" { index += 1 }
            guard index < scalars.count else { throw ParseError.invalidNumber }
            if scalars[index] == "0" {
                index += 1
            } else if scalars[index] >= "1" && scalars[index] <= "9" {
                while index < scalars.count && scalars[index] >= "0" && scalars[index] <= "9" {
                    index += 1
                }
            } else {
                throw ParseError.invalidNumber
            }
            var isInt = true
            if index < scalars.count && scalars[index] == "." {
                isInt = false
                index += 1
                let fracStart = index
                while index < scalars.count && scalars[index] >= "0" && scalars[index] <= "9" {
                    index += 1
                }
                guard index > fracStart else { throw ParseError.invalidNumber }
            }
            if index < scalars.count && (scalars[index] == "e" || scalars[index] == "E") {
                isInt = false
                index += 1
                if index < scalars.count && (scalars[index] == "+" || scalars[index] == "-") {
                    index += 1
                }
                let expStart = index
                while index < scalars.count && scalars[index] >= "0" && scalars[index] <= "9" {
                    index += 1
                }
                guard index > expStart else { throw ParseError.invalidNumber }
            }
            let raw = String(String.UnicodeScalarView(scalars[start ..< index]))
            return .number(raw, isInteger: isInt)
        }
    }
}

/// Fibo 2.0 prompt formatting, cleaning, edit-prompt wrapping, default negatives, and VGL caption verification.
/// Direct port of `Fibo2PromptEncoder` and `Fibo2CaptionCheck` in mflux 0.24.
public enum Fibo2PromptFormat {
    public static let promptTemplatePrefix = "<|im_start|>user\n"
    public static let promptTemplateSuffix = "<|im_end|>\n<|im_start|>assistant\n"
    public static let visionMarker = "<|vision_start|><|image_pad|><|vision_end|>"
    public static let scoreKeys: Set<String> = ["aesthetic_score", "preference_score"]

    public static let nullCaption =
        #"{"short_description":"","objects":[],"background_setting":"","lighting":{},"aesthetics":{},"photographic_characteristics":{},"style_medium":"","context":"","artistic_style":""}"#

    public static let textToImageNegative =
        #"{"short_description":"","objects":[{"description":"the main subject","texture":"smooth, featureless, plastic-like, airbrushed, no fine surface detail","appearance_details":"soft blurred edges, simplified shapes, no fine detail","skin_tone_and_texture":"waxy airbrushed skin, poreless, plastic smooth"}],"background_setting":"a plain seamless studio backdrop, perfectly smooth gradient, blurred and featureless, no visible texture","lighting":{},"aesthetics":{"artifacts":["oversaturated colours","neon colour cast","overexposed highlights","lens flare","slight blur","motion blur","haze"]},"photographic_characteristics":{"depth_of_field":"shallow, heavy bokeh obscuring most of the frame","focus":"soft, slightly out of focus, lacking fine texture"},"style_medium":"","context":"","artistic_style":""}"#

    public static func applyChatTemplate(_ prompt: String) -> String {
        promptTemplatePrefix + prompt + promptTemplateSuffix
    }

    /// Formats a text-to-image prompt exactly as `Fibo2PromptEncoder.format_prompt`:
    /// - JSON object: drops empty values and score keys, preserves key order, serializes compactly.
    /// - Plain text (not a JSON object): returned unchanged.
    public static func formatPrompt(_ prompt: String) -> String {
        let (caption, _) = parseEditPrompt(prompt)
        if case .string = caption {
            return prompt
        }
        guard let caption else {
            return "{}"
        }
        return caption.serializeCompact()
    }

    /// Formats an edit prompt with vision markers for `numImages` reference images,
    /// matching `Fibo2PromptEncoder.edit_prompt`.
    public static func formatEditPrompt(_ prompt: String, numImages: Int) -> String {
        let (caption, instruction) = editCaption(prompt)
        var pairs: [(String, Fibo2JSONValue)] = []
        if numImages == 1 {
            pairs.append(("image", .string(visionMarker)))
        } else {
            for k in 1 ... numImages {
                pairs.append(("image_\(k)", .string(visionMarker)))
            }
        }
        if let caption, !isEmptyValue(caption) {
            pairs.append(("structured_caption", caption))
        }
        pairs.append(("edit_instruction", .string(instruction)))
        return Fibo2JSONValue.object(pairs).serializeCompact()
    }

    /// Cleans a parsed JSON object matching `Fibo2PromptEncoder.clean_caption`.
    public static func cleanCaption(_ pairs: [(String, Fibo2JSONValue)]) -> Fibo2JSONValue {
        let originalKeys = Set(pairs.map(\.0))
        var cleaned: [(String, Fibo2JSONValue)] = []
        if case .object(let dropped) = dropEmpty(.object(pairs)) {
            for (key, value) in dropped {
                if scoreKeys.contains(key) { continue }
                if case .object(let subPairs) = value {
                    let filtered = subPairs.filter { !scoreKeys.contains($0.0) }
                    if !filtered.isEmpty {
                        cleaned.append((key, .object(filtered)))
                    }
                } else {
                    cleaned.append((key, value))
                }
            }
        }
        if originalKeys == ["short_description", "text_render"] {
            let shortDesc = cleaned.first(where: { $0.0 == "short_description" })?.1 ?? .string("")
            let textRender = cleaned.first(where: { $0.0 == "text_render" })?.1 ?? .array([])
            return .object([
                ("short_description", shortDesc),
                ("text_render", textRender),
            ])
        }
        return .object(cleaned)
    }

    public static func editCaption(_ prompt: String) -> (caption: Fibo2JSONValue?, instruction: String) {
        let (caption, instruction) = parseEditPrompt(prompt)
        guard let instruction else {
            return (nil, prompt)
        }
        return (caption, instruction)
    }

    private static func parseEditPrompt(_ prompt: String) -> (caption: Fibo2JSONValue?, instruction: String?) {
        guard let parsed = try? Fibo2JSONValue.parse(prompt),
              case .object(var pairs) = parsed
        else {
            return (.string(prompt), nil)
        }

        var instruction: String? = nil
        if let idx = pairs.firstIndex(where: { $0.0 == "edit_instruction" }) {
            if case .string(let s) = pairs[idx].1 {
                instruction = s
            }
            pairs.remove(at: idx)
        }

        if let idx = pairs.firstIndex(where: { $0.0 == "structured_caption" }) {
            let sc = pairs[idx].1
            if case .object(let scPairs) = sc {
                let cleaned = cleanCaption(scPairs)
                return (isEmptyValue(cleaned) ? nil : cleaned, instruction)
            }
            return (isEmptyValue(sc) ? nil : sc, instruction)
        }

        let cleaned = cleanCaption(pairs)
        return (isEmptyValue(cleaned) ? nil : cleaned, instruction)
    }

    private static func dropEmpty(_ value: Fibo2JSONValue) -> Fibo2JSONValue {
        switch value {
        case .object(let pairs):
            var kept: [(String, Fibo2JSONValue)] = []
            for (k, v) in pairs {
                let dv = dropEmpty(v)
                if !isEmptyValue(dv) {
                    kept.append((k, dv))
                }
            }
            return .object(kept)
        case .array(let items):
            var kept: [Fibo2JSONValue] = []
            for item in items {
                let dv = dropEmpty(item)
                if !isEmptyValue(dv) {
                    kept.append(dv)
                }
            }
            return .array(kept)
        default:
            return value
        }
    }

    private static func isEmptyValue(_ value: Fibo2JSONValue) -> Bool {
        switch value {
        case .null: return true
        case .string(let s): return s.isEmpty
        case .array(let a): return a.isEmpty
        case .object(let o): return o.isEmpty
        case .bool, .number: return false
        }
    }
}

/// Validates a Fibo 2.0 VGL JSON caption produced by the prompt rewriter (`target: "fibo2"`).
/// Follows `ThalesVGL` / `Fibo2CaptionCheck` (`briaai/Fibo-2.0-dev/vgl/README.md`).
public struct Fibo2CaptionVerifier: Sendable {
    public static let allowedTopLevelKeys: Set<String> = [
        "short_description",
        "objects",
        "background_setting",
        "lighting",
        "aesthetics",
        "photographic_characteristics",
        "style_medium",
        "text_render",
        "context",
        "artistic_style",
        "edit_instruction",
    ]

    public static let requiredTopLevelKeys: [String] = [
        "short_description",
        "background_setting",
        "lighting",
        "aesthetics",
        "context",
    ]

    public static let requiredLightingKeys: [String] = ["conditions", "direction"]
    public static let allowedLightingKeys: Set<String> = ["conditions", "direction", "shadows"]

    public static let requiredAestheticsKeys: [String] = ["composition", "color_scheme", "mood_atmosphere"]
    public static let allowedAestheticsKeys: Set<String> = ["composition", "color_scheme", "mood_atmosphere"]

    public static let requiredPhotographicKeys: [String] = [
        "depth_of_field", "focus", "camera_angle", "lens_focal_length",
    ]
    public static let allowedPhotographicKeys: Set<String> = [
        "depth_of_field", "focus", "camera_angle", "lens_focal_length",
    ]

    public static let requiredObjectKeys: [String] = ["description", "location", "relationship"]
    public static let allowedObjectKeys: Set<String> = [
        "description", "location", "relationship", "relative_size", "shape_and_color",
        "texture", "appearance_details", "number_of_objects", "pose", "expression",
        "clothing", "action", "gender", "skin_tone_and_texture", "orientation",
    ]

    public static let requiredTextRenderKeys: [String] = ["text", "location", "size", "color", "font"]
    public static let allowedTextRenderKeys: Set<String> = [
        "text", "location", "size", "color", "font", "appearance_details",
    ]

    public init() {}

    /// Verifies raw JSON text and returns a list of schema errors (empty = valid).
    public func verifyRaw(_ raw: String) -> [String] {
        let parsed: Fibo2JSONValue
        do {
            parsed = try Fibo2JSONValue.parse(raw)
        } catch {
            return ["invalid JSON: \(error.localizedDescription)"]
        }
        guard case .object(let pairs) = parsed else {
            return ["caption must be a JSON object"]
        }

        let cleaned = Fibo2PromptFormat.cleanCaption(pairs)
        guard case .object(let cleanPairs) = cleaned else {
            return ["caption is empty after cleaning"]
        }
        let map = Dictionary(uniqueKeysWithValues: cleanPairs)

        var errors: [String] = []
        for req in Self.requiredTopLevelKeys where map[req] == nil {
            errors.append("missing required top-level field '\(req)'")
        }
        for (k, _) in cleanPairs where !Self.allowedTopLevelKeys.contains(k) {
            errors.append("unknown top-level field '\(k)'")
        }

        for strKey in ["short_description", "background_setting", "style_medium", "context", "artistic_style", "edit_instruction"] {
            if let val = map[strKey] {
                if case .string(let s) = val {
                    if s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        errors.append("'\(strKey)' must be a non-empty string")
                    }
                } else {
                    errors.append("'\(strKey)' must be a string")
                }
            }
        }

        if let lighting = map["lighting"] {
            checkSubObject(
                lighting,
                name: "lighting",
                required: Self.requiredLightingKeys,
                allowed: Self.allowedLightingKeys,
                errors: &errors
            )
        }
        if let aesthetics = map["aesthetics"] {
            checkSubObject(
                aesthetics,
                name: "aesthetics",
                required: Self.requiredAestheticsKeys,
                allowed: Self.allowedAestheticsKeys,
                errors: &errors
            )
        }
        if let photo = map["photographic_characteristics"] {
            checkSubObject(
                photo,
                name: "photographic_characteristics",
                required: Self.requiredPhotographicKeys,
                allowed: Self.allowedPhotographicKeys,
                errors: &errors
            )
        }
        if let objects = map["objects"] {
            if case .array(let items) = objects {
                for (i, item) in items.enumerated() {
                    checkSubObject(
                        item,
                        name: "objects[\(i)]",
                        required: Self.requiredObjectKeys,
                        allowed: Self.allowedObjectKeys,
                        integerKeys: ["number_of_objects"],
                        errors: &errors
                    )
                }
            } else {
                errors.append("'objects' must be a JSON array")
            }
        }
        if let textRender = map["text_render"] {
            if case .array(let items) = textRender {
                for (i, item) in items.enumerated() {
                    checkSubObject(
                        item,
                        name: "text_render[\(i)]",
                        required: Self.requiredTextRenderKeys,
                        allowed: Self.allowedTextRenderKeys,
                        errors: &errors
                    )
                }
            } else {
                errors.append("'text_render' must be a JSON array")
            }
        }

        return errors
    }

    private func checkSubObject(
        _ value: Fibo2JSONValue,
        name: String,
        required: [String],
        allowed: Set<String>,
        integerKeys: Set<String> = [],
        errors: inout [String]
    ) {
        guard case .object(let pairs) = value else {
            errors.append("'\(name)' must be a JSON object")
            return
        }
        let map = Dictionary(uniqueKeysWithValues: pairs)
        for req in required where map[req] == nil {
            errors.append("'\(name)' is missing required field '\(req)'")
        }
        for (k, v) in pairs {
            if !allowed.contains(k) {
                errors.append("'\(name)' contains unknown field '\(k)'")
                continue
            }
            if integerKeys.contains(k) {
                switch v {
                case .number(_, let isInt) where isInt:
                    break
                case .string(let s) where Int(s.trimmingCharacters(in: .whitespaces)) != nil:
                    break
                default:
                    errors.append("'\(name).\(k)' must be an integer")
                }
            } else {
                if case .string = v {
                    // valid
                } else {
                    errors.append("'\(name).\(k)' must be a string")
                }
            }
        }
    }
}
