import Foundation

// MARK: - Order-preserving JSON representation (matching Python json.loads / json.dumps)

/// Minimal RFC 8259 JSON AST that preserves object key insertion order and distinguishes
/// integers from booleans and floats, matching Python's `json.loads` / `json.dumps(ensure_ascii=False, separators=(",", ":"))`.
public enum OrderedJSONValue: Sendable, Equatable {
    case object([(String, OrderedJSONValue)])
    case array([OrderedJSONValue])
    case string(String)
    case integer(Int64)
    case number(Double)
    case bool(Bool)
    case null

    public static func == (lhs: OrderedJSONValue, rhs: OrderedJSONValue) -> Bool {
        switch (lhs, rhs) {
        case (.object(let a), .object(let b)):
            return a.count == b.count && zip(a, b).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        case (.array(let a), .array(let b)):
            return a == b
        case (.string(let a), .string(let b)):
            return a == b
        case (.integer(let a), .integer(let b)):
            return a == b
        case (.number(let a), .number(let b)):
            return a == b
        case (.bool(let a), .bool(let b)):
            return a == b
        case (.null, .null):
            return true
        default:
            return false
        }
    }

    var typeName: String {
        switch self {
        case .object: return "dict"
        case .array: return "list"
        case .string: return "str"
        case .integer: return "int"
        case .number: return "float"
        case .bool: return "bool"
        case .null: return "NoneType"
        }
    }

    /// Serializes with `ensure_ascii=False, separators=(",", ":")` matching Python `json.dumps`.
    public func serializedCompact() -> String {
        var out = ""
        appendSerialized(to: &out)
        return out
    }

    private func appendSerialized(to out: inout String) {
        switch self {
        case .null:
            out.append("null")
        case .bool(let b):
            out.append(b ? "true" : "false")
        case .integer(let n):
            out.append(String(n))
        case .number(let d):
            out.append(String(d))
        case .string(let s):
            Self.appendEscapedString(s, to: &out)
        case .array(let items):
            out.append("[")
            for (i, item) in items.enumerated() {
                if i > 0 { out.append(",") }
                item.appendSerialized(to: &out)
            }
            out.append("]")
        case .object(let entries):
            out.append("{")
            for (i, (k, v)) in entries.enumerated() {
                if i > 0 { out.append(",") }
                Self.appendEscapedString(k, to: &out)
                out.append(":")
                v.appendSerialized(to: &out)
            }
            out.append("}")
        }
    }

    private static func appendEscapedString(_ s: String, to out: inout String) {
        out.append("\"")
        for scalar in s.unicodeScalars {
            switch scalar.value {
            case 0x22: out.append("\\\"")
            case 0x5C: out.append("\\\\")
            case 0x08: out.append("\\b")
            case 0x0C: out.append("\\f")
            case 0x0A: out.append("\\n")
            case 0x0D: out.append("\\r")
            case 0x09: out.append("\\t")
            case 0x00 ..< 0x20:
                out.append(String(format: "\\u%04x", scalar.value))
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out.append("\"")
    }
}

public struct OrderedJSONParseError: Error, CustomStringConvertible {
    public let message: String
    public var description: String { message }
}

private struct OrderedJSONParser {
    private let scalars: [Unicode.Scalar]
    private var idx: Int = 0

    init(_ text: String) {
        self.scalars = Array(text.unicodeScalars)
    }

    mutating func parse() throws -> OrderedJSONValue {
        skipWhitespace()
        let value = try parseValue()
        skipWhitespace()
        if idx < scalars.count {
            throw OrderedJSONParseError(message: "Extra data at offset \(idx)")
        }
        return value
    }

    private mutating func skipWhitespace() {
        while idx < scalars.count {
            switch scalars[idx].value {
            case 0x20, 0x09, 0x0A, 0x0D:
                idx += 1
            default:
                return
            }
        }
    }

    private mutating func parseValue() throws -> OrderedJSONValue {
        skipWhitespace()
        guard idx < scalars.count else {
            throw OrderedJSONParseError(message: "Unexpected end of JSON input")
        }
        switch scalars[idx] {
        case "{": return try parseObject()
        case "[": return try parseArray()
        case "\"": return .string(try parseString())
        case "t": return try parseLiteral("true", value: .bool(true))
        case "f": return try parseLiteral("false", value: .bool(false))
        case "n": return try parseLiteral("null", value: .null)
        case "-", "0"..."9": return try parseNumber()
        default:
            throw OrderedJSONParseError(message: "Unexpected character '\(scalars[idx])' at offset \(idx)")
        }
    }

    private mutating func parseLiteral(_ expected: String, value: OrderedJSONValue) throws -> OrderedJSONValue {
        for ch in expected.unicodeScalars {
            guard idx < scalars.count, scalars[idx] == ch else {
                throw OrderedJSONParseError(message: "Invalid literal at offset \(idx)")
            }
            idx += 1
        }
        return value
    }

    private mutating func parseObject() throws -> OrderedJSONValue {
        idx += 1 // '{'
        skipWhitespace()
        var entries: [(String, OrderedJSONValue)] = []
        var keyIndex: [String: Int] = [:]
        if idx < scalars.count, scalars[idx] == "}" {
            idx += 1
            return .object(entries)
        }
        while true {
            skipWhitespace()
            guard idx < scalars.count, scalars[idx] == "\"" else {
                throw OrderedJSONParseError(message: "Expected string key at offset \(idx)")
            }
            let key = try parseString()
            skipWhitespace()
            guard idx < scalars.count, scalars[idx] == ":" else {
                throw OrderedJSONParseError(message: "Expected ':' at offset \(idx)")
            }
            idx += 1
            let val = try parseValue()
            if let existing = keyIndex[key] {
                entries[existing] = (key, val)
            } else {
                keyIndex[key] = entries.count
                entries.append((key, val))
            }
            skipWhitespace()
            guard idx < scalars.count else {
                throw OrderedJSONParseError(message: "Unterminated object")
            }
            if scalars[idx] == "}" {
                idx += 1
                return .object(entries)
            }
            guard scalars[idx] == "," else {
                throw OrderedJSONParseError(message: "Expected ',' or '}' at offset \(idx)")
            }
            idx += 1
        }
    }

    private mutating func parseArray() throws -> OrderedJSONValue {
        idx += 1 // '['
        skipWhitespace()
        var items: [OrderedJSONValue] = []
        if idx < scalars.count, scalars[idx] == "]" {
            idx += 1
            return .array(items)
        }
        while true {
            items.append(try parseValue())
            skipWhitespace()
            guard idx < scalars.count else {
                throw OrderedJSONParseError(message: "Unterminated array")
            }
            if scalars[idx] == "]" {
                idx += 1
                return .array(items)
            }
            guard scalars[idx] == "," else {
                throw OrderedJSONParseError(message: "Expected ',' or ']' at offset \(idx)")
            }
            idx += 1
        }
    }

    private mutating func parseString() throws -> String {
        idx += 1 // opening '"'
        var result = ""
        while idx < scalars.count {
            let s = scalars[idx]
            idx += 1
            if s == "\"" {
                return result
            }
            if s == "\\" {
                guard idx < scalars.count else {
                    throw OrderedJSONParseError(message: "Unterminated escape sequence")
                }
                let esc = scalars[idx]
                idx += 1
                switch esc {
                case "\"": result.append("\"")
                case "\\": result.append("\\")
                case "/": result.append("/")
                case "b": result.append("\u{0008}")
                case "f": result.append("\u{000C}")
                case "n": result.append("\n")
                case "r": result.append("\r")
                case "t": result.append("\t")
                case "u":
                    let code = try parseHex4()
                    if (0xD800 ... 0xDBFF).contains(code) {
                        guard idx + 1 < scalars.count, scalars[idx] == "\\", scalars[idx + 1] == "u" else {
                            throw OrderedJSONParseError(message: "Invalid high surrogate")
                        }
                        idx += 2
                        let low = try parseHex4()
                        guard (0xDC00 ... 0xDFFF).contains(low) else {
                            throw OrderedJSONParseError(message: "Invalid low surrogate")
                        }
                        let combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        guard let us = Unicode.Scalar(combined) else {
                            throw OrderedJSONParseError(message: "Invalid surrogate pair")
                        }
                        result.unicodeScalars.append(us)
                    } else if let us = Unicode.Scalar(code) {
                        result.unicodeScalars.append(us)
                    } else {
                        throw OrderedJSONParseError(message: "Invalid unicode scalar \\u\(String(code, radix: 16))")
                    }
                default:
                    throw OrderedJSONParseError(message: "Invalid escape '\\\(esc)'")
                }
            } else if s.value < 0x20 {
                throw OrderedJSONParseError(message: "Unescaped control character in string")
            } else {
                result.unicodeScalars.append(s)
            }
        }
        throw OrderedJSONParseError(message: "Unterminated string")
    }

    private mutating func parseHex4() throws -> UInt32 {
        guard idx + 4 <= scalars.count else {
            throw OrderedJSONParseError(message: "Truncated \\uXXXX escape")
        }
        var val: UInt32 = 0
        for _ in 0 ..< 4 {
            let v = scalars[idx].value
            idx += 1
            val <<= 4
            if v >= 0x30 && v <= 0x39 {
                val |= v - 0x30
            } else if v >= 0x41 && v <= 0x46 {
                val |= v - 0x41 + 10
            } else if v >= 0x61 && v <= 0x66 {
                val |= v - 0x61 + 10
            } else {
                throw OrderedJSONParseError(message: "Invalid hex digit in \\u escape")
            }
        }
        return val
    }

    private mutating func parseNumber() throws -> OrderedJSONValue {
        let start = idx
        var isFloat = false
        if scalars[idx] == "-" { idx += 1 }
        guard idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" else {
            throw OrderedJSONParseError(message: "Invalid number at offset \(start)")
        }
        if scalars[idx] == "0" {
            idx += 1
        } else {
            while idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" { idx += 1 }
        }
        if idx < scalars.count, scalars[idx] == "." {
            isFloat = true
            idx += 1
            guard idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" else {
                throw OrderedJSONParseError(message: "Invalid fraction in number at offset \(start)")
            }
            while idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" { idx += 1 }
        }
        if idx < scalars.count, scalars[idx] == "e" || scalars[idx] == "E" {
            isFloat = true
            idx += 1
            if idx < scalars.count, scalars[idx] == "+" || scalars[idx] == "-" { idx += 1 }
            guard idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" else {
                throw OrderedJSONParseError(message: "Invalid exponent in number at offset \(start)")
            }
            while idx < scalars.count, scalars[idx] >= "0" && scalars[idx] <= "9" { idx += 1 }
        }
        let str = String(String.UnicodeScalarView(scalars[start ..< idx]))
        if !isFloat, let i = Int64(str) {
            return .integer(i)
        }
        guard let d = Double(str) else {
            throw OrderedJSONParseError(message: "Could not parse number '\(str)'")
        }
        return .number(d)
    }
}

// MARK: - Ideogram4Caption & Ideogram4CaptionVerifier (direct port of mflux caption.py)

public enum Ideogram4CaptionError: Error, CustomStringConvertible {
    case validationFailed([String])
    case emptyPrompt

    public var description: String {
        switch self {
        case .validationFailed(let messages):
            let formatted = messages.map { "- \($0)" }.joined(separator: "\n")
            return "Ideogram 4 caption validation failed:\n\(formatted)"
        case .emptyPrompt:
            return "prompt must not be empty"
        }
    }
}

public struct Ideogram4PreparedPrompt: Sendable, Equatable {
    public let prompt: String
    public let warnings: [String]
    public let isJSONCaption: Bool
}

public struct Ideogram4CaptionVerifier: Sendable {
    public static let topLevelKnownKeys: Set<String> = [
        "high_level_description",
        "style_description",
        "compositional_deconstruction",
    ]
    public static let styleDescriptionKnownKeys: Set<String> = [
        "aesthetics",
        "lighting",
        "photo",
        "art_style",
        "medium",
        "color_palette",
    ]
    public static let compositionalDeconstructionKeyOrder: [String] = ["background", "elements"]
    public static let elementKnownKeys: Set<String> = [
        "type",
        "bbox",
        "text",
        "desc",
        "color_palette",
    ]
    public static let elementTypes: Set<String> = ["obj", "text"]

    private static let nonASCIIEscapeRegex = try! NSRegularExpression(
        pattern: #"\\u(?:00[89a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F]{2}|[1-9a-fA-F][0-9a-fA-F]{3})"#
    )

    public init() {}

    public func verifyRaw(_ rawText: String) -> [String] {
        var messages = Self.checkEnsureASCIIFalse(rawText)
        var parser = OrderedJSONParser(rawText)
        let caption: OrderedJSONValue
        do {
            caption = try parser.parse()
        } catch {
            messages.append("invalid JSON: \(error)")
            return messages
        }
        return messages + verify(caption)
    }

    public func verify(_ caption: OrderedJSONValue) -> [String] {
        var messages: [String] = []
        guard case .object(let entries) = caption else {
            messages.append("root: expected a JSON object, got \(caption.typeName)")
            return messages
        }
        let dict = Dictionary(uniqueKeysWithValues: entries)
        let keys = entries.map(\.0)

        Self.checkUnknownKeys(keys, known: Self.topLevelKnownKeys, path: "root", messages: &messages)
        if let hld = dict["high_level_description"] {
            if case .string = hld {} else {
                messages.append("high_level_description: expected a string, got \(hld.typeName)")
            }
        }
        if let style = dict["style_description"] {
            verifyStyleDescription(style, messages: &messages)
        }
        if let comp = dict["compositional_deconstruction"] {
            verifyCompositionalDeconstruction(comp, messages: &messages)
        } else {
            messages.append("root: 'compositional_deconstruction' should exist")
        }
        return messages
    }

    public static func checkEnsureASCIIFalse(_ rawText: String) -> [String] {
        let range = NSRange(rawText.startIndex ..< rawText.endIndex, in: rawText)
        let matches = nonASCIIEscapeRegex.matches(in: rawText, range: range)
        if matches.isEmpty || rawText.unicodeScalars.contains(where: { $0.value > 0x7F }) {
            return []
        }
        let unique = Set(matches.compactMap { Range($0.range, in: rawText).map { String(rawText[$0]) } }).sorted()
        let examples = unique.prefix(3).joined(separator: ", ")
        return [
            "raw text: found non-ASCII unicode escapes (\(examples)); use json.dumps(..., ensure_ascii=False) for JSON captions",
        ]
    }

    private func verifyStyleDescription(_ value: OrderedJSONValue, messages: inout [String]) {
        guard case .object(let entries) = value else {
            messages.append("style_description: expected an object, got \(value.typeName)")
            return
        }
        let dict = Dictionary(uniqueKeysWithValues: entries)
        let keys = entries.map(\.0)

        Self.checkUnknownKeys(keys, known: Self.styleDescriptionKnownKeys, path: "style_description", messages: &messages)
        let hasPhoto = dict["photo"] != nil
        let hasArtStyle = dict["art_style"] != nil
        if hasPhoto == hasArtStyle {
            messages.append("style_description: expected exactly one of 'photo' or 'art_style'")
            return
        }

        let expectedOrder = Self.styleDescriptionKeyOrder(dict)
        Self.checkKeyOrder(keys, expectedOrder: expectedOrder, path: "style_description", messages: &messages)
        for key in expectedOrder where key != "color_palette" {
            guard let v = dict[key] else {
                messages.append("style_description: '\(key)' should exist")
                continue
            }
            if case .string = v {} else {
                messages.append("style_description.\(key): expected a string")
            }
        }
        if let palette = dict["color_palette"] {
            Self.verifyColorPalette(palette, path: "style_description.color_palette", maxColors: 16, messages: &messages)
        }
    }

    private func verifyCompositionalDeconstruction(_ value: OrderedJSONValue, messages: inout [String]) {
        guard case .object(let entries) = value else {
            messages.append("compositional_deconstruction: expected an object, got \(value.typeName)")
            return
        }
        let dict = Dictionary(uniqueKeysWithValues: entries)
        let keys = entries.map(\.0)

        Self.checkKeyOrder(keys, expectedOrder: Self.compositionalDeconstructionKeyOrder, path: "compositional_deconstruction", messages: &messages)
        if let bg = dict["background"] {
            if case .string = bg {} else {
                messages.append("compositional_deconstruction.background: expected a string")
            }
        } else {
            messages.append("compositional_deconstruction: 'background' should exist")
        }

        guard let elementsVal = dict["elements"] else {
            messages.append("compositional_deconstruction: 'elements' should exist")
            return
        }
        guard case .array(let elements) = elementsVal else {
            messages.append("compositional_deconstruction.elements: expected a list")
            return
        }
        for (index, element) in elements.enumerated() {
            verifyElement(index: index, element: element, messages: &messages)
        }
    }

    private func verifyElement(index: Int, element: OrderedJSONValue, messages: inout [String]) {
        let path = "elements[\(index)]"
        guard case .object(let entries) = element else {
            messages.append("\(path): expected an object, got \(element.typeName)")
            return
        }
        let dict = Dictionary(uniqueKeysWithValues: entries)
        let keys = entries.map(\.0)

        Self.checkUnknownKeys(keys, known: Self.elementKnownKeys, path: path, messages: &messages)
        guard case .string(let elementType) = dict["type"], Self.elementTypes.contains(elementType) else {
            messages.append("\(path): 'type' should be one of \(Self.elementTypes.sorted())")
            return
        }

        Self.checkKeyOrder(keys, expectedOrder: Self.elementKeyOrder(dict, elementType: elementType), path: path, messages: &messages)
        if let desc = dict["desc"] {
            if case .string = desc {} else {
                messages.append("\(path).desc: expected a string")
            }
        } else {
            messages.append("\(path): 'desc' should exist")
        }

        if elementType == "text" {
            if let text = dict["text"] {
                if case .string = text {} else {
                    messages.append("\(path).text: expected a string")
                }
            } else {
                messages.append("\(path): text elements should include 'text'")
            }
        }

        if let bbox = dict["bbox"] {
            Self.verifyBBox(index: index, bbox: bbox, messages: &messages)
        }
        if let palette = dict["color_palette"] {
            Self.verifyColorPalette(palette, path: "\(path).color_palette", maxColors: 5, messages: &messages)
        }
    }

    private static func styleDescriptionKeyOrder(_ dict: [String: OrderedJSONValue]) -> [String] {
        let order = dict["photo"] != nil
            ? ["aesthetics", "lighting", "photo", "medium", "color_palette"]
            : ["aesthetics", "lighting", "medium", "art_style", "color_palette"]
        return order.filter { $0 != "color_palette" || dict[$0] != nil }
    }

    private static func elementKeyOrder(_ dict: [String: OrderedJSONValue], elementType: String) -> [String] {
        let order = elementType == "text"
            ? ["type", "bbox", "text", "desc", "color_palette"]
            : ["type", "bbox", "desc", "color_palette"]
        return order.filter { ($0 != "bbox" && $0 != "color_palette") || dict[$0] != nil }
    }

    private static func verifyBBox(index: Int, bbox: OrderedJSONValue, messages: inout [String]) {
        let path = "elements[\(index)].bbox"
        guard case .array(let items) = bbox, items.count == 4 else {
            messages.append("\(path): expected [y_min, x_min, y_max, x_max]")
            return
        }
        var ints: [Int64] = []
        ints.reserveCapacity(4)
        for item in items {
            guard case .integer(let v) = item else {
                messages.append("\(path): all values should be integers")
                return
            }
            ints.append(v)
        }
        let (yMin, xMin, yMax, xMax) = (ints[0], ints[1], ints[2], ints[3])
        if !ints.allSatisfy({ $0 >= 0 && $0 <= 1000 }) {
            messages.append("\(path): values should be in [0, 1000], got \(ints)")
        }
        if yMin > yMax {
            messages.append("\(path): y_min (\(yMin)) should be <= y_max (\(yMax))")
        }
        if xMin > xMax {
            messages.append("\(path): x_min (\(xMin)) should be <= x_max (\(xMax))")
        }
    }

    private static func verifyColorPalette(_ value: OrderedJSONValue, path: String, maxColors: Int, messages: inout [String]) {
        guard case .array(let items) = value else {
            messages.append("\(path): expected a list")
            return
        }
        if items.count > maxColors {
            messages.append("\(path): expected at most \(maxColors) colors, got \(items.count)")
        }
        let hexChars = Set("0123456789ABCDEF")
        for (index, item) in items.enumerated() {
            guard case .string(let color) = item,
                  color.count == 7,
                  color.hasPrefix("#"),
                  color.dropFirst().allSatisfy({ hexChars.contains($0) })
            else {
                messages.append("\(path)[\(index)]: expected uppercase #RRGGBB hex color")
                continue
            }
        }
    }

    private static func checkKeyOrder(_ keys: [String], expectedOrder: [String], path: String, messages: inout [String]) {
        let expectedSet = Set(expectedOrder)
        let presentKeys = keys.filter { expectedSet.contains($0) }
        if presentKeys != expectedOrder {
            messages.append("\(path): key order is \(presentKeys), expected \(expectedOrder)")
        }
        let extraKeys = keys.filter { !expectedSet.contains($0) }
        if !extraKeys.isEmpty {
            messages.append("\(path): keys \(extraKeys) are not allowed in this context")
        }
    }

    private static func checkUnknownKeys(_ keys: [String], known: Set<String>, path: String, messages: inout [String]) {
        let unknown = keys.filter { !known.contains($0) }
        if !unknown.isEmpty {
            messages.append("\(path): unknown keys \(unknown)")
        }
    }
}

public enum Ideogram4Caption {
    public static let plainPromptWarning =
        "plain prompt: Ideogram 4 was trained on structured JSON captions; plain text may reduce quality "
        + "and increase safety-filter false positives"

    public static func prepare(_ prompt: String) -> Ideogram4PreparedPrompt {
        let verifier = Ideogram4CaptionVerifier()
        let stripped = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard stripped.hasPrefix("{") else {
            return Ideogram4PreparedPrompt(
                prompt: prompt,
                warnings: [plainPromptWarning],
                isJSONCaption: false
            )
        }

        var parser = OrderedJSONParser(stripped)
        let parsed: OrderedJSONValue
        do {
            parsed = try parser.parse()
        } catch {
            return Ideogram4PreparedPrompt(
                prompt: prompt,
                warnings: ["invalid JSON caption: \(error); prompt will be used verbatim"],
                isJSONCaption: false
            )
        }
        guard case .object = parsed else {
            return Ideogram4PreparedPrompt(
                prompt: prompt,
                warnings: ["JSON caption should be an object, got \(parsed.typeName); prompt will be used verbatim"],
                isJSONCaption: false
            )
        }

        let normalized = parsed.serializedCompact()
        return Ideogram4PreparedPrompt(
            prompt: normalized,
            warnings: verifier.verifyRaw(stripped),
            isJSONCaption: true
        )
    }

    public static func resolvePrompt(
        _ prompt: String,
        strictCaptionValidation: Bool = false,
        warnOnCaptionIssues: Bool = true
    ) throws -> String {
        let prepared = prepare(prompt)
        if strictCaptionValidation, !prepared.warnings.isEmpty {
            throw Ideogram4CaptionError.validationFailed(prepared.warnings)
        }
        if warnOnCaptionIssues {
            for msg in prepared.warnings {
                fputs("Warning: Ideogram 4 caption: \(msg)\n", stderr)
            }
        }
        if prepared.prompt.isEmpty {
            throw Ideogram4CaptionError.emptyPrompt
        }
        return prepared.prompt
    }
}
