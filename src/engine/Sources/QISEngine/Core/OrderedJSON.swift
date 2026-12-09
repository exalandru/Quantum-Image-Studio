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

struct OrderedJSONParser {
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
