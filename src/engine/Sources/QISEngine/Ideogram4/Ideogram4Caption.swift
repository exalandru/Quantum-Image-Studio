import Foundation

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
