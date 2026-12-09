import Foundation

/// Port of `ideogram4/caption_verifier.py` (`CaptionVerifier`) of the Ideogram 4.6 reference: the text-to-image caption schema and
/// the image-to-image `instruction_caption` schema. Every `verify*` returns warning strings; empty means the input passed.
// ref: caption_verifier.py:1-422 (all `ref:` line numbers below are caption_verifier.py)
public struct Ideogram46CaptionVerifier: Sendable {
    public static let topLevelKnownKeys: Set<String> = ["high_level_description", "style_description", "compositional_deconstruction"]  // ref: :26-32
    public static let styleDescriptionKeyOrderPhoto = ["aesthetics", "lighting", "photo", "medium", "color_palette"]  // ref: :34-40
    public static let styleDescriptionKeyOrderNonPhoto = ["aesthetics", "lighting", "medium", "art_style", "color_palette"]  // ref: :42-48
    public static let compositionalDeconstructionKeyOrder = ["background", "elements"]  // ref: :50-53
    public static let elementKeyOrderObj = ["type", "bbox", "desc", "color_palette"]  // ref: :55
    public static let elementKeyOrderText = ["type", "bbox", "text", "desc", "color_palette"]  // ref: :56-62
    public static let styleDescriptionKnownKeys: Set<String> = ["aesthetics", "lighting", "photo", "art_style", "medium", "color_palette"]  // ref: :64-73
    public static let elementKnownKeys: Set<String> = ["type", "bbox", "text", "desc", "color_palette"]  // ref: :75-83
    public static let elementTypes: Set<String> = ["obj", "text"]  // ref: :85
    public static let bboxMin: Int64 = 0  // ref: :87
    public static let bboxMax: Int64 = 1000  // ref: :88
    /// ref: :90-100 (image-to-image prompts use one top-level `instruction_caption` object)
    public static let instructionCaptionKeyOrder = [
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ]
    public static let instructionEntryKeyOrder = ["type", "desc"]
    public static let styleDescriptionPaletteMax = 16  // ref: :102
    public static let elementPaletteMax = 5  // ref: :103

    private static let nonASCIIEscapeRegex = try! NSRegularExpression(
        pattern: #"\\u(?:00[89a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F]{2}|[1-9a-fA-F][0-9a-fA-F]{3})"#
    )

    public init() {}

    // MARK: entry points

    /// Verifies a raw JSON string, including the `ensure_ascii=False` check.
    // ref: :139-147 (`verify_raw`)
    public func verifyRaw(_ rawText: String) -> [String] {
        let warnings = Self.checkEnsureASCIIFalse(rawText)
        var parser = OrderedJSONParser(rawText)
        do {
            return warnings + verify(try parser.parse())
        } catch {
            return warnings + ["invalid JSON: \(error)"]
        }
    }

    /// Verifies a parsed caption. ref: :108-135 (`verify`)
    public func verify(_ caption: OrderedJSONValue) -> [String] {
        var warnings: [String] = []
        guard case .object(let entries) = caption else {
            warnings.append("root: expected a JSON object (dict), got \(caption.pythonTypeName)")
            return warnings
        }
        let keys = entries.map(\.0)
        let dict = Self.lastWins(entries)

        if let ic = dict["instruction_caption"] {
            Self.checkUnknownKeys(keys, known: ["instruction_caption"], path: "root", warnings: &warnings)
            verifyInstructionCaption(ic, warnings: &warnings)
            return warnings
        }

        Self.checkUnknownKeys(keys, known: Self.topLevelKnownKeys, path: "root", warnings: &warnings)
        if let hld = dict["high_level_description"] {
            if case .string = hld {} else {
                warnings.append("high_level_description: expected a string, got \(hld.pythonTypeName)")  // ref: :218-222
            }
        }
        if let sd = dict["style_description"] {
            verifyStyleDescription(sd, warnings: &warnings)
        }
        if let cd = dict["compositional_deconstruction"] {
            verifyCompositionalDeconstruction(cd, warnings: &warnings)
        } else {
            warnings.append("root: 'compositional_deconstruction' must exist")  // ref: :136
        }
        return warnings
    }

    /// Warns if the raw text holds `\uXXXX` escapes of non-ASCII characters but no literal non-ASCII (the writer used ensure_ascii=True).
    // ref: :157-179 (`check_ensure_ascii_false`)
    public static func checkEnsureASCIIFalse(_ rawText: String, maxExamples: Int = 3) -> [String] {
        let range = NSRange(rawText.startIndex ..< rawText.endIndex, in: rawText)
        let matches = nonASCIIEscapeRegex.matches(in: rawText, range: range).compactMap { Range($0.range, in: rawText).map { String(rawText[$0]) } }
        if matches.isEmpty { return [] }
        if rawText.unicodeScalars.contains(where: { $0.value > 0x7F }) { return [] }
        let unique = Array(Set(matches)).sorted()
        let examples = unique.prefix(maxExamples).joined(separator: ", ")
        let extra = unique.count <= maxExamples ? "" : ", ..."
        return [
            "raw text: found \(matches.count) non-ASCII unicode escape(s) (e.g. \(examples)\(extra)) and no literal non-ASCII characters. "
                + "This usually means the file was saved with ensure_ascii=True; please re-save with json.dump(..., ensure_ascii=False) so "
                + "non-ASCII characters are stored as literal UTF-8. Note: this is a warning, not an error, because the escapes could have "
                + "been written intentionally — we cannot tell from the file alone."
        ]
    }

    // MARK: instruction caption

    // ref: :181-216 (`_verify_instruction_caption`)
    private func verifyInstructionCaption(_ value: OrderedJSONValue, warnings: inout [String]) {
        guard case .object(let entries) = value else {
            warnings.append("instruction_caption: expected a dict")
            return
        }
        let keys = entries.map(\.0)
        let dict = Self.lastWins(entries)
        let missing = Self.instructionCaptionKeyOrder.filter { dict[$0] == nil }
        if !missing.isEmpty {
            warnings.append("instruction_caption: keys \(Self.pyList(missing)) must exist")
            return
        }
        Self.checkKeyOrder(keys, expected: Self.instructionCaptionKeyOrder, path: "instruction_caption", warnings: &warnings)
        if let hli = dict["high_level_instruction"], case .string = hli {} else if let hli = dict["high_level_instruction"] {
            warnings.append("instruction_caption.high_level_instruction: expected a string, got \(hli.pythonTypeName)")
        }
        for key in Self.instructionCaptionKeyOrder.dropFirst() {
            guard case .array(let items) = dict[key]! else {
                warnings.append("instruction_caption.\(key): expected a list")
                continue
            }
            for (i, entry) in items.enumerated() {
                let path = "instruction_caption.\(key)[\(i)]"
                guard case .object(let entryItems) = entry else {
                    warnings.append("\(path): expected a dict")
                    continue
                }
                let entryDict = Self.lastWins(entryItems)
                let miss = Self.instructionEntryKeyOrder.filter { entryDict[$0] == nil }
                if !miss.isEmpty {
                    warnings.append("\(path): keys \(Self.pyList(miss)) must exist")
                    continue
                }
                Self.checkKeyOrder(entryItems.map(\.0), expected: Self.instructionEntryKeyOrder, path: path, warnings: &warnings)
                for field in Self.instructionEntryKeyOrder {
                    if case .string = entryDict[field]! {} else {
                        warnings.append("\(path).\(field): expected a string, got \(entryDict[field]!.pythonTypeName)")
                    }
                }
            }
        }
    }

    // MARK: text-to-image caption

    // ref: :224-258 (`_verify_style_description`)
    private func verifyStyleDescription(_ value: OrderedJSONValue, warnings: inout [String]) {
        guard case .object(let entries) = value else {
            warnings.append("style_description: expected a dict")
            return
        }
        let keys = entries.map(\.0)
        let dict = Self.lastWins(entries)
        Self.checkUnknownKeys(keys, known: Self.styleDescriptionKnownKeys, path: "style_description", warnings: &warnings)
        let hasPhoto = dict["photo"] != nil
        let hasArtStyle = dict["art_style"] != nil
        if hasPhoto && hasArtStyle {
            warnings.append("style_description: contains both 'photo' and 'art_style'; expected exactly one")
            return
        } else if !hasPhoto && !hasArtStyle {
            warnings.append("style_description: expected one of 'photo' (for photo captions) or 'art_style' (for non-photo captions)")
            return
        }
        // ref: :379-398 (`_style_description_key_order`)
        let order = (hasArtStyle ? Self.styleDescriptionKeyOrderNonPhoto : Self.styleDescriptionKeyOrderPhoto)
            .filter { $0 != "color_palette" || dict[$0] != nil }
        Self.checkKeyOrder(keys, expected: order, path: "style_description", warnings: &warnings)
        if let palette = dict["color_palette"] {
            Self.verifyColorPalette(palette, path: "style_description.color_palette", maxColors: Self.styleDescriptionPaletteMax, warnings: &warnings)
        }
    }

    // ref: :260-287 (`_verify_compositional_deconstruction`)
    private func verifyCompositionalDeconstruction(_ value: OrderedJSONValue, warnings: inout [String]) {
        guard case .object(let entries) = value else {
            warnings.append("compositional_deconstruction: expected a dict")
            return
        }
        let keys = entries.map(\.0)
        let dict = Self.lastWins(entries)
        guard let bg = dict["background"] else {
            warnings.append("compositional_deconstruction: 'background' must exist")
            return
        }
        if case .string = bg {} else {
            warnings.append("compositional_deconstruction.background: expected a string, got \(bg.pythonTypeName)")
            return
        }
        guard let elementsValue = dict["elements"] else {
            warnings.append("compositional_deconstruction: 'elements' must exist")
            return
        }
        Self.checkKeyOrder(keys, expected: Self.compositionalDeconstructionKeyOrder, path: "compositional_deconstruction", warnings: &warnings)
        guard case .array(let elements) = elementsValue else {
            warnings.append("compositional_deconstruction.elements: expected a list")
            return
        }
        for (i, element) in elements.enumerated() {
            verifyElement(index: i, element: element, warnings: &warnings)
        }
    }

    // ref: :289-315 (`_verify_element`)
    private func verifyElement(index i: Int, element: OrderedJSONValue, warnings: inout [String]) {
        guard case .object(let entries) = element else {
            warnings.append("elements[\(i)]: expected a dict")
            return
        }
        let keys = entries.map(\.0)
        let dict = Self.lastWins(entries)
        Self.checkUnknownKeys(keys, known: Self.elementKnownKeys, path: "elements[\(i)]", warnings: &warnings)
        guard let typeValue = dict["type"] else {
            warnings.append("elements[\(i)]: 'type' must exist")
            return
        }
        guard case .string(let type) = typeValue, Self.elementTypes.contains(type) else {
            warnings.append("elements[\(i)]: 'type' must be one of {'obj', 'text'}")
            return
        }
        // ref: :356-377 (`_element_key_order`)
        let base = type == "text" ? Self.elementKeyOrderText : Self.elementKeyOrderObj
        let order = base.filter { ($0 != "bbox" && $0 != "color_palette") || dict[$0] != nil }
        Self.checkKeyOrder(keys, expected: order, path: "elements[\(i)]", warnings: &warnings)
        if let bbox = dict["bbox"] {
            Self.verifyBBox(index: i, bbox: bbox, warnings: &warnings)
        }
        if let palette = dict["color_palette"] {
            Self.verifyColorPalette(palette, path: "elements[\(i)].color_palette", maxColors: Self.elementPaletteMax, warnings: &warnings)
        }
    }

    // ref: :317-336 (`_verify_color_palette`)
    private static func verifyColorPalette(_ value: OrderedJSONValue, path: String, maxColors: Int, warnings: inout [String]) {
        guard case .array(let items) = value else {
            warnings.append("\(path): expected a list")
            return
        }
        if items.count > maxColors {
            warnings.append("\(path): too many colors (\(items.count)), expected at most \(maxColors)")
            return
        }
        let hex = Set("0123456789ABCDEF")
        for (i, item) in items.enumerated() {
            if case .string(let c) = item, c.count == 7, c.hasPrefix("#"), c.dropFirst().allSatisfy({ hex.contains($0) }) {
                continue
            }
            let shown: String
            if case .string(let c) = item { shown = c } else { shown = "\(item)" }
            warnings.append("\(path)[\(i)]: '\(shown)' is not a valid #RRGGBB hex color")
        }
    }

    // ref: :338-354 (`_verify_bbox`); Python `isinstance(v, int)` is also true for booleans.
    private static func verifyBBox(index i: Int, bbox: OrderedJSONValue, warnings: inout [String]) {
        guard case .array(let items) = bbox, items.count == 4 else {
            warnings.append("elements[\(i)].bbox: expected [ymin, xmin, ymax, xmax]")
            return
        }
        var ints: [Int64] = []
        for item in items {
            switch item {
            case .integer(let v): ints.append(v)
            case .bool(let b): ints.append(b ? 1 : 0)
            default:
                warnings.append("elements[\(i)].bbox: all values must be int")
                return
            }
        }
        let (ymin, xmin, ymax, xmax) = (ints[0], ints[1], ints[2], ints[3])
        if !ints.allSatisfy({ bboxMin <= $0 && $0 <= bboxMax }) {
            warnings.append("elements[\(i)].bbox: values must be in [\(bboxMin), \(bboxMax)], got \(pyList(ints))")
        }
        if ymin > ymax { warnings.append("elements[\(i)].bbox: ymin (\(ymin)) > ymax (\(ymax))") }
        if xmin > xmax { warnings.append("elements[\(i)].bbox: xmin (\(xmin)) > xmax (\(xmax))") }
    }

    // MARK: helpers

    /// ref: :400-412 (`_check_key_order`)
    private static func checkKeyOrder(_ keys: [String], expected: [String], path: String, warnings: inout [String]) {
        let set = Set(expected)
        let present = keys.filter { set.contains($0) }
        if present != expected {
            warnings.append("\(path): key order is \(pyTuple(present)), expected \(pyTuple(expected))")
        }
        let extra = keys.filter { !set.contains($0) }
        if !extra.isEmpty {
            warnings.append("\(path): keys \(pyList(extra)) are not allowed in this context")
        }
    }

    /// ref: :414-422 (`_check_unknown_keys`)
    private static func checkUnknownKeys(_ keys: [String], known: Set<String>, path: String, warnings: inout [String]) {
        let unknown = keys.filter { !known.contains($0) }
        if !unknown.isEmpty {
            warnings.append("\(path): unknown keys \(pyList(unknown)) (not in schema)")
        }
    }

    /// `json.loads` keeps the last of duplicate keys.
    private static func lastWins(_ entries: [(String, OrderedJSONValue)]) -> [String: OrderedJSONValue] {
        var d: [String: OrderedJSONValue] = [:]
        for (k, v) in entries { d[k] = v }
        return d
    }

    private static func pyList(_ items: [String]) -> String { "[" + items.map { "'\($0)'" }.joined(separator: ", ") + "]" }
    private static func pyList(_ items: [Int64]) -> String { "[" + items.map(String.init).joined(separator: ", ") + "]" }
    private static func pyTuple(_ items: [String]) -> String {
        items.count == 1 ? "('\(items[0])',)" : "(" + items.map { "'\($0)'" }.joined(separator: ", ") + ")"
    }
}

extension OrderedJSONValue {
    /// `type(x).__name__` of the Python value `json.loads` would give.
    fileprivate var pythonTypeName: String { typeName }
}

/// The prompt rule of the pipeline: a prompt that starts with `{` is a JSON caption and is verified; anything else is a natural-language
/// prompt and is not checked. The prompt reaches the text encoder verbatim.
// ref: pipeline_ideogram4_6.py:797-821 (`_verify_prompts`), :889
public enum Ideogram46Caption {
    public static func issues(for prompt: String) -> [String] {
        guard prompt.drop(while: { $0.isWhitespace }).hasPrefix("{") else {  // ref: :815 (`prompt.lstrip().startswith("{")`)
            return []
        }
        return Ideogram46CaptionVerifier().verifyRaw(prompt)
    }

    /// Throws `Ideogram46Error.captionIssues` when a JSON caption has issues (`raise_on_caption_issues=True`).
    public static func validate(_ prompt: String) throws {
        let found = issues(for: prompt)
        if !found.isEmpty { throw Ideogram46Error.captionIssues(found) }
    }
}
