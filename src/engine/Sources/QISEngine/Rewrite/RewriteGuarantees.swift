import Foundation

public struct EnglishLanguageCheck: Equatable, Sendable {
    public let isEnglish: Bool
    public let enHits: Int
    public let frHits: Int

    public init(isEnglish: Bool, enHits: Int, frHits: Int) {
        self.isEnglish = isEnglish
        self.enHits = enHits
        self.frHits = frHits
    }
}

public enum RewriteVerificationResult: Equatable, Sendable {
    case valid(output: String)
    case invalid(reasons: [String])
}

/// Pure-function output guarantees for the prompt rewriter:
/// 1. Strip a single surrounding markdown code fence before verifying.
/// 2. Reject `<think>` leaks, residual fences, or conversational preambles.
/// 3. Ideogram 4.6 captions pass `Ideogram46CaptionVerifier` and are normalized.
/// 4. Qwen-Image 2.1 `{"rewritten_prompt": ...}` JSON wrapper is unwrapped cleanly.
/// 5. Every quoted string (`"…"`, `“…”`, `«…»`) in the user prompt appears verbatim in the output.
/// 6. Output is in English (exact stop-word check from `tools/bench/enhance_eval.py`).
public enum RewriteGuarantees {
    /// Exact stop-word sets from `tools/bench/enhance_eval.py`.
    public static let enStopwords: Set<String> = [
        "the", "and", "of", "in", "a", "an", "with", "on", "to", "from", "is", "are",
        "at", "by", "for", "that", "this", "its", "their", "as", "into", "over",
        "across", "beneath", "above", "through", "soft", "warm", "light", "dark",
        "background", "foreground", "surface", "wooden", "stone", "glass", "shadow",
    ]

    public static let frStopwords: Set<String> = [
        "le", "la", "les", "un", "une", "des", "du", "de", "dans", "sur", "avec",
        "pour", "par", "est", "sont", "au", "aux", "qui", "que", "ce", "cette",
        "ces", "son", "sa", "ses", "leur", "leurs", "entre", "sous", "vers",
        "lumière", "ombre", "pierre", "bois", "verre", "matin", "pluie", "ciel",
    ]

    private static let alphaWordRegex = try! NSRegularExpression(pattern: #"[a-zA-ZÀ-ÿ]+"#)
    private static let surroundingFenceRegex = try! NSRegularExpression(
        pattern: #"^```[a-zA-Z0-9_-]*[ \t]*\r?\n([\s\S]*?)\r?\n```$"#
    )
    private static let inlineFenceRegex = try! NSRegularExpression(
        pattern: #"^```[a-zA-Z0-9_-]*[ \t]+([\s\S]*?)[ \t]*```$"#
    )
    private static let quotedStraightRegex = try! NSRegularExpression(pattern: #""([^"\r\n]+)""#)
    private static let quotedCurlyRegex = try! NSRegularExpression(pattern: #"\u201C([^\u201D\r\n]+)\u201D"#)
    private static let quotedGuillemetRegex = try! NSRegularExpression(pattern: #"«([^»\r\n]+)»"#)

    private static let preamblePrefixes: [String] = [
        "here is ",
        "here's ",
        "sure,",
        "sure!",
        "certainly,",
        "of course,",
        "expanded prompt:",
        "rewritten prompt:",
        "enhanced prompt:",
        "output:",
    ]

    /// Strips a single surrounding markdown code fence (` ```...``` `) if present, and trims whitespace.
    public static func stripSingleCodeFence(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let fullRange = NSRange(trimmed.startIndex ..< trimmed.endIndex, in: trimmed)
        if let m = surroundingFenceRegex.firstMatch(in: trimmed, range: fullRange),
           m.numberOfRanges >= 2,
           let innerRange = Range(m.range(at: 1), in: trimmed)
        {
            return String(trimmed[innerRange]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let m = inlineFenceRegex.firstMatch(in: trimmed, range: fullRange),
           m.numberOfRanges >= 2,
           let innerRange = Range(m.range(at: 1), in: trimmed)
        {
            return String(trimmed[innerRange]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return trimmed
    }

    /// Extracts every quoted string in `"…"`, `“…”`, and `«…»` from the user prompt (in order, deduplicated).
    public static func extractQuotedStrings(from userPrompt: String) -> [String] {
        var found: [(location: Int, text: String)] = []
        let fullRange = NSRange(userPrompt.startIndex ..< userPrompt.endIndex, in: userPrompt)

        for regex in [quotedStraightRegex, quotedCurlyRegex, quotedGuillemetRegex] {
            let matches = regex.matches(in: userPrompt, range: fullRange)
            for match in matches {
                guard match.numberOfRanges >= 2,
                      let innerRange = Range(match.range(at: 1), in: userPrompt)
                else { continue }
                var inner = String(userPrompt[innerRange])
                if regex === quotedGuillemetRegex {
                    // French guillemets routinely include thin/regular interior spaces: « BONJOUR » -> BONJOUR
                    inner = inner.trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "\u{00A0}\u{202F}")))
                } else {
                    inner = inner.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                if !inner.isEmpty {
                    found.append((match.range.location, inner))
                }
            }
        }

        found.sort { $0.location < $1.location }
        var seen = Set<String>()
        var result: [String] = []
        for item in found {
            if seen.insert(item.text).inserted {
                result.append(item.text)
            }
        }
        return result
    }

    /// Returns any quoted strings from `userPrompt` missing verbatim (case-sensitive) from `output`.
    public static func missingQuotedStrings(userPrompt: String, output: String) -> [String] {
        let required = extractQuotedStrings(from: userPrompt)
        guard !required.isEmpty else { return [] }
        return required.filter { !output.contains($0) }
    }

    /// Exact port of `tools/bench/enhance_eval.py:is_english_output`.
    public static func isEnglishOutput(_ text: String) -> EnglishLanguageCheck {
        let lowered = text.lowercased()
        let fullRange = NSRange(lowered.startIndex ..< lowered.endIndex, in: lowered)
        let matches = alphaWordRegex.matches(in: lowered, range: fullRange)

        var enHits = 0
        var frHits = 0
        for match in matches {
            guard let r = Range(match.range, in: lowered) else { continue }
            let word = String(lowered[r])
            if enStopwords.contains(word) { enHits += 1 }
            if frStopwords.contains(word) { frHits += 1 }
        }
        let isEn = (enHits >= 2 && enHits > frHits * 2) || (enHits >= 1 && frHits == 0)
        return EnglishLanguageCheck(isEnglish: isEn, enHits: enHits, frHits: frHits)
    }

    /// Detects `<think>` tags, residual markdown code fences, or conversational preambles.
    public static func detectFenceOrPreamble(_ text: String) -> String? {
        if text.contains("<think>") || text.contains("</think>") {
            return "output contains <think> reasoning tags"
        }
        if text.contains("```") {
            return "output contains markdown code fences"
        }
        let lowered = text.lowercased()
        for prefix in preamblePrefixes {
            if lowered.hasPrefix(prefix) {
                return "output begins with conversational preamble ('\(prefix.trimmingCharacters(in: .whitespaces))')"
            }
        }
        return nil
    }

    /// Unwraps Qwen-Image 2.1's `{"rewritten_prompt": "...", "wh_ratio": "..."}` JSON wrapper when present.
    public static func unwrapQwen21Output(_ cleaned: String) -> (text: String?, error: String?) {
        guard cleaned.hasPrefix("{") else {
            return (cleaned, nil)
        }
        guard let data = cleaned.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any],
              let rewritten = obj["rewritten_prompt"] as? String
        else {
            return (nil, "invalid qwen21 JSON wrapper: expected {\"rewritten_prompt\": \"...\"}")
        }
        let trimmed = rewritten.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return (nil, "qwen21 JSON field 'rewritten_prompt' is empty")
        }
        return (trimmed, nil)
    }

    /// The caption as one compact JSON line with its key order kept (`json.dumps(ensure_ascii=False, separators=(",", ":"))`); the text
    /// itself when it does not parse (a caption that passed its verifier always does).
    public static func ideogramCompactCaption(_ jsonText: String) -> String {
        var parser = OrderedJSONParser(jsonText.trimmingCharacters(in: .whitespacesAndNewlines))
        guard let parsed = try? parser.parse() else { return jsonText }
        return parsed.serializedCompact()
    }

    /// Extracts human-readable prose fields from an Ideogram JSON caption for language verification.
    public static func ideogramProseForLanguageCheck(_ jsonText: String) -> String {
        guard let data = jsonText.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any]
        else {
            return jsonText
        }
        var parts: [String] = []
        if let hld = obj["high_level_description"] as? String {
            parts.append(hld)
        }
        if let comp = obj["compositional_deconstruction"] as? [String: Any] {
            if let bg = comp["background"] as? String {
                parts.append(bg)
            }
            if let elements = comp["elements"] as? [[String: Any]] {
                for el in elements {
                    if let desc = el["desc"] as? String {
                        parts.append(desc)
                    }
                }
            }
        }
        return parts.isEmpty ? jsonText : parts.joined(separator: " ")
    }

    /// Extracts human-readable prose fields from a Fibo 2.0 VGL JSON caption for language verification.
    public static func fibo2ProseForLanguageCheck(_ jsonText: String) -> String {
        guard let data = jsonText.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any]
        else {
            return jsonText
        }
        var parts: [String] = []
        if let sd = obj["short_description"] as? String {
            parts.append(sd)
        }
        if let bg = obj["background_setting"] as? String {
            parts.append(bg)
        }
        if let ctx = obj["context"] as? String {
            parts.append(ctx)
        }
        if let objects = obj["objects"] as? [[String: Any]] {
            for item in objects {
                if let desc = item["description"] as? String {
                    parts.append(desc)
                }
            }
        }
        return parts.isEmpty ? jsonText : parts.joined(separator: " ")
    }

    /// Verifies all guarantees for a single rewriter output.
    public static func verify(
        target: RewriteTarget,
        userPrompt: String,
        rawOutput: String
    ) -> RewriteVerificationResult {
        let stripped = stripSingleCodeFence(rawOutput)
        guard !stripped.isEmpty else {
            return .invalid(reasons: ["rewriter produced empty output"])
        }

        if let fenceOrPreamble = detectFenceOrPreamble(stripped) {
            return .invalid(reasons: [fenceOrPreamble])
        }

        var reasons: [String] = []
        let finalOutput: String
        let englishCheckText: String

        switch target {
        case .ideogram46:
            let captionErrors = Ideogram46CaptionVerifier().verifyRaw(stripped)
            if !captionErrors.isEmpty {
                return .invalid(reasons: captionErrors)
            }
            finalOutput = ideogramCompactCaption(stripped)
            englishCheckText = ideogramProseForLanguageCheck(finalOutput)

        case .fibo2:
            let verifier = Fibo2CaptionVerifier()
            let captionErrors = verifier.verifyRaw(stripped)
            if !captionErrors.isEmpty {
                return .invalid(reasons: captionErrors)
            }
            finalOutput = Fibo2PromptFormat.formatPrompt(stripped)
            englishCheckText = fibo2ProseForLanguageCheck(finalOutput)

        case .qwen21:
            let unwrapped = unwrapQwen21Output(stripped)
            if let err = unwrapped.error {
                return .invalid(reasons: [err])
            }
            let text = unwrapped.text ?? stripped
            if let innerFence = detectFenceOrPreamble(text) {
                return .invalid(reasons: [innerFence])
            }
            finalOutput = text
            englishCheckText = text

        case .krea2, .flux3, .h3image, .anima, .moss, .ltx25:
            finalOutput = stripped
            englishCheckText = stripped
        }

        let missingQuotes = missingQuotedStrings(userPrompt: userPrompt, output: finalOutput)
        if !missingQuotes.isEmpty {
            let formatted = missingQuotes.map { "\"\($0)\"" }.joined(separator: ", ")
            reasons.append("missing verbatim quoted text from user prompt: \(formatted)")
        }

        let lang = isEnglishOutput(englishCheckText)
        if !lang.isEnglish {
            reasons.append("output is not in English (en_hits=\(lang.enHits), fr_hits=\(lang.frHits))")
        }

        if reasons.isEmpty {
            return .valid(output: finalOutput)
        }
        return .invalid(reasons: reasons)
    }

    /// Builds the follow-up user message for the single retry carrying the exact validation errors.
    public static func buildRetryMessage(target: RewriteTarget, reasons: [String]) -> String {
        let summary = reasons.map { "- \($0)" }.joined(separator: "\n")
        switch target {
        case .ideogram46:
            return """
            Your JSON caption failed validation with these errors:
            \(summary)

            Output ONLY the corrected, strictly valid JSON object in English with exact key order, \
            all quoted text from the user prompt preserved verbatim, no markdown code fences, and no extra commentary.
            """
        case .fibo2:
            return """
            Your Fibo 2.0 VGL JSON caption failed validation with these errors:
            \(summary)

            Output ONLY the corrected, strictly valid Fibo 2.0 VGL JSON object in English containing all required fields \
            (short_description, background_setting, lighting, aesthetics, context), no unknown keys, \
            all quoted text from the user prompt preserved verbatim, no markdown code fences, and no extra commentary.
            """
        case .qwen21:
            return """
            Your output failed validation with these errors:
            \(summary)

            Output ONLY the corrected strictly valid single-line JSON object {"rewritten_prompt": "...", "wh_ratio": "..."} \
            in English, preserving any quoted text from the user prompt verbatim, with no markdown code fences and no preamble.
            """
        case .krea2, .flux3, .h3image, .anima, .moss, .ltx25:
            return """
            Your output failed validation with these errors:
            \(summary)

            Output ONLY the corrected expanded prompt in English, preserving any quoted text from the user prompt verbatim, \
            with no markdown code fences, no preamble, and no commentary.
            """
        }
    }
}
