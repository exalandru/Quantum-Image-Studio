import Foundation

/// Image-model targets supported by `qis-engine` `rewrite`.
public enum RewriteTarget: String, CaseIterable, Codable, Equatable, Sendable {
    case krea2 = "krea2"
    case qwen21 = "qwen21"
    case flux3 = "flux3"
    case h3image = "h3image"
    case anima = "anima"
    case ideogram46 = "ideogram46"
    case fibo2 = "fibo2"
    case moss = "moss"
    /// LTX-2.5 video (the `ltx25` family): the official LTX enhancer prompt, Stylus target `ltx`.
    case ltx25 = "ltx25"
    /// Wan 2.2 video (the `wan22` family: TI2V-5B, I2V-A14B Lightning, T2V-A14B), Stylus target `wan`.
    case wan22 = "wan22"

    public static let allNames: [String] = allCases.map(\.rawValue)

    /// Video targets take the clip length as a Stylus option.
    public var isVideo: Bool { self == .ltx25 || self == .wan22 }

    /// Template filename under `Resources/rewrite/` (without `.txt`).
    public var templateName: String {
        switch self {
        case .krea2, .flux3, .h3image, .moss:
            return "general"
        case .qwen21:
            return "qwen21"
        case .anima:
            return "anima"
        case .ideogram46:
            return "ideogram46-caption"
        case .fibo2:
            return "fibo2"
        case .ltx25:
            return "ltx25"
        case .wan22:
            return "wan22"
        }
    }

    /// The target name Stylus expects for this target (QuantumStylus/docs/HF-USAGE.md target table).
    public var stylusName: String {
        switch self {
        case .krea2:
            return "krea-2"
        case .qwen21:
            return "qwen-image-2.1"
        case .flux3:
            return "flux-3-klein"
        case .h3image:
            return "minimax-h3-image"
        case .anima:
            return "anima"
        case .ideogram46:
            return "ideogram-4.6"
        case .fibo2:
            return "fibo-2"
        case .moss:
            return "moss-image"
        case .ltx25:
            return "ltx"
        case .wan22:
            return "wan"
        }
    }

    /// Whether the QDS medium/register rule applies to this target's system prompt.
    public var usesRegisterRule: Bool {
        switch self {
        case .krea2, .flux3, .h3image, .moss:
            return true
        case .qwen21, .anima, .ideogram46, .fibo2, .ltx25, .wan22:
            return false
        }
    }

    /// Maximum generation tokens per target (matching `tools/bench/enhance_eval.py`).
    public var maxTokens: Int {
        switch self {
        case .krea2, .flux3, .h3image, .moss:
            return 320
        case .qwen21:
            return 850
        case .anima:
            return 384
        case .ideogram46:
            return 768
        case .fibo2:
            return 900
        case .wan22:
            return 400 // the official Wan extender asks for 60-200 words
        case .ltx25:
            return 600 // max_new_tokens of the official LTX enhance helper (GEMMA4_ENHANCE_GENERATION_KWARGS in Lightricks/LTX-2)
        }
    }

    /// Deterministic decoding temperature for the initial attempt (matching `enhance_eval.py`).
    public var temperature: Float {
        switch self {
        case .ideogram46, .fibo2:
            return 0.4
        case .ltx25:
            return 0 // the official enhancer is greedy (do_sample False)
        case .krea2, .qwen21, .flux3, .h3image, .anima, .moss, .wan22:
            return 0.6
        }
    }

    /// Lower temperature used on the single guarantee-failure retry.
    public var retryTemperature: Float {
        0.2
    }

    public var topP: Float {
        0.9
    }

    public var seed: UInt64 {
        42
    }

    public var retrySeed: UInt64 {
        43
    }
}

public enum RewritePromptsError: Error, LocalizedError, Equatable {
    case templateNotFound(name: String, searched: [String])

    public var errorDescription: String? {
        switch self {
        case .templateNotFound(let name, let searched):
            return "Rewrite system prompt '\(name).txt' not found (searched: \(searched.joined(separator: ", ")))"
        }
    }
}

/// Canonical system-prompt loading and QDS register-rule builder shared by `qis-engine` and `qis-rewrite`.
public enum RewritePrompts {
    public static let opticsPhotographic = "Name one lens, matching that distance."
    public static let opticsOther = "A camera belongs to a photographic medium only."

    private static let photographicRegex = try! NSRegularExpression(
        pattern: #"\b(?:photo\w*|film|dslr|slr|camera|lens|cinemat\w*|polaroid|daguerreotype)\b"#,
        options: [.caseInsensitive]
    )

    private static let registerMarkersRegex = try! NSRegularExpression(
        pattern: #"\b(?:styl(?:e|es|ed|ised|ized)|aesthetic|paint(?:ing|ings)|illustration|illustrated|drawing|sketch(?:es)?|print|engraving|etching|woodcut|woodblock|linocut|lithograph|screenprint|collage|montage|mosaic|fresco|mural|photo|photos|photograph(?:s|y|ic)?|photoreal(?:istic)?|render|renders|rendered|rendering|cgi|3d|art|artwork|comic|comics|animation|anime|manga|cel|vector|watercolou?r|gouache|acrylic|tempera|impasto|airbrush(?:ed)?|ink|charcoal|graphite|pastel|crayon)\b"#,
        options: [.caseInsensitive]
    )

    private static let clauseSplitRegex = try! NSRegularExpression(
        pattern: #"(\s*[,;:]\s*|\s*[—–]+\s*|\s*[.!?]+\s+)"#
    )

    /// Exact port of QDS `src/server/qds/rewrite/prompt.py:declared_register` (and `enhance_eval.py`).
    public static func declaredRegister(in prompt: String) -> String? {
        let clauses = splitWithCapturingDelimiters(prompt, regex: clauseSplitRegex)
        var spans: [String] = []
        for clause in clauses {
            let range = NSRange(clause.startIndex ..< clause.endIndex, in: clause)
            if registerMarkersRegex.firstMatch(in: clause, range: range) != nil {
                let normalized = clause
                    .split(whereSeparator: { $0.isWhitespace })
                    .joined(separator: " ")
                if !normalized.isEmpty {
                    spans.append(normalized)
                }
            }
        }
        let joined = spans.joined(separator: ", ")
        guard !joined.isEmpty else { return nil }
        return String(joined.prefix(100))
    }

    /// Builds the full system prompt for `target` and `userPrompt`, applying the QDS register rule when appropriate.
    public static func buildSystemPrompt(
        target: RewriteTarget,
        userPrompt: String,
        promptsDirectory: URL? = nil
    ) throws -> String {
        let base = try loadTemplate(named: target.templateName, promptsDirectory: promptsDirectory)
        return applyRegisterRule(basePrompt: base, target: target, userPrompt: userPrompt)
    }

    /// Pure function applying the QDS register rule to a loaded template.
    public static func applyRegisterRule(
        basePrompt: String,
        target: RewriteTarget,
        userPrompt: String
    ) -> String {
        guard target.usesRegisterRule, let reg = declaredRegister(in: userPrompt) else {
            return basePrompt
        }
        let range = NSRange(reg.startIndex ..< reg.endIndex, in: reg)
        let isPhotographic = photographicRegex.firstMatch(in: reg, range: range) != nil
        let optics = isPhotographic ? opticsPhotographic : opticsOther
        return basePrompt
            + "\n\n"
            + "The user named the medium themselves, in these words: \(reg). Those "
            + "words must appear in your output unchanged, and the scene must be described "
            + "the way that medium makes an image: its marks, its materials, its surface. "
            + optics
    }

    /// Resolves and loads `<name>.txt` from the canonical engine prompts directory.
    public static func loadTemplate(named name: String, promptsDirectory: URL? = nil) throws -> String {
        let fm = FileManager.default
        let candidates = candidatePromptDirectories(explicit: promptsDirectory)
        for dir in candidates {
            let fileURL = dir.appendingPathComponent("\(name).txt", isDirectory: false)
            if fm.fileExists(atPath: fileURL.path) {
                let text = try String(contentsOf: fileURL, encoding: .utf8)
                return text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        throw RewritePromptsError.templateNotFound(name: name, searched: candidates.map(\.path))
    }

    /// Search order:
    /// 1. Explicit directory argument
    /// 2. `QIS_REWRITE_PROMPTS_DIR` environment variable
    /// 3. App bundle resources: `<executable>/../Resources/rewrite`
    /// 4. Source tree: `src/engine/Resources/rewrite` (relative to `#filePath`)
    public static func candidatePromptDirectories(explicit: URL? = nil) -> [URL] {
        var dirs: [URL] = []
        if let explicit {
            dirs.append(explicit)
        }
        if let envDir = ProcessInfo.processInfo.environment["QIS_REWRITE_PROMPTS_DIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !envDir.isEmpty
        {
            dirs.append(URL(fileURLWithPath: envDir, isDirectory: true))
        }
        if let execPath = CommandLine.arguments.first, !execPath.isEmpty {
            let execURL = URL(fileURLWithPath: execPath).resolvingSymlinksInPath()
            let bundleRes = execURL
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("Resources/rewrite", isDirectory: true)
            dirs.append(bundleRes)
        }
        // Source-tree fallback: Sources/QISEngine/Rewrite/RewritePrompts.swift -> src/engine/Resources/rewrite
        let sourceFallback = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // Rewrite
            .deletingLastPathComponent() // QISEngine
            .deletingLastPathComponent() // Sources
            .deletingLastPathComponent() // engine
            .appendingPathComponent("Resources/rewrite", isDirectory: true)
        dirs.append(sourceFallback)
        return dirs
    }

    private static func splitWithCapturingDelimiters(_ text: String, regex: NSRegularExpression) -> [String] {
        let fullRange = NSRange(text.startIndex ..< text.endIndex, in: text)
        let matches = regex.matches(in: text, range: fullRange)
        if matches.isEmpty {
            return [text]
        }
        var parts: [String] = []
        var cursor = text.startIndex
        for match in matches {
            guard let range = Range(match.range, in: text) else { continue }
            parts.append(String(text[cursor ..< range.lowerBound]))
            parts.append(String(text[range]))
            cursor = range.upperBound
        }
        parts.append(String(text[cursor ..< text.endIndex]))
        return parts
    }
}
