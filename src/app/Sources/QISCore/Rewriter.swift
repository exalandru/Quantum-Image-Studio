import Foundation

/// The local prompt rewriter component (Gemma 4 E4B, Apache-2.0). It is a store model (`gemma-4-e4b-it`), not a model in
/// the diffusion model picker; the Models sheet installs it, the engine's `rewrite` op reads it.
public enum Rewriter {
    public static let storeModelId = "gemma-4-e4b-it"
    public static let displayName = "Gemma 4 E4B"
}

// MARK: - Custom rewriter folder (developer setting)

/// The developer's custom rewriter folder (Settings → "Use custom rewriter"): any local MLX text-model folder, turned
/// into the same job shape the store produces. The engine detects the prompt format from the folder's `stylus.json`
/// marker; the job's model id is `custom-rewriter`. The setting persists in UserDefaults (the keys below).
public enum CustomRewriterFolder {
    public static let modelId = "custom-rewriter"
    /// UserDefaults key: the toggle is on (the store Gemma is not required while it is).
    public static let enabledKey = "qis.rewriter.customEnabled"
    /// UserDefaults key: the folder path (remembered while the toggle is off).
    public static let folderKey = "qis.rewriter.customFolder"

    /// The tokenizer/template/generation files the job carries under `tokenizer/` (only the ones the folder has).
    static let tokenizerFileNames = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]

    /// The files that go under `model/` next to `config.json` and the weights.
    static let extraModelFileNames = ["model.safetensors.index.json", "stylus.json"]

    /// The job's `weights` for the folder: `model/config.json`, every `*.safetensors`, the safetensors index and the
    /// `stylus.json` marker under `model/`; `tokenizer/…` for the tokenizer files present. The bits / groupSize are
    /// the folder `config.json`'s `quantization.bits` / `quantization.group_size` (0 / 0 when it carries none).
    /// A folder missing what loading needs throws a clear error.
    public static func engineWeights(folder: URL) throws -> EngineWeights {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw CustomRewriterFolderError.notAFolder(folder.path)
        }
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        guard names.contains("config.json") else {
            throw CustomRewriterFolderError.missingFile("config.json", inFolder: folder.path)
        }
        let safetensors = names.filter { $0.hasSuffix(".safetensors") }.sorted()
        guard !safetensors.isEmpty else {
            throw CustomRewriterFolderError.missingFile("*.safetensors", inFolder: folder.path)
        }
        for required in ["tokenizer.json", "tokenizer_config.json"] where !names.contains(required) {
            throw CustomRewriterFolderError.missingFile(required, inFolder: folder.path)
        }

        // The quantization facts come from the folder's config.json; a folder without one is not quantized.
        var bits = 0
        var groupSize = 0
        if let configData = try? Data(contentsOf: folder.appendingPathComponent("config.json")),
           let config = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
           let quantization = config["quantization"] as? [String: Any]
        {
            bits = (quantization["bits"] as? Int) ?? 0
            groupSize = (quantization["group_size"] as? Int) ?? 0
        }

        var files: [String: String] = ["model/config.json": folder.appendingPathComponent("config.json").path]
        for name in safetensors + names.filter({ extraModelFileNames.contains($0) }) {
            files["model/" + name] = folder.appendingPathComponent(name).path
        }
        for name in tokenizerFileNames where names.contains(name) {
            files["tokenizer/" + name] = folder.appendingPathComponent(name).path
        }

        let variant = bits > 0 ? "q\(bits)" : "native"
        return EngineWeights(models: [EngineModelWeights(
            modelId: modelId, variant: variant, bits: bits, groupSize: groupSize, files: files)])
    }
}

public enum CustomRewriterFolderError: Error, LocalizedError, Equatable {
    case notAFolder(String)
    case missingFile(String, inFolder: String)

    public var errorDescription: String? {
        switch self {
        case .notAFolder(let path):
            return "The custom rewriter folder is not a folder: \(path)"
        case .missingFile(let name, let folder):
            return "The custom rewriter folder has no \(name): \(folder)"
        }
    }
}

// MARK: - Ideogram Caption Helpers (App-side detection & readable display)

public struct IdeogramCaptionElement: Equatable, Sendable {
    public let type: String
    public let text: String?
    public let desc: String
}

public struct IdeogramCaptionSummary: Equatable, Sendable {
    public let highLevelDescription: String?
    public let styleFields: [(label: String, value: String)]
    public let background: String
    public let elements: [IdeogramCaptionElement]
    public let prettyJSON: String

    public static func == (lhs: IdeogramCaptionSummary, rhs: IdeogramCaptionSummary) -> Bool {
        lhs.highLevelDescription == rhs.highLevelDescription
            && lhs.background == rhs.background
            && lhs.elements == rhs.elements
            && lhs.prettyJSON == rhs.prettyJSON
            && lhs.styleFields.count == rhs.styleFields.count
            && zip(lhs.styleFields, rhs.styleFields).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
    }
}

/// Lightweight Ideogram JSON caption detection and display helper for `QISCore` / `QISUI`.
public enum IdeogramCaptionHelper {
    /// Returns `true` iff `prompt` is already a valid Ideogram structured JSON caption (text-to-image schema)
    /// (used to pass through JSON captions verbatim without re-running the rewriter).
    public static func isValidCaptionJSON(_ prompt: String) -> Bool {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("{"), trimmed.hasSuffix("}"),
              let data = trimmed.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any]
        else {
            return false
        }

        let knownTopKeys: Set<String> = [
            "high_level_description",
            "style_description",
            "compositional_deconstruction",
        ]
        if !Set(obj.keys).isSubset(of: knownTopKeys) {
            return false
        }
        if let hld = obj["high_level_description"], !(hld is String) {
            return false
        }
        if let styleRaw = obj["style_description"] {
            guard let style = styleRaw as? [String: Any] else { return false }
            let hasPhoto = style["photo"] is String
            let hasArt = style["art_style"] is String
            if hasPhoto == hasArt { return false }
        }
        guard let comp = obj["compositional_deconstruction"] as? [String: Any],
              comp["background"] is String,
              let elements = comp["elements"] as? [[String: Any]]
        else {
            return false
        }
        for el in elements {
            guard let type = el["type"] as? String,
                  (type == "obj" || type == "text"),
                  el["desc"] is String
            else {
                return false
            }
            if type == "text", !(el["text"] is String) {
                return false
            }
        }
        return true
    }

    /// Parses a valid Ideogram JSON caption into readable summary fields plus formatted JSON.
    public static func parseSummary(from rawText: String) -> IdeogramCaptionSummary? {
        guard isValidCaptionJSON(rawText),
              let data = rawText.trimmingCharacters(in: .whitespacesAndNewlines).data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let comp = obj["compositional_deconstruction"] as? [String: Any],
              let background = comp["background"] as? String,
              let rawElements = comp["elements"] as? [[String: Any]]
        else {
            return nil
        }

        let hld = obj["high_level_description"] as? String
        var styleFields: [(String, String)] = []
        if let style = obj["style_description"] as? [String: Any] {
            let ordered: [(String, String)] = [
                ("aesthetics", "Aesthetics"),
                ("lighting", "Lighting"),
                ("medium", "Medium"),
                ("photo", "Photo"),
                ("art_style", "Art style"),
            ]
            for (key, label) in ordered {
                if let val = style[key] as? String, !val.isEmpty {
                    styleFields.append((label, val))
                }
            }
        }

        let elements = rawElements.compactMap { el -> IdeogramCaptionElement? in
            guard let type = el["type"] as? String, let desc = el["desc"] as? String else { return nil }
            return IdeogramCaptionElement(type: type, text: el["text"] as? String, desc: desc)
        }

        let pretty: String
        if let prettyData = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .withoutEscapingSlashes]),
           let s = String(data: prettyData, encoding: .utf8)
        {
            pretty = s
        } else {
            pretty = rawText
        }

        return IdeogramCaptionSummary(
            highLevelDescription: hld,
            styleFields: styleFields,
            background: background,
            elements: elements,
            prettyJSON: pretty
        )
    }
}
