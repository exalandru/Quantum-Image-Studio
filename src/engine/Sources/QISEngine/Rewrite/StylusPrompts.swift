import Foundation
import MLXLMCommon

/// The prompt format a rewriter session serves. It is detected from the model's files (the `stylus.json` marker),
/// never from the job's model id: one job shape serves both rewriters.
public enum PromptFormat: Equatable, Sendable {
    /// The store Gemma rewriter: the detailed per-target system prompts of `Resources/rewrite/` (today's path).
    case gemma
    /// Stylus: one verbatim system prompt and a `Target:` line in the user turn (QuantumStylus/docs/HF-USAGE.md).
    case stylus
}

/// The `stylus.json` marker a Stylus weights folder ships (`{"model":…, "version":…, "promptFormat":…}`).
public struct StylusMarker: Equatable, Sendable {
    /// The marker's file name inside the model folder; a store job carries it as `model/stylus.json`.
    public static let fileName = "stylus.json"
    /// The only prompt format value this engine serves.
    public static let supportedPromptFormat = 1

    public let model: String
    public let version: String
    public let promptFormat: Int

    public init(model: String, version: String, promptFormat: Int) {
        self.model = model
        self.version = version
        self.promptFormat = promptFormat
    }

    /// Parses marker bytes; anything else is an error.
    public static func parse(data: Data) throws -> StylusMarker {
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = obj["model"] as? String, !model.isEmpty,
              let promptFormat = obj["promptFormat"] as? Int
        else {
            throw StylusMarkerError.invalid
        }
        let version = (obj["version"] as? String) ?? ""
        return StylusMarker(model: model, version: version, promptFormat: promptFormat)
    }

    /// Reads the marker at `url`; nil when the file is absent (the Gemma format).
    public static func load(from url: URL?) throws -> StylusMarker? {
        guard let url, FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try parse(data: Data(contentsOf: url))
    }
}

public enum StylusMarkerError: Error, LocalizedError, Equatable {
    case invalid
    case unknownPromptFormat(Int)

    public var errorDescription: String? {
        switch self {
        case .invalid:
            return "'stylus.json' is not a valid marker (expected {\"model\": …, \"version\": …, \"promptFormat\": …})"
        case .unknownPromptFormat(let value):
            return "'stylus.json' names promptFormat \(value); this engine serves promptFormat \(StylusMarker.supportedPromptFormat)"
        }
    }
}

/// Stylus's prompt format (QuantumStylus/docs/HF-USAGE.md): the verbatim system prompt, the `Target:` user turn,
/// the per-target token budgets and the anima repetition penalty.
public enum StylusPrompts {
    /// The system prompt, verbatim: Stylus was trained on exactly this text.
    public static let systemPrompt = "You are Stylus, a prompt rewriter for generative models. The first line names the target model and its options; rewrite the request that follows into the prompt that model expects. Output only that prompt."

    /// The option part of the target line: the clip length of a video target, rounded to whole seconds (`5 s`);
    /// nil for the image targets or when the job carries no length.
    public static func options(target: RewriteTarget, durationSeconds: Double?) -> String? {
        guard target == .ltx25, let durationSeconds, durationSeconds.isFinite else { return nil }
        return "\(max(1, Int(durationSeconds.rounded()))) s"
    }

    /// The user turn: the target line (`Target: ltx, 5 s`), one blank line, the idea.
    public static func userTurn(target: RewriteTarget, prompt: String, durationSeconds: Double? = nil) -> String {
        let line = [target.stylusName, options(target: target, durationSeconds: durationSeconds)]
            .compactMap { $0 }
            .joined(separator: ", ")
        return "Target: \(line)\n\n\(prompt)"
    }

    /// The full message list of a Stylus rewrite (system prompt + `Target:` turn).
    public static func messages(target: RewriteTarget, prompt: String, durationSeconds: Double? = nil) -> [Chat.Message] {
        [.system(systemPrompt), .user(userTurn(target: target, prompt: prompt, durationSeconds: durationSeconds))]
    }

    /// The token budget per target (HF-USAGE): 1,800 for the JSON-caption targets, 700 for the prose image targets, 1,100 for video.
    public static func maxTokens(for target: RewriteTarget) -> Int {
        switch target {
        case .qwen21, .ideogram46, .fibo2:
            return 1800
        case .ltx25:
            return 1100
        case .krea2, .flux3, .h3image, .anima, .moss:
            return 700
        }
    }

    /// The `anima`-only repetition penalty (1.1 over the last 64 tokens, HF-USAGE); nil for every other target.
    public static func repetitionPenalty(for target: RewriteTarget) -> (penalty: Float, contextSize: Int)? {
        target == .anima ? (1.1, 64) : nil
    }
}