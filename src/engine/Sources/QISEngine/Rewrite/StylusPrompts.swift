import Foundation
import MLXLMCommon
import QuantumRewriting

/// The image and video side of Stylus's prompt format (QuantumStylus/docs/HF-USAGE.md): the target options, the per-target token budgets
/// and the anima repetition penalty. The system prompt and the `Target:` turn are `QuantumRewriting.StylusFormat`.
public enum StylusPrompts {
    /// The option part of the target line: the clip length of a video target, rounded to whole seconds (`5 s`);
    /// nil for the image targets or when the job carries no length.
    public static func options(target: RewriteTarget, durationSeconds: Double?) -> String? {
        guard target.isVideo, let durationSeconds, durationSeconds.isFinite else { return nil }
        return "\(max(1, Int(durationSeconds.rounded()))) s"
    }

    /// The user turn: the target line (`Target: ltx, 5 s`), one blank line, the idea.
    public static func userTurn(target: RewriteTarget, prompt: String, durationSeconds: Double? = nil) -> String {
        StylusFormat.userTurn(
            target: target.stylusName,
            options: options(target: target, durationSeconds: durationSeconds).map { [$0] } ?? [],
            idea: prompt
        )
    }

    /// The full message list of a Stylus rewrite (system prompt + `Target:` turn).
    public static func messages(target: RewriteTarget, prompt: String, durationSeconds: Double? = nil) -> [Chat.Message] {
        [.system(StylusFormat.systemPrompt), .user(userTurn(target: target, prompt: prompt, durationSeconds: durationSeconds))]
    }

    /// The token budget per target (HF-USAGE): 1,800 for the JSON-caption targets, 700 for the prose image targets, 1,100 for video.
    public static func maxTokens(for target: RewriteTarget) -> Int {
        switch target {
        case .qwen21, .ideogram46, .fibo2:
            return 1800
        case .ltx25, .wan22:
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