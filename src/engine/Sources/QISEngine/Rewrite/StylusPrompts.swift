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

    /// The fixed English note appended to the idea (user turn only; the Stylus system prompt stays verbatim) when the clip's subject comes
    /// from reference images the rewriter cannot see (`referenceSubject`, SkyReels R2V). It keeps Stylus from inventing the subject's look.
    /// No examples and no double quotes on purpose: examples ("the fox") leaked into unrelated rewrites, and the quoted-text guarantee
    /// would demand them verbatim in the output.
    public static let referenceSubjectInstruction =
        "The subject comes from reference images the reader cannot see: refer to it only in the words of the idea, and never describe or add its appearance, species, age, clothing, hair or colours; describe action, motion, camera, setting and light."

    /// The idea as the user turn carries it: unchanged, or followed by one blank line and `referenceSubjectInstruction`.
    public static func idea(_ prompt: String, referenceSubject: Bool) -> String {
        referenceSubject ? prompt + "\n\n" + referenceSubjectInstruction : prompt
    }

    /// The user turn: the target line (`Target: ltx, 5 s`), one blank line, the idea.
    public static func userTurn(
        target: RewriteTarget, prompt: String, durationSeconds: Double? = nil, referenceSubject: Bool = false
    ) -> String {
        StylusFormat.userTurn(
            target: target.stylusName,
            options: options(target: target, durationSeconds: durationSeconds).map { [$0] } ?? [],
            idea: idea(prompt, referenceSubject: referenceSubject)
        )
    }

    /// The full message list of a Stylus rewrite (system prompt + `Target:` turn).
    public static func messages(
        target: RewriteTarget, prompt: String, durationSeconds: Double? = nil, referenceSubject: Bool = false
    ) -> [Chat.Message] {
        [.system(StylusFormat.systemPrompt), .user(userTurn(target: target, prompt: prompt, durationSeconds: durationSeconds, referenceSubject: referenceSubject))]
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