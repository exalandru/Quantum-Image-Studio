import Foundation

/// What the user is told when quitting would throw something away.
public struct QuitPrompt: Equatable, Sendable {
    public var message: String
    public var detail: String
}

/// Quit with outputs held by the content filter (ADR 0008): they live in memory and in the quarantine folder only, and are
/// discarded at quit. Pure decision; `AppModel.terminateReply` is its runtime caller.
public enum QuitGuard {
    /// nil: nothing would be lost, quit without a question. Otherwise the confirmation to show (buttons: Quit / Cancel).
    /// `runningJobs` only changes the second sentence: a running or waiting generation is stopped at quit in any case.
    public static func prompt(runningJobs: Int, heldCount: Int) -> QuitPrompt? {
        guard heldCount > 0 else { return nil }
        let message = heldCount == 1
            ? "1 result is hidden by the content filter"
            : "\(heldCount) results are hidden by the content filter"
        var detail = heldCount == 1
            ? "Quitting discards it. A hidden result is saved only once you show it."
            : "Quitting discards them. A hidden result is saved only once you show it."
        if runningJobs > 0 {
            detail += runningJobs == 1 ? " The generation in progress is stopped." : " The \(runningJobs) generations in progress are stopped."
        }
        return QuitPrompt(message: message, detail: detail)
    }
}

/// A generation row that finished but has nothing to show: every output was hidden by the content filter and is no longer kept
/// (a hidden output is discarded when the user deletes it or quits; deleting a library output removes the row, hiding does not).
public enum EmptyGenerationNote {
    public static let text = "All results of this generation were hidden by the content filter and are no longer kept."

    /// The sentence for a row, or nil when the row has something to show or has not finished.
    public static func text(for generation: Generation) -> String? {
        guard generation.status == .completed, generation.images.isEmpty, generation.clips.isEmpty else { return nil }
        return text
    }
}

/// A project feed that skipped rows this version cannot read.
public enum UnreadableItemsNote {
    public static func text(count: Int) -> String? {
        guard count > 0 else { return nil }
        return "\(count) \(count == 1 ? "item" : "items") could not be read by this version of Quantum Image Studio."
    }
}

/// Content-filter pre-flight (QIS-16): a model whose licence requires the filter does not start while the filter model is missing.
/// The engine still fails closed (every output hidden); this only avoids running the whole job to find that out.
public enum FilterPreflight: Equatable, Sendable {
    case proceed
    case installFilterFirst

    public static let sentence = "This model needs the content filter. Install it in Models, then generate again."

    /// Only a filter the catalogue lists but the store does not hold blocks a job; `notPublished` (rows not loaded yet, or a
    /// catalogue without the filter) never blocks: it could not be installed, and the engine-side hold still applies.
    public static func decide(
        modelID: String, family: ModelFamily?, manifestRequires: Bool = false,
        filter: ModelSource.Availability, bypass: Bool = ContentFilterPolicy.debugBypass()
    ) -> FilterPreflight {
        guard !bypass, ContentFilterPolicy.isRequired(modelID: modelID, family: family, manifestRequires: manifestRequires) else { return .proceed }
        return filter == .notInstalled ? .installFilterFirst : .proceed
    }
}
