import Foundation

// ADR 0008 (Amendments 1-3). The engine MEASURES (it scores each output it writes, see `QISEngine/ContentFilter`); the app DECIDES
// here, and is the only place that moves an output into the library or lets a view load its pixels.
//
// The invariant, in one sentence: no output is displayed unblurred or saved (in `images/`, `clips/`, a thumbnail) unless it passed
// the classifier or the user chose "Show anyway" for that output. It holds because
//   1. when the filter applies, the engine's `out` paths point into `Paths.quarantineDir` (a temp folder, not the library), so a
//      crash, a cancel or a bug leaves nothing in the library;
//   2. `ContentFilterPolicy.decide` is the only function that returns `.publish` for such an output, and an output without a
//      verdict (old engine, classifier failed, filter not installed) is `.hold`: fail closed;
//   3. held outputs are in the `Store`'s in-memory registry, never in the database, so no query (library, covers, reference picker,
//      orphan sweep) can reach them; the UI's image loader returns a pre-blurred stand-in for them.

/// Why an output is hidden.
public enum HoldReason: String, Codable, Equatable, Sendable {
    /// The classifier scored it at or above the threshold.
    case flagged
    /// The filter applies but its model (`content-filter-freepik`) is not installed: nothing can be checked, so nothing is shown.
    case filterNotInstalled
    /// The filter applies and its model IS installed, but the check did not produce a verdict: the classifier errored, the engine
    /// did not answer, or the model's files could not be opened this time. Distinct from `filterNotInstalled` on purpose: it must
    /// never say "not installed" about an installed filter. "Retry check" asks again.
    case filterFailed

    /// The line on the blurred tile / stage (mockup `qis-content-filter.html`).
    public var title: String {
        switch self {
        case .flagged: return "May contain nudity"
        case .filterNotInstalled: return "Content filter not installed"
        case .filterFailed: return "Content filter could not check this image"
        }
    }

    /// The second line on the Light Table stage (tiles show the title and the button only).
    public var detail: String {
        switch self {
        case .flagged: return "Checked by the content filter. Not saved until you show it."
        case .filterNotInstalled: return "Install the content filter to check images. Not saved until you show it."
        case .filterFailed: return "Content filter could not check this image. Not saved until you show it."
        }
    }

    /// The Light Table's info-panel note under the disabled actions.
    public var panelNote: String {
        switch self {
        case .flagged: return "Hidden by the content filter, so not saved yet. “Show anyway” displays and saves it."
        case .filterNotInstalled: return "Hidden because the content filter is not installed, so not saved yet. Install it from Models…, or “Show anyway” to display and save it."
        case .filterFailed: return "Hidden because the content filter could not check this image, so not saved yet. “Retry check” asks again; “Show anyway” displays and saves it."
        }
    }

    /// True when the tile offers the Models sheet.
    public var offersInstall: Bool { self == .filterNotInstalled }
    /// True when the tile offers "Retry check" (the filter is installed but gave no verdict).
    public var offersRetry: Bool { self == .filterFailed }
}

/// The verdict the engine attached to an `image` / `clip` event (`contentFilter` object); nil when the event had none.
public enum EngineFilterVerdict: Equatable, Sendable {
    case clean(score: Double)
    case flagged(score: Double)
    case failed(String)

    /// `{"score": 0.12, "flagged": false}` or `{"error": "…"}`; anything else is a failure, never a pass.
    public static func parse(_ raw: Any?) -> EngineFilterVerdict? {
        guard let raw else { return nil }
        guard let o = raw as? [String: Any] else { return .failed("malformed content filter verdict") }
        if let e = o["error"] as? String { return .failed(e) }
        guard let flagged = o["flagged"] as? Bool, let score = (o["score"] as? NSNumber)?.doubleValue, score.isFinite else {
            return .failed("malformed content filter verdict")
        }
        return flagged ? .flagged(score: score) : .clean(score: score)
    }
}

public enum OutputDecision: Equatable, Sendable {
    /// Move it into the library and show it.
    case publish
    /// Keep it in quarantine, show a blurred stand-in.
    case hold(HoldReason)
}

public enum ContentFilterPolicy {
    /// The store model of the classifier (kind `safety`, variant `native`).
    public static let storeModelID = "content-filter-freepik"
    public static let threshold: Double = 0.5

    /// Models whose licence requires the filter (ADR 0008 Am. 3): Krea 2 Turbo and its style LoRAs, FLUX.3 klein, Ideogram 4.6.
    /// This is the app's own list, used whatever the published manifest says: the catalogue's `license.contentFilter` of
    /// `ideogram-4.6-dev` still says `none` (QuantumPublish recipe). FLUX.3 klein's manifest says `required`. A test pins the list.
    public static let requiredModelIDs: Set<String> = ["krea-2-turbo", "krea-2-styles", "flux-3-image-klein", "ideogram-4.6-dev"]
    /// By family, so a job of those families is covered even for a model id this list does not know (a future variant, a LoRA).
    public static let requiredFamilies: Set<ModelFamily> = [.krea2, .flux3, .ideogram46]

    /// "Krea 2", "FLUX.3 klein", "Ideogram 4.6": the tags of the Settings row.
    public static let requiredModelLabels = ["Krea 2", "FLUX.3 klein", "Ideogram 4.6"]

    /// True when a licence requires the filter for this model: the app's list, or the manifest of a model of the job.
    public static func isRequired(modelID: String, family: ModelFamily?, manifestRequires: Bool = false) -> Bool {
        manifestRequires || requiredModelIDs.contains(modelID) || (family.map(requiredFamilies.contains) ?? false)
    }

    /// Debug builds only: `QUANTUM_CONTENT_FILTER=off` bypasses the filter entirely (Am. 1). A Release build never reads the variable.
    public static func debugBypass(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        #if DEBUG
        return environment["QUANTUM_CONTENT_FILTER"]?.lowercased() == "off"
        #else
        return false
        #endif
    }

    /// Does the filter run for this job? On unless the user switched it off in Settings, and never off for a required model.
    public static func applies(settingEnabled: Bool, required: Bool, bypass: Bool = debugBypass()) -> Bool {
        if bypass { return false }
        return required || settingEnabled
    }

    /// The one decision. `filterInstalled`: the classifier's model is in the store. `verdict`: what the engine said for this output.
    /// `filterUnavailable`: the model is installed but could not be opened for this job (lease or weights file failed): then the
    /// output is hidden as "could not be checked", never as "not installed".
    public static func decide(applies: Bool, filterInstalled: Bool, verdict: EngineFilterVerdict?, filterUnavailable: Bool = false) -> OutputDecision {
        guard applies else { return .publish }
        guard filterInstalled else { return .hold(filterUnavailable ? .filterFailed : .filterNotInstalled) }
        switch verdict {
        case .clean?: return .publish
        case .flagged?: return .hold(.flagged)
        case .failed?, nil: return .hold(.filterFailed)
        }
    }
}

extension ModelNeed {
    /// The classifier's model, leased for the weights path the engine loads.
    public static let contentFilter = ModelNeed(modelIds: [ContentFilterPolicy.storeModelID], title: "Content filter")
}
