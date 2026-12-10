import Foundation

/// Labels for library records of images upscaled by older versions (job kind `upscale`): QIS no longer upscales, the records
/// keep loading, displaying and carrying their Upscale tag. Plain data only; nothing here can run an upscale.
public enum LegacyUpscale {
    /// The two model keys older records hold, either as the app's id (`photo`, `illustration`) or as the QDS key.
    private static let models: [(ids: [String], label: String, displayName: String, qdsKey: String)] = [
        (["photo", "realesrgan-x4plus"], "Photo", "Real-ESRGAN ×4", "realesrgan-x4plus"),
        (["illustration", "realesrgan-x4plus-anime"], "Illustration", "Real-ESRGAN ×4 anime", "realesrgan-x4plus-anime"),
    ]

    /// Name of the model that made an old upscaled image, as the Light Table shows it.
    public static let engineName = "Real-ESRGAN"

    /// The factors an old record can hold.
    public static let scales: [Int] = [2, 4]

    private static func entry(_ modelID: String) -> (ids: [String], label: String, displayName: String, qdsKey: String)? {
        models.first { $0.ids.contains(modelID) }
    }

    /// `"photo"` or `"illustration"` for either spelling of a model key; `"photo"` for an unknown key.
    public static func canonicalModel(_ modelID: String) -> String {
        entry(modelID)?.ids[0] ?? "photo"
    }

    /// Short label of an old record's model: `"Photo"` or `"Illustration"` (`"Photo"` for an unknown key).
    public static func modelLabel(_ modelID: String) -> String {
        entry(modelID)?.label ?? "Photo"
    }

    /// Name of the old model in history and queue rows (`"Real-ESRGAN ×4"`); nil for a key that is not one of the two.
    public static func displayName(forModelID modelID: String) -> String? {
        entry(modelID)?.displayName
    }

    /// The QDS model key behind either spelling of the id; nil for a key that is not one of the two.
    public static func qdsKey(forModelID modelID: String) -> String? {
        entry(modelID)?.qdsKey
    }

    /// Detail line of an old upscale row in the queue: `"Real-ESRGAN ×4 · 1024×1024 → 4096×4096"`.
    public static func rowDetail(scale: Int, width: Int, height: Int) -> String {
        let s = max(1, scale)
        return "\(engineName) ×\(scale) · \(max(1, width / s))×\(max(1, height / s)) → \(width)×\(height)"
    }

    /// Badge text of an old upscaled image, e.g. `"×4 · Photo"`.
    public static func tagLabel(scale: Int, modelID: String) -> String {
        "×\(scale) · \(modelLabel(modelID))"
    }
}
