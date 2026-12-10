import Foundation

/// One style applied to a generation: a Krea 2 LoRA store model and its weight. Stored with the generation (`styles` column),
/// kept in the composer settings, and turned into the job's `loras` entry at run time.
public struct AppliedStyle: Codable, Equatable, Sendable, Hashable {
    public var modelId: String
    public var weight: Double

    public init(modelId: String, weight: Double) {
        self.modelId = modelId
        self.weight = weight
    }
}

/// One entry of the bundled `krea-styles.json` (built from QuantumPublish's `krea-lora/presets.json`).
public struct KreaStyle: Codable, Equatable, Sendable, Identifiable {
    public var modelId: String
    /// \"Retro anime\".
    public var displayName: String
    /// The phrase the LoRA was trained on; appended to the job prompt.
    public var trigger: String
    /// File name of the thumbnail in the app resources (JPEG, 320 px wide).
    public var preview: String
    public var defaultWeight: Double

    public var id: String { modelId }
}

/// The bundled style collection and the pure rules around it (prompt suffix, job `loras`, limits).
public struct KreaStyleCatalogue: Codable, Equatable, Sendable {
    public var schema: String
    /// The store model the styles belong to (`krea-2-turbo`).
    public var base: String
    /// Attribution line for the preview images (also in the README credits).
    public var previewCredit: String
    public var styles: [KreaStyle]

    public static let schemaID = "krea-styles/1"
    /// The weight slider's range; the engine accepts 0…2.
    public static let weightRange: ClosedRange<Double> = 0...1.5
    public static let defaultWeight = 1.0
    /// The Models row (requirements `group`) the styles install through.
    public static let groupTitle = "Krea 2 styles"

    public static func decode(from data: Data) throws -> KreaStyleCatalogue {
        let c = try JSONDecoder().decode(KreaStyleCatalogue.self, from: data)
        guard c.schema == schemaID else { throw KreaStyleError.unknownSchema(c.schema) }
        guard Set(c.styles.map(\.modelId)).count == c.styles.count else { throw KreaStyleError.duplicate }
        return c
    }

    /// `krea-styles.json` embedded in the app (Contents/Resources in the bundle, QISCore's resource bundle in SwiftPM builds).
    public static let bundled: KreaStyleCatalogue = {
        let url = BundledResources.url("krea-styles", "json")
        guard let d = try? Data(contentsOf: url), let c = try? decode(from: d) else {
            preconditionFailure("krea-styles.json is missing or invalid in the app bundle")
        }
        return c
    }()

    public func style(_ modelId: String) -> KreaStyle? { styles.first { $0.modelId == modelId } }

    /// The thumbnail of a style (nil when the file is missing).
    public func previewURL(_ style: KreaStyle) -> URL? {
        let name = (style.preview as NSString)
        let url = BundledResources.url(name.deletingPathExtension, name.pathExtension)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    public static func clampedWeight(_ w: Double) -> Double {
        guard w.isFinite else { return defaultWeight }
        return min(max(w, weightRange.lowerBound), weightRange.upperBound)
    }

    /// The applied styles that count for a job: known to the collection, weight above 0, first occurrence of an id, in order.
    public func effective(_ applied: [AppliedStyle]) -> [AppliedStyle] {
        var seen = Set<String>()
        return applied.compactMap { a in
            guard a.weight.isFinite, a.weight > 0, style(a.modelId) != nil, seen.insert(a.modelId).inserted else { return nil }
            return AppliedStyle(modelId: a.modelId, weight: a.weight)
        }
    }

    /// The job's prompt: the user's text, then \", \" and each effective style's trigger in order. The stored prompt stays the user's text.
    public func jobPrompt(_ userPrompt: String, applied: [AppliedStyle]) -> String {
        let triggers = effective(applied).compactMap { style($0.modelId)?.trigger }
        guard !triggers.isEmpty else { return userPrompt }
        return userPrompt + ", " + triggers.joined(separator: ", ")
    }

    /// `name · 1.0` tags of the feed entry (all applied styles, weight 0 included: that is what was set).
    public func tagLabel(_ a: AppliedStyle) -> String {
        "\(style(a.modelId)?.displayName ?? a.modelId) · \(String(format: "%.1f", a.weight))"
    }

    /// The applied styles without unknown ids, weights clamped to the slider range (a settings file edited by hand).
    public func sanitized(_ applied: [AppliedStyle]) -> [AppliedStyle] {
        var seen = Set<String>()
        return applied.compactMap { a in
            guard style(a.modelId) != nil, seen.insert(a.modelId).inserted else { return nil }
            return AppliedStyle(modelId: a.modelId, weight: Self.clampedWeight(a.weight))
        }
    }
}

public enum KreaStyleError: Error, LocalizedError, Equatable {
    case unknownSchema(String)
    case duplicate

    public var errorDescription: String? {
        switch self {
        case .unknownSchema(let s): return "Unknown styles schema '\(s)'"
        case .duplicate: return "Duplicate style id in krea-styles.json"
        }
    }
}

/// One entry of the generate job's `loras` (PROTOCOL.md "`loras`: Krea 2 LoRAs").
public struct EngineLoRA: Codable, Equatable, Sendable {
    public var modelId: String
    public var weight: Double
    public var files: [String: String]

    public init(modelId: String, weight: Double, files: [String: String]) {
        self.modelId = modelId; self.weight = weight; self.files = files
    }
}

extension ModelNeed {
    /// The store models of the styles a job applies, in order; nil when no style counts. They live in one Models row, so one lease covers them.
    public static func styles(_ effective: [AppliedStyle]) -> ModelNeed? {
        guard !effective.isEmpty else { return nil }
        return ModelNeed(modelIds: effective.map(\.modelId), title: KreaStyleCatalogue.groupTitle)
    }
}

extension EngineWeights {
    /// The job's `loras` from the lease's weights (`ModelNeed.styles`), with the weights of `effective` in the same order.
    public func loras(weights effective: [AppliedStyle]) -> [EngineLoRA] {
        effective.compactMap { a in
            guard let m = models.first(where: { $0.modelId == a.modelId }) else { return nil }
            return EngineLoRA(modelId: a.modelId, weight: a.weight, files: m.files)
        }
    }
}
