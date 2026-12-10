import Foundation

/// One style applied to a generation: the style's id (`retroanime`, a file of the `krea-2-styles` store model) and its weight.
/// Stored with the generation (`styles` column), kept in the composer settings, and turned into the job's `loras` entry at run
/// time. The field keeps its stored name `modelId`; it holds the style id, not a store model id.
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
    /// The style id (`retroanime`): the file stem in the store model and the suffix of the job's adapter identity.
    public var id: String
    /// \"Retro anime\".
    public var displayName: String
    /// The phrase the LoRA was trained on; appended to the job prompt.
    public var trigger: String
    /// The style's LoRA in the `krea-2-styles` manifest (`lora/retroanime.safetensors`).
    public var file: String
    /// File name of the thumbnail in the app resources (JPEG, 320 px wide).
    public var preview: String
    public var defaultWeight: Double

    /// The adapter identity sent to the engine (`krea-2-styles/retroanime`).
    public var adapterId: String { "\(KreaStyleCatalogue.storeModelId)/\(id)" }
}

/// The bundled style collection and the pure rules around it (prompt suffix, job `loras`, limits).
public struct KreaStyleCatalogue: Codable, Equatable, Sendable {
    public var schema: String
    /// The one store model that holds all nine LoRAs (`krea-2-styles`).
    public var modelId: String
    /// The model the styles apply to (`krea-2-turbo`).
    public var base: String
    /// Attribution line for the preview images (also in the README credits).
    public var previewCredit: String
    public var styles: [KreaStyle]

    public static let schemaID = "krea-styles/2"
    /// The weight slider's range; the engine accepts 0…2.
    public static let weightRange: ClosedRange<Double> = 0...1.5
    public static let defaultWeight = 1.0
    /// The store model with the nine LoRAs (`lora/<style>.safetensors`), repo `quantum-suite/Krea-2-LoRA-Styles-Quantum-MLX`.
    public static let storeModelId = "krea-2-styles"
    /// Names the styles model in messages.
    public static let groupTitle = "Krea 2 styles"
    /// The logical key the engine reads a LoRA's file under (PROTOCOL.md `loras`).
    public static let engineFileKey = "lora/model.safetensors"

    public static func decode(from data: Data) throws -> KreaStyleCatalogue {
        let c = try JSONDecoder().decode(KreaStyleCatalogue.self, from: data)
        guard c.schema == schemaID else { throw KreaStyleError.unknownSchema(c.schema) }
        guard c.modelId == storeModelId else { throw KreaStyleError.unknownSchema("modelId \(c.modelId)") }
        guard Set(c.styles.map(\.id)).count == c.styles.count else { throw KreaStyleError.duplicate }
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

    public func style(_ id: String) -> KreaStyle? { styles.first { $0.id == id } }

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
    /// It is also the idea Enhance rewrites, so the rewriter writes for the style; a trigger the text already holds (an enhanced
    /// prompt keeps it) is not appended twice.
    public func jobPrompt(_ userPrompt: String, applied: [AppliedStyle]) -> String {
        let triggers = effective(applied).compactMap { style($0.modelId)?.trigger }
            .filter { userPrompt.range(of: $0, options: .caseInsensitive) == nil }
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
    case missingFile(String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let f): return "The installed Krea 2 styles do not contain \(f). Reinstall them from Models… in the toolbar."
        case .unknownSchema(let s): return "Unknown styles schema '\(s)'"
        case .duplicate: return "Duplicate style id in krea-styles.json"
        }
    }
}

/// One entry of the generate job's `loras` (PROTOCOL.md "`loras`: Krea 2 LoRAs"): `modelId` is the adapter identity
/// (`krea-2-styles/retroanime`), `files` maps the logical key `lora/model.safetensors` to the style's blob.
public struct EngineLoRA: Codable, Equatable, Sendable {
    public var modelId: String
    public var weight: Double
    public var files: [String: String]

    public init(modelId: String, weight: Double, files: [String: String]) {
        self.modelId = modelId; self.weight = weight; self.files = files
    }
}

extension ModelNeed {
    /// The `krea-2-styles` store model (one row, all nine LoRAs), when at least one style counts for the job; else nil.
    public static func styles(_ effective: [AppliedStyle]) -> ModelNeed? {
        guard !effective.isEmpty else { return nil }
        return stylesModel
    }

    public static let stylesModel = ModelNeed(modelIds: [KreaStyleCatalogue.storeModelId], title: KreaStyleCatalogue.groupTitle)
}

extension EngineWeights {
    /// The job's `loras` from the lease's weights (`ModelNeed.styles`), in the order of `effective`: each style's file of the
    /// manifest (`lora/<id>.safetensors`) goes in under the logical key `lora/model.safetensors`.
    public func loras(weights effective: [AppliedStyle], catalogue: KreaStyleCatalogue = .bundled) throws -> [EngineLoRA] {
        guard let m = models.first(where: { $0.modelId == KreaStyleCatalogue.storeModelId }) else {
            throw ModelSourceError.notInstalled(KreaStyleCatalogue.groupTitle)
        }
        return try effective.compactMap { a in
            guard let style = catalogue.style(a.modelId) else { return nil }
            guard let blob = m.files[style.file] else {
                throw KreaStyleError.missingFile(style.file)
            }
            return EngineLoRA(modelId: style.adapterId, weight: a.weight, files: [KreaStyleCatalogue.engineFileKey: blob])
        }
    }
}
