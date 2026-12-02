import Foundation

/// Arbitrary JSON value used to preserve unknown keys across Settings rewrites.
public enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int64.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([JSONValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: JSONValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let b): try container.encode(b)
        case .int(let i): try container.encode(i)
        case .double(let d): try container.encode(d)
        case .string(let s): try container.encode(s)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        }
    }
}

private struct DynamicCodingKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }

    init(stringValue: String) {
        self.stringValue = stringValue
    }

    init?(intValue: Int) {
        nil
    }
}

/// Application settings stored as JSON on disk.
/// Unknown top-level keys are preserved on rewrite so future or external fields are never lost.
public struct Settings: Codable, Equatable, Sendable {
    /// Default directory for QIS's own converted models (`~/Library/Application Support/com.exalandru.qis/models`).
    public static var defaultModelsDirectory: String {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/com.exalandru.qis/models", isDirectory: true)
            .path
    }
    public static let defaultEngineIdleSeconds = 300
    /// Project sidebar width in points when expanded: default and the range the resize handle allows.
    public static let defaultSidebarWidth: Double = 280
    public static let sidebarWidthRange: ClosedRange<Double> = 220...400

    /// Clamps a sidebar width into `sidebarWidthRange`; non-finite values fall back to the default.
    public static func clampedSidebarWidth(_ width: Double) -> Double {
        guard width.isFinite else { return defaultSidebarWidth }
        return min(max(width, sidebarWidthRange.lowerBound), sidebarWidthRange.upperBound)
    }

    /// Directory holding QIS's own converted models (`<modelsDirectory>/<model-id>/q<bits>/`).
    public var modelsDirectory: String
    /// Optional read-only Hugging Face cache used as a download source when it already holds the files; never deleted from.
    public var sourceCacheDirectory: String?
    /// Optional developer-only local H3 text-encoder directory (`.../FL2VA/text_encoder`). `nil` by default:
    /// QIS downloads, converts and owns its own copy. Like `sourceCacheDirectory` it is read-only, never
    /// deleted from, and only used when set.
    public var h3TextEncoderDirectory: String?
    public var engineIdleSeconds: Int
    public var queuePaused: Bool
    /// Last active workspace tab per project ID (e.g. `"Prompts"`, `"Gallery"`, `"Light Table"`).
    public var projectWorkspaces: [String: String]
    /// Persisted composer aspect ratio (`"Auto"`, `"1:1"`, `"4:3"`, `"3:2"`, `"16:9"`, `"21:9"`).
    public var composerAspect: String?
    /// Persisted composer orientation (`"landscape"` or `"portrait"`).
    public var composerOrientation: String?
    /// Persisted composer resolution in MP (`0.25`, `1.0`, `2.0`, `4.0`).
    public var composerResolutionMP: Double?
    /// Persisted Anima variant (`"aesthetic"` or `"turbo"`).
    public var composerAnimaVariant: String?
    public var composerFibo2Variant: String?
    /// Persisted Enhance toggle state in the composer.
    public var composerEnhance: Bool
    /// Last chosen upscaler model (`"photo"` or `"illustration"`) per source kind (`"anima"` or `"other"`).
    public var upscaleModelByKind: [String: String]
    /// Last chosen upscale factor (`2` or `4`).
    public var upscaleScale: Int?
    /// Persisted project sidebar width (points, expanded state). `nil` = `defaultSidebarWidth`.
    public var sidebarWidth: Double?
    public var unknownFields: [String: JSONValue]

    public var modelsDirectoryURL: URL {
        URL(fileURLWithPath: modelsDirectory, isDirectory: true)
    }

    public var downloadsDirectoryURL: URL {
        modelsDirectoryURL.appendingPathComponent(".downloads", isDirectory: true)
    }

    public var sourceCacheDirectoryURL: URL? {
        guard let raw = sourceCacheDirectory?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty
        else {
            return nil
        }
        return URL(fileURLWithPath: raw, isDirectory: true)
    }

    public var h3TextEncoderDirectoryURL: URL? {
        guard let raw = h3TextEncoderDirectory?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty
        else {
            return nil
        }
        return URL(fileURLWithPath: raw, isDirectory: true)
    }

    public init(
        modelsDirectory: String = Settings.defaultModelsDirectory,
        sourceCacheDirectory: String? = nil,
        h3TextEncoderDirectory: String? = nil,
        engineIdleSeconds: Int = Settings.defaultEngineIdleSeconds,
        queuePaused: Bool = false,
        projectWorkspaces: [String: String] = [:],
        composerAspect: String? = nil,
        composerOrientation: String? = nil,
        composerResolutionMP: Double? = nil,
        composerAnimaVariant: String? = nil,
        composerFibo2Variant: String? = nil,
        composerEnhance: Bool = false,
        upscaleModelByKind: [String: String] = [:],
        upscaleScale: Int? = nil,
        sidebarWidth: Double? = nil,
        unknownFields: [String: JSONValue] = [:]
    ) {
        self.modelsDirectory = modelsDirectory
        self.sourceCacheDirectory = sourceCacheDirectory
        self.h3TextEncoderDirectory = h3TextEncoderDirectory
        self.engineIdleSeconds = engineIdleSeconds
        self.queuePaused = queuePaused
        self.projectWorkspaces = projectWorkspaces
        self.composerAspect = composerAspect
        self.composerOrientation = composerOrientation
        self.composerResolutionMP = composerResolutionMP
        self.composerAnimaVariant = composerAnimaVariant
        self.composerFibo2Variant = composerFibo2Variant
        self.composerEnhance = composerEnhance
        self.upscaleModelByKind = upscaleModelByKind
        self.upscaleScale = upscaleScale
        self.sidebarWidth = sidebarWidth
        self.unknownFields = unknownFields
    }

    private enum KnownKey: String, CaseIterable {
        case modelsDirectory
        case sourceCacheDirectory
        case h3TextEncoderDirectory
        case engineIdleSeconds
        case queuePaused
        case projectWorkspaces
        case composerAspect
        case composerOrientation
        case composerResolutionMP
        case composerAnimaVariant
        case composerFibo2Variant
        case composerEnhance
        case upscaleModelByKind
        case upscaleScale
        case sidebarWidth
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DynamicCodingKey.self)
        let knownSet = Set(KnownKey.allCases.map(\.rawValue))

        self.modelsDirectory = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.modelsDirectory.rawValue)
        ) ?? Settings.defaultModelsDirectory

        let decodedSourceCache = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.sourceCacheDirectory.rawValue)
        )
        if let trimmed = decodedSourceCache?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty {
            self.sourceCacheDirectory = trimmed
        } else {
            self.sourceCacheDirectory = nil
        }

        let decodedH3TE = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.h3TextEncoderDirectory.rawValue)
        )
        if let trimmed = decodedH3TE?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty {
            self.h3TextEncoderDirectory = trimmed
        } else {
            self.h3TextEncoderDirectory = nil
        }

        self.engineIdleSeconds = try container.decodeIfPresent(
            Int.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.engineIdleSeconds.rawValue)
        ) ?? Settings.defaultEngineIdleSeconds

        self.queuePaused = try container.decodeIfPresent(
            Bool.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.queuePaused.rawValue)
        ) ?? false

        self.projectWorkspaces = try container.decodeIfPresent(
            [String: String].self,
            forKey: DynamicCodingKey(stringValue: KnownKey.projectWorkspaces.rawValue)
        ) ?? [:]

        self.composerAspect = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerAspect.rawValue)
        )
        self.composerOrientation = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerOrientation.rawValue)
        )
        self.composerResolutionMP = try container.decodeIfPresent(
            Double.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerResolutionMP.rawValue)
        )
        self.composerAnimaVariant = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerAnimaVariant.rawValue)
        )
        self.composerFibo2Variant = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerFibo2Variant.rawValue)
        )
        self.composerEnhance = try container.decodeIfPresent(
            Bool.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.composerEnhance.rawValue)
        ) ?? false
        self.upscaleModelByKind = try container.decodeIfPresent(
            [String: String].self,
            forKey: DynamicCodingKey(stringValue: KnownKey.upscaleModelByKind.rawValue)
        ) ?? [:]
        self.upscaleScale = try container.decodeIfPresent(
            Int.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.upscaleScale.rawValue)
        )
        self.sidebarWidth = try container.decodeIfPresent(
            Double.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.sidebarWidth.rawValue)
        )

        var extras: [String: JSONValue] = [:]
        for key in container.allKeys where !knownSet.contains(key.stringValue) {
            extras[key.stringValue] = try container.decode(JSONValue.self, forKey: key)
        }
        self.unknownFields = extras
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: DynamicCodingKey.self)
        let knownSet = Set(KnownKey.allCases.map(\.rawValue))

        for (k, v) in unknownFields where !knownSet.contains(k) {
            try container.encode(v, forKey: DynamicCodingKey(stringValue: k))
        }
        try container.encode(modelsDirectory, forKey: DynamicCodingKey(stringValue: KnownKey.modelsDirectory.rawValue))
        if let sourceCacheDirectory, !sourceCacheDirectory.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            try container.encode(sourceCacheDirectory, forKey: DynamicCodingKey(stringValue: KnownKey.sourceCacheDirectory.rawValue))
        }
        if let h3TextEncoderDirectory, !h3TextEncoderDirectory.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            try container.encode(h3TextEncoderDirectory, forKey: DynamicCodingKey(stringValue: KnownKey.h3TextEncoderDirectory.rawValue))
        }
        try container.encode(engineIdleSeconds, forKey: DynamicCodingKey(stringValue: KnownKey.engineIdleSeconds.rawValue))
        try container.encode(queuePaused, forKey: DynamicCodingKey(stringValue: KnownKey.queuePaused.rawValue))
        if !projectWorkspaces.isEmpty {
            try container.encode(projectWorkspaces, forKey: DynamicCodingKey(stringValue: KnownKey.projectWorkspaces.rawValue))
        }
        if let composerAspect {
            try container.encode(composerAspect, forKey: DynamicCodingKey(stringValue: KnownKey.composerAspect.rawValue))
        }
        if let composerOrientation {
            try container.encode(composerOrientation, forKey: DynamicCodingKey(stringValue: KnownKey.composerOrientation.rawValue))
        }
        if let composerResolutionMP {
            try container.encode(composerResolutionMP, forKey: DynamicCodingKey(stringValue: KnownKey.composerResolutionMP.rawValue))
        }
        if let composerAnimaVariant {
            try container.encode(composerAnimaVariant, forKey: DynamicCodingKey(stringValue: KnownKey.composerAnimaVariant.rawValue))
        }
        if let composerFibo2Variant {
            try container.encode(composerFibo2Variant, forKey: DynamicCodingKey(stringValue: KnownKey.composerFibo2Variant.rawValue))
        }
        try container.encode(composerEnhance, forKey: DynamicCodingKey(stringValue: KnownKey.composerEnhance.rawValue))
        if !upscaleModelByKind.isEmpty {
            try container.encode(upscaleModelByKind, forKey: DynamicCodingKey(stringValue: KnownKey.upscaleModelByKind.rawValue))
        }
        if let upscaleScale {
            try container.encode(upscaleScale, forKey: DynamicCodingKey(stringValue: KnownKey.upscaleScale.rawValue))
        }
        if let sidebarWidth {
            try container.encode(sidebarWidth, forKey: DynamicCodingKey(stringValue: KnownKey.sidebarWidth.rawValue))
        }
    }

    /// Loads settings from `url`, returning defaults if the file does not exist.
    public static func load(from url: URL) throws -> Settings {
        guard FileManager.default.fileExists(atPath: url.path) else {
            return Settings()
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(Settings.self, from: data)
    }

    /// Writes settings atomically (temp file in the same directory, then `rename`).
    public func save(to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try Self.atomicWrite(data, to: url)
    }

    static func atomicWrite(_ data: Data, to url: URL) throws {
        let tmp = url
            .deletingLastPathComponent()
            .appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString.prefix(8)).tmp")
        try data.write(to: tmp)
        if rename(tmp.path, url.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: tmp)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(err),
                userInfo: [NSLocalizedDescriptionKey: "rename failed: \(String(cString: strerror(err)))"]
            )
        }
    }
}
