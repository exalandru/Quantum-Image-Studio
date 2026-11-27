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
    public static let defaultModelsDirectory = "$QUANTUM_DEV_DATA/AI Models/Diffusion"
    public static let defaultH3TextEncoderDirectory =
        "$QUANTUM_DEV_DATA/Projects/QuantumFilmMaker/.models/h3/release/FL2VA/text_encoder"
    public static let defaultEngineIdleSeconds = 300

    public var modelsDirectory: String
    public var h3TextEncoderDirectory: String
    public var engineIdleSeconds: Int
    public var queuePaused: Bool
    /// Last active workspace tab per project ID (e.g. `"Prompts"`, `"Gallery"`, `"Light Table"`).
    public var projectWorkspaces: [String: String]
    public var unknownFields: [String: JSONValue]

    public var modelsDirectoryURL: URL {
        URL(fileURLWithPath: modelsDirectory, isDirectory: true)
    }

    public var h3TextEncoderDirectoryURL: URL {
        URL(fileURLWithPath: h3TextEncoderDirectory, isDirectory: true)
    }

    public init(
        modelsDirectory: String = Settings.defaultModelsDirectory,
        h3TextEncoderDirectory: String = Settings.defaultH3TextEncoderDirectory,
        engineIdleSeconds: Int = Settings.defaultEngineIdleSeconds,
        queuePaused: Bool = false,
        projectWorkspaces: [String: String] = [:],
        unknownFields: [String: JSONValue] = [:]
    ) {
        self.modelsDirectory = modelsDirectory
        self.h3TextEncoderDirectory = h3TextEncoderDirectory
        self.engineIdleSeconds = engineIdleSeconds
        self.queuePaused = queuePaused
        self.projectWorkspaces = projectWorkspaces
        self.unknownFields = unknownFields
    }

    private enum KnownKey: String, CaseIterable {
        case modelsDirectory
        case h3TextEncoderDirectory
        case engineIdleSeconds
        case queuePaused
        case projectWorkspaces
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DynamicCodingKey.self)
        let knownSet = Set(KnownKey.allCases.map(\.rawValue))

        self.modelsDirectory = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.modelsDirectory.rawValue)
        ) ?? Settings.defaultModelsDirectory

        self.h3TextEncoderDirectory = try container.decodeIfPresent(
            String.self,
            forKey: DynamicCodingKey(stringValue: KnownKey.h3TextEncoderDirectory.rawValue)
        ) ?? Settings.defaultH3TextEncoderDirectory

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
        try container.encode(h3TextEncoderDirectory, forKey: DynamicCodingKey(stringValue: KnownKey.h3TextEncoderDirectory.rawValue))
        try container.encode(engineIdleSeconds, forKey: DynamicCodingKey(stringValue: KnownKey.engineIdleSeconds.rawValue))
        try container.encode(queuePaused, forKey: DynamicCodingKey(stringValue: KnownKey.queuePaused.rawValue))
        if !projectWorkspaces.isEmpty {
            try container.encode(projectWorkspaces, forKey: DynamicCodingKey(stringValue: KnownKey.projectWorkspaces.rawValue))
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
