import Foundation
import QuantumStore

// MARK: - Footprint Table (Resources/footprints.json)

public struct PrecisionFootprint: Codable, Equatable, Sendable {
    public var convertedBytes: Int64
    public var peakMemoryGB: Double
    public var measured: Bool

    public var convertedGB: Double {
        Double(convertedBytes) / 1_000_000_000.0
    }

    public init(convertedBytes: Int64, peakMemoryGB: Double, measured: Bool) {
        self.convertedBytes = convertedBytes
        self.peakMemoryGB = peakMemoryGB
        self.measured = measured
    }
}

public struct ModelFootprints: Codable, Equatable, Sendable {
    public var family: String
    public var defaultWidth: Int
    public var defaultHeight: Int
    public var precisions: [String: PrecisionFootprint]

    public func footprint(forBits bits: Int) -> PrecisionFootprint? {
        precisions[String(bits)]
    }

    public init(
        family: String,
        defaultWidth: Int,
        defaultHeight: Int,
        precisions: [String: PrecisionFootprint]
    ) {
        self.family = family
        self.defaultWidth = defaultWidth
        self.defaultHeight = defaultHeight
        self.precisions = precisions
    }
}

public struct FootprintTable: Codable, Equatable, Sendable {
    public static let defaultHeadroomGB: Double = 8.0

    public var schemaVersion: Int
    public var headroomGB: Double
    public var formula: String
    public var models: [String: ModelFootprints]

    public init(
        schemaVersion: Int = 1,
        headroomGB: Double = FootprintTable.defaultHeadroomGB,
        formula: String = "",
        models: [String: ModelFootprints]
    ) {
        self.schemaVersion = schemaVersion
        self.headroomGB = headroomGB
        self.formula = formula
        self.models = models
    }

    public func footprint(modelID: String, bits: Int) -> PrecisionFootprint? {
        models[modelID]?.footprint(forBits: bits)
    }

    /// Loads the bundled `Resources/footprints.json` from the app bundle or SwiftPM resource bundle.
    public static func loadBundled() throws -> FootprintTable {
        if let url = Bundle.main.url(forResource: "footprints", withExtension: "json"),
           FileManager.default.fileExists(atPath: url.path) {
            return try load(from: url)
        }
        if let resURL = Bundle.main.resourceURL?
            .appendingPathComponent("QIS_QISCore.bundle/Contents/Resources/footprints.json", isDirectory: false),
           FileManager.default.fileExists(atPath: resURL.path) {
            return try load(from: resURL)
        }
        if let url = Bundle.module.url(forResource: "footprints", withExtension: "json") {
            return try load(from: url)
        }
        throw NSError(
            domain: "QISCore.FootprintTable",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "footprints.json resource not found"]
        )
    }

    public static func load(from url: URL) throws -> FootprintTable {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(FootprintTable.self, from: data)
    }

    public static let shared: FootprintTable = {
        (try? loadBundled()) ?? FootprintTable(models: [:])
    }()
}

// MARK: - System Hardware

public enum SystemHardware {
    /// Physical memory of this Mac in GB.
    /// In DEBUG builds, honours `QIS_FAKE_RAM_GB` for UI state testing.
    public static func physicalMemoryGB(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        #if DEBUG
        if let raw = environment["QIS_FAKE_RAM_GB"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           let val = Double(raw), val > 0 {
            return val
        }
        #endif
        return Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }
}

// MARK: - Precision recommendation

/// Which precision the Models sheet preselects: the highest one whose measured/estimated peak memory plus headroom fits this Mac.
public enum PrecisionRecommendation {
    /// The app's footprint key of a store model id (`fibo-2` covers both Fibo store models; `moss-image` is `moss-image-sft`).
    public static func footprintKey(forStoreModel id: String) -> String? {
        switch id {
        case "fibo-2-dev", "fibo-2-edit-turbo": return "fibo-2"
        case "moss-image-sft": return "moss-image"
        case "krea-2-turbo", "ideogram-4.6-dev", "qwen-image-2.1", "flux-3-image-klein", "anima", VideoCatalogue.ltx25StoreModelID: return id
        case "minimax-h3-image": return "h3-image"
        default: return nil
        }
    }

    /// Bits (8 / 6 / 4) to preselect among `offered`, or nil when the table has no entry or nothing fits.
    public static func recommendedBits(
        storeModel id: String, offered: [Int], physicalMemoryGB: Double,
        footprints: FootprintTable = .shared
    ) -> Int? {
        guard let key = footprintKey(forStoreModel: id) else { return nil }
        return offered.sorted(by: >).first { bits in
            guard let fp = footprints.footprint(modelID: key, bits: bits) else { return false }
            return fp.peakMemoryGB + footprints.headroomGB <= physicalMemoryGB + 1e-9
        }
    }

    public static func variant(forBits bits: Int) -> Variant? {
        switch bits { case 8: .q8; case 6: .q6; case 4: .q4; default: nil }
    }
}
