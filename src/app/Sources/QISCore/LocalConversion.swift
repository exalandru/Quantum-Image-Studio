import Foundation
import QuantumModels
import QuantumStore

// MARK: - The engine as the converter sees it

/// What a converter needs from the engine: one `convert` request, and the cooperative `cancel` of it.
public protocol ConversionEngine: Sendable {
    func convert(_ request: EngineConvertRequest, onEvent: (@Sendable (EngineEvent) -> Void)?) async throws -> EngineConvertOutcome
    func cancel(id: String)
}

extension EngineHost: ConversionEngine {}

/// The app's engine host, handed to the converters once it exists (`ModelSource.bind(engine:)`): the converters are created
/// with the Models controller, before the host.
public final class ConversionEngineLink: @unchecked Sendable {
    private let lock = NSLock()
    private var engine: (any ConversionEngine)?
    public init(_ engine: (any ConversionEngine)? = nil) { self.engine = engine }
    public func set(_ e: (any ConversionEngine)?) { lock.withLock { engine = e } }
    public var current: (any ConversionEngine)? { lock.withLock { engine } }
}

// MARK: - The converter's record (`qis-model.json`, PROTOCOL.md `convert`)

/// What the engine writes next to the components it produced: paths, bytes and sha256 per component, bits, group size.
public struct ConverterRecord: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable { public var path: String; public var bytes: Int64; public var sha256: String }
    public struct Component: Codable, Equatable, Sendable {
        public var quantized: Bool
        public var bits: Int?
        public var groupSize: Int?
        public var files: [File]
        public var totalBytes: Int64
    }
    public var formatVersion: Int
    public var family: String
    public var modelId: String
    public var sourceRepo: String?
    public var sourceRevision: String?
    public var bits: Int
    public var groupSize: Int
    public var predicateVersion: Int
    public var components: [String: Component]

    public static let filename = "qis-model.json"
    public static func read(from directory: URL) throws -> ConverterRecord {
        let data = try Data(contentsOf: directory.appendingPathComponent(filename))
        return try JSONDecoder().decode(ConverterRecord.self, from: data)
    }
}

public enum LocalConversionFailure: Error, Equatable, LocalizedError {
    case engineUnavailable
    case engineBusy
    case engine(String)
    case engineDied(String)
    case record(String)

    public var errorDescription: String? {
        switch self {
        case .engineUnavailable: return "The conversion engine is not available."
        case .engineBusy: return "The engine is busy with another job. Try again when it has finished."
        case .engine(let m): return "The conversion failed: \(m)"
        case .engineDied(let m): return "The conversion engine stopped: \(m)"
        case .record(let m): return "The converter's result was not usable: \(m)"
        }
    }
}

// MARK: - Anima

/// Anima (CircleStone Labs): downloaded from its two pinned upstream repos and converted on this Mac into ONE store model that
/// holds both DiTs (`transformer_aesthetic/`, `transformer_turbo/`), the text encoder, the text conditioner, the tokenizers and
/// the VAE; the composer's Aesthetic / Turbo toggle picks the DiT through the job's `variant` (A1b goldens).
/// Variants: q8 and q6 (the engine refuses 4-bit Anima). `install` = download → engine `convert` → manifest → register → clean up.
public struct AnimaConverter: LocalConverter {
    public static let storeModelId = "anima"
    public static let family = "anima"
    /// The release number of the local manifest (a local conversion has no catalogue release).
    public static let release = 1

    public let modelId = AnimaConverter.storeModelId
    public let displayName = "Anima"
    public let category: String? = "Image"
    public let variants: [Variant] = [.q8, .q6]
    public let license = CatalogueLicense(
        id: "circlestone-labs-nc-1.2", name: "CircleStone Labs Non-Commercial License v1.2", acceptance: .clickThrough,
        restrictions: AnimaConverter.restrictions, label: "Non-commercial")
    public var licenseURL: URL? { source.pageURL }

    static let restrictions = [
        "Non-commercial use only; any use in a product that serves end users, or that earns revenue, needs a licence from CircleStone Labs",
        "Anima is a derivative of NVIDIA Cosmos-Predict2: the NVIDIA Open Model License applies to it as well (\"Built on NVIDIA Cosmos\")",
        "Files converted on this Mac are modified copies: keep the licence and the notice with them when you share them",
    ]

    let source: UpstreamSource
    let transport: any BlobTransport
    let engine: ConversionEngineLink
    let footprints: FootprintTable

    public init(source: UpstreamSource = .anima, transport: any BlobTransport, engine: ConversionEngineLink,
                footprints: FootprintTable = .shared) {
        self.source = source; self.transport = transport; self.engine = engine; self.footprints = footprints
    }

    // Sizes

    /// The sum of the pinned upstream sizes (both DiTs, the encoder, VAE, tokenizers, licence).
    public func downloadBytes(for variant: Variant) -> Int64 { source.downloadBytes }

    /// Bytes the converted model occupies, from the converter's bit width `b` (8 or 6) and the measured footprint table
    /// (`footprints.json`: 5 474 295 783 B at 8 bits, 4 386 069 623 B at 6): `bytes(b)` is the table's `convertedBytes`; for a
    /// width the table lacks it is linear in `b` through the 8- and 6-bit points, `bytes(8) − (8 − b) × (bytes(8) − bytes(6)) / 2`
    /// (about 544 MB per bit: the quantised weights are ~4.78 G parameters, plus the scales and biases, over a fixed ~0.5 GB of
    /// unquantised text conditioner, VAE and tokenizers). The two licence files are included (a few KB).
    public func producedBytes(for variant: Variant) -> Int64 {
        guard let bits = AnimaConverter.bits(of: variant) else { return 0 }
        return Self.producedBytes(bits: bits, footprints: footprints)
    }

    static func producedBytes(bits: Int, footprints: FootprintTable) -> Int64 {
        if let fp = footprints.footprint(modelID: "anima", bits: bits) { return fp.convertedBytes }
        guard let hi = footprints.footprint(modelID: "anima", bits: 8), let lo = footprints.footprint(modelID: "anima", bits: 6) else { return 0 }
        let perBit = (hi.convertedBytes - lo.convertedBytes) / 2
        return max(0, hi.convertedBytes - Int64(8 - bits) * perBit)
    }

    static func bits(of variant: Variant) -> Int? {
        switch variant { case .q8: 8; case .q6: 6; case .q4: 4; case .native: nil }
    }

    // Install

    public func install(variant: Variant, progress: @escaping @Sendable (ConversionProgress) -> Void,
                        context: LocalConversionContext) async throws {
        guard let bits = Self.bits(of: variant), variants.contains(variant) else { throw LocalConversionFailure.engine("Anima has no \(variant.rawValue) variant.") }
        let layout = context.store.layout
        let work = layout.tmpDir.appendingPathComponent("anima-convert-\(UUID().uuidString)", isDirectory: true)
        var originals: [String: VerifiedFile] = [:]
        // Originals and the conversion's output are deleted whatever happens (done, failed, cancelled); QuantumKit's own
        // clean-up of `makeWriter` files is the second line.
        defer {
            for (_, f) in originals { try? FileManager.default.removeItem(at: f.url) }
            try? FileManager.default.removeItem(at: work)
            try? FileManager.default.removeItem(at: URL(fileURLWithPath: work.path + ".partial", isDirectory: true))
        }

        // 1. Download, every file checked against its pinned size and sha256 while it arrives.
        let total = source.downloadBytes
        let counter = LockedCounter()
        progress(ConversionProgress(phase: .downloading, doneBytes: 0, totalBytes: total))
        for file in source.files {
            try context.checkCancellation()
            let writer = try context.makeWriter()
            let verified = try await UpstreamDownloader.download(file, with: transport, into: writer) { n in
                let done = counter.add(n)
                if counter.shouldReport(done) { progress(ConversionProgress(phase: .downloading, doneBytes: done, totalBytes: total)) }
            }
            originals[file.path] = verified
        }
        progress(ConversionProgress(phase: .downloading, doneBytes: total, totalBytes: total))
        try context.checkCancellation()

        // 2. Convert on this Mac through the app's engine host.
        guard let engine = engine.current else { throw LocalConversionFailure.engineUnavailable }
        let producedEstimate = producedBytes(for: variant)
        let requestID = "convert-\(UUID().uuidString.prefix(8))"
        let request = EngineConvertRequest(
            id: requestID, family: Self.family, modelId: modelId,
            weights: EngineConvertWeights(files: Dictionary(uniqueKeysWithValues: source.engineFiles.compactMap { f in originals[f.path].map { (f.path, $0.url.path) } })),
            bits: bits, out: work.path, sourceRepo: source.repo, sourceRevision: source.revision)
        progress(ConversionProgress(phase: .converting, doneBytes: 0, totalBytes: producedEstimate))
        let outcome: EngineConvertOutcome
        do {
            outcome = try await withTaskCancellationHandler {
                try await engine.convert(request) { event in
                    if case .convertProgress(_, _, _, _, let written) = event {
                        progress(ConversionProgress(phase: .converting, doneBytes: min(written, producedEstimate), totalBytes: producedEstimate))
                        // A cancel that arrived before the engine knew this request is ignored by it: say it again.
                        if Task.isCancelled { engine.cancel(id: requestID) }
                    }
                }
            } onCancel: {
                engine.cancel(id: requestID)
            }
        } catch EngineHostError.busy {
            throw LocalConversionFailure.engineBusy
        }
        switch outcome {
        case .converted: break
        case .cancelled: throw CancellationError()
        case .error(_, let message): throw LocalConversionFailure.engine(message)
        case .died(let message, _, _): throw LocalConversionFailure.engineDied(message)
        }
        try context.checkCancellation()

        // The originals are no longer needed (they are not part of the model): free their ~9.8 GB before the output is published.
        for path in source.engineFiles.map(\.path) {
            if let f = originals[path] { try? FileManager.default.removeItem(at: f.url); originals[path] = nil }
        }

        // 3. The converter's record → the store manifest; the produced files → verified files in tmp.
        let record = try ConverterRecord.read(from: work)
        try Self.check(record, bits: bits, modelId: modelId)
        var produced: [String: VerifiedFile] = [:]
        var components: [String: ComponentManifest] = [:]
        var precisions: [String: Precision] = [:]
        var total2: Int64 = 0
        for name in record.components.keys.sorted() {
            let c = record.components[name]!
            let precision = Self.precision(component: name, quantized: c.quantized, bits: c.bits ?? record.bits)
            precisions[name] = precision
            var entries: [FileEntry] = []
            for f in c.files {
                try context.checkCancellation()
                let src = work.appendingPathComponent(f.path)
                guard FileManager.default.fileExists(atPath: src.path) else { throw LocalConversionFailure.record("\(f.path) is missing in the converter's output") }
                // Into tmp/ (same volume, a rename): `verify` and the store's `put` only take files directly there.
                let slot = try context.makeWriter(); slot.close()
                guard rename(src.path, slot.url.path) == 0 else { throw LocalConversionFailure.record("could not move \(f.path)") }
                produced[f.path] = try context.store.blobs.verify(file: slot.url, expectedBytes: f.bytes, expectedSHA256: f.sha256)
                entries.append(FileEntry(path: f.path, bytes: f.bytes, sha256: f.sha256))
                total2 += f.bytes
            }
            components[name] = ComponentManifest(precision: precision, files: entries)
        }

        // LICENSE = the pinned upstream licence text (kept from the download); NOTICE = written here.
        guard let licenseFile = originals[source.licensePath] else { throw LocalConversionFailure.record("the licence text was not downloaded") }
        let noticeWriter = try context.makeWriter()
        try noticeWriter.append(Data(notice(variant: variant).utf8))
        let noticeFile = try noticeWriter.finish()
        produced["LICENSE"] = licenseFile
        produced["NOTICE"] = noticeFile
        originals[source.licensePath] = nil   // published as a blob now; not ours to delete
        let aux = ["LICENSE": AuxiliaryFile(bytes: licenseFile.bytes, sha256: licenseFile.sha256),
                   "NOTICE": AuxiliaryFile(bytes: noticeFile.bytes, sha256: noticeFile.sha256)]
        total2 += licenseFile.bytes + noticeFile.bytes

        let peak = footprints.footprint(modelID: "anima", bits: bits)?.peakMemoryGB ?? 8
        let manifest = ModelManifest(
            modelId: modelId, displayName: displayName, variant: variant, release: Self.release, origin: .localConversion,
            engine: Engine(family: record.family, formatVersion: record.formatVersion, predicateVersion: record.predicateVersion),
            quantization: Quantization(recipe: "qis-\(record.family)-r\(record.predicateVersion)", bits: record.bits, groupSize: record.groupSize,
                                       componentPrecision: precisions, keepBF16: []),
            provenance: Provenance(sourceRepo: source.repo, sourceRevision: source.revision, converter: nil,
                                   createdAt: ISO8601DateFormatter().string(from: Date())),
            license: License(id: license.id, name: license.name ?? license.id, file: "LICENSE", notice: "NOTICE",
                             acceptance: license.acceptance, restrictions: license.restrictions, label: license.label, contentFilter: .none),
            requires: Requires(storeClient: 1, recommendedMemoryGB: Int((peak + footprints.headroomGB).rounded(.up))),
            components: components, files: aux, totalBytes: total2)
        progress(ConversionProgress(phase: .converting, doneBytes: produced.values.reduce(0) { $0 + $1.bytes }, totalBytes: max(total2, 1)))
        try context.checkCancellation()
        try await context.register(manifest: manifest, files: produced)
    }

    // Record checks and the manifest's facts

    static func check(_ record: ConverterRecord, bits: Int, modelId: String) throws {
        guard record.family == family else { throw LocalConversionFailure.record("family \(record.family), expected \(family)") }
        guard record.bits == bits else { throw LocalConversionFailure.record("\(record.bits)-bit output, \(bits) requested") }
        let need: Set<String> = ["text_encoder", "text_conditioner", "transformer_aesthetic", "transformer_turbo", "vae", "tokenizer", "t5_tokenizer"]
        let missing = need.subtracting(record.components.keys)
        guard missing.isEmpty else { throw LocalConversionFailure.record("components missing: \(missing.sorted().joined(separator: ", "))") }
    }

    /// Quantised components carry their bits; tokenizers are not weights; the rest (VAE, text conditioner) stay bf16.
    static func precision(component: String, quantized: Bool, bits: Int) -> Precision {
        if quantized { return bits == 8 ? .q8 : bits == 6 ? .q6 : .q4 }
        return component.contains("tokenizer") ? .none : .bf16
    }

    func notice(variant: Variant) -> String {
        var lines = [
            "Anima (\(variant.rawValue)) — converted to MLX and quantised on this Mac by Quantum Image Studio.",
            "",
            "Anima is licensed under the CircleStone Labs Non-Commercial License v1.2 (the file LICENSE). This copy is a modified",
            "version of the original weights: the transformers and the text encoder were quantised to \(variant.rawValue == "q8" ? 8 : 6) bits, the files",
            "were re-written in MLX layout. Use is limited to non-commercial purposes.",
            "",
            "Anima is a derivative model of NVIDIA Cosmos-Predict2-2B-Text2Image. Licensed by NVIDIA Corporation under the NVIDIA Open",
            "Model License. Built on NVIDIA Cosmos.",
            "",
            "Source: \(source.repo) @ \(source.revision)",
        ]
        for c in source.companions { lines.append("Companion (VAE, tokenizers): \(c.repo) @ \(c.revision)") }
        return lines.joined(separator: "\n") + "\n"
    }
}

/// A byte counter that decides when a progress callback is worth sending (every MiB).
final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var done: Int64 = 0
    private var reported: Int64 = 0
    func add(_ n: Int64) -> Int64 { lock.withLock { done += n; return done } }
    func shouldReport(_ d: Int64) -> Bool {
        lock.withLock { if d - reported >= 1 << 20 { reported = d; return true }; return false }
    }
}
