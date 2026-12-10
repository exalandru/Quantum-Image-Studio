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

// MARK: - The install every conversion shares (Anima, H3-Image)

/// What one converted model is: its pinned upstream, licence, engine family and the facts its manifest states.
struct LocalConversionSpec {
    let modelId: String
    let displayName: String
    /// The engine's family name (`anima`, `h3image`): the converter record must say the same.
    let family: String
    /// The key of the footprint table (`footprints.json`) the peak memory comes from.
    let footprintKey: String
    /// The release number of the local manifest (a local conversion has no catalogue release).
    let release: Int
    let source: UpstreamSource
    let license: CatalogueLicense
    /// Components the converter record must list (anything else is a refusal).
    let requiredComponents: Set<String>
    let footprints: FootprintTable
    /// Bytes the converted model occupies for a variant (the row's size; the convert phase's progress total).
    let producedBytes: @Sendable (Variant) -> Int64
    /// The NOTICE file's text for a variant.
    let notice: @Sendable (Variant) -> String
}

/// The one download → convert → manifest → register → clean-up path of every converted model (plan D12, brief A1c/A1d).
enum LocalConversionPipeline {
    /// `externalComponents` are components the model takes from an installed catalogue model (`from`, H3-Image's text encoder);
    /// their files are not produced or stored again, only listed (QuantumStore checks them against that model).
    static func install(
        spec: LocalConversionSpec, variant: Variant, bits: Int,
        transport: any BlobTransport, engine: ConversionEngineLink,
        progress: @escaping @Sendable (ConversionProgress) -> Void, context: LocalConversionContext,
        externalComponents: @Sendable (ModelStore) async throws -> [String: ComponentManifest]
    ) async throws {
        let source = spec.source
        let layout = context.store.layout
        let work = layout.tmpDir.appendingPathComponent("\(spec.modelId)-convert-\(UUID().uuidString)", isDirectory: true)
        var originals: [String: VerifiedFile] = [:]
        // What this run puts into tmp/ is recorded under this process's name, so a run cut short by a force quit can be cleaned up
        // at the next launch (`ConversionTrace.sweep`).
        let trace = ConversionTrace(tmpDir: layout.tmpDir)
        trace.note(directory: work)
        trace.note(directory: URL(fileURLWithPath: work.path + ".partial", isDirectory: true))
        // Originals and the conversion's output are deleted whatever happens (done, failed, cancelled); QuantumKit's own
        // clean-up of `makeWriter` files is the second line.
        defer {
            for (_, f) in originals { try? FileManager.default.removeItem(at: f.url) }
            try? FileManager.default.removeItem(at: work)
            try? FileManager.default.removeItem(at: URL(fileURLWithPath: work.path + ".partial", isDirectory: true))
            trace.finish()
        }

        // 1. Download, every file checked against its pinned size and sha256 while it arrives.
        let total = source.downloadBytes
        let counter = LockedCounter()
        progress(ConversionProgress(phase: .downloading, doneBytes: 0, totalBytes: total))
        for file in source.files {
            try context.checkCancellation()
            let writer = try trace.makeWriter(context)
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
        let producedEstimate = spec.producedBytes(variant)
        let requestID = "convert-\(UUID().uuidString.prefix(8))"
        let request = EngineConvertRequest(
            id: requestID, family: spec.family, modelId: spec.modelId,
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

        // The originals are no longer needed (they are not part of the model): free their bytes before the output is published.
        for path in source.engineFiles.map(\.path) {
            if let f = originals[path] { try? FileManager.default.removeItem(at: f.url); originals[path] = nil }
        }

        // 3. The converter's record → the store manifest; the produced files → verified files in tmp.
        let record = try ConverterRecord.read(from: work)
        try check(record, family: spec.family, bits: bits, modelId: spec.modelId, required: spec.requiredComponents)
        var produced: [String: VerifiedFile] = [:]
        var components: [String: ComponentManifest] = [:]
        var precisions: [String: Precision] = [:]
        var total2: Int64 = 0
        for name in record.components.keys.sorted() {
            let c = record.components[name]!
            let prec = precision(component: name, quantized: c.quantized, bits: c.bits ?? record.bits)
            precisions[name] = prec
            var entries: [FileEntry] = []
            for f in c.files {
                try context.checkCancellation()
                let src = work.appendingPathComponent(f.path)
                guard FileManager.default.fileExists(atPath: src.path) else { throw LocalConversionFailure.record("\(f.path) is missing in the converter's output") }
                // Into tmp/ (same volume, a rename): `verify` and the store's `put` only take files directly there.
                let slot = try trace.makeWriter(context); slot.close()
                guard rename(src.path, slot.url.path) == 0 else { throw LocalConversionFailure.record("could not move \(f.path)") }
                produced[f.path] = try context.store.blobs.verify(file: slot.url, expectedBytes: f.bytes, expectedSHA256: f.sha256)
                entries.append(FileEntry(path: f.path, bytes: f.bytes, sha256: f.sha256))
                total2 += f.bytes
            }
            components[name] = ComponentManifest(precision: prec, files: entries)
        }
        for (name, external) in try await externalComponents(context.store) {
            guard components[name] == nil else { throw LocalConversionFailure.record("\(name) is both produced and external") }
            components[name] = external
            precisions[name] = external.precision
            total2 += external.files.reduce(0) { $0 + $1.bytes }
        }

        // LICENSE = the pinned upstream licence text (kept from the download); NOTICE = written here.
        guard let licenseFile = originals[source.licensePath] else { throw LocalConversionFailure.record("the licence text was not downloaded") }
        let noticeWriter = try trace.makeWriter(context)
        try noticeWriter.append(Data(spec.notice(variant).utf8))
        let noticeFile = try noticeWriter.finish()
        produced["LICENSE"] = licenseFile
        produced["NOTICE"] = noticeFile
        originals[source.licensePath] = nil   // published as a blob now; not ours to delete
        let aux = ["LICENSE": AuxiliaryFile(bytes: licenseFile.bytes, sha256: licenseFile.sha256),
                   "NOTICE": AuxiliaryFile(bytes: noticeFile.bytes, sha256: noticeFile.sha256)]
        total2 += licenseFile.bytes + noticeFile.bytes

        let peak = spec.footprints.footprint(modelID: spec.footprintKey, bits: bits)?.peakMemoryGB ?? 8
        let license = spec.license
        let manifest = ModelManifest(
            modelId: spec.modelId, displayName: spec.displayName, variant: variant, release: spec.release, origin: .localConversion,
            engine: Engine(family: record.family, formatVersion: record.formatVersion, predicateVersion: record.predicateVersion),
            quantization: Quantization(recipe: "qis-\(record.family)-r\(record.predicateVersion)", bits: record.bits, groupSize: record.groupSize,
                                       componentPrecision: precisions, keepBF16: []),
            provenance: Provenance(sources: source.provenanceSources, converter: nil,
                                   createdAt: ISO8601DateFormatter().string(from: Date())),
            license: License(id: license.id, name: license.name ?? license.id, file: "LICENSE", notice: "NOTICE",
                             acceptance: license.acceptance, restrictions: license.restrictions, label: license.label, contentFilter: .none),
            requires: Requires(storeClient: 1, recommendedMemoryGB: Int((peak + spec.footprints.headroomGB).rounded(.up))),
            components: components, files: aux, totalBytes: total2)
        progress(ConversionProgress(phase: .converting, doneBytes: produced.values.reduce(0) { $0 + $1.bytes }, totalBytes: max(total2, 1)))
        try context.checkCancellation()
        try await context.register(manifest: manifest, files: produced)
    }

    /// The record must be this family, at the requested width, and list every required component.
    static func check(_ record: ConverterRecord, family: String, bits: Int, modelId: String, required: Set<String>) throws {
        guard record.family == family else { throw LocalConversionFailure.record("family \(record.family), expected \(family)") }
        guard record.bits == bits else { throw LocalConversionFailure.record("\(record.bits)-bit output, \(bits) requested") }
        let missing = required.subtracting(record.components.keys)
        guard missing.isEmpty else { throw LocalConversionFailure.record("components missing: \(missing.sorted().joined(separator: ", "))") }
    }

    /// Quantised components carry their bits; tokenizers are not weights; the rest (VAE, text conditioner) stay bf16.
    static func precision(component: String, quantized: Bool, bits: Int) -> Precision {
        if quantized { return bits == 8 ? .q8 : bits == 6 ? .q6 : .q4 }
        return component.contains("tokenizer") ? .none : .bf16
    }

    /// Bits of a variant (the engine's `convert` `bits`); nil for a variant that is not a quantisation.
    static func bits(of variant: Variant) -> Int? {
        switch variant { case .q8: 8; case .q6: 6; case .q4: 4; case .native: nil }
    }
}

// MARK: - Anima

/// Anima (CircleStone Labs): downloaded from its two pinned upstream repos and converted on this Mac into ONE store model that
/// holds both DiTs (`transformer_aesthetic/`, `transformer_turbo/`), the text encoder, the text conditioner, the tokenizers and
/// the VAE; the composer's Aesthetic / Turbo toggle picks the DiT through the job's `variant` (A1b goldens).
/// Variants: q8, q6 and q4 (q4 is MIXED 4-bit: the engine keeps the text encoder, the adaLN / timestep / output paths, the
/// cross-attention and the first and last block at 8 bits, `AnimaQuantPolicy`). `install` = download → engine `convert` → manifest → register → clean up.
public struct AnimaConverter: LocalConverter {
    public static let storeModelId = "anima"
    public static let family = "anima"
    /// The release number of the local manifest (a local conversion has no catalogue release).
    public static let release = 1
    static let requiredComponents: Set<String> = ["text_encoder", "text_conditioner", "transformer_aesthetic", "transformer_turbo", "vae", "tokenizer", "t5_tokenizer"]

    public let modelId = AnimaConverter.storeModelId
    public let displayName = "Anima"
    public let category: String? = "Image"
    public let variants: [Variant] = [.q8, .q6, .q4]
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

    /// Bytes the converted model occupies at the converter's bit width `b` (8, 6 or 4): the table's `convertedBytes`
    /// (`footprints.json`: 5 474 295 783 B at 8 bits and 4 386 069 623 B at 6, both measured; 4 165 672 935 B at 4, an ESTIMATE,
    /// `measured: false`). The quantised weights are 4.353 G parameters (both DiTs and the Qwen3-0.6B encoder, counted from the
    /// tensor shapes; the two measured sizes agree with that count to 1 KB), 1.0625 B per parameter at 8 bits and 0.8125 at 6
    /// (scales and biases included), over a fixed 0.85 GB of unquantised text conditioner, VAE and tokenizers. The q4 model is mixed
    /// (`AnimaQuantPolicy`): 2 × 1.309 G bulk parameters at 0.5625 B, 2 × 0.648 G DiT parameters and the 0.44 G encoder kept at 8
    /// bits (1.0625 B), so it is only 0.22 GB below q6. For a width the table lacks (none today) the size is linear through
    /// the 8- and 6-bit points. The two licence files are included (a few KB).
    public func producedBytes(for variant: Variant) -> Int64 {
        guard let bits = LocalConversionPipeline.bits(of: variant) else { return 0 }
        return Self.producedBytes(bits: bits, footprints: footprints)
    }

    static func producedBytes(bits: Int, footprints: FootprintTable) -> Int64 {
        if let fp = footprints.footprint(modelID: "anima", bits: bits) { return fp.convertedBytes }
        guard let hi = footprints.footprint(modelID: "anima", bits: 8), let lo = footprints.footprint(modelID: "anima", bits: 6) else { return 0 }
        let perBit = (hi.convertedBytes - lo.convertedBytes) / 2
        return max(0, hi.convertedBytes - Int64(8 - bits) * perBit)
    }

    // Install

    public func install(variant: Variant, progress: @escaping @Sendable (ConversionProgress) -> Void,
                        context: LocalConversionContext) async throws {
        guard let bits = LocalConversionPipeline.bits(of: variant), variants.contains(variant) else {
            throw LocalConversionFailure.engine("Anima has no \(variant.rawValue) variant.")
        }
        try await LocalConversionPipeline.install(
            spec: spec(), variant: variant, bits: bits, transport: transport, engine: engine,
            progress: progress, context: context, externalComponents: { _ in [:] })
    }

    func spec() -> LocalConversionSpec {
        LocalConversionSpec(
            modelId: modelId, displayName: displayName, family: Self.family, footprintKey: "anima", release: Self.release,
            source: source, license: license, requiredComponents: Self.requiredComponents, footprints: footprints,
            producedBytes: { [footprints] v in
                guard let bits = LocalConversionPipeline.bits(of: v) else { return 0 }
                return Self.producedBytes(bits: bits, footprints: footprints)
            },
            notice: { [source] v in Self.notice(variant: v, source: source) })
    }

    // Record checks and the manifest's facts

    static func check(_ record: ConverterRecord, bits: Int, modelId: String) throws {
        try LocalConversionPipeline.check(record, family: family, bits: bits, modelId: modelId, required: requiredComponents)
    }

    static func precision(component: String, quantized: Bool, bits: Int) -> Precision {
        LocalConversionPipeline.precision(component: component, quantized: quantized, bits: bits)
    }

    static func notice(variant: Variant, source: UpstreamSource) -> String {
        var lines = [
            "Anima (\(variant.rawValue)) — converted to MLX and quantised on this Mac by Quantum Image Studio.",
            "",
            "Anima is licensed under the CircleStone Labs Non-Commercial License v1.2 (the file LICENSE). This copy is a modified",
            "version of the original weights: the transformers and the text encoder were quantised to \(variant.rawValue == "q8" ? "8 bits" : variant.rawValue == "q6" ? "6 bits" : "4 bits (mixed: the sensitive layers and the text encoder at 8)"), the files",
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

// MARK: - H3-Image

/// H3-Image (MiniMax): transformer, VAE and tokenizer converted on this Mac from `MiniMaxAI/MiniMax-H3-Image`; the text encoder is
/// the published `qwen3-vl-32b-text-encoder` at the SAME variant, declared as a `from` component of the local manifest and
/// returned by `dependencies(for:)` (installed first, through the catalogue path). Variants q8, q6, q4 (the engine's H3 widths).
/// The encoder's tokenizer is not used: H3 ships its own (`tokenizer/`, the A1c STOP decision (a)).
public struct H3ImageConverter: LocalConverter {
    public static let storeModelId = "minimax-h3-image"
    public static let family = "h3image"
    public static let release = 1
    /// The published text encoder this model takes its `text_encoder` component from, and the release it must be at least.
    public static let encoderModelId = "qwen3-vl-32b-text-encoder"
    public static let encoderMinRelease = 2
    static let requiredComponents: Set<String> = ["transformer", "vae", "tokenizer"]

    public let modelId = H3ImageConverter.storeModelId
    public let displayName = "H3-Image"
    public let category: String? = "Image"
    public let variants: [Variant] = [.q8, .q6, .q4]
    public let license = CatalogueLicense(
        id: "minimax-h3-image-community", name: "MiniMax-H3-Image Community License Agreement", acceptance: .clickThrough,
        restrictions: H3ImageConverter.restrictions, label: "Territory-limited")
    public var licenseURL: URL? { source.pageURL }

    static let restrictions = [
        "Use only inside the Applicable Territory: worldwide except the European Union, the United Kingdom, the Republic of Korea and the United States of America. Use, reproduction, modification, distribution and display outside it are not permitted (licence §V.4)",
        "Commercial use whose annualised revenue exceeds US$1 million, or any hosted service for third parties, needs a separate written authorisation from MiniMax (§IV.1)",
        "A commercial product must display \"MiniMax-H3-Image\" in its user interface (§IV.2)",
    ]

    let source: UpstreamSource
    let transport: any BlobTransport
    let engine: ConversionEngineLink
    let footprints: FootprintTable

    public init(source: UpstreamSource = .h3Image, transport: any BlobTransport, engine: ConversionEngineLink,
                footprints: FootprintTable = .shared) {
        self.source = source; self.transport = transport; self.engine = engine; self.footprints = footprints
    }

    // Sizes

    /// The sum of the pinned upstream sizes (shards, VAE, tokenizer, licence): 68 637 916 237 B.
    public func downloadBytes(for variant: Variant) -> Int64 { source.downloadBytes }

    /// Bytes the converted H3 model occupies at the variant's width: the footprint table's `convertedBytes` (measured at 4 and 6
    /// bits, estimated at 8) minus the published encoder's `text_encoder/` bytes at that width, because the table's figure
    /// includes the encoder that the store installs separately (its 4- and 6-bit figures are consistent with transformer + VAE +
    /// encoder, ~36.7 and ~51.2 GB; the 8-bit figure is an estimate). Unmeasured for the H3 part alone: see the report.
    public func producedBytes(for variant: Variant) -> Int64 {
        guard let bits = LocalConversionPipeline.bits(of: variant) else { return 0 }
        return Self.producedBytes(bits: bits, footprints: footprints)
    }

    static func producedBytes(bits: Int, footprints: FootprintTable) -> Int64 {
        guard let fp = footprints.footprint(modelID: "h3-image", bits: bits), let enc = textEncoderBytes(bits: bits) else { return 0 }
        return max(0, fp.convertedBytes - enc)
    }

    /// `text_encoder/` bytes of the published encoder's manifest (release 2) at each width: q8 27 978 353 630, q6 21 761 608 286, q4 15 544 863 190.
    static func textEncoderBytes(bits: Int) -> Int64? {
        switch bits { case 8: 27_978_353_630; case 6: 21_761_608_286; case 4: 15_544_863_190; default: nil }
    }

    // Dependencies

    /// The encoder at the same variant, installed first through the catalogue path (its licence is Apache-2.0, no click-through).
    public func dependencies(for variant: Variant) -> [LocalConversionDependency] {
        [LocalConversionDependency(modelId: Self.encoderModelId, variant: variant, minRelease: Self.encoderMinRelease)]
    }

    // Install

    public func install(variant: Variant, progress: @escaping @Sendable (ConversionProgress) -> Void,
                        context: LocalConversionContext) async throws {
        guard let bits = LocalConversionPipeline.bits(of: variant), variants.contains(variant) else {
            throw LocalConversionFailure.engine("H3-Image has no \(variant.rawValue) variant.")
        }
        let spec = LocalConversionSpec(
            modelId: modelId, displayName: displayName, family: Self.family, footprintKey: "h3-image", release: Self.release,
            source: source, license: license, requiredComponents: Self.requiredComponents, footprints: footprints,
            producedBytes: { [footprints] v in
                guard let bits = LocalConversionPipeline.bits(of: v) else { return 0 }
                return Self.producedBytes(bits: bits, footprints: footprints)
            },
            notice: { [source] v in Self.notice(variant: v, source: source) })
        try await LocalConversionPipeline.install(
            spec: spec, variant: variant, bits: bits, transport: transport, engine: engine,
            progress: progress, context: context,
            externalComponents: { store in try await Self.textEncoderComponent(store: store, variant: variant) })
    }

    /// The `text_encoder` `from` component: the encoder's own component, as its installed manifest lists it (QuantumStore checks it).
    static func textEncoderComponent(store: ModelStore, variant: Variant) async throws -> [String: ComponentManifest] {
        let installs = try await store.installs()
        guard let rec = installs.installed
            .filter({ $0.modelId == encoderModelId && $0.variant == variant && $0.release >= encoderMinRelease })
            .max(by: { $0.release < $1.release })
        else { throw LocalConversionFailure.record("\(encoderModelId) (\(variant.rawValue)) is not installed") }
        let url = store.layout.manifestURL(modelId: encoderModelId, variant: variant, release: rec.release)
        let encoder = try ModelManifest.decode(from: Data(contentsOf: url))
        guard let te = encoder.components["text_encoder"] else { throw LocalConversionFailure.record("\(encoderModelId) has no text_encoder") }
        let from = ComponentSource(modelId: encoderModelId, variant: variant, release: rec.release)
        // A local manifest has no remotes: the encoder's files are listed by path, bytes and sha256 only.
        let files = te.files.map { FileEntry(path: $0.path, bytes: $0.bytes, sha256: $0.sha256) }
        return ["text_encoder": ComponentManifest(precision: te.precision, files: files, from: from)]
    }

    // Record checks and the manifest's facts

    static func notice(variant: Variant, source: UpstreamSource) -> String {
        var lines = [
            "H3-Image (\(variant.rawValue)) — converted to MLX and quantised on this Mac by Quantum Image Studio.",
            "",
            "MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement, Copyright © 2026 MiniMax.",
            "All Rights Reserved. The file LICENSE is the upstream licence text. This copy is a modified version of the original",
            "weights: the transformer was quantised to \(variant.rawValue == "q8" ? 8 : variant.rawValue == "q6" ? 6 : 4) bits and the files were re-written in MLX layout.",
            "The text encoder is not part of this model: it is the published Qwen3-VL-32B text encoder (Apache-2.0), installed separately.",
            "",
            "Source: \(source.repo) @ \(source.revision)",
        ]
        for c in source.companions { lines.append("Companion: \(c.repo) @ \(c.revision)") }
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
