import Foundation
import QuantumModels
import QuantumStore

// MARK: - Engine `weights` (PROTOCOL.md "weights: the job contract")

/// One store model of an engine job: the manifest's facts plus logical path → absolute blob path.
public struct EngineModelWeights: Codable, Equatable, Sendable {
    public var modelId: String
    public var variant: String
    public var bits: Int
    public var groupSize: Int
    public var files: [String: String]

    public init(modelId: String, variant: String, bits: Int, groupSize: Int, files: [String: String]) {
        self.modelId = modelId; self.variant = variant; self.bits = bits; self.groupSize = groupSize; self.files = files
    }
}

/// The `weights` field of `generate` and `rewrite`: `{"models": [...]}`.
public struct EngineWeights: Codable, Equatable, Sendable {
    public var models: [EngineModelWeights]
    public init(models: [EngineModelWeights]) { self.models = models }
}

// MARK: - What a job step needs

/// The store models one engine step reads. The job's variant (q8 | q6 | q4 | native) is the one the user installed for the row.
public struct ModelNeed: Hashable, Sendable {
    /// Store model ids, in the order they go into the job (H3-Image: the converted model, then the text encoder).
    public let modelIds: [String]
    /// "Krea 2 Turbo": names the need in messages.
    public let title: String

    public init(modelIds: [String], title: String) { self.modelIds = modelIds; self.title = title }

    /// The Models row to focus: the first model of the need.
    public var focusTarget: String { modelIds[0] }

    /// The store models a generation of `model` reads. `variant` is the request's variant (`dev` | `turbo` for Fibo 2).
    /// nil for a family that has no store model.
    public static func generation(_ model: ModelEntry, variant: String?) -> ModelNeed? {
        switch model.family {
        case .krea2: return ModelNeed(modelIds: ["krea-2-turbo"], title: model.label)
        case .ideogram46: return ModelNeed(modelIds: ["ideogram-4.6-dev"], title: model.label)
        case .qwen21: return ModelNeed(modelIds: ["qwen-image-2.1"], title: model.label)
        case .flux3: return ModelNeed(modelIds: ["flux-3-image-klein"], title: model.label)
        case .moss: return ModelNeed(modelIds: ["moss-image-sft"], title: model.label)
        case .fibo2:
            let turbo = (variant ?? model.capabilities.defaultVariant ?? "dev") == "turbo"
            return ModelNeed(modelIds: [turbo ? "fibo-2-edit-turbo" : "fibo-2-dev"],
                             title: turbo ? "\(model.label) (turbo edits)" : "\(model.label) (dev)")
        case .h3image: return ModelNeed(modelIds: ["minimax-h3-image", "qwen3-vl-32b-text-encoder"], title: model.label)
        case .anima: return ModelNeed(modelIds: ["anima"], title: model.label)
        case .ltx25: return ModelNeed(modelIds: [VideoCatalogue.ltx25StoreModelID], title: model.label)
        case .wan22: return ModelNeed(modelIds: [model.id], title: model.label)
        default: return nil
        }
    }

    /// The logical paths each model of a job contributes (one place, brief A1d). H3-Image's text encoder is the published
    /// `qwen3-vl-32b-text-encoder`: the converted H3 model leaves `text_encoder/` to it (its `from` component), and the encoder
    /// model contributes `text_encoder/` only. The encoder's tokenizer is not sent: H3 ships its own `tokenizer/`
    /// (A1c STOP, decision (a)); without this filter the two file maps would carry two `tokenizer/` sets.
    static let excludedJobPrefixes: [String: [String]] = ["minimax-h3-image": ["text_encoder/"]]
    static let includedJobPrefixes: [String: [String]] = ["qwen3-vl-32b-text-encoder": ["text_encoder/"]]

    /// The job's `files` of one model: logical path → blob path, with the prefixes above applied.
    public static func jobFiles(modelId: String, _ files: [String: String]) -> [String: String] {
        files.filter { path, _ in
            if let excluded = excludedJobPrefixes[modelId], excluded.contains(where: { path.hasPrefix($0) }) { return false }
            if let included = includedJobPrefixes[modelId] { return included.contains { path.hasPrefix($0) } }
            return true
        }
    }

    public static let rewriter = ModelNeed(modelIds: [Rewriter.storeModelId], title: Rewriter.displayName)
}

public enum ModelSourceError: Error, LocalizedError, Equatable {
    case notInstalled(String)
    case notInCatalogue(String)

    public var errorDescription: String? {
        switch self {
        case .notInstalled(let t): return "\(t) is not installed. Install it from Models… in the toolbar."
        case .notInCatalogue(let t): return "\(t) is not in the model catalogue."
        }
    }
}

// MARK: - Job leases

/// Resolved model files of one engine step, under store leases that hold until `release()`. A lease keeps the store's
/// garbage collection (and another app's removal of the model) from deleting the blobs while the engine reads them.
public final class JobLease: @unchecked Sendable {
    public let need: ModelNeed
    private let lease: ModelLease
    /// The row's variant; a member that offers only `native` is held under that one.
    private let variant: Variant

    init(need: ModelNeed, lease: ModelLease, variant: Variant) {
        self.need = need; self.lease = lease; self.variant = variant
    }

    /// Number of models still under lease.
    public var heldCount: Int { lease.heldCount }

    /// The store model ids this lease holds.
    public var modelIds: [String] { need.modelIds }

    /// The engine job's `weights`, one entry per model of the need: its manifest's variant, bits and groupSize (0 / 0 for a
    /// native model) and every file of the manifest by logical path.
    public func engineWeights() throws -> EngineWeights {
        var models: [EngineModelWeights] = []
        for id in need.modelIds {
            let r = try lease.resolved(id, variantFor(id))
            let q = r.manifest.quantization
            models.append(EngineModelWeights(
                modelId: id, variant: r.manifest.variant.rawValue,
                bits: q?.bits ?? 0, groupSize: q?.groupSize ?? 0,
                files: ModelNeed.jobFiles(modelId: id, r.allFiles.mapValues { $0.path })))
        }
        return EngineWeights(models: models)
    }

    /// A model that offers one variant uses it (native); any other follows the row.
    private func variantFor(_ id: String) -> Variant {
        for held in [variant, .native] where (try? lease.resolved(id, held)) != nil { return held }
        return variant
    }

    /// True when a model of this job says `license.contentFilter: required` in its manifest (ADR 0008): the filter is then on whatever
    /// the Settings switch says.
    public var manifestRequiresContentFilter: Bool {
        need.modelIds.contains { id in
            (try? lease.resolved(id, variantFor(id)))?.manifest.license.contentFilter == .required
        }
    }

    /// Releases every lease taken for this job. Safe to call twice.
    public func release() async { await lease.release() }
}

// MARK: - Warm engine leases (I5)

/// The leases of what the warm engine keeps loaded: the diffusion model and the rewriter each have one slot.
/// A lease stays until the slot gets another model, the engine unloads or exits, or the Models sheet asks to remove the model.
/// (The engine may drop its rewriter under memory pressure without telling the app; the lease then outlives the weights
/// until the next unload, which only delays a removal.)
public final class ResidentLeases: @unchecked Sendable {
    public enum Slot: Hashable, Sendable { case diffusion, rewriter }

    private let lock = NSLock()
    private var held: [Slot: JobLease] = [:]

    public init() {}

    public var heldSlots: Set<Slot> { lock.withLock { Set(held.keys) } }
    public func lease(in slot: Slot) -> JobLease? { lock.withLock { held[slot] } }

    /// Keeps `lease` for the slot and releases the one it replaces.
    public func hold(_ lease: JobLease, in slot: Slot) async {
        let old = lock.withLock { () -> JobLease? in
            let o = held[slot]; held[slot] = lease; return o
        }
        if let old, old !== lease { await old.release() }
    }

    /// True when a slot holds any of the models.
    public func holds(anyOf modelIds: [String]) -> Bool {
        let ids = Set(modelIds)
        return lock.withLock { held.values.contains { !ids.isDisjoint(with: $0.modelIds) } }
    }

    /// Releases the slots that hold any of the models (a removal from the Models sheet).
    public func release(ifHolding modelIds: [String]) async {
        let ids = Set(modelIds)
        let gone = lock.withLock { () -> [JobLease] in
            let slots = held.filter { !ids.isDisjoint(with: $0.value.modelIds) }.map(\.key)
            return slots.compactMap { held.removeValue(forKey: $0) }
        }
        for l in gone { await l.release() }
    }

    /// The engine unloaded or exited: nothing stays loaded.
    public func releaseAll() async {
        let all = lock.withLock { () -> [JobLease] in let a = Array(held.values); held = [:]; return a }
        for l in all { await l.release() }
    }
}

// MARK: - ModelSource

/// QIS's door to the shared model store: the app's `AppModels` (the Models sheet, installs, removal, licences) and the
/// per-job resolution under leases. Nothing else in the app opens a model file.
@MainActor
public final class ModelSource {
    /// QIS's Models controller: the sheet's model, the requirement key `com.exalandru.qis`, the store.
    public let models: AppModels
    /// What the warm engine keeps loaded (released on unload, exit and removal).
    public nonisolated let resident = ResidentLeases()
    private let queuedJobs: QueuedJobCounter
    /// Unloads the warm engine (`bind(engine:)`); called before a model it holds is removed.
    private var engineUnload: (@Sendable () async -> Void)?

    /// Queued jobs that read the given store models (the remove dialog says how many will ask again). Set by the queue's owner.
    public func setQueuedJobCounter(_ count: @escaping @MainActor ([String]) -> Int) { queuedJobs.count = count }

    /// The engine host the on-device conversions run on (set by `bind(engine:)`).
    public nonisolated let conversionEngine: ConversionEngineLink

    /// `animaSource` / `h3Source`: the upstream files of the conversions (the pinned ones; a test passes tiny pinned files).
    public init(store: ModelStore, transport: any BlobTransport, requirements: AppRequirements = ModelSource.bundledRequirements(),
                animaSource: UpstreamSource = .anima, h3Source: UpstreamSource = .h3Image,
                physicalMemoryGB: Double = SystemHardware.physicalMemoryGB(),
                freeSpace: @escaping @Sendable (URL) -> Int64 = { VolumeInfo.read(at: AppModels.existingAncestor($0)).freeBytes ?? 0 }) {
        let counter = QueuedJobCounter()
        let link = ConversionEngineLink()
        self.conversionEngine = link
        self.queuedJobs = counter
        self.models = AppModels(app: .qis, requirements: requirements, store: store, transport: transport,
                                recommend: { ModelSource.recommendedVariant($0, physicalMemoryGB: physicalMemoryGB) },
                                freeSpace: freeSpace,
                                jobsUsing: { ids in counter.count(ids) },
                                localConverters: [AnimaConverter(source: animaSource, transport: transport, engine: link),
                                                  H3ImageConverter(source: h3Source, transport: transport, engine: link)])
        // Removing or switching a model in the sheet: the warm engine lets go of it first (it unloads, its lease ends), then GC runs.
        self.models.willRelease = { [weak self] ids in await self?.letGo(ids) }
    }

    /// Ties the warm leases to the engine: its exit (quit, idle stop, crash) ends them, and removing a model it holds warm unloads it first.
    public func bind(engine: EngineHost) {
        let resident = self.resident
        conversionEngine.set(engine)
        engine.addStopObserver { _ in Task { await resident.releaseAll() } }
        engineUnload = { [weak engine] in _ = try? await engine?.unload() }
    }

    /// Asks the engine to unload (when it holds one of the models warm) and ends the warm leases of the models.
    func letGo(_ modelIds: [String]) async {
        if resident.holds(anyOf: modelIds) { await engineUnload?() }
        await resident.release(ifHolding: modelIds)
    }

    /// The shared model store: `QP_STORE_ROOT`, else the per-user location decided by QuantumKit (`StoreLocation`). `home` is
    /// injectable so tests never read the real Library.
    public static func standard(env: [String: String] = ProcessInfo.processInfo.environment,
                                home: URL = FileManager.default.homeDirectoryForCurrentUser) -> ModelSource {
        let root = StoreLocation.resolve(environment: env, home: home)
        return ModelSource(store: ModelStore(layout: StoreLayout(root: root), bundleId: SuiteApp.qis.bundleId), transport: URLSessionTransport())
    }

    /// `quantum-requirements.json` embedded in the app (store spec §3.3).
    public nonisolated static func bundledRequirements() -> AppRequirements {
        let url = BundledResources.url("quantum-requirements", "json")
        guard let d = try? Data(contentsOf: url), let r = try? AppRequirements.decode(from: d) else {
            preconditionFailure("quantum-requirements.json is missing or invalid in the app bundle")
        }
        return r
    }

    /// The precision this Mac should use for a catalogue entry (`PrecisionRecommendation`); nil for models without a footprint.
    nonisolated static func recommendedVariant(_ e: CatalogueEntry, physicalMemoryGB: Double) -> Variant? {
        let offered = e.variants.keys.compactMap { Variant(rawValue: $0) }.compactMap { v -> Int? in
            switch v { case .q8: 8; case .q6: 6; case .q4: 4; default: nil }
        }
        return PrecisionRecommendation.recommendedBits(storeModel: e.modelId, offered: offered, physicalMemoryGB: physicalMemoryGB)
            .flatMap { PrecisionRecommendation.variant(forBits: $0) }
    }

    public var storeRoot: URL { models.store.layout.root }
    public var isInstalling: Bool { models.isInstalling }

    public func start() async {
        // Before any install of this run: what an earlier run's interrupted conversion left in the store's tmp/.
        try? await models.store.open()
        ConversionTrace.sweep(tmpDir: models.store.layout.tmpDir)
        await models.start()
    }
    public func refreshCatalogue() async { await models.refreshCatalogue() }
    public func reload() async { await models.reload() }

    /// The Models row that holds the need's first model.
    public func row(for need: ModelNeed) -> ModelRow? { models.rows.first { $0.modelIds.contains(need.modelIds[0]) } }

    /// The variant the user installed for the row of `need` (every model of the row installed for QIS), else nil.
    public func installedVariant(for need: ModelNeed) -> Variant? { row(for: need)?.installedVariant }

    public func isInstalled(_ need: ModelNeed) -> Bool { installedVariant(for: need) != nil }

    /// Where a need stands: installed, in the catalogue but not installed, or not in the catalogue at all (a model the app lists in
    /// `quantum-requirements.json` before it is published: LTX-2.5 until its publication). The app shows the last as "not available yet".
    public enum Availability: Equatable, Sendable {
        case installed(Variant)
        case notInstalled
        case notPublished
    }

    public func availability(of need: ModelNeed) -> Availability {
        guard let row = row(for: need), row.inCatalogue else { return .notPublished }
        guard let v = row.installedVariant else { return .notInstalled }
        return .installed(v)
    }

    /// Resolves every model of `need` under store leases, all or nothing. The caller keeps the returned lease for the whole
    /// step and calls `release()` when the step ends, is cancelled or fails (or hands it to `resident`).
    public func acquire(_ need: ModelNeed) async throws -> JobLease {
        guard let row = row(for: need) else { throw ModelSourceError.notInCatalogue(need.title) }
        guard let v = row.installedVariant else { throw ModelSourceError.notInstalled(need.title) }
        do {
            let lease = try await models.acquire(modelIds: need.modelIds, variant: v)
            return JobLease(need: need, lease: lease, variant: v)
        } catch is ModelAcquireError {
            throw ModelSourceError.notInstalled(need.title)
        }
    }

    /// What the content filter's model is, resolved for one job or re-check. Does NOT trust the cached Models rows alone: a row
    /// that is stale or not built yet (first job after launch, an install made by another process, a reload that raced) used to
    /// read as "not installed". The store is asked directly; only its own "not installed / not required" answer counts as such,
    /// and any other failure is `unavailable` (installed, but not usable right now).
    public enum ContentFilterResolution: Sendable {
        case ready(JobLease, weights: String)
        case notInstalled
        case unavailable(String)
    }

    public func resolveContentFilter() async -> ContentFilterResolution {
        let need = ModelNeed.contentFilter
        var lastFailure = "the content filter model could not be opened"
        for attempt in 0..<2 {
            if attempt == 1 { await models.reload(); try? await Task.sleep(nanoseconds: 150_000_000) }
            var variants: [Variant] = []
            for v in [installedVariant(for: need), Variant.native] { if let v, !variants.contains(v) { variants.append(v) } }
            var definitelyMissing = true
            for v in variants {
                let lease: ModelLease
                do { lease = try await models.acquire(modelIds: need.modelIds, variant: v) }
                catch is ModelAcquireError { continue }
                catch { definitelyMissing = false; lastFailure = describe(error); continue }
                let job = JobLease(need: need, lease: lease, variant: v)
                do {
                    let weights = try job.engineWeights().models.first?.files.first(where: { $0.key.hasSuffix("model.safetensors") })?.value
                    if let weights, FileManager.default.fileExists(atPath: weights) { return .ready(job, weights: weights) }
                    lastFailure = "the content filter's weights file is missing from the store"
                } catch { lastFailure = describe(error) }
                definitelyMissing = false
                await job.release()
            }
            if definitelyMissing && attempt == 1 { return .notInstalled }
        }
        return .unavailable(lastFailure)
    }

    private func describe(_ error: Error) -> String { (error as? LocalizedError)?.errorDescription ?? String(describing: error) }

    /// The logical paths of the installed manifest of `need`'s first model (the composer's Decoder row asks which video
    /// decoder files the installed model has); nil when the need is not installed or its manifest cannot be read.
    public func installedFilePaths(for need: ModelNeed) async -> Set<String>? {
        guard let variant = installedVariant(for: need), let id = need.modelIds.first else { return nil }
        let installs = try? await models.store.installs()
        guard let entry = installs?.installed
            .filter({ $0.modelId == id && $0.variant == variant })
            .max(by: { $0.release < $1.release }),
            let data = try? Data(contentsOf: models.store.layout.manifestURL(modelId: id, variant: variant, release: entry.release)),
            let manifest = try? ModelManifest.decode(from: data)
        else { return nil }
        return Set(manifest.components.values.flatMap { $0.files.map(\.path) } + manifest.files.keys)
    }
}

/// Holds the queue's job counter so the Models controller (created before the queue) can ask it.
@MainActor
final class QueuedJobCounter {
    var count: @MainActor ([String]) -> Int = { _ in 0 }
}

/// Files shipped inside the app: `quantum-requirements.json` and `footprints.json`. In the app bundle they sit in
/// Contents/Resources (the Makefile copies them); in a SwiftPM build (tests, `swift run`) they come from QISCore's resource bundle.
public enum BundledResources {
    public static func url(_ name: String, _ ext: String) -> URL {
        if let u = Bundle.main.url(forResource: name, withExtension: ext) { return u }
        return Bundle.module.url(forResource: name, withExtension: ext)
            ?? Bundle.module.bundleURL.appendingPathComponent("\(name).\(ext)")
    }
}
