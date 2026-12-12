import CoreGraphics
import Foundation
import ImageIO
import QuantumSafety
import UniformTypeIdentifiers

// MARK: - Thumbnail Generator

/// Generates gallery thumbnails natively via ImageIO.
/// Format: JPEG (`.jpg`, quality 0.85), longest edge 512 px (matching QDS `THUMBNAIL_EDGE = 512`).
public enum ThumbnailGenerator {
    public static let longestEdge: Int = 512
    public static let jpegQuality: Double = 0.85

    @discardableResult
    public static func generate(
        from sourceURL: URL,
        to destinationURL: URL,
        maxPixelSize: Int = longestEdge
    ) throws -> Bool {
        guard let source = CGImageSourceCreateWithURL(sourceURL as CFURL, nil) else {
            return false
        }
        let thumbOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions as CFDictionary) else {
            return false
        }

        let dir = destinationURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let tmpURL = dir.appendingPathComponent(".\(destinationURL.lastPathComponent).\(UUID().uuidString.prefix(8)).tmp")
        guard let dest = CGImageDestinationCreateWithURL(
            tmpURL as CFURL,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            try? FileManager.default.removeItem(at: tmpURL)
            return false
        }

        let destOptions: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: jpegQuality,
        ]
        CGImageDestinationAddImage(dest, cgImage, destOptions as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            try? FileManager.default.removeItem(at: tmpURL)
            return false
        }

        if rename(tmpURL.path, destinationURL.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: tmpURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(err),
                userInfo: [NSLocalizedDescriptionKey: "rename thumbnail failed: \(String(cString: strerror(err)))"]
            )
        }
        return true
    }
}

// MARK: - Queue Progress

public struct QueueProgress: Equatable, Sendable {
    public var generationID: String
    /// 0-based index of the image currently being generated within the batch.
    public var imageIndex: Int
    /// Total images `n` in this generation batch.
    public var imageCount: Int
    /// 1-based denoising step within the current image (0 before denoising starts).
    public var step: Int
    /// Total denoising steps per image.
    public var steps: Int
    public var stage: EngineStage?
    public var loadingComponent: EngineComponent?
    /// Estimated remaining seconds derived from measured step durations.
    public var etaSeconds: Double?
    /// Latest live preview JPEG bytes (transient, never saved to the library).
    public var previewJPEGData: Data?
    /// 1-based step index corresponding to `previewJPEGData`.
    public var previewStep: Int
    /// True while this job is in its prompt-enhancement (`rewrite`) phase.
    public var isEnhancing: Bool
    /// True when this progress update belongs to a video job: `imageIndex` / `imageCount` count its clips and `step` / `steps`
    /// are overall (denoise 1...8, then refine 9...11).
    public var isVideo: Bool

    /// 1-based image number (`1...imageCount`).
    public var imageNumber: Int {
        min(imageCount, imageIndex + 1)
    }

    public init(
        generationID: String,
        imageIndex: Int,
        imageCount: Int,
        step: Int,
        steps: Int,
        stage: EngineStage?,
        loadingComponent: EngineComponent?,
        etaSeconds: Double?,
        previewJPEGData: Data? = nil,
        previewStep: Int = 0,
        isEnhancing: Bool = false,
        isVideo: Bool = false
    ) {
        self.generationID = generationID
        self.imageIndex = imageIndex
        self.imageCount = imageCount
        self.step = step
        self.steps = steps
        self.stage = stage
        self.loadingComponent = loadingComponent
        self.etaSeconds = etaSeconds
        self.previewJPEGData = previewJPEGData
        self.previewStep = previewStep
        self.isEnhancing = isEnhancing
        self.isVideo = isVideo
    }
}

// MARK: - Generation Queue

/// FIFO GPU generation queue backed directly by `Store`.
///
/// A `queued` generation row in SQLite IS the job; the queue holds no separate job list in memory.
/// Runs strictly one GPU job at a time. `n > 1` is sent as a single `PROTOCOL.md` `generate` request
/// with concrete seeds `seed, seed+1, ...` so the prompt is encoded once.
public final class GenerationQueue: @unchecked Sendable {
    public let store: Store
    public let engine: EngineHost
    public let paths: Paths

    public var clock: @Sendable () -> Date = { Date() }
    public var seedGenerator: @Sendable () -> UInt64 = {
        UInt64.random(in: 1...UInt64(Int64.max - 1024))
    }
    /// Optional override for loading settings (defaults to reading `paths.settingsURL`).
    public var settingsProvider: (@Sendable () -> Settings)?
    /// The developer's custom rewriter (Settings → "Use custom rewriter"): nil = off (the store Stylus 4B);
    /// `.success` = the job built from the folder; `.failure` = the folder is set but unusable and the job
    /// fails with its message. Set by `AppModel`.
    public var customRewriter: (@Sendable () -> Result<EngineWeights, CustomRewriterFolderError>?)?
    /// The shared model store: job leases (a job reads its models under a lease) and the warm engine's leases.
    public let models: ModelSource
    /// ADR 0008 Am. 1: Debug builds only, `QUANTUM_CONTENT_FILTER=off`. Tests set it explicitly.
    public var contentFilterBypass: Bool = ContentFilterPolicy.debugBypass()

    private let lock = NSLock()
    private var started = false
    private var paused: Bool
    private var shuttingDown = false
    private var workerTask: Task<Void, Never>?
    private var activeGenerationID: String?
    private var cancelledActiveID: String?
    private var progress: QueueProgress?
    private var progressObservers: [UUID: @Sendable (QueueProgress?) -> Void] = [:]
    private var generationObservers: [UUID: @Sendable (Generation) -> Void] = [:]
    private var idleContinuations: [CheckedContinuation<Void, Never>] = []

    public init(
        store: Store,
        engine: EngineHost,
        models: ModelSource,
        paths: Paths? = nil
    ) {
        self.store = store
        self.engine = engine
        self.paths = paths ?? store.paths
        self.models = models
        let loaded = (try? Settings.load(from: self.paths.settingsURL)) ?? Settings()
        self.paused = loaded.queuePaused
    }


    // MARK: - Content filter (ADR 0008)

    /// What one job does about the content filter, decided once at its start.
    struct ContentFilterPlan: Sendable {
        /// The filter runs for this job: on in Settings, or the model's licence requires it (never off for those).
        var applies: Bool
        /// The classifier's model is installed and leased: the engine can be asked for verdicts.
        var installed: Bool
        /// The model IS installed but could not be opened for this job: outputs are hidden as "could not be checked".
        var unavailable: Bool = false
        var lease: JobLease?
        /// Absolute `model.safetensors` of the classifier, when `installed`.
        var weights: String?

        static let off = ContentFilterPlan(applies: false, installed: false, lease: nil, weights: nil)

        var request: EngineContentFilterRequest? { weights.map { EngineContentFilterRequest(weights: $0) } }
    }

    /// Decides whether the filter applies and, if so, leases the classifier (`ModelSource.resolveContentFilter`: the store, not
    /// only the cached rows). A missing or unusable classifier does not stop the job: its outputs are all hidden, never shown
    /// unchecked: as "not installed" only when the store says so, otherwise as "could not be checked".
    private func makeContentFilterPlan(modelID: String, family: ModelFamily, manifestRequires: Bool) async -> ContentFilterPlan {
        let settings = settingsProvider?() ?? ((try? Settings.load(from: paths.settingsURL)) ?? Settings())
        let required = ContentFilterPolicy.isRequired(modelID: modelID, family: family, manifestRequires: manifestRequires)
        guard ContentFilterPolicy.applies(settingEnabled: settings.contentFilterEnabled, required: required, bypass: contentFilterBypass) else {
            return .off
        }
        var plan = ContentFilterPlan(applies: true, installed: false, lease: nil, weights: nil)
        switch await models.resolveContentFilter() {
        case .ready(let lease, let weights):
            plan.installed = true; plan.lease = lease; plan.weights = weights
        case .notInstalled:
            break
        case .unavailable:
            plan.unavailable = true
        }
        return plan
    }

    // MARK: Re-check of hidden outputs

    /// What a re-check did.
    public struct RecheckResult: Equatable, Sendable {
        public var checked = 0, passed = 0, flagged = 0, failed = 0
        /// The filter model is not installed (nothing could be checked).
        public var notInstalled = false
        /// The engine could not be asked (busy, died): outputs keep their state.
        public var engineError: String?
    }

    private let recheckLock = NSLock()
    private var rechecking = false

    /// Asks the content filter again about every hidden output that had no verdict (filter not installed / could not check).
    /// Called by "Retry check" and automatically when the filter becomes installed. Clean ones go into the library exactly like
    /// a passed output; flagged ones become "May contain nudity"; the rest stay hidden with the honest reason. Waits for the GPU
    /// slot, so it never runs inside a generation.
    @discardableResult
    public func recheckHeld() async -> RecheckResult {
        var result = RecheckResult()
        let already: Bool = recheckLock.withLock { let r = rechecking; rechecking = true; return r }
        if already { return result }
        defer { recheckLock.withLock { rechecking = false } }
        func pending() -> [(generationID: String, position: Int, isClip: Bool, filename: String, frames: Int?, fps: Int?)] { store.uncheckedHeld() }
        guard !pending().isEmpty else { return result }

        await engine.acquireGPUSlot()
        defer { engine.releaseGPUSlot() }
        let items = pending()   // read again: the wait may have changed it
        guard !items.isEmpty else { return result }
        var touched = Set<String>()
        func apply(_ reason: HoldReason) {
            for it in items { store.updateHold(generationID: it.generationID, position: it.position, to: reason, clip: it.isClip); touched.insert(it.generationID) }
        }
        let resolution = await models.resolveContentFilter()
        let lease: JobLease, weights: String
        switch resolution {
        case .notInstalled:
            result.notInstalled = true
            apply(.filterNotInstalled)
            for id in touched { if let g = try? store.getGeneration(id: id) { notifyGeneration(g) } }
            return result
        case .unavailable(let why):
            result.failed = items.count; result.engineError = why
            apply(.filterFailed)
            for id in touched { if let g = try? store.getGeneration(id: id) { notifyGeneration(g) } }
            return result
        case .ready(let l, let w):
            lease = l; weights = w
        }
        defer { Task { await lease.release() } }

        let files = items.map { EngineCheckFile(path: paths.quarantineURL($0.filename).path, frames: $0.isClip ? $0.frames : nil, fps: $0.isClip ? $0.fps : nil) }
        let answers: [EngineCheckResult]
        do {
            answers = try await engine.checkContent(id: "recheck-\(UUID().uuidString)", weights: weights, files: files)
        } catch {
            result.engineError = error.localizedDescription
            result.failed = items.count
            apply(.filterFailed)
            for id in touched { if let g = try? store.getGeneration(id: id) { notifyGeneration(g) } }
            return result
        }
        let byPath = Dictionary(answers.map { ($0.path, $0.verdict) }, uniquingKeysWith: { a, _ in a })
        for (item, file) in zip(items, files) {
            result.checked += 1
            touched.insert(item.generationID)
            let verdict = byPath[file.path]
            switch ContentFilterPolicy.decide(applies: true, filterInstalled: true, verdict: verdict) {
            case .publish:
                do {
                    if item.isClip { _ = try store.revealClip(generationID: item.generationID, position: item.position) }
                    else { _ = try store.revealImage(generationID: item.generationID, position: item.position) }
                    result.passed += 1
                } catch {
                    store.updateHold(generationID: item.generationID, position: item.position, to: .filterFailed, clip: item.isClip)
                    result.failed += 1
                }
            case .hold(let reason):
                store.updateHold(generationID: item.generationID, position: item.position, to: reason, clip: item.isClip)
                if reason == .flagged { result.flagged += 1 } else { result.failed += 1 }
            }
        }
        for id in touched { if let g = try? store.getGeneration(id: id) { notifyGeneration(g) } }
        return result
    }

    /// The engine's `out` for a file of a job that is filtered: the same name in quarantine (a private temp folder), not in the library.
    private func quarantined(_ path: String) throws -> String {
        try FileManager.default.createDirectory(
            at: paths.quarantineDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        return paths.quarantineURL(URL(fileURLWithPath: path).lastPathComponent).path
    }

    // MARK: - State & Observers

    public var isPaused: Bool {
        lock.lock()
        defer { lock.unlock() }
        return paused
    }

    public var currentGenerationID: String? {
        lock.lock()
        defer { lock.unlock() }
        return activeGenerationID
    }

    public var currentProgress: QueueProgress? {
        lock.lock()
        defer { lock.unlock() }
        return progress
    }

    @discardableResult
    public func addProgressObserver(_ observer: @escaping @Sendable (QueueProgress?) -> Void) -> UUID {
        let token = UUID()
        lock.lock()
        progressObservers[token] = observer
        lock.unlock()
        return token
    }

    public func removeProgressObserver(_ token: UUID) {
        lock.lock()
        progressObservers.removeValue(forKey: token)
        lock.unlock()
    }

    @discardableResult
    public func addGenerationObserver(_ observer: @escaping @Sendable (Generation) -> Void) -> UUID {
        let token = UUID()
        lock.lock()
        generationObservers[token] = observer
        lock.unlock()
        return token
    }

    public func removeGenerationObserver(_ token: UUID) {
        lock.lock()
        generationObservers.removeValue(forKey: token)
        lock.unlock()
    }

    // MARK: - Control

    /// Restores the queue left by the previous run (`Store.restoreInterruptedQueue`) and starts the FIFO queue. Restored jobs wait
    /// with the queue paused (persisted like a pause by the user); the user resumes it. Nothing runs before that.
    @discardableResult
    public func start(restoreQueue: Bool = true) throws -> Store.QueueRestoration {
        var restoration = Store.QueueRestoration(waiting: 0, legacyFailed: 0)
        if restoreQueue {
            restoration = try store.restoreInterruptedQueue(now: clock().timeIntervalSince1970)
            if restoration.waiting > 0 { try pause() }
        }
        lock.lock()
        started = true
        shuttingDown = false
        let shouldWake = !paused
        lock.unlock()
        if shouldWake {
            wakeWorker()
        }
        return restoration
    }

    /// Enqueues a generation into `Store` (if not already present), resolves its `n` concrete seeds,
    /// and wakes the queue if running and not paused.
    @discardableResult
    public func enqueue(_ generation: Generation) throws -> Generation {
        let concreteSeeds = resolveSeeds(existing: generation.seeds, count: max(1, generation.n))
        let stored: Generation
        if let existing = try store.getGeneration(id: generation.id) {
            if existing.seeds != concreteSeeds {
                stored = try store.updateGenerationSeeds(id: existing.id, seeds: concreteSeeds)
            } else {
                stored = existing
            }
        } else {
            stored = try store.appendGeneration(
                id: generation.id,
                projectID: generation.projectID,
                groupID: generation.groupID == generation.id ? nil : generation.groupID,
                prompt: generation.prompt,
                negativePrompt: generation.negativePrompt,
                rewrittenPrompt: generation.rewrittenPrompt,
                rewriteError: generation.rewriteError,
                modelID: generation.modelID,
                kind: generation.kind,
                n: max(1, generation.n),
                width: generation.width,
                height: generation.height,
                steps: generation.steps,
                params: generation.params,
                seeds: concreteSeeds,
                contextImage: generation.contextImage,
                styles: generation.styles,
                medium: generation.medium,
                createdAt: generation.createdAt
            )
        }

        notifyGeneration(stored)
        wakeWorker()
        return stored
    }

    /// Cancels a generation: `queued` -> `cancelled` immediately; `running` -> engine `cancel`.
    public func cancel(id: String) throws {
        guard let gen = try store.getGeneration(id: id) else { return }
        switch gen.status {
        case .queued:
            do {
                let updated = try store.transitionGeneration(
                    id: id,
                    to: .cancelled,
                    now: clock().timeIntervalSince1970
                )
                notifyGeneration(updated)
            } catch StoreError.invalidStatusTransition {
                // Race: transitioned to running right before our cancel; forward to engine.
                engine.cancel(id: id)
            }
        case .running:
            lock.withLock {
                if activeGenerationID == id {
                    cancelledActiveID = id
                }
            }
            engine.cancel(id: id)
        case .completed, .failed, .cancelled:
            break
        }
    }

    /// Pauses the queue: lets any running job finish, starts nothing new. Persisted in `Settings`.
    public func pause() throws {
        lock.lock()
        paused = true
        lock.unlock()
        var settings = loadSettings()
        settings.queuePaused = true
        try settings.save(to: paths.settingsURL)
    }

    /// Resumes the queue and wakes the worker. Persisted in `Settings`.
    public func resume() throws {
        lock.lock()
        paused = false
        lock.unlock()
        var settings = loadSettings()
        settings.queuePaused = false
        try settings.save(to: paths.settingsURL)
        wakeWorker()
    }

    /// Waits until no job is currently running and (either queue is paused or no queued rows remain).
    public func waitUntilIdle() async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let isIdle: Bool = lock.withLock {
                let hasQueued = !paused && ((try? store.nextQueuedGeneration()) != nil)
                if workerTask == nil && activeGenerationID == nil && (!started || paused || !hasQueued) {
                    return true
                }
                idleContinuations.append(cont)
                return false
            }
            if isIdle {
                cont.resume()
            }
        }
    }

    /// Stops starting new jobs, awaits the current job if any, and stops the engine host.
    public func shutdown() async {
        let task: Task<Void, Never>? = lock.withLock {
            shuttingDown = true
            return workerTask
        }
        await task?.value
        await engine.stopAndWait(reason: .requested)
    }

    // MARK: - Worker Loop

    private func wakeWorker() {
        lock.withLock {
            guard started, !paused, !shuttingDown, workerTask == nil else {
                return
            }
            workerTask = Task { [weak self] in
                await self?.runLoop()
            }
        }
    }

    private func runLoop() async {
        while true {
            let shouldStop = lock.withLock { paused || shuttingDown }
            if shouldStop { break }

            let nextJob: Generation?
            do {
                nextJob = try store.nextQueuedGeneration()
            } catch {
                break
            }
            guard let job = nextJob else { break }
            await execute(job)
        }

        let (shouldRestart, waiters): (Bool, [CheckedContinuation<Void, Never>]) = lock.withLock {
            workerTask = nil
            activeGenerationID = nil
            let moreWork = started && !paused && !shuttingDown && ((try? store.nextQueuedGeneration()) != nil)
            if moreWork {
                return (true, [])
            }
            let list = idleContinuations
            idleContinuations.removeAll()
            return (false, list)
        }

        if shouldRestart {
            wakeWorker()
        } else {
            for w in waiters {
                w.resume()
            }
        }
    }

    private func execute(_ initialJob: Generation) async {
        let now = clock().timeIntervalSince1970
        let runningJob: Generation
        do {
            runningJob = try store.transitionGeneration(id: initialJob.id, to: .running, now: now)
        } catch {
            // Cancelled or deleted before we could transition it.
            return
        }

        lock.withLock {
            activeGenerationID = runningJob.id
            cancelledActiveID = nil
        }
        notifyGeneration(runningJob)

        defer {
            lock.withLock {
                activeGenerationID = nil
                cancelledActiveID = nil
                progress = nil
            }
            publishProgress(nil)
        }

        if runningJob.kind == "upscale" {
            finish(id: runningJob.id, status: .failed, error: Store.upscaleMovedErrorMessage)
            return
        }
        if runningJob.medium == .video {
            await executeVideo(runningJob)
            return
        }

        // 1. Validate model in catalogue
        guard let model = Catalogue.model(id: runningJob.modelID) else {
            let replaced = Catalogue.replacementNote(forModelID: runningJob.modelID).map { ". \($0)" } ?? ""
            finish(id: runningJob.id, status: .failed, error: "Unknown model '\(runningJob.modelID)'\(replaced)")
            return
        }
        guard model.status == .available else {
            finish(
                id: runningJob.id,
                status: .failed,
                error: "Model '\(model.label)' is not runnable (status: \(model.status.rawValue))"
            )
            return
        }

        // 2. The model must be installed in the store (a job never downloads)
        let fiboVariant = runningJob.params.variant
        guard let need = ModelNeed.generation(model, variant: fiboVariant), await models.isInstalled(need) else {
            finish(
                id: runningJob.id,
                status: .failed,
                error: "code: weights — \(ModelNeed.generation(model, variant: fiboVariant)?.title ?? model.label) is not installed. Install it from Models… in the toolbar."
            )
            return
        }

        // 2b. Krea 2 styles: the ones that count (known, weight above 0) must be installed too; a job never downloads them
        let effectiveStyles = model.family == .krea2 ? KreaStyleCatalogue.bundled.effective(runningJob.styles) : []
        let styleNeed = ModelNeed.styles(effectiveStyles)
        if let styleNeed, !(await models.isInstalled(styleNeed)) {
            finish(
                id: runningJob.id,
                status: .failed,
                error: "code: weights — \(styleNeed.title) are not installed. Install them from Models… in the toolbar."
            )
            return
        }

        // 3. Ensure concrete seeds (seed, seed+1, ...) are persisted
        let count = max(1, runningJob.n)
        let concreteSeeds = resolveSeeds(existing: runningJob.seeds, count: count)
        if runningJob.seeds != concreteSeeds {
            _ = try? store.updateGenerationSeeds(id: runningJob.id, seeds: concreteSeeds)
        }

        // 4. Allocate images/<uuid>.png targets for the single batch request
        do {
            try paths.ensureDirectories()
        } catch {
            finish(id: runningJob.id, status: .failed, error: "Cannot prepare output directory: \(error.localizedDescription)")
            return
        }

        var targets: [EngineGenerateImageTarget] = []
        targets.reserveCapacity(count)
        for seed in concreteSeeds {
            let filename = "\(UUID().uuidString.lowercased()).png"
            let outURL = paths.imageURL(filename)
            targets.append(EngineGenerateImageTarget(seed: UInt64(bitPattern: seed), out: outURL.path))
        }

        // 5. Build single PROTOCOL.md generate request (with live preview enabled)
        var resolvedInit: EngineGenerateInit?
        if runningJob.isRefinement {
            guard let sourceName = runningJob.refineSourceFilename else {
                finish(id: runningJob.id, status: .failed, error: "Refine job is missing its source image")
                return
            }
            let sourceURL = paths.imageURL(sourceName)
            guard FileManager.default.fileExists(atPath: sourceURL.path) else {
                finish(id: runningJob.id, status: .failed, error: "Source image not found on disk: \(sourceName)")
                return
            }
            resolvedInit = EngineGenerateInit(
                image: sourceURL.path,
                strength: runningJob.params.imageStrength ?? Catalogue.defaultRefineStrength
            )
        }

        var resolvedReferences: [String]?
        let refFilenames = runningJob.referenceImageFilenames
        if !refFilenames.isEmpty && resolvedInit == nil {
            var refPaths: [String] = []
            refPaths.reserveCapacity(refFilenames.count)
            for name in refFilenames {
                let refURL = paths.imageURL(name)
                guard FileManager.default.fileExists(atPath: refURL.path) else {
                    finish(id: runningJob.id, status: .failed, error: "Reference image not found on disk: \(name)")
                    return
                }
                refPaths.append(refURL.path)
            }
            resolvedReferences = refPaths
        }

        // 5. Optional prompt rewrite phase (single job: rewrite -> generate). An Ideogram caption that is already valid JSON is
        // sent as written, and an Ideogram 4.6 edit (reference images) is sent as written too: its caption has another schema.
        let ideogramAlreadyJSON = model.family == .ideogram46 && IdeogramCaptionHelper.isValidCaptionJSON(runningJob.prompt)
        let needsRewrite = runningJob.params.enhance == true
            && !ideogramAlreadyJSON
            && Catalogue.enhanceApplies(to: model, hasReferences: resolvedReferences != nil)

        let expectedSteps: Int
        if let initImg = resolvedInit {
            expectedSteps = Catalogue.actualImg2ImgSteps(steps: runningJob.steps, strength: initImg.strength)
        } else {
            expectedSteps = runningJob.steps
        }

        // Acquire the single GPU slot across rewrite -> generate so they execute atomically as one job.
        await engine.acquireGPUSlot()
        defer { engine.releaseGPUSlot() }

        var effectivePrompt = runningJob.prompt

        if needsRewrite {
            // The rewrite phase is shared with video jobs (`runRewritePhase`); the applied styles' triggers are part of the idea.
            let rewriteIdea = KreaStyleCatalogue.bundled.jobPrompt(runningJob.prompt, applied: effectiveStyles)
            switch await runRewritePhase(
                job: runningJob, target: model.family.rawValue, idea: rewriteIdea, imageCount: count,
                steps: expectedSteps, isVideo: false, durationSeconds: nil
            ) {
            case .rewritten(let text): effectivePrompt = text
            case .unchanged: break
            case .cancelled:
                finish(id: runningJob.id, status: .cancelled, error: nil)
                return
            }
        }

        if lock.withLock({ cancelledActiveID == runningJob.id }) {
            finish(id: runningJob.id, status: .cancelled, error: nil)
            return
        }

        // The stored prompt stays the user's text; the job's prompt ends with each applied style's trigger, in order.
        if !effectiveStyles.isEmpty {
            effectivePrompt = KreaStyleCatalogue.bundled.jobPrompt(effectivePrompt, applied: effectiveStyles)
        }

        // 6. Build single PROTOCOL.md generate request (with live preview enabled)
        let genParams: GenerationParameters
        switch model.family {
        case .krea2:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                sampler: runningJob.params.sampler,
                initImage: resolvedInit,
                references: resolvedReferences,
                preview: true
            )
        case .ideogram46:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                width: runningJob.width,
                height: runningJob.height,
                preset: runningJob.params.preset,
                initImage: resolvedInit,
                references: resolvedReferences,
                preview: true
            )
        case .h3image:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                width: runningJob.width,
                height: runningJob.height,
                minArea: runningJob.params.minArea,
                initImage: resolvedInit,
                references: resolvedReferences,
                preview: true
            )
        case .qwen21:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                guidance: runningJob.params.guidance,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                initImage: resolvedInit,
                references: resolvedReferences,
                preview: true
            )
        case .flux3:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                initImage: resolvedInit,
                references: resolvedReferences,
                preview: true
            )
        case .anima:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                guidance: runningJob.params.guidance,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                variant: runningJob.params.variant ?? model.capabilities.defaultVariant ?? "aesthetic",
                initImage: resolvedInit,
                preview: true
            )
        case .fibo2:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                guidance: runningJob.params.guidance,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                variant: runningJob.params.variant ?? model.capabilities.defaultVariant ?? "dev",
                references: resolvedReferences,
                preview: true
            )
        case .moss:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                guidance: runningJob.params.guidance,
                width: runningJob.width,
                height: runningJob.height,
                steps: runningJob.steps,
                preview: true
            )
        default:
            genParams = GenerationParameters(
                requestID: runningJob.id,
                prompt: effectivePrompt,
                negativePrompt: runningJob.negativePrompt,
                width: runningJob.width,
                height: runningJob.height,
                initImage: resolvedInit,
                preview: true
            )
        }

        // The job reads its models under a store lease: kept until the job ends, then handed to the warm engine or released.
        let genLease: JobLease
        let request: EngineGenerateRequest
        do {
            genLease = try await models.acquire(need)
        } catch {
            finish(id: runningJob.id, status: .failed, error: "code: weights — \(error.localizedDescription)")
            return
        }
        var styleLease: JobLease?
        // ADR 0008: with the filter on, the engine writes into quarantine and measures; the library only ever gets what passed.
        let filter = await makeContentFilterPlan(
            modelID: model.id, family: model.family, manifestRequires: genLease.manifestRequiresContentFilter)
        do {
            var loras: [EngineLoRA] = []
            if let styleNeed {
                let lease = try await models.acquire(styleNeed)
                styleLease = lease
                loras = try lease.engineWeights().loras(weights: effectiveStyles)
            }
            if filter.applies {
                targets = try targets.map { EngineGenerateImageTarget(seed: $0.seed, out: try quarantined($0.out)) }
            }
            var built = try Catalogue.buildGenerateRequest(
                model: model,
                parameters: genParams,
                weights: try genLease.engineWeights(),
                images: targets,
                loras: loras
            )
            built.contentFilter = filter.request
            request = built
        } catch {
            await styleLease?.release()
            await genLease.release()
            await filter.lease?.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }

        // Initial diffusion progress state
        let initialProgress = QueueProgress(
            generationID: runningJob.id,
            imageIndex: 0,
            imageCount: count,
            step: 0,
            steps: expectedSteps,
            stage: nil,
            loadingComponent: nil,
            etaSeconds: nil
        )
        updateProgress(initialProgress)

        // Track measured step durations for ETA
        let tracker = ProgressTracker(
            generationID: runningJob.id,
            imageCount: count,
            defaultSteps: expectedSteps
        )

        // 7. Execute diffusion via EngineHost
        let outcome: EngineGenerateOutcome
        do {
            outcome = try await engine.generate(request) { [weak self] event in
                guard let self else { return }
                self.handleEngineEvent(event, job: runningJob, tracker: tracker, filter: filter)
            }
        } catch {
            await styleLease?.release()
            await genLease.release()
            await filter.lease?.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }
        // The engine reads the adapter files while it loads them; the adapters stay in its memory, not the leases.
        await styleLease?.release()
        // The classifier is resident in the engine after its first score; the file is not read again.
        await filter.lease?.release()

        // The warm engine keeps this family loaded when it is still running: its lease stays until it unloads or exits (I5).
        if case .died = outcome { await genLease.release() } else { await keepWarm(genLease, in: .diffusion) }

        // 7. Record terminal status
        switch outcome {
        case .done:
            finish(id: runningJob.id, status: .completed, error: nil)
        case .cancelled:
            finish(id: runningJob.id, status: .cancelled, error: nil)
        case .error(let code, let message, _):
            finish(id: runningJob.id, status: .failed, error: "code: \(code.rawValue) — \(message)")
        case .died(let message, _, _):
            finish(id: runningJob.id, status: .failed, error: message)
        }
    }

    // MARK: - Rewrite phase (image and video)

    /// How the rewrite phase of a job ended.
    private enum RewritePhase {
        /// The rewritten prompt (already stored on the job).
        case rewritten(String)
        /// The job goes on with the user's prompt; the reason is stored as the job's `rewriteError` when there is one.
        case unchanged
        case cancelled
    }

    /// The `rewrite` request of a job, before its `generate`: the custom folder rewriter when the Settings toggle is on, the
    /// store Stylus 4B otherwise. The input guard (`InputGuard`) screens the idea first: a refused idea never reaches either rewriter. The caller holds the GPU slot. A rewrite that cannot run or fails leaves the job on the user's prompt.
    private func runRewritePhase(
        job: Generation, target: String, idea: String, imageCount: Int, steps: Int, isVideo: Bool,
        durationSeconds: Double?, referenceSubject: Bool = false
    ) async -> RewritePhase {
        if lock.withLock({ cancelledActiveID == job.id }) { return .cancelled }

        func record(_ rewritten: String?, error: String?) {
            if let updated = try? store.updateGenerationRewrite(id: job.id, rewrittenPrompt: rewritten, rewriteError: error) {
                notifyGeneration(updated)
            }
        }
        func progress(loading: EngineComponent?) {
            updateProgress(QueueProgress(
                generationID: job.id, imageIndex: 0, imageCount: imageCount, step: 0, steps: steps, stage: nil,
                loadingComponent: loading, etaSeconds: nil, isEnhancing: true, isVideo: isVideo
            ))
        }

        // Minors-safety input guard (layer 1): the request is refused before it reaches Stylus or a custom rewriter. The job goes on with
        // the user's own prompt, as it does when any rewrite cannot run; the reason is the job's rewrite note.
        if case .refused(let note) = InputGuard.screen(idea) {
            record(nil, error: note)
            return .unchanged
        }

        let custom = customRewriter?()
        let rewriterReady: Bool
        let unavailableReason: String
        switch custom {
        case .some(.success):
            rewriterReady = true
            unavailableReason = ""
        case .some(.failure(let error)):
            rewriterReady = false
            unavailableReason = error.localizedDescription
        case .none:
            rewriterReady = await models.isInstalled(.rewriter)
            unavailableReason = "Rewriter model (\(Rewriter.displayName)) is not installed"
        }
        guard rewriterReady else {
            record(nil, error: unavailableReason)
            return .unchanged
        }

        progress(loading: nil)
        let outcome: EngineRewriteOutcome
        var rewriterLease: JobLease?
        do {
            let request: EngineRewriteRequest
            if case .some(.success(let weights)) = custom {
                // A folder job has no store lease: the engine keeps the rewriter resident like any other.
                request = EngineRewriteRequest(id: job.id, weights: weights, target: target, prompt: idea, durationSeconds: durationSeconds,
                    referenceSubject: referenceSubject)
            } else {
                let lease = try await models.acquire(.rewriter)
                rewriterLease = lease
                request = EngineRewriteRequest(
                    id: job.id, weights: try lease.engineWeights(), target: target, prompt: idea, durationSeconds: durationSeconds,
                    referenceSubject: referenceSubject)
            }
            outcome = try await engine.rewrite(request) { event in
                if case .loading(_, let comp) = event {
                    progress(loading: comp)
                } else if case .loaded = event {
                    progress(loading: nil)
                }
            }
        } catch {
            if let l = rewriterLease { await l.release(); rewriterLease = nil }
            let msg = error.localizedDescription
            record(nil, error: msg)
            return .unchanged
        }
        // The warm engine keeps the rewriter loaded after a good rewrite: its lease stays until it unloads (I5).
        if let l = rewriterLease {
            if case .done = outcome { await keepWarm(l, in: .rewriter) } else { await l.release() }
        }

        switch outcome {
        case .done(let text, _, _, _, _, _):
            record(text, error: nil)
            return .rewritten(text)
        case .cancelled:
            return .cancelled
        case .error(_, let message), .died(let message, _, _):
            record(nil, error: message)
            return .unchanged
        }
    }

    // MARK: - Video

    /// One `ltx25` request for the whole batch: `n` clips (one per seed), the prompt encoded once. Same lifecycle as the image path
    /// (store lease, GPU slot, cancel keeps the finished clips), with the same optional rewrite phase before `generate`; no steps parameter (distilled schedule).
    private func executeVideo(_ runningJob: Generation) async {
        // 1. The model: LTX-2.5 (the one video family with an engine).
        guard let model = VideoCatalogue.model(id: runningJob.modelID), let spec = VideoCatalogue.spec(for: model) else {
            finish(id: runningJob.id, status: .failed, error: "Unknown video model '\(runningJob.modelID)'")
            return
        }
        guard model.status == .available else {
            finish(id: runningJob.id, status: .failed, error: "Model '\(model.label)' is not runnable (status: \(model.status.rawValue))")
            return
        }

        // 2. It must be installed in the store (a job never downloads). Not yet published = a plain "not available", never a crash.
        guard let need = ModelNeed.generation(model, variant: nil) else {
            finish(id: runningJob.id, status: .failed, error: "Model '\(model.label)' has no engine")
            return
        }
        switch await models.availability(of: need) {
        case .installed:
            break
        case .notInstalled:
            finish(id: runningJob.id, status: .failed,
                   error: "code: weights — \(need.title) is not installed. Install it from Models… in the toolbar.")
            return
        case .notPublished:
            finish(id: runningJob.id, status: .failed,
                   error: "code: weights — \(need.title) is not available yet: it is not in the model catalogue.")
            return
        }

        // 3. Seeds, output targets (`clips/<uuid>.mp4`, `posters/<uuid>.jpg`), first / last frame files.
        let count = max(1, runningJob.n)
        let concreteSeeds = resolveSeeds(existing: runningJob.seeds, count: count)
        if runningJob.seeds != concreteSeeds {
            _ = try? store.updateGenerationSeeds(id: runningJob.id, seeds: concreteSeeds)
        }
        do {
            try paths.ensureDirectories()
        } catch {
            finish(id: runningJob.id, status: .failed, error: "Cannot prepare output directory: \(error.localizedDescription)")
            return
        }
        var targets: [EngineClipTarget] = []
        for seed in concreteSeeds {
            let base = UUID().uuidString.lowercased()
            targets.append(EngineClipTarget(
                seed: UInt64(bitPattern: seed), out: paths.clipURL("\(base).mp4").path, poster: paths.posterURL("\(base).jpg").path
            ))
        }
        func framePath(_ name: String?, _ what: String) -> (path: String?, error: String?) {
            guard let name, !name.isEmpty else { return (nil, nil) }
            let url = paths.imageURL(name)
            guard FileManager.default.fileExists(atPath: url.path) else { return (nil, "\(what) not found on disk: \(name)") }
            return (url.path, nil)
        }
        let first = framePath(runningJob.params.firstFrame ?? runningJob.contextImage, "First frame")
        let last = framePath(runningJob.params.lastFrame, "Last frame")
        // SkyReels R2V: the reference images (1...4), checked on disk like the frames
        var referencePaths: [String] = []
        var referenceError: String?
        for name in runningJob.params.referenceImages ?? [] {
            let r = framePath(name, "Reference image")
            if let e = r.error { referenceError = referenceError ?? e } else if let p = r.path { referencePaths.append(p) }
        }
        if let e = first.error ?? last.error ?? referenceError {
            finish(id: runningJob.id, status: .failed, error: e)
            return
        }

        if lock.withLock({ cancelledActiveID == runningJob.id }) {
            finish(id: runningJob.id, status: .cancelled, error: nil)
            return
        }

        let fps = runningJob.params.fps ?? spec.fps
        let frames = runningJob.params.frames ?? spec.frames(seconds: Double(spec.durations[0]))

        // 4. Build the PROTOCOL `ltx25` request under a store lease (kept until the job ends, then handed to the warm engine).
        await engine.acquireGPUSlot()
        defer { engine.releaseGPUSlot() }
        if lock.withLock({ cancelledActiveID == runningJob.id }) {
            finish(id: runningJob.id, status: .cancelled, error: nil)
            return
        }

        // Enhance: the rewrite phase runs before the clip request, exactly as for images (same GPU slot, cancel and error surfacing);
        // the clip length goes to the rewriter (Stylus `Target: ltx, 5 s`). Any prompt length is accepted.
        var effectivePrompt = runningJob.prompt
        if runningJob.params.enhance == true {
            switch await runRewritePhase(
                job: runningJob, target: model.family.rawValue, idea: runningJob.prompt, imageCount: count, steps: spec.totalSteps,
                isVideo: true, durationSeconds: spec.seconds(frames: frames),
                referenceSubject: !referencePaths.isEmpty   // SkyReels R2V: the rewriter cannot see the subject's images
            ) {
            case .rewritten(let text): effectivePrompt = text
            case .unchanged: break
            case .cancelled:
                finish(id: runningJob.id, status: .cancelled, error: nil)
                return
            }
            if lock.withLock({ cancelledActiveID == runningJob.id }) {
                finish(id: runningJob.id, status: .cancelled, error: nil)
                return
            }
        }
        let genLease: JobLease
        var request: EngineVideoRequest
        do {
            genLease = try await models.acquire(need)
        } catch {
            finish(id: runningJob.id, status: .failed, error: "code: weights — \(error.localizedDescription)")
            return
        }
        // ADR 0008: the clips are written into quarantine and checked on sampled frames (first, last, every 8th); the library only
        // ever gets a clip whose frames all passed.
        let filter = await makeContentFilterPlan(
            modelID: model.id, family: model.family, manifestRequires: genLease.manifestRequiresContentFilter)
        do {
            if filter.applies {
                targets = try targets.map {
                    EngineClipTarget(seed: $0.seed, out: try quarantined($0.out), poster: try $0.poster.map(quarantined))
                }
            }
            let weights = try genLease.engineWeights()
            if spec.engineFamily == .wan22 {
                // Wan 2.2: no decoder choice, no sound, no last frame, no preview map yet (PROTOCOL.md `wan22`).
                request = try VideoCatalogue.buildWanRequest(
                    id: runningJob.id, spec: spec, prompt: effectivePrompt, width: runningJob.width, height: runningJob.height, frames: frames, fps: fps,
                    steps: runningJob.steps, firstFrame: first.path, references: referencePaths, clips: targets, weights: weights
                )
            } else {
                // The decoder the job captured at enqueue. The installed model must have its file: the job fails rather than
                // decoding with another decoder than the one its result is labelled with.
                let choice = runningJob.params.effectiveVideoDecoder
                guard let decoder = VideoCatalogue.videoDecoderField(choice, weightFiles: Set(weights.models.flatMap { $0.files.keys })) else {
                    throw VideoDecoderUnavailable(choice: choice)
                }
                request = try VideoCatalogue.buildRequest(
                    id: runningJob.id,
                    prompt: effectivePrompt,
                    width: runningJob.width,
                    height: runningJob.height,
                    frames: frames,
                    fps: fps,
                    audio: runningJob.params.audio ?? true,
                    firstFrame: first.path,
                    lastFrame: last.path,
                    clips: targets,
                    weights: weights,
                    preview: true,
                    videoDecoder: decoder
                )
            }
            request.contentFilter = filter.request
        } catch {
            await genLease.release()
            await filter.lease?.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }

        updateProgress(QueueProgress(
            generationID: runningJob.id, imageIndex: 0, imageCount: count, step: 0, steps: spec.totalSteps,
            stage: nil, loadingComponent: nil, etaSeconds: nil, isVideo: true
        ))
        let tracker = ProgressTracker(generationID: runningJob.id, imageCount: count, defaultSteps: spec.totalSteps, isVideo: true)
        let recorder = ClipRecorder(job: runningJob, fps: fps, store: store, paths: paths, filter: filter, clock: clock) { [weak self] in
            if let refreshed = try? self?.store.getGeneration(id: runningJob.id) { self?.notifyGeneration(refreshed) }
        }

        // 5. Run it.
        let outcome: EngineGenerateOutcome
        do {
            outcome = try await engine.generate(request) { [weak self] event in
                guard let self else { return }
                self.handleVideoEvent(event, job: runningJob, tracker: tracker, recorder: recorder, spec: spec)
            }
        } catch {
            await genLease.release()
            await filter.lease?.release()
            await recorder.waitAll()
            recorder.removeUnrecorded(targets)
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }
        if case .died = outcome { await genLease.release() } else { await keepWarm(genLease, in: .diffusion) }
        await filter.lease?.release()
        await recorder.waitAll()
        // Whatever the engine left for clips that were not recorded (a crash between the rename and the `clip` event).
        recorder.removeUnrecorded(targets)

        switch outcome {
        case .done:
            finish(id: runningJob.id, status: .completed, error: nil)
        case .cancelled:
            finish(id: runningJob.id, status: .cancelled, error: nil)
        case .error(let code, let message, _):
            finish(id: runningJob.id, status: .failed, error: "code: \(code.rawValue) — \(message)")
        case .died(let message, _, _):
            finish(id: runningJob.id, status: .failed, error: message)
        }
    }

    private func handleVideoEvent(
        _ event: EngineEvent, job: Generation, tracker: ProgressTracker, recorder: ClipRecorder, spec: VideoFamilySpec
    ) {
        switch event {
        case .loading(_, let component):
            updateProgress(tracker.setLoading(component))
        case .loaded:
            updateProgress(tracker.clearLoading())
        case .clipStage(_, let clip, let stage):
            updateProgress(tracker.setClipStage(clip: clip, stage: stage))
        case .clipStep(_, let clip, let stage, let step, _, let seconds):
            // Overall step: denoise 1...8, then refine 9...11.
            let overall = (stage == .refine ? spec.denoiseSteps : 0) + step
            updateProgress(tracker.recordStep(image: clip, step: overall, steps: spec.totalSteps, seconds: seconds, stage: stage))
        case .clipPreview(_, let clip, let step, let steps, let path):
            if let jpegData = try? Data(contentsOf: URL(fileURLWithPath: path)) {
                updateProgress(tracker.recordPreview(image: clip, step: step, steps: steps, jpegData: jpegData))
            }
        case .clip(_, let clip, let seed, let out, let poster, _, let frames, let hasAudio, let verdict):
            updateProgress(tracker.clearPreview())
            recorder.record(clip: clip, seed: seed, out: out, poster: poster, frames: frames, hasAudio: hasAudio, verdict: verdict)
        case .videoDone(_, _, _, _, _, _, _, let clips):
            // The terminal event lists every finished clip: any `clip` event that was lost is recorded here (same row, same files).
            for c in clips {
                recorder.record(clip: c.clip, seed: c.seed, out: c.out, poster: c.poster, frames: c.frames, hasAudio: c.hasAudio, verdict: c.contentFilter)
            }
        case .resident:
            break
        default:
            break
        }
    }

    private func handleEngineEvent(_ event: EngineEvent, job: Generation, tracker: ProgressTracker, filter: ContentFilterPlan) {
        switch event {
        case .loading(_, let component):
            let updated = tracker.setLoading(component)
            updateProgress(updated)

        case .loaded:
            let updated = tracker.clearLoading()
            updateProgress(updated)

        case .stage(_, let stage):
            let updated = tracker.setStage(stage)
            updateProgress(updated)

        case .step(_, let image, let step, let steps, let seconds):
            let updated = tracker.recordStep(image: image, step: step, steps: steps, seconds: seconds)
            updateProgress(updated)

        case .preview(_, let image, let step, let steps, let path):
            if let jpegData = try? Data(contentsOf: URL(fileURLWithPath: path)) {
                let updated = tracker.recordPreview(image: image, step: step, steps: steps, jpegData: jpegData)
                updateProgress(updated)
            }

        case .image(_, let imageIndex, let seed, let outPath, _, let verdict):
            let cleared = tracker.clearPreview()
            updateProgress(cleared)
            let outURL = URL(fileURLWithPath: outPath)
            let filename = outURL.lastPathComponent
            let seed64 = Int64(bitPattern: seed)
            // The one decision (ADR 0008): publish into the library, or keep hidden. No verdict while the filter applies = hidden.
            var decision = ContentFilterPolicy.decide(applies: filter.applies, filterInstalled: filter.installed, verdict: verdict, filterUnavailable: filter.unavailable)
            if filter.applies, case .publish = decision {
                // Passed: move it out of quarantine into the library, with its thumbnail and row.
                do {
                    _ = try store.publishImage(
                        generationID: job.id, position: imageIndex, from: outURL, seed: seed64,
                        width: job.width, height: job.height, now: clock().timeIntervalSince1970)
                } catch {
                    decision = .hold(.filterFailed)   // could not be moved: it stays in quarantine, hidden
                }
            } else if case .publish = decision {
                _ = try? store.addImage(
                    generationID: job.id, position: imageIndex, filename: filename, seed: seed64,
                    width: job.width, height: job.height, now: clock().timeIntervalSince1970)
                _ = try? ThumbnailGenerator.generate(from: outURL, to: paths.thumbnailURL(filename))
            }
            if case .hold(let reason) = decision {
                store.holdImage(
                    generationID: job.id, position: imageIndex, filename: filename, seed: seed64,
                    width: job.width, height: job.height, reason: reason)
            }
            if let refreshed = try? store.getGeneration(id: job.id) {
                notifyGeneration(refreshed)
            }

        case .ready, .done, .rewriteDone, .checked, .convertProgress, .converted, .cancelled, .error, .unloaded,
             .clipStage, .clipStep, .clipPreview, .clip, .videoDone, .resident:
            break
        }
    }

    private func finish(id: String, status: GenerationStatus, error: String?) {
        if let updated = try? store.transitionGeneration(
            id: id,
            to: status,
            error: error,
            now: clock().timeIntervalSince1970
        ) {
            notifyGeneration(updated)
        }
    }

    private func updateProgress(_ value: QueueProgress) {
        lock.lock()
        progress = value
        lock.unlock()
        publishProgress(value)
    }

    private func publishProgress(_ value: QueueProgress?) {
        lock.lock()
        let observers = Array(progressObservers.values)
        lock.unlock()
        for obs in observers {
            obs(value)
        }
    }

    private func notifyGeneration(_ generation: Generation) {
        lock.lock()
        let observers = Array(generationObservers.values)
        lock.unlock()
        for obs in observers {
            obs(generation)
        }
    }

    /// The engine keeps what it loaded between requests; its model files stay under lease until it unloads or exits.
    private func keepWarm(_ lease: JobLease, in slot: ResidentLeases.Slot) async {
        // A diffusion model counts as loaded only once the engine reported a resident family; the rewriter
        // has no such report, a running engine is the best the app knows.
        let loaded = slot == .diffusion ? engine.loadedFamily != nil : engine.isRunning
        if loaded {
            await models.resident.hold(lease, in: slot)
        } else {
            await lease.release()
        }
    }

    private func loadSettings() -> Settings {
        if let provider = settingsProvider {
            return provider()
        }
        return (try? Settings.load(from: paths.settingsURL)) ?? Settings()
    }

    private func resolveSeeds(existing: [Int64], count: Int) -> [Int64] {
        guard count > 0 else { return [] }
        if existing.count == count {
            return existing
        }
        let base: Int64
        if let first = existing.first {
            base = first
        } else {
            let raw = seedGenerator()
            base = Int64(raw & 0x7FFF_FFFF_FFFF_0000)
        }
        return (0..<count).map { base &+ Int64($0) }
    }
}

private final class ProgressTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var state: QueueProgress
    private var stepSeconds: [Double] = []

    init(generationID: String, imageCount: Int, defaultSteps: Int, isVideo: Bool = false) {
        self.state = QueueProgress(
            generationID: generationID,
            imageIndex: 0,
            imageCount: imageCount,
            step: 0,
            steps: defaultSteps,
            stage: nil,
            loadingComponent: nil,
            etaSeconds: nil,
            isVideo: isVideo
        )
    }

    /// A video stage change; the first stage of another clip starts that clip's steps from 0.
    func setClipStage(clip: Int, stage: EngineStage) -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        if clip != state.imageIndex {
            state.imageIndex = clip
            state.step = 0
        }
        state.stage = stage
        state.loadingComponent = nil
        return state
    }

    func setLoading(_ component: EngineComponent) -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        state.loadingComponent = component
        return state
    }

    func clearLoading() -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        state.loadingComponent = nil
        return state
    }

    func setStage(_ stage: EngineStage) -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        state.stage = stage
        return state
    }

    func recordStep(image: Int, step: Int, steps: Int, seconds: Double, stage: EngineStage = .denoise) -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        if seconds.isFinite && seconds >= 0 {
            stepSeconds.append(seconds)
        }
        state.imageIndex = image
        state.step = step
        state.steps = steps
        state.stage = stage
        state.loadingComponent = nil

        if !stepSeconds.isEmpty {
            let avg = stepSeconds.reduce(0, +) / Double(stepSeconds.count)
            let remainingInCurrent = max(0, steps - step)
            let remainingImages = max(0, state.imageCount - 1 - image)
            let totalRemainingSteps = remainingInCurrent + remainingImages * max(1, steps)
            state.etaSeconds = Double(totalRemainingSteps) * avg
        }
        return state
    }

    func recordPreview(image: Int, step: Int, steps: Int, jpegData: Data) -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        state.imageIndex = image
        state.step = max(state.step, step)
        state.steps = steps
        state.previewJPEGData = jpegData
        state.previewStep = step
        return state
    }

    func clearPreview() -> QueueProgress {
        lock.lock()
        defer { lock.unlock() }
        state.previewJPEGData = nil
        state.previewStep = 0
        return state
    }
}

/// Writes the `clips` rows of one video job as the engine reports them (`clip` events, then `done.clips[]` as a safety net):
/// one row per position, the poster the engine wrote or, when it is missing, one made from the MP4's first frame.
private final class ClipRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var recorded = Set<Int>()
    private var pending: [Task<Void, Never>] = []
    private let job: Generation
    private let fps: Int
    private let store: Store
    private let paths: Paths
    private let filter: GenerationQueue.ContentFilterPlan
    private let clock: @Sendable () -> Date
    private let onChange: @Sendable () -> Void

    init(
        job: Generation, fps: Int, store: Store, paths: Paths, filter: GenerationQueue.ContentFilterPlan,
        clock: @escaping @Sendable () -> Date, onChange: @escaping @Sendable () -> Void
    ) {
        self.job = job; self.fps = fps; self.store = store; self.paths = paths; self.filter = filter; self.clock = clock
        self.onChange = onChange
    }

    /// `verdict`: the engine's content filter verdict for this clip (the whole clip: any sampled frame flagged = flagged).
    func record(clip: Int, seed: UInt64, out: String, poster: String?, frames: Int, hasAudio: Bool, verdict: EngineFilterVerdict? = nil) {
        let isNew = lock.withLock { recorded.insert(clip).inserted }
        guard isNew else { return }
        var outURL = URL(fileURLWithPath: out)
        let base = outURL.deletingPathExtension().lastPathComponent
        var posterURL = poster.map { URL(fileURLWithPath: $0) }
            ?? (filter.applies ? paths.quarantineURL(base + ".jpg") : paths.posterURL(base + ".jpg"))
        let duration = Double(frames) / Double(max(1, fps))
        let fm = FileManager.default

        // ADR 0008: the one decision. A clip whose outputs are in quarantine only leaves it when it passed.
        let decision = ContentFilterPolicy.decide(applies: filter.applies, filterInstalled: filter.installed, verdict: verdict, filterUnavailable: filter.unavailable)
        if case .hold(let reason) = decision {
            let hOut = outURL, hPoster = posterURL
            let hold: @Sendable () -> Void = { [self] in
                store.holdClip(
                    generationID: job.id, position: clip, filename: hOut.lastPathComponent,
                    posterFilename: FileManager.default.fileExists(atPath: hPoster.path) ? hPoster.lastPathComponent : nil, seed: Int64(bitPattern: seed),
                    width: job.width, height: job.height, frames: frames, fps: fps, duration: duration, hasAudio: hasAudio, reason: reason)
                onChange()
            }
            if fm.fileExists(atPath: posterURL.path) {
                hold()
            } else {
                let target = posterURL, source = outURL
                let task = Task {
                    try? await Posters.writeJPEG(from: source, to: target)
                    hold()
                }
                lock.withLock { pending.append(task) }
            }
            return
        }
        if filter.applies {
            // Passed: out of quarantine into clips/ and posters/.
            try? fm.createDirectory(at: paths.clipsDir, withIntermediateDirectories: true)
            try? fm.createDirectory(at: paths.postersDir, withIntermediateDirectories: true)
            let dst = paths.clipURL(outURL.lastPathComponent)
            try? fm.removeItem(at: dst)
            if (try? fm.moveItem(at: outURL, to: dst)) != nil {
                outURL = dst
            } else {
                // Could not move it: it stays in quarantine, hidden.
                store.holdClip(
                    generationID: job.id, position: clip, filename: outURL.lastPathComponent, posterFilename: nil, seed: Int64(bitPattern: seed),
                    width: job.width, height: job.height, frames: frames, fps: fps, duration: duration, hasAudio: hasAudio, reason: .filterFailed)
                onChange()
                return
            }
            let pdst = paths.posterURL(base + ".jpg")
            if fm.fileExists(atPath: posterURL.path) {
                try? fm.removeItem(at: pdst)
                if (try? fm.moveItem(at: posterURL, to: pdst)) != nil { posterURL = pdst }
            }
            posterURL = pdst
        }
        let iOut = outURL, iPoster = posterURL
        let insert: @Sendable () -> Void = { [self] in
            let hasPoster = FileManager.default.fileExists(atPath: iPoster.path)
            _ = try? store.addClip(
                generationID: job.id,
                position: clip,
                filename: iOut.lastPathComponent,
                posterFilename: hasPoster ? iPoster.lastPathComponent : nil,
                seed: Int64(bitPattern: seed),
                width: job.width,
                height: job.height,
                frames: frames,
                fps: fps,
                duration: duration,
                hasAudio: hasAudio,
                now: clock().timeIntervalSince1970
            )
            onChange()
        }
        if FileManager.default.fileExists(atPath: posterURL.path) {
            // The common case: the engine wrote the poster, the row goes in right now.
            insert()
        } else {
            let target = posterURL, source = outURL
            let task = Task {
                try? await Posters.writeJPEG(from: source, to: target)
                insert()
            }
            lock.withLock { pending.append(task) }
        }
    }

    func waitAll() async {
        let tasks = lock.withLock { pending }
        for t in tasks { await t.value }
    }

    /// Removes the outputs of clips that never got a row (and any `.part` left behind).
    func removeUnrecorded(_ targets: [EngineClipTarget]) {
        let done = lock.withLock { recorded }
        let fm = FileManager.default
        for (i, t) in targets.enumerated() {
            try? fm.removeItem(atPath: t.out + ".part")
            if let p = t.poster { try? fm.removeItem(atPath: p + ".part") }
            if !done.contains(i) {
                try? fm.removeItem(atPath: t.out)
                if let p = t.poster { try? fm.removeItem(atPath: p) }
            }
        }
    }
}

/// A video job asks for an LTX decoder whose file the installed model does not have (the composer disables the choice,
/// but the model can change between Generate and the job's start).
struct VideoDecoderUnavailable: LocalizedError {
    let choice: LTXVideoDecoderPreference
    var errorDescription: String? {
        "The installed LTX-2.5 has no \(choice == .quality ? "Quality (diffusion)" : "Fast (conv)") decoder: update LTX-2.5 in Models, or pick the other decoder."
    }
}
