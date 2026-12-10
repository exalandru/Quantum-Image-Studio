import CoreGraphics
import Foundation
import ImageIO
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
    /// True when this progress update belongs to an upscale job.
    public var isUpscale: Bool
    /// 1-based completed tile count during an upscale job.
    public var tile: Int
    /// Total tiles during an upscale job.
    public var tiles: Int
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
        isUpscale: Bool = false,
        tile: Int = 0,
        tiles: Int = 0,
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
        self.isUpscale = isUpscale
        self.tile = tile
        self.tiles = tiles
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
    /// The developer's custom rewriter (Settings → "Use custom rewriter"): nil = off (the store Gemma);
    /// `.success` = the job built from the folder; `.failure` = the folder is set but unusable and the job
    /// fails with its message. Set by `AppModel`.
    public var customRewriter: (@Sendable () -> Result<EngineWeights, CustomRewriterFolderError>?)?
    /// The shared model store: job leases (a job reads its models under a lease) and the warm engine's leases.
    public let models: ModelSource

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

    /// Marks any leftover `queued`/`running` rows as interrupted (default) and starts the FIFO queue.
    @discardableResult
    public func start(markInterrupted: Bool = true) throws -> Int {
        var interrupted = 0
        if markInterrupted {
            interrupted = try store.markInterrupted(now: clock().timeIntervalSince1970)
        }
        lock.lock()
        started = true
        shuttingDown = false
        let shouldWake = !paused
        lock.unlock()
        if shouldWake {
            wakeWorker()
        }
        return interrupted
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
            await executeUpscale(runningJob)
            return
        }
        if runningJob.medium == .video {
            await executeVideo(runningJob)
            return
        }

        // 1. Validate model in catalogue
        guard let model = Catalogue.model(id: runningJob.modelID) else {
            finish(id: runningJob.id, status: .failed, error: "Unknown model '\(runningJob.modelID)'")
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

        // 5. Optional / required prompt rewrite phase (single job: rewrite -> generate)
        let isIdeogram = model.family == .ideogram4
        let ideogramAlreadyJSON = isIdeogram && IdeogramCaptionHelper.isValidCaptionJSON(runningJob.prompt)
        let needsRewrite: Bool
        if isIdeogram {
            needsRewrite = !ideogramAlreadyJSON
        } else {
            needsRewrite = (runningJob.params.enhance == true)
        }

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
            if lock.withLock({ cancelledActiveID == runningJob.id }) {
                finish(id: runningJob.id, status: .cancelled, error: nil)
                return
            }

            // The rewriter is the developer's custom folder when the Settings toggle is on; the store Gemma otherwise.
            let custom = customRewriter?()
            let rewriterReady: Bool
            let rewriterUnavailableReason: String
            switch custom {
            case .some(.success):
                rewriterReady = true
                rewriterUnavailableReason = ""
            case .some(.failure(let error)):
                rewriterReady = false
                rewriterUnavailableReason = error.localizedDescription
            case .none:
                rewriterReady = await models.isInstalled(.rewriter)
                rewriterUnavailableReason = "Rewriter model (Gemma 4 E4B) is not installed"
            }
            if !rewriterReady {
                let reason = rewriterUnavailableReason
                if isIdeogram {
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: nil,
                        rewriteError: reason
                    ) {
                        notifyGeneration(updated)
                    }
                    finish(id: runningJob.id, status: .failed, error: "Enhance failed: \(reason)")
                    return
                } else {
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: nil,
                        rewriteError: reason
                    ) {
                        notifyGeneration(updated)
                    }
                }
            } else {
                updateProgress(QueueProgress(
                    generationID: runningJob.id,
                    imageIndex: 0,
                    imageCount: count,
                    step: 0,
                    steps: expectedSteps,
                    stage: nil,
                    loadingComponent: nil,
                    etaSeconds: nil,
                    isEnhancing: true
                ))

                let rewriteOutcome: EngineRewriteOutcome
                var rewriterLease: JobLease?
                // The rewriter sees the applied styles' triggers, so it writes for the style instead of against it.
                let rewriteIdea = KreaStyleCatalogue.bundled.jobPrompt(runningJob.prompt, applied: effectiveStyles)
                do {
                    let rewriteReq: EngineRewriteRequest
                    if case .some(.success(let weights)) = custom {
                        // A folder job has no store lease: the engine keeps the rewriter resident like any other.
                        rewriteReq = EngineRewriteRequest(
                            id: runningJob.id,
                            weights: weights,
                            target: model.family.rawValue,
                            prompt: rewriteIdea
                        )
                    } else {
                        let lease = try await models.acquire(.rewriter)
                        rewriterLease = lease
                        rewriteReq = EngineRewriteRequest(
                            id: runningJob.id,
                            weights: try lease.engineWeights(),
                            target: model.family.rawValue,
                            prompt: rewriteIdea
                        )
                    }
                    rewriteOutcome = try await engine.rewrite(rewriteReq) { [weak self] event in
                        guard let self else { return }
                        if case .loading(_, let comp) = event {
                            self.updateProgress(QueueProgress(
                                generationID: runningJob.id,
                                imageIndex: 0,
                                imageCount: count,
                                step: 0,
                                steps: expectedSteps,
                                stage: nil,
                                loadingComponent: comp,
                                etaSeconds: nil,
                                isEnhancing: true
                            ))
                        } else if case .loaded = event {
                            self.updateProgress(QueueProgress(
                                generationID: runningJob.id,
                                imageIndex: 0,
                                imageCount: count,
                                step: 0,
                                steps: expectedSteps,
                                stage: nil,
                                loadingComponent: nil,
                                etaSeconds: nil,
                                isEnhancing: true
                            ))
                        }
                    }
                } catch {
                    if let l = rewriterLease { await l.release(); rewriterLease = nil }
                    let msg = error.localizedDescription
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: nil,
                        rewriteError: msg
                    ) {
                        notifyGeneration(updated)
                    }
                    if isIdeogram {
                        finish(id: runningJob.id, status: .failed, error: "Enhance failed: \(msg)")
                        return
                    }
                    rewriteOutcome = .error(code: .internal, message: msg)
                }
                // The warm engine keeps the rewriter loaded after a good rewrite: its lease stays until it unloads (I5).
                if let l = rewriterLease {
                    if case .done = rewriteOutcome { await keepWarm(l, in: .rewriter) } else { await l.release() }
                }

                switch rewriteOutcome {
                case .done(let rewrittenText, _, _, _, _, _):
                    effectivePrompt = rewrittenText
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: rewrittenText,
                        rewriteError: nil
                    ) {
                        notifyGeneration(updated)
                    }
                case .cancelled:
                    finish(id: runningJob.id, status: .cancelled, error: nil)
                    return
                case .error(_, let message):
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: nil,
                        rewriteError: message
                    ) {
                        notifyGeneration(updated)
                    }
                    if isIdeogram {
                        finish(id: runningJob.id, status: .failed, error: "Enhance failed: \(message)")
                        return
                    }
                case .died(let message, _, _):
                    if let updated = try? store.updateGenerationRewrite(
                        id: runningJob.id,
                        rewrittenPrompt: nil,
                        rewriteError: message
                    ) {
                        notifyGeneration(updated)
                    }
                    if isIdeogram {
                        finish(id: runningJob.id, status: .failed, error: "Enhance failed: \(message)")
                        return
                    }
                }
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
        case .ideogram4:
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
        do {
            var loras: [EngineLoRA] = []
            if let styleNeed {
                let lease = try await models.acquire(styleNeed)
                styleLease = lease
                loras = try lease.engineWeights().loras(weights: effectiveStyles)
            }
            request = try Catalogue.buildGenerateRequest(
                model: model,
                parameters: genParams,
                weights: try genLease.engineWeights(),
                images: targets,
                loras: loras
            )
        } catch {
            await styleLease?.release()
            await genLease.release()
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
                self.handleEngineEvent(event, job: runningJob, tracker: tracker)
            }
        } catch {
            await styleLease?.release()
            await genLease.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }
        // The engine reads the adapter files while it loads them; the adapters stay in its memory, not the leases.
        await styleLease?.release()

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

    private func executeUpscale(_ runningJob: Generation) async {
        // 1. Resolve upscaler entry & scale
        let rawUpscalerID = runningJob.params.upscaleModel ?? runningJob.modelID
        guard let upscaler = Upscalers.entry(forAnyID: rawUpscalerID) else {
            finish(id: runningJob.id, status: .failed, error: "Unknown upscaler '\(rawUpscalerID)'")
            return
        }
        let scale = runningJob.params.upscaleScale ?? 4
        guard Upscalers.supportedScales.contains(scale) else {
            finish(id: runningJob.id, status: .failed, error: "Unsupported upscale factor ×\(scale)")
            return
        }

        // 2. Locate source image on disk
        guard let sourceFilename = runningJob.params.sourceImageFilename ?? runningJob.contextImage,
              !sourceFilename.isEmpty
        else {
            finish(id: runningJob.id, status: .failed, error: "The source image is missing.")
            return
        }
        let sourceURL = paths.imageURL(sourceFilename)
        guard FileManager.default.fileExists(atPath: sourceURL.path) else {
            finish(id: runningJob.id, status: .failed, error: "The source image is no longer on disk.")
            return
        }

        // 3. The upscaler must be installed in the store (a job never downloads)
        let need = ModelNeed.upscaler(upscaler)
        guard await models.isInstalled(need) else {
            finish(
                id: runningJob.id,
                status: .failed,
                error: "code: weights — \(need.title) is not installed. Install it from Models… in the toolbar."
            )
            return
        }

        if lock.withLock({ cancelledActiveID == runningJob.id }) {
            finish(id: runningJob.id, status: .cancelled, error: nil)
            return
        }

        // 4. Prepare output path
        do {
            try paths.ensureDirectories()
        } catch {
            finish(id: runningJob.id, status: .failed, error: "Cannot prepare output directory: \(error.localizedDescription)")
            return
        }
        let outFilename = "\(UUID().uuidString.lowercased()).png"
        let outURL = paths.imageURL(outFilename)

        updateProgress(QueueProgress(
            generationID: runningJob.id,
            imageIndex: 0,
            imageCount: 1,
            step: 0,
            steps: 0,
            stage: nil,
            loadingComponent: nil,
            etaSeconds: nil,
            isUpscale: true
        ))

        let upLease: JobLease
        let request: EngineUpscaleRequest
        do {
            upLease = try await models.acquire(need)
            request = EngineUpscaleRequest(
                id: runningJob.id,
                model: upscaler.id,
                weights: try upLease.engineWeights(),
                input: sourceURL.path,
                scale: scale,
                out: outURL.path
            )
        } catch {
            finish(id: runningJob.id, status: .failed, error: "code: weights — \(error.localizedDescription)")
            return
        }

        let tileStartTime = CFAbsoluteTimeGetCurrent()

        // 5. Acquire GPU slot (one GPU job at a time) and run upscale
        await engine.acquireGPUSlot()
        let outcome: EngineUpscaleOutcome
        do {
            defer { engine.releaseGPUSlot() }
            if lock.withLock({ cancelledActiveID == runningJob.id }) {
                await upLease.release()
                finish(id: runningJob.id, status: .cancelled, error: nil)
                return
            }
            outcome = try await engine.upscale(request) { [weak self] event in
                guard let self else { return }
                if case .progress(_, let tile, let tiles) = event {
                    let elapsed = max(0.001, CFAbsoluteTimeGetCurrent() - tileStartTime)
                    let eta: Double? = (tile > 0 && tiles > tile)
                        ? (elapsed / Double(tile)) * Double(tiles - tile)
                        : nil
                    self.updateProgress(QueueProgress(
                        generationID: runningJob.id,
                        imageIndex: 0,
                        imageCount: 1,
                        step: tile,
                        steps: tiles,
                        stage: nil,
                        loadingComponent: nil,
                        etaSeconds: eta,
                        isUpscale: true,
                        tile: tile,
                        tiles: tiles
                    ))
                }
            }
        } catch {
            await upLease.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }
        if case .died = outcome { await upLease.release() } else { await keepWarm(upLease, in: .upscaler) }

        // 6. Persist derived image and thumbnail on completion
        switch outcome {
        case .done(let outWidth, let outHeight, _, _):
            let seed = runningJob.seeds.first ?? 0
            _ = try? store.addImage(
                generationID: runningJob.id,
                position: 0,
                filename: outFilename,
                seed: seed,
                width: outWidth,
                height: outHeight,
                sourceFilename: sourceFilename,
                now: clock().timeIntervalSince1970
            )
            _ = try? ThumbnailGenerator.generate(
                from: outURL,
                to: paths.thumbnailURL(outFilename)
            )
            finish(id: runningJob.id, status: .completed, error: nil)
        case .cancelled:
            finish(id: runningJob.id, status: .cancelled, error: nil)
        case .error(let code, let message):
            finish(id: runningJob.id, status: .failed, error: "code: \(code.rawValue) — \(message)")
        case .died(let message, _, _):
            finish(id: runningJob.id, status: .failed, error: message)
        }
    }

    // MARK: - Video

    /// One `ltx25` request for the whole batch: `n` clips (one per seed), the prompt encoded once. Same lifecycle as the image path
    /// (store lease, GPU slot, cancel keeps the finished clips); there is no rewrite phase and no steps parameter (distilled schedule).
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
        if let e = first.error ?? last.error {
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
        let genLease: JobLease
        let request: EngineVideoRequest
        do {
            genLease = try await models.acquire(need)
        } catch {
            finish(id: runningJob.id, status: .failed, error: "code: weights — \(error.localizedDescription)")
            return
        }
        do {
            let weights = try genLease.engineWeights()
            // The decoder the job captured at enqueue. The installed model must have its file: the job fails rather than
            // decoding with another decoder than the one its result is labelled with.
            let choice = runningJob.params.effectiveVideoDecoder
            guard let decoder = VideoCatalogue.videoDecoderField(choice, weightFiles: Set(weights.models.flatMap { $0.files.keys })) else {
                throw VideoDecoderUnavailable(choice: choice)
            }
            request = try VideoCatalogue.buildRequest(
                id: runningJob.id,
                prompt: runningJob.prompt,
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
        } catch {
            await genLease.release()
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }

        updateProgress(QueueProgress(
            generationID: runningJob.id, imageIndex: 0, imageCount: count, step: 0, steps: spec.totalSteps,
            stage: nil, loadingComponent: nil, etaSeconds: nil, isVideo: true
        ))
        let tracker = ProgressTracker(generationID: runningJob.id, imageCount: count, defaultSteps: spec.totalSteps, isVideo: true)
        let recorder = ClipRecorder(job: runningJob, fps: fps, store: store, paths: paths, clock: clock) { [weak self] in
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
            await recorder.waitAll()
            recorder.removeUnrecorded(targets)
            finish(id: runningJob.id, status: .failed, error: error.localizedDescription)
            return
        }
        if case .died = outcome { await genLease.release() } else { await keepWarm(genLease, in: .diffusion) }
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
        case .clip(_, let clip, let seed, let out, let poster, _, let frames, let hasAudio):
            updateProgress(tracker.clearPreview())
            recorder.record(clip: clip, seed: seed, out: out, poster: poster, frames: frames, hasAudio: hasAudio)
        case .videoDone(_, _, _, _, _, _, _, let clips):
            // The terminal event lists every finished clip: any `clip` event that was lost is recorded here (same row, same files).
            for c in clips {
                recorder.record(clip: c.clip, seed: c.seed, out: c.out, poster: c.poster, frames: c.frames, hasAudio: c.hasAudio)
            }
        case .resident:
            break
        default:
            break
        }
    }

    private func handleEngineEvent(_ event: EngineEvent, job: Generation, tracker: ProgressTracker) {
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

        case .image(_, let imageIndex, let seed, let outPath, _):
            let cleared = tracker.clearPreview()
            updateProgress(cleared)
            let outURL = URL(fileURLWithPath: outPath)
            let filename = outURL.lastPathComponent
            _ = try? store.addImage(
                generationID: job.id,
                position: imageIndex,
                filename: filename,
                seed: Int64(bitPattern: seed),
                width: job.width,
                height: job.height,
                now: clock().timeIntervalSince1970
            )
            _ = try? ThumbnailGenerator.generate(
                from: outURL,
                to: paths.thumbnailURL(filename)
            )
            if let refreshed = try? store.getGeneration(id: job.id) {
                notifyGeneration(refreshed)
            }

        case .ready, .progress, .done, .rewriteDone, .convertProgress, .converted, .cancelled, .error, .unloaded,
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
        // A diffusion model counts as loaded only once the engine reported a resident family; the upscaler and the rewriter
        // have no such report, a running engine is the best the app knows.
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
    private let clock: @Sendable () -> Date
    private let onChange: @Sendable () -> Void

    init(
        job: Generation, fps: Int, store: Store, paths: Paths, clock: @escaping @Sendable () -> Date, onChange: @escaping @Sendable () -> Void
    ) {
        self.job = job; self.fps = fps; self.store = store; self.paths = paths; self.clock = clock; self.onChange = onChange
    }

    func record(clip: Int, seed: UInt64, out: String, poster: String?, frames: Int, hasAudio: Bool) {
        let isNew = lock.withLock { recorded.insert(clip).inserted }
        guard isNew else { return }
        let outURL = URL(fileURLWithPath: out)
        let posterURL = poster.map { URL(fileURLWithPath: $0) }
            ?? paths.posterURL(outURL.deletingPathExtension().lastPathComponent + ".jpg")
        let insert: @Sendable () -> Void = { [self] in
            let hasPoster = FileManager.default.fileExists(atPath: posterURL.path)
            _ = try? store.addClip(
                generationID: job.id,
                position: clip,
                filename: outURL.lastPathComponent,
                posterFilename: hasPoster ? posterURL.lastPathComponent : nil,
                seed: Int64(bitPattern: seed),
                width: job.width,
                height: job.height,
                frames: frames,
                fps: fps,
                duration: Double(frames) / Double(max(1, fps)),
                hasAudio: hasAudio,
                now: clock().timeIntervalSince1970
            )
            onChange()
        }
        if FileManager.default.fileExists(atPath: posterURL.path) {
            // The common case: the engine wrote the poster, the row goes in right now.
            insert()
        } else {
            let task = Task {
                try? await Posters.writeJPEG(from: outURL, to: posterURL)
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
