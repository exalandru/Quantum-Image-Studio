import Foundation
import MLX
import QISEngine

/// Owns the single resident model family and executes generation requests on the worker thread.
final class EngineRunner {
    private struct ResidentUpscaler {
        let model: UpscalerModel
        let weightsFile: URL
        let net: RRDBNet
    }

    private struct ResidentRewriter {
        /// Identity of the job's files and facts (the same job loads once).
        let key: String
        let session: PromptRewriterSession
    }

    /// Physical RAM threshold (48 GB) below which the resident rewriter LLM (~4.9 GB)
    /// is released before loading a diffusion model so peak memory stays comfortable.
    /// `h3image` always releases the rewriter because H3 peaks near 70+ GB.
    private static let coResidentRewriterMinRAMBytes: UInt64 = 48_000_000_000

    /// The ONE resident generation family (image or video): loading another family releases this one first.
    let residency = FamilyResidency()
    /// True when memory pressure arrived while a request ran (and clears it): the runner then drops the resident models BEFORE the
    /// request's terminal event, as the host sends its next request on seeing it.
    var consumePressure: () -> Bool = { false }
    /// Marks the engine free (the host's next request is accepted, not `busy`). Called right before a generate's terminal event is
    /// written, after the residency announcements.
    var freeEngine: () -> Void = {}
    /// Separate second resident slot for Real-ESRGAN (9-34 MB) so `upscale` can run
    /// while a diffusion model stays resident.
    private var residentUpscaler: ResidentUpscaler?
    /// Separate resident slot for the local prompt rewriter LLM (Gemma 4 E4B, ~4.9 GB).
    /// Released on `unload`, `convert`, engine idle exit, before `h3image`, or on Macs with < 48 GB RAM
    /// when a diffusion model needs the memory.
    private var residentRewriter: ResidentRewriter?
    let writer: EventWriter

    init(writer: EventWriter) {
        self.writer = writer
        residency.onResident = { [writer] model, reason in
            writer.emitResident(model: model, activeGB: Self.gb(UInt64(max(0, Memory.activeMemory))), reason: reason.rawValue)
        }
    }

    static func gb(_ bytes: UInt64) -> Double { (Double(bytes) / 1e9 * 1000).rounded() / 1000 }

    /// Identity of a job's weights for the residency slot (the same job loads once).
    static func residentKey(_ weights: WeightsSpec) -> String {
        switch weights {
        case .models(let job):
            return job.models.map { "\($0.modelId)/\($0.bits)/\($0.groupSize)/\($0.files.signature)" }.joined(separator: ";")
        case .original(let root, let textEncoder, let companion):
            return "original|\(root)|\(textEncoder ?? "")|\(companion ?? "")"
        }
    }

    /// The name announced in the `resident` event: `<family>-q<bits>` for a store job (bits of the first model that carries a
    /// transformer), `<family>-original` for the parity form.
    static func residentModel(_ family: String, _ weights: WeightsSpec) -> String {
        switch weights {
        case .models(let job):
            let bits = job.models.first(where: { $0.files.map.keys.contains { $0.hasPrefix("transformer") } })?.bits ?? job.models.first?.bits ?? 0
            return bits > 0 ? "\(family)-q\(bits)" : family
        case .original:
            return "\(family)-original"
        }
    }

    /// `unload`, `convert`: releases the resident family (announced as `resident`), the upscaler and the rewriter.
    func unload() {
        residency.release(reason: .unload)
        residentUpscaler = nil
        dropRewriter()
        Memory.clearCache()
    }

    /// System memory pressure: the same releases, announced with reason `memory_pressure`. `announce: false` when the request that
    /// was running has just ended and its terminal event follows.
    func releaseUnderMemoryPressure(announce: Bool = true) {
        residency.release(reason: .memoryPressure, announce: announce)
        residentUpscaler = nil
        dropRewriter()
        Memory.clearCache()
    }

    /// Releases the rewriter and removes its view directory (D9).
    private func dropRewriter() {
        residentRewriter?.session.close()
        residentRewriter = nil
    }

    private func releaseRewriterIfNeeded(for family: EngineFamily) {
        guard residentRewriter != nil else { return }
        if family == .h3image || ProcessInfo.processInfo.physicalMemory < Self.coResidentRewriterMinRAMBytes {
            dropRewriter()
            Memory.clearCache()
        }
    }

    func runRewrite(_ req: RewriteRequest, shouldCancel: @escaping () -> Bool) {
        let reqStart = CFAbsoluteTimeGetCurrent()
        Memory.peakMemory = 0

        let box = RewriteRunBox()
        let sema = DispatchSemaphore(value: 0)

        Task.detached { [self] in
            do {
                if shouldCancel() { throw QISCancelled() }
                let session = try await self.acquireRewriter(id: req.id, model: req.model)
                if shouldCancel() { throw QISCancelled() }

                let result = try await session.rewrite(
                    target: req.target,
                    prompt: req.prompt,
                    durationSeconds: req.durationSeconds,
                    shouldCancel: shouldCancel
                )
                box.result = .success(result)
            } catch {
                box.result = .failure(error)
            }
            sema.signal()
        }
        sema.wait()

        switch box.result {
        case .success(let res):
            let wallSeconds = CFAbsoluteTimeGetCurrent() - reqStart
            let peakMemoryGB = Double(Memory.peakMemory) / 1e9
            Memory.clearCache()
            writer.emitRewriteDone(
                id: req.id,
                target: req.target,
                output: res.output,
                seconds: wallSeconds,
                peakMemoryGB: peakMemoryGB,
                promptTokens: res.promptTokens,
                generationTokens: res.generationTokens,
                retried: res.retried
            )
        case .failure(let err):
            Memory.clearCache()
            if err is QISCancelled {
                writer.emitCancelled(id: req.id, completed: nil)
            } else if let weightsErr = err as? QISWeightsError {
                writer.emitError(id: req.id, code: .weights, message: weightsErr.message)
            } else if let rwErr = err as? PromptRewriterError {
                writer.emitError(id: req.id, code: .internal, message: rwErr.localizedDescription)
            } else if let promptErr = err as? RewritePromptsError {
                writer.emitError(id: req.id, code: .internal, message: promptErr.localizedDescription)
            } else {
                logError("rewrite request \(req.id) failed: \(err)")
                writer.emitError(id: req.id, code: .internal, message: "\(err)")
            }
        case .none:
            Memory.clearCache()
            writer.emitError(id: req.id, code: .internal, message: "rewrite exited without result")
        }
    }

    private func acquireRewriter(id: String, model: JobModel) async throws -> PromptRewriterSession {
        // The key carries the model id: the store Gemma and a custom-folder rewriter are different residents.
        let key = "\(model.modelId)/\(model.bits)/\(model.groupSize)/\(model.files.signature)"
        if let existing = residentRewriter, existing.key == key {
            return existing.session
        }
        dropRewriter()
        Memory.clearCache()
        writer.emitComponentLoading(id: id, component: "rewriter")
        let session = try await PromptRewriterSession.load(
            files: model.files,
            bits: model.bits,
            groupSize: model.groupSize,
            viewName: "rewriter"
        )
        writer.emitComponentLoaded(id: id, component: "rewriter", seconds: session.loadSeconds)
        residentRewriter = ResidentRewriter(key: key, session: session)
        return session
    }

    func runUpscale(_ req: UpscaleRequest, shouldCancel: @escaping () -> Bool) {
        let reqStart = CFAbsoluteTimeGetCurrent()
        let outURL = URL(fileURLWithPath: req.outPath)
        let partURL = URL(fileURLWithPath: req.outPath + ".part")
        let inputURL = URL(fileURLWithPath: req.inputPath)

        Memory.peakMemory = 0

        do {
            if shouldCancel() { throw QISCancelled() }

            let net = try acquireUpscaler(model: req.model, weightsFile: req.weightsFile)
            if shouldCancel() { throw QISCancelled() }

            let metrics = try UpscalePipeline.upscalePNG(
                model: net,
                spec: req.model.spec,
                inputURL: inputURL,
                outputURL: partURL,
                scale: req.scale,
                shouldCancel: shouldCancel,
                onTile: { [writer] tile, tiles in
                    writer.emitUpscaleProgress(id: req.id, tile: tile, tiles: tiles)
                }
            )

            if shouldCancel() {
                try? FileManager.default.removeItem(at: partURL)
                throw QISCancelled()
            }
            try atomicRename(from: partURL, to: outURL)

            let wallSeconds = CFAbsoluteTimeGetCurrent() - reqStart
            let peakMemoryGB = Double(Memory.peakMemory) / 1e9
            Memory.clearCache()
            writer.emitDone(
                id: req.id,
                width: metrics.outputWidth,
                height: metrics.outputHeight,
                seconds: wallSeconds,
                peakMemoryGB: peakMemoryGB
            )
        } catch is QISCancelled {
            try? FileManager.default.removeItem(at: partURL)
            Memory.clearCache()
            writer.emitCancelled(id: req.id, completed: nil)
        } catch let err as UpscaleError {
            try? FileManager.default.removeItem(at: partURL)
            Memory.clearCache()
            switch err {
            case .weightsFileMissing, .tensorMismatch, .shapeMismatch:
                writer.emitError(id: req.id, code: .weights, message: err.description)
            case .invalidModel, .invalidScale, .invalidDimensions, .imageReadFailed, .invalidImageShape:
                writer.emitError(id: req.id, code: .invalid, message: err.description)
            case .nonFiniteOutput, .imageWriteFailed:
                writer.emitError(id: req.id, code: .internal, message: err.description)
            }
        } catch let err as QISWeightsError {
            try? FileManager.default.removeItem(at: partURL)
            Memory.clearCache()
            writer.emitError(id: req.id, code: .weights, message: err.message)
        } catch {
            try? FileManager.default.removeItem(at: partURL)
            Memory.clearCache()
            logError("upscale request \(req.id) failed: \(error)")
            writer.emitError(id: req.id, code: .internal, message: "\(error)")
        }
    }

    private func acquireUpscaler(model: UpscalerModel, weightsFile: URL) throws -> RRDBNet {
        if let existing = residentUpscaler,
           existing.model == model,
           existing.weightsFile == weightsFile
        {
            return existing.net
        }
        residentUpscaler = nil
        let net = try RRDBNet.load(spec: model.spec, fileURL: weightsFile)
        residentUpscaler = ResidentUpscaler(model: model, weightsFile: weightsFile, net: net)
        return net
    }

    func runConvert(_ req: ConvertRequest, shouldCancel: @escaping () -> Bool) {
        // Free any resident model before streaming conversion so peak memory stays bounded.
        unload()

        guard let family = QISModelFamily(rawValue: req.family.rawValue) else {
            writer.emitError(id: req.id, code: .invalid, message: "unknown family '\(req.family.rawValue)'")
            return
        }

        let source = QISConvertSource(
            files: req.files,
            modelId: req.modelId,
            sourceRepo: req.sourceRepo,
            sourceRevision: req.sourceRevision
        )
        let outURL = URL(fileURLWithPath: req.outPath, isDirectory: true)

        do {
            let result = try QISModelConverter.convert(
                family: family,
                source: source,
                bits: req.bits,
                out: outURL,
                shouldCancel: shouldCancel,
                onProgress: { [writer] prog in
                    writer.emitConvertProgress(
                        id: req.id,
                        component: prog.component,
                        tensor: prog.tensor,
                        tensors: prog.tensors,
                        bytesWritten: prog.bytesWritten
                    )
                }
            )
            writer.emitConverted(
                id: req.id,
                out: result.out.path,
                bytes: result.bytes,
                seconds: result.seconds,
                peakMemoryGB: result.peakMemoryGB
            )
        } catch is QISCancelled {
            writer.emitCancelled(id: req.id, completed: nil)
        } catch let err as QISConvertError {
            writer.emitError(id: req.id, code: .weights, message: err.description)
        } catch {
            logError("convert request \(req.id) failed: \(error)")
            writer.emitError(id: req.id, code: .internal, message: "\(error)")
        }
    }

    func run(_ req: GenerateRequest, shouldCancel: @escaping () -> Bool) {
        if req.family == .ltx25 {
            runVideo(req, shouldCancel: shouldCancel)
            return
        }
        let reqStart = CFAbsoluteTimeGetCurrent()
        let seeds = req.images.map(\.seed)
        // `resident` is announced before the terminal event (the host sends its next request on seeing it).
        let residentBefore = residency.model
        var residencyAnnounced = false
        func announceResidency() {
            guard !residencyAnnounced else { return }
            residencyAnnounced = true
            if consumePressure() { releaseUnderMemoryPressure() }
            residency.announceLoaded(before: residentBefore)
            freeEngine()
        }
        var completed: [Int] = []
        var activePartURL: URL?

        Memory.peakMemory = 0

        let onEvent: (QISPipelineEvent) -> Void = { [writer] event in
            writer.emitPipelineEvent(id: req.id, event: event)
        }

        var previewDir: URL?
        if req.preview {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("qis-preview-\(UUID().uuidString)", isDirectory: true)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            previewDir = dir
        }

        func cleanupPreviewDir() {
            if let dir = previewDir {
                try? FileManager.default.removeItem(at: dir)
                previewDir = nil
            }
        }
        defer { cleanupPreviewDir() }

        let onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)?
        if let dir = previewDir, let qisFamily = QISModelFamily(rawValue: req.family.rawValue) {
            onPreview = { [writer] imageIndex, step, steps, unpackedX0 in
                let jpgURL = dir.appendingPathComponent("img\(imageIndex)_step\(step).jpg")
                do {
                    try LatentPreview.writeJPEG(unpackedX0, family: qisFamily, to: jpgURL)
                    writer.emitPreview(
                        id: req.id,
                        image: imageIndex,
                        step: step,
                        steps: steps,
                        path: jpgURL.path
                    )
                } catch {
                    logError("preview write failed for \(req.id) step \(step): \(error)")
                }
            }
        } else {
            onPreview = nil
        }

        func finishImage(
            index: Int,
            seed: UInt64,
            seconds: Double,
            writeToPart: (URL) throws -> Void
        ) throws {
            let target = req.images[index]
            let outURL = URL(fileURLWithPath: target.outPath)
            let partURL = URL(fileURLWithPath: target.outPath + ".part")
            if shouldCancel() { throw QISCancelled() }
            activePartURL = partURL
            defer { activePartURL = nil }
            do {
                try writeToPart(partURL)
                if shouldCancel() {
                    try? FileManager.default.removeItem(at: partURL)
                    throw QISCancelled()
                }
                try atomicRename(from: partURL, to: outURL)
            } catch {
                try? FileManager.default.removeItem(at: partURL)
                throw error
            }
            completed.append(index)
            writer.emitImage(
                id: req.id,
                image: index,
                seed: seed,
                out: target.outPath,
                seconds: seconds
            )
        }

        do {
            if shouldCancel() { throw QISCancelled() }
            releaseRewriterIfNeeded(for: req.family)

            switch req.family {
            case .krea2:
                let pipeline = try acquireKrea2(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    seeds: seeds,
                    scheduler: req.sampler,
                    initImage: req.initImage,
                    loras: req.loras.map { Krea2LoRASpec(modelId: $0.modelId, weight: $0.weight, files: $0.files) },
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeKrea2PNG(decoded, to: partURL)
                    }
                }

            case .ideogram4:
                let pipeline = try acquireIdeogram4(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    preset: req.preset,
                    seeds: seeds,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeKrea2PNG(decoded, to: partURL)
                    }
                }

            case .ideogram46:
                let pipeline = try acquireIdeogram46(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    preset: req.preset,
                    references: req.references,
                    seeds: seeds,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, image, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writePNGImage(image, to: partURL)
                    }
                }

            case .h3image:
                let pipeline = try acquireH3Image(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    minGenerationArea: req.minArea,
                    seeds: seeds,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, _, imageU8, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeH3ImageUInt8PNG(imageU8, to: partURL, outputWidth: req.width, outputHeight: req.height)
                    }
                }

            case .qwen21:
                let pipeline = try acquireQwen21(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance: req.guidance,
                    seeds: seeds,
                    references: req.references,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeQwen21PNG(decoded, to: partURL)
                    }
                }

            case .flux3:
                let pipeline = try acquireFlux3(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    seeds: seeds,
                    references: req.references,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeFlux3PNG(decoded, to: partURL)
                    }
                }

            case .anima:
                guard let variant = req.variant else {
                    throw RequestValidationError(id: req.id, code: .invalid, message: "anima requires 'variant'")
                }
                let pipeline = try acquireAnima(weights: req.weights)
                try pipeline.generate(
                    variant: variant,
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance: req.guidance,
                    seeds: seeds,
                    initImage: req.initImage,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeKrea2PNG(decoded, to: partURL)
                    }
                }

            case .fibo2:
                guard let variant = req.fibo2Variant else {
                    throw RequestValidationError(id: req.id, code: .invalid, message: "fibo2 requires 'variant'")
                }
                let pipeline = try acquireFibo2(weights: req.weights)
                try pipeline.generate(
                    variant: variant,
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance: req.guidance,
                    seeds: seeds,
                    references: req.references,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeFlux3PNG(decoded, to: partURL)
                    }
                }

            case .ltx25:
                throw RequestValidationError(id: req.id, code: .internal, message: "ltx25 generates clips (runVideo)")

            case .moss:
                let pipeline = try acquireMoss(weights: req.weights)
                try pipeline.generate(
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt ?? "",
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance: req.guidance,
                    seeds: seeds,
                    onPreview: onPreview,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeFlux3PNG(decoded, to: partURL)
                    }
                }
            }

            cleanupPreviewDir()
            let wallSeconds = CFAbsoluteTimeGetCurrent() - reqStart
            let peakMemoryGB = Double(Memory.peakMemory) / 1e9
            announceResidency()
            writer.emitDone(
                id: req.id,
                width: req.width,
                height: req.height,
                seconds: wallSeconds,
                peakMemoryGB: peakMemoryGB
            )
        } catch is QISCancelled {
            cleanupPreviewDir()
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            announceResidency()
            writer.emitCancelled(id: req.id, completed: completed)
        } catch let err as RequestValidationError {
            cleanupPreviewDir()
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            announceResidency()
            writer.emitError(id: req.id, code: err.code, message: err.message, completed: completed)
        } catch let err as QISWeightsError {
            cleanupPreviewDir()
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            announceResidency()
            writer.emitError(id: req.id, code: .weights, message: err.message, completed: completed)
        } catch {
            cleanupPreviewDir()
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            announceResidency()
            logError("request \(req.id) failed: \(error)")
            writer.emitError(id: req.id, code: .internal, message: "\(error)", completed: completed)
        }
    }

    private func acquireKrea2(weights: WeightsSpec) throws -> Krea2Pipeline {
        try residency.acquire(family: "krea2", key: Self.residentKey(weights), model: Self.residentModel("krea2", weights)) { () throws -> Krea2Pipeline in
            let pipeline: Krea2Pipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .krea2, weights: jobWeights)
                pipeline = Krea2Pipeline(converted: model)
            case .original(let root, _, _):
                let paths = Krea2ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
                pipeline = Krea2Pipeline(paths: paths)
            }
            return pipeline
        }
    }

    private func acquireIdeogram4(weights: WeightsSpec) throws -> Ideogram4Pipeline {
        try residency.acquire(family: "ideogram4", key: Self.residentKey(weights), model: Self.residentModel("ideogram4", weights)) { () throws -> Ideogram4Pipeline in
            let pipeline: Ideogram4Pipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .ideogram4, weights: jobWeights)
                pipeline = Ideogram4Pipeline(converted: model)
            case .original(let root, _, _):
                let paths = Ideogram4ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
                pipeline = Ideogram4Pipeline(paths: paths)
            }
            return pipeline
        }
    }

    private func acquireIdeogram46(weights: WeightsSpec) throws -> Ideogram46Pipeline {
        try residency.acquire(family: "ideogram46", key: Self.residentKey(weights), model: Self.residentModel("ideogram46", weights)) { () throws -> Ideogram46Pipeline in
            guard case .models(let jobWeights) = weights else {
                throw RequestValidationError(id: "", code: .invalid, message: "ideogram46 reads store models only")
            }
            let pipeline = Ideogram46Pipeline(converted: try QISStoreModel(family: .ideogram46, weights: jobWeights))
            return pipeline
        }
    }

    private func acquireH3Image(weights: WeightsSpec) throws -> H3ImagePipeline {
        try residency.acquire(family: "h3image", key: Self.residentKey(weights), model: Self.residentModel("h3image", weights)) { () throws -> H3ImagePipeline in
            let pipeline: H3ImagePipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .h3image, weights: jobWeights)
                pipeline = H3ImagePipeline(converted: model)
            case .original(let root, let textEncoder, _):
                let teURL = textEncoder.map { URL(fileURLWithPath: $0, isDirectory: true) }
                let paths = H3ImageModelPaths(
                    snapshotRoot: URL(fileURLWithPath: root, isDirectory: true),
                    textEncoderDirectory: teURL
                )
                pipeline = H3ImagePipeline(paths: paths, quantize8Bit: false)
            }
            return pipeline
        }
    }

    private func acquireQwen21(weights: WeightsSpec) throws -> Qwen21Pipeline {
        try residency.acquire(family: "qwen21", key: Self.residentKey(weights), model: Self.residentModel("qwen21", weights)) { () throws -> Qwen21Pipeline in
            let pipeline: Qwen21Pipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .qwen21, weights: jobWeights)
                pipeline = Qwen21Pipeline(converted: model)
            case .original(let root, _, _):
                let paths = Qwen21ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
                pipeline = Qwen21Pipeline(paths: paths, quantize8Bit: false)
            }
            return pipeline
        }
    }

    private func acquireFlux3(weights: WeightsSpec) throws -> Flux3Pipeline {
        try residency.acquire(family: "flux3", key: Self.residentKey(weights), model: Self.residentModel("flux3", weights)) { () throws -> Flux3Pipeline in
            let pipeline: Flux3Pipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .flux3, weights: jobWeights)
                pipeline = Flux3Pipeline(converted: model)
            case .original(let root, _, _):
                let paths = Flux3ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
                pipeline = Flux3Pipeline(paths: paths, quantize8Bit: false)
            }
            return pipeline
        }
    }

    private func acquireAnima(weights: WeightsSpec) throws -> AnimaPipeline {
        try residency.acquire(family: "anima", key: Self.residentKey(weights), model: Self.residentModel("anima", weights)) { () throws -> AnimaPipeline in
            let pipeline: AnimaPipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .anima, weights: jobWeights)
                pipeline = AnimaPipeline(converted: model)
            case .original(let root, _, let companion):
                let compURL = companion.map { URL(fileURLWithPath: $0, isDirectory: true) }
                let paths = AnimaModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true), companionRoot: compURL)
                pipeline = AnimaPipeline(paths: paths, quantizeBits: nil)
            }
            return pipeline
        }
    }

    private func acquireFibo2(weights: WeightsSpec) throws -> Fibo2Pipeline {
        try residency.acquire(family: "fibo2", key: Self.residentKey(weights), model: Self.residentModel("fibo2", weights)) { () throws -> Fibo2Pipeline in
            let pipeline: Fibo2Pipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .fibo2, weights: jobWeights)
                pipeline = Fibo2Pipeline(converted: model)
            case .original(let root, _, let companion):
                let compURL = companion.map { URL(fileURLWithPath: $0, isDirectory: true) }
                let paths = Fibo2ModelPaths(devRoot: URL(fileURLWithPath: root, isDirectory: true), turboRoot: compURL)
                pipeline = Fibo2Pipeline(paths: paths, quantizeBits: nil)
            }
            return pipeline
        }
    }

    private func acquireMoss(weights: WeightsSpec) throws -> MossPipeline {
        try residency.acquire(family: "moss", key: Self.residentKey(weights), model: Self.residentModel("moss", weights)) { () throws -> MossPipeline in
            let pipeline: MossPipeline
            switch weights {
            case .models(let jobWeights):
                let model = try QISStoreModel(family: .moss, weights: jobWeights)
                pipeline = MossPipeline(converted: model)
            case .original(let root, _, _):
                let paths = MossModelPaths(root: URL(fileURLWithPath: root, isDirectory: true))
                pipeline = MossPipeline(paths: paths, quantizeBits: nil)
            }
            return pipeline
        }
    }

    private func atomicRename(from partURL: URL, to outURL: URL) throws {
        if Darwin.rename(partURL.path, outURL.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: partURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(err),
                userInfo: [NSLocalizedDescriptionKey: "rename(\(partURL.path) -> \(outURL.path)) failed: \(String(cString: strerror(err)))"]
            )
        }
    }
}

private final class RewriteRunBox: @unchecked Sendable {
    var result: Result<RewriteResult, Error>?
}
