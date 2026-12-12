import Foundation
import MLX
import QISEngine

/// `generate` for family `wan22` (Wan 2.2 TI2V-5B / T2V-A14B / I2V-A14B): clips (MP4, no sound), not images. One clip per `clips` entry, each with its seed.
extension EngineRunner {
    func runWan(_ req: GenerateRequest, shouldCancel: @escaping () -> Bool) {
        let t0 = Date()
        let fm = FileManager.default
        guard let video = req.video, case .models(let job) = req.weights else {
            writer.emitError(id: req.id, code: .internal, message: "wan22 request without a video job")
            return
        }
        var completed: [Int] = []
        var finished: [[String: Any]] = []
        var partFiles: [String] = []
        func cleanup() { for p in partFiles { try? fm.removeItem(atPath: p) } }
        let residentBefore = residency.model
        var announced = false
        func announce() {
            guard !announced else { return }
            announced = true
            if consumePressure() { releaseUnderMemoryPressure() }
            residency.announceLoaded(before: residentBefore)
            freeEngine()
        }
        // As the LTX video path: Winograd off for the video VAE's 3x3 convolutions (memory and rounding), the buffer cache capped for the request.
        let cacheBefore = Memory.cacheLimit
        let winogradWasUnset = getenv("MLX_CONV_WINOGRAD") == nil
        if winogradWasUnset { setenv("MLX_CONV_WINOGRAD", "0", 0) }
        defer {
            Memory.cacheLimit = cacheBefore
            if winogradWasUnset { unsetenv("MLX_CONV_WINOGRAD") }
        }
        do {
            for c in video.clips {
                try fm.createDirectory(at: URL(fileURLWithPath: c.outPath).deletingLastPathComponent(), withIntermediateDirectories: true)
            }
            Memory.cacheLimit = 2 << 30
            let source = try WanSource(job: job)
            // The denoiser is loaded per request (experts one at a time inside a clip); nothing is kept resident but the slot is taken, so the
            // previous family is released and announced first (one family resident at a time).
            let pipeline = residency.acquire(family: "wan22", key: Self.residentKey(req.weights), model: Self.residentModel("wan22", req.weights), keep: false) {
                WanPipeline(source: source)
            }
            var image: StillImage?
            if let f = video.firstFrame { image = try StillImage.load(url: f) }
            let references = try req.references.map { try StillImage.load(url: $0) }     // SkyReels R2V: 1...4 images, decoded once for every clip
            Memory.peakMemory = 0
            var hooks = WanPipelineHooks()
            hooks.isCancelled = shouldCancel
            hooks.loading = { [writer] in writer.emitComponentLoading(id: req.id, component: $0) }
            hooks.loaded = { [writer] in writer.emitComponentLoaded(id: req.id, component: $0, seconds: $1) }
            var clipIndex = 0
            // the protocol's stage names (the host already knows them): text and first-frame encoding are `encode`, the VAE decode is `decode`
            var lastStage = ""
            hooks.stage = { [writer] name in
                let mapped = ["text": "encode", "vae encode": "encode", "denoise": "denoise", "vae decode": "decode"][name] ?? name
                if mapped != lastStage { writer.emitVideoStage(id: req.id, clip: clipIndex, stage: mapped) }
                lastStage = mapped
            }
            hooks.step = { [writer] step, steps, seconds in writer.emitVideoStep(id: req.id, clip: clipIndex, stage: "denoise", step: step, steps: steps, seconds: seconds) }

            var lastClipStart = Date()
            for (index, target) in video.clips.enumerated() {
                clipIndex = index
                lastStage = ""
                var wan = WanGenerationRequest(prompt: req.prompt, width: req.width, height: req.height, frames: video.frames)
                wan.negativePrompt = req.negativePrompt
                wan.seed = target.seed
                wan.steps = req.steps > 0 ? req.steps : nil
                wan.guidance = req.guidance > 0 ? req.guidance : nil
                wan.lightning = video.lightning
                wan.image = image
                wan.references = references
                let result = try pipeline.generate(wan, hooks: hooks, log: { logError($0) })
                writer.emitVideoStage(id: req.id, clip: index, stage: "write")
                let part = target.outPath + ".part"
                partFiles.append(part)
                try? fm.removeItem(atPath: part)
                try MP4Writer.write(url: URL(fileURLWithPath: part), rgb: result.rgb, frames: result.frames, width: result.width, height: result.height, fps: video.fps)
                if shouldCancel() { throw QISCancelled() }
                try? fm.removeItem(atPath: target.outPath)
                try fm.moveItem(atPath: part, toPath: target.outPath)
                partFiles.removeAll { $0 == part }
                if let poster = target.posterPath {
                    try LTXJPEG.writePoster(rgb: result.rgb, width: result.width, height: result.height, to: URL(fileURLWithPath: poster))
                }
                completed.append(index)
                let seconds = Date().timeIntervalSince(lastClipStart)
                let verdict = req.contentFilter.map {
                    contentFilter.verdict(forClipAt: URL(fileURLWithPath: target.outPath), frameCount: result.frames, fps: video.fps, spec: $0)
                }
                writer.emitClip(id: req.id, clip: index, seed: target.seed, out: target.outPath, poster: target.posterPath, seconds: seconds, frames: result.frames, hasAudio: false, contentFilter: verdict)
                var entry: [String: Any] = ["clip": index, "seed": NSNumber(value: target.seed), "out": target.outPath, "frames": result.frames, "hasAudio": false]
                if let verdict { entry["contentFilter"] = verdict.json }
                if let poster = target.posterPath { entry["poster"] = poster }
                finished.append(entry)
                lastClipStart = Date()
            }
            cleanup()
            let peak = Self.gb(ProcessStats.peakFootprintBytes())
            announce()
            writer.emitVideoDone(id: req.id, width: req.width, height: req.height, frames: video.frames, fps: video.fps,
                                 seconds: Date().timeIntervalSince(t0), peakMemoryGB: peak, clips: finished)
        } catch is QISCancelled {
            cleanup(); announce()
            writer.emitCancelled(id: req.id, completed: completed)
        } catch let e as RequestValidationError {
            cleanup(); announce()
            writer.emitError(id: e.id ?? req.id, code: e.code, message: e.message, completed: completed)
        } catch let e as QISWeightsError {
            cleanup(); announce()
            writer.emitError(id: req.id, code: .weights, message: e.message, completed: completed)
        } catch {
            cleanup(); announce()
            logError("generate failed: \(error)")
            let code: ProtocolErrorCode = "\(error)".contains("weights") || "\(error)".lowercased().contains("missing") ? .weights : .internal
            writer.emitError(id: req.id, code: code, message: "\(error)", completed: completed)
        }
    }
}
