import Foundation
import MLX
import QISEngine

/// `generate` for family `ltx25` (LTX-2.5 distilled text/image-to-video with joint audio): clips, not images.
extension EngineRunner {
    /// Scratch directory of this process for the video previews (removed per request).
    private var videoScratch: URL {
        // Foundation's temporaryDirectory ignores $TMPDIR on macOS: read the variable
        let tmp = ProcessInfo.processInfo.environment["TMPDIR"] ?? NSTemporaryDirectory()
        return URL(fileURLWithPath: tmp, isDirectory: true).appendingPathComponent("qis-engine-\(getpid())", isDirectory: true)
    }

    func runVideo(_ req: GenerateRequest, shouldCancel: @escaping () -> Bool) {
        let t0 = Date()
        let fm = FileManager.default
        guard let video = req.video else {
            writer.emitError(id: req.id, code: .internal, message: "ltx25 request without a video job")
            return
        }
        var completed: [Int] = []
        var finished: [[String: Any]] = []
        var partFiles: [String] = []
        var previewDir: URL?
        func cleanup() {
            for p in partFiles { try? fm.removeItem(atPath: p) }
            if let d = previewDir { try? fm.removeItem(at: d) }
        }
        // `resident` is announced before the terminal event (the host sends its next request on seeing it).
        let residentBefore = residency.model
        var announced = false
        func announce() {
            guard !announced else { return }
            announced = true
            if consumePressure() { releaseUnderMemoryPressure() }
            residency.announceLoaded(before: residentBefore)
            freeEngine()
        }
        // The LTX pipeline sets its own buffer-cache cap; the other families keep theirs. MLX's Winograd path for the video VAE's 3x3
        // convs allocates 2-3x the activations and rounds differently from the goldens: off for the duration of an LTX request,
        // unless the environment says otherwise.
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
            if req.preview {
                let d = videoScratch.appendingPathComponent(req.id, isDirectory: true)
                try fm.createDirectory(at: d, withIntermediateDirectories: true)
                previewDir = d
            }

            // ---- weights: the job's file map (production) or the official bf16 snapshot (parity form, never resident)
            let source: LTXSource
            let keep: Bool
            switch req.weights {
            case .models(let job):
                source = try LTXSource(job: job)
                keep = LTXResidency.isEligible(source)
            case .original(let root, _, let companion):
                let rootURL = URL(fileURLWithPath: root, isDirectory: true)
                let tok = companion.map { URL(fileURLWithPath: $0, isDirectory: true) }
                    ?? rootURL.deletingLastPathComponent().appendingPathComponent("LTX-2.5-Diffusers/tokenizer", isDirectory: true)
                source = LTXSource(officialRoot: rootURL, tokenizerDir: tok)
                keep = false
            }

            var ltx = LTXGenerationRequest(prompt: req.prompt)
            ltx.width = req.width; ltx.height = req.height; ltx.frames = video.frames; ltx.fps = Double(video.fps)
            ltx.seeds = video.clips.map(\.seed)
            ltx.firstFrame = video.firstFrame; ltx.lastFrame = video.lastFrame
            ltx.audio = video.audio
            ltx.videoDecoder = video.videoDecoder

            var hooks = LTXPipelineHooks()
            hooks.isCancelled = shouldCancel
            hooks.loading = { [writer] in writer.emitComponentLoading(id: req.id, component: $0) }
            hooks.loaded = { [writer] in writer.emitComponentLoaded(id: req.id, component: $0, seconds: $1) }
            hooks.stage = { [writer] in writer.emitVideoStage(id: req.id, clip: $0, stage: $1) }
            hooks.step = { [writer] in writer.emitVideoStep(id: req.id, clip: $0, stage: $1, step: $2, steps: $3, seconds: $4) }
            hooks.wantsPreview = req.preview
            hooks.preview = { [writer] clip, step, steps, rgb, w, h in
                guard let dir = previewDir else { return }
                let url = dir.appendingPathComponent(String(format: "clip%d-step%02d.jpg", clip, step))
                LTXJPEG.write(rgb: rgb, width: w, height: h, to: url)
                writer.emitVideoPreview(id: req.id, clip: clip, step: step, steps: steps, path: url.path)
            }
            Memory.peakMemory = 0

            // One family resident: a request for the video family releases whatever else is resident first (announced).
            let model = Self.residentModel("ltx25", req.weights)
            let resident = residency.acquire(family: "ltx25", key: Self.residentKey(req.weights), model: model, keep: keep) {
                LTXResidentModel(source: source)
            }
            var lastClipStart = Date()
            try resident.pipeline.generate(ltx, hooks: hooks, log: { logError($0) }) { index, seed, result in
                self.writer.emitVideoStage(id: req.id, clip: index, stage: "write")
                let target = video.clips[index]
                let part = target.outPath + ".part"
                partFiles.append(part)
                try? fm.removeItem(atPath: part)
                var interleaved: [Float]?
                if let a = result.audio {
                    let t = a.T.asType(.float32)
                    eval(t)
                    interleaved = t.reshaped(-1).asArray(Float.self)
                }
                try MP4Writer.write(url: URL(fileURLWithPath: part), rgb: result.frames, frames: result.frameCount, width: result.width, height: result.height,
                                    fps: video.fps, audio: interleaved, audioRate: result.audioRate)
                if shouldCancel() { throw QISCancelled() }
                try? fm.removeItem(atPath: target.outPath)
                try fm.moveItem(atPath: part, toPath: target.outPath)
                partFiles.removeAll { $0 == part }
                if let poster = target.posterPath {
                    try LTXJPEG.writePoster(rgb: result.frames, width: result.width, height: result.height, to: URL(fileURLWithPath: poster))
                }
                completed.append(index)
                let seconds = Date().timeIntervalSince(lastClipStart)
                let verdict = req.contentFilter.map {
                    self.contentFilter.verdict(forClipAt: URL(fileURLWithPath: target.outPath), frameCount: result.frameCount, fps: video.fps, spec: $0)
                }
                self.writer.emitClip(id: req.id, clip: index, seed: seed, out: target.outPath, poster: target.posterPath, seconds: seconds,
                                     frames: result.frameCount, hasAudio: interleaved != nil, contentFilter: verdict)
                var entry: [String: Any] = ["clip": index, "seed": NSNumber(value: seed), "out": target.outPath, "frames": result.frameCount,
                                            "hasAudio": interleaved != nil]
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
            cleanup()
            announce()
            writer.emitCancelled(id: req.id, completed: completed)
        } catch let e as RequestValidationError {
            cleanup()
            announce()
            writer.emitError(id: e.id ?? req.id, code: e.code, message: e.message, completed: completed)
        } catch let e as QISWeightsError {
            cleanup()
            announce()
            writer.emitError(id: req.id, code: .weights, message: e.message, completed: completed)
        } catch {
            cleanup()
            announce()
            logError("generate failed: \(error)")
            let code: ProtocolErrorCode
            if let m = error as? LTXError {
                if case .missingWeight = m { code = .weights } else { code = "\(m)".contains("weights") ? .weights : .internal }
            } else {
                code = .internal
            }
            writer.emitError(id: req.id, code: code, message: "\(error)", completed: completed)
        }
    }
}
