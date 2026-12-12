import AVFoundation
import CoreGraphics
import ImageIO
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

/// Video through the queue and the engine host, against the fake engine (`ltx25` of `FakeQISEngine`): no GPU, no real weights.
@MainActor
final class VideoQueueTests: XCTestCase {
    // MARK: - Rig

    struct Rig {
        let root: URL
        let paths: Paths
        let env: TestStoreEnv
        let host: EngineHost
        let store: Store
        let queue: GenerationQueue
        let requestLog: URL
        let project: Project

        /// The `generate` requests the fake engine received, as JSON objects, in order.
        func generateRequests() throws -> [[String: Any]] {
            guard let text = try? String(contentsOf: requestLog, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap {
                try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
            }.filter { $0["cmd"] as? String == "generate" }
        }

        var clipFiles: [String] { ((try? FileManager.default.contentsOfDirectory(atPath: paths.clipsDir.path)) ?? []).sorted() }
        var posterFiles: [String] { ((try? FileManager.default.contentsOfDirectory(atPath: paths.postersDir.path)) ?? []).sorted() }
    }

    private func fakeEngineURL() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = products.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        let alt = products.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) { return alt }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private func makeRig(
        engine: [String: String] = [:], publishLTX: Bool = true, installLTX: Bool = true, installKrea: Bool = false, includeWan: Bool = false,
        started: Bool = true
    ) async throws -> Rig {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-vq-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let env = try await TestStoreEnv.make(includeLTX: publishLTX, includeWan: includeWan)
        if installLTX && publishLTX { try await env.install(VideoCatalogue.ltx25StoreModelID) }
        if installKrea { try await env.install("krea-2-turbo") }
        let log = root.appendingPathComponent("requests.jsonl")
        var environment = ["FAKE_ENGINE_MODE": "succeed", "FAKE_ENGINE_STEP_DELAY_MS": "2", "FAKE_ENGINE_LOG_FILE": log.path]
        environment.merge(engine) { _, new in new }
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL, environment: environment))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source)
        if started { try queue.start() }
        let project = try store.createProject(title: "Video")
        addTeardownBlock {
            await queue.shutdown()
            await env.cleanUp()
            try? FileManager.default.removeItem(at: root)
        }
        return Rig(root: root, paths: paths, env: env, host: host, store: store, queue: queue, requestLog: log, project: project)
    }

    private func videoGeneration(
        _ rig: Rig, id: String = UUID().uuidString.lowercased(), n: Int = 1, createdAt: Double, sound: Bool = true,
        first: String? = nil, last: String? = nil, seed: Int64? = nil, prompt: String = "A red fox in snow", duration: Int = 5
    ) throws -> Generation {
        let state = VideoComposerState(
            prompt: prompt, sizeIndex: 2, durationSeconds: duration, sound: sound, clipCount: n, firstFrame: first, lastFrame: last, seed: seed
        )
        return try state.makeGeneration(projectID: rig.project.id, id: id, createdAt: createdAt)
    }

    private func imageGeneration(_ rig: Rig, id: String = UUID().uuidString.lowercased(), createdAt: Double, seed: Int64 = 100) throws -> Generation {
        try rig.store.appendGeneration(
            id: id, projectID: rig.project.id, prompt: "a lighthouse", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 3,
            params: GenerationParams(sampler: "er_sde"), seeds: [seed], createdAt: createdAt
        )
    }

    /// A real PNG in `images/` (the first / last frame a request points at).
    private func makeFrame(_ rig: Rig, shade: UInt8 = 120) throws -> String {
        try rig.paths.ensureDirectories()
        var px = [UInt8](repeating: shade, count: 16 * 16 * 4)
        let ctx = try XCTUnwrap(CGContext(data: &px, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 64, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return try ContextInputs.store(png: out as Data, in: rig.paths)
    }

    private func assertVideoFile(_ url: URL, audio: Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        XCTAssertGreaterThan(size, 0, "\(url.lastPathComponent) is empty or missing", file: file, line: line)
        let asset = AVURLAsset(url: url)
        let video = try await asset.loadTracks(withMediaType: .video)
        let sound = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertEqual(video.count, 1, file: file, line: line)
        XCTAssertEqual(!sound.isEmpty, audio, "audio track", file: file, line: line)
    }

    private func assertJPEG(_ url: URL, file: StaticString = #filePath, line: UInt = #line) throws {
        let head = try Data(contentsOf: url).prefix(3)
        XCTAssertEqual(head, Data([0xFF, 0xD8, 0xFF]), "\(url.lastPathComponent) is not a JPEG", file: file, line: line)
    }

    // MARK: - Mixed queue

    /// Every request the fake engine received, in order.
    private func allRequests(_ rig: Rig) throws -> [[String: Any]] {
        try String(contentsOf: rig.requestLog, encoding: .utf8).split(separator: "\n").compactMap {
            try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
    }

    func testEnhancedClipJobSendsRewriteThenGenerateWithTheRewrittenPrompt() async throws {
        let rig = try await makeRig()
        try await rig.env.install("stylus-4b")
        let state = VideoComposerState(prompt: "A red fox in snow", sizeIndex: 2, durationSeconds: 5, enhance: true)
        let gen = try state.makeGeneration(projectID: rig.project.id, id: "g-enh", createdAt: 10)
        XCTAssertEqual(gen.params.enhance, true)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()

        let done = try XCTUnwrap(rig.store.getGeneration(id: "g-enh"))
        XCTAssertEqual(done.status, .completed)
        XCTAssertEqual(done.prompt, "A red fox in snow", "the stored prompt stays the user's text")
        XCTAssertTrue(done.rewrittenPrompt?.contains("Enhanced:") == true)
        XCTAssertNil(done.rewriteError)
        let reqs = try allRequests(rig)
        XCTAssertEqual(reqs.compactMap { $0["cmd"] as? String }, ["rewrite", "generate"])
        XCTAssertEqual(reqs[0]["target"] as? String, "ltx25")
        XCTAssertEqual(reqs[0]["prompt"] as? String, "A red fox in snow")
        let seconds = try XCTUnwrap(reqs[0]["durationSeconds"] as? Double, "the clip length goes to the rewriter")
        XCTAssertEqual(seconds, 5.0, accuracy: 0.1, "5 s on the 8k+1 frame grid (the engine rounds to whole seconds)")
        XCTAssertEqual(reqs[1]["prompt"] as? String, done.rewrittenPrompt)
    }

    func testEnhancedWanClipJobSendsTheWanRewriteTarget() async throws {
        let rig = try await makeRig(includeWan: true)
        try await rig.env.install("stylus-4b")
        try await rig.env.install("wan-2.2-i2v-a14b")
        let frame = try makeFrame(rig)
        var state = VideoComposerState(prompt: "A red fox in snow", firstFrame: frame, enhance: true)
        state.select(model: "wan-2.2-i2v-a14b")
        state.durationSeconds = 3
        let gen = try state.makeGeneration(projectID: rig.project.id, id: "g-wan-enh", createdAt: 10)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()

        let done = try XCTUnwrap(rig.store.getGeneration(id: "g-wan-enh"))
        XCTAssertEqual(done.status, .completed, done.error ?? "")
        XCTAssertNil(done.rewriteError)
        let reqs = try allRequests(rig)
        XCTAssertEqual(reqs.compactMap { $0["cmd"] as? String }, ["rewrite", "generate"])
        XCTAssertEqual(reqs[0]["target"] as? String, "wan22")
        XCTAssertNil(reqs[0]["referenceSubject"], "plain Wan never carries the reference-subject flag")
        XCTAssertEqual(reqs[0]["prompt"] as? String, "A red fox in snow")
        XCTAssertNotNil(reqs[0]["durationSeconds"] as? Double)
        XCTAssertEqual(reqs[1]["prompt"] as? String, done.rewrittenPrompt)
    }

    func testEnhanceOffClipJobSendsNoRewrite() async throws {
        let rig = try await makeRig()
        let gen = try videoGeneration(rig, id: "g-plain", createdAt: 10)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()
        XCTAssertEqual(try allRequests(rig).compactMap { $0["cmd"] as? String }, ["generate"])
        XCTAssertNil(try rig.store.getGeneration(id: "g-plain")?.rewrittenPrompt)
    }

    func testFailedRewriteSurfacesTheErrorAndTheClipStillRunsWithTheUsersPrompt() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_REWRITE_MODE": "fail", "FAKE_ENGINE_REWRITE_ERROR": "rewriter exploded"])
        try await rig.env.install("stylus-4b")
        let state = VideoComposerState(prompt: "A red fox in snow", sizeIndex: 2, durationSeconds: 5, enhance: true)
        try rig.queue.enqueue(try state.makeGeneration(projectID: rig.project.id, id: "g-bad", createdAt: 10))
        await rig.queue.waitUntilIdle()
        let done = try XCTUnwrap(rig.store.getGeneration(id: "g-bad"))
        XCTAssertEqual(done.status, .completed)
        XCTAssertNil(done.rewrittenPrompt)
        XCTAssertTrue(done.rewriteError?.contains("rewriter exploded") == true)
        let reqs = try allRequests(rig)
        XCTAssertEqual(reqs.last?["cmd"] as? String, "generate")
        XCTAssertEqual(reqs.last?["prompt"] as? String, "A red fox in snow")
    }

    func testMixedQueueRunsImageThenClipsThenImageOnOneEngineAndWritesClipRowsFilesAndPosters() async throws {
        let rig = try await makeRig(installKrea: true)
        let order = NSLock()
        var running: [String] = []
        var clipCountsSeen: [Int] = []
        rig.queue.addGenerationObserver { g in
            order.withLock {
                if g.status == .running, !running.contains(g.id) { running.append(g.id) }
                if g.medium == .video { clipCountsSeen.append(g.clips.count) }
            }
        }
        let progressLock = NSLock()
        var progress: [QueueProgress] = []
        rig.queue.addProgressObserver { p in if let p { progressLock.withLock { progress.append(p) } } }

        let frame = try makeFrame(rig)
        let g1 = try imageGeneration(rig, id: "g-img-1", createdAt: 10)
        let g2 = try videoGeneration(rig, id: "g-vid", n: 2, createdAt: 20, first: frame, seed: 500)
        let g3 = try imageGeneration(rig, id: "g-img-3", createdAt: 30, seed: 300)
        try rig.queue.enqueue(g1)
        try rig.queue.enqueue(g2)
        try rig.queue.enqueue(g3)
        await rig.queue.waitUntilIdle()

        XCTAssertEqual(order.withLock { running }, ["g-img-1", "g-vid", "g-img-3"], "one mixed FIFO queue")
        for id in ["g-img-1", "g-vid", "g-img-3"] {
            let g = try XCTUnwrap(rig.store.getGeneration(id: id))
            XCTAssertEqual(g.status, .completed, "\(id): \(g.error ?? "")")
        }
        XCTAssertEqual(rig.host.starts, 1, "one engine process for images and clips")

        // The job JSON the engine got for the clip batch: PROTOCOL `ltx25`.
        let requests = try rig.generateRequests()
        XCTAssertEqual(requests.compactMap { $0["family"] as? String }, ["krea2", "ltx25", "krea2"])
        let v = requests[1]
        XCTAssertEqual(v["id"] as? String, "g-vid")
        XCTAssertEqual(v["frames"] as? Int, 121); XCTAssertEqual(v["fps"] as? Int, 24)
        XCTAssertEqual(v["audio"] as? Bool, true); XCTAssertEqual(v["preview"] as? Bool, true)
        XCTAssertEqual(v["width"] as? Int, 448); XCTAssertEqual(v["height"] as? Int, 256)
        XCTAssertEqual(v["firstFrame"] as? String, rig.paths.imageURL(frame).path)
        XCTAssertNil(v["lastFrame"]); XCTAssertNil(v["images"]); XCTAssertNil(v["steps"])
        let wire = try XCTUnwrap(v["clips"] as? [[String: Any]])
        XCTAssertEqual(wire.compactMap { ($0["seed"] as? NSNumber)?.uint64Value }, [500, 501])
        for c in wire {
            XCTAssertTrue((c["out"] as? String ?? "").hasPrefix(rig.paths.clipsDir.path + "/") && (c["out"] as? String ?? "").hasSuffix(".mp4"))
            XCTAssertTrue((c["poster"] as? String ?? "").hasPrefix(rig.paths.postersDir.path + "/") && (c["poster"] as? String ?? "").hasSuffix(".jpg"))
        }
        XCTAssertEqual(((v["weights"] as? [String: Any])?["models"] as? [[String: Any]])?.first?["modelId"] as? String, "ltx-2.5-distilled")

        // Clip rows, files, posters.
        let video = try XCTUnwrap(rig.store.getGeneration(id: "g-vid"))
        XCTAssertEqual(video.seeds, [500, 501])
        XCTAssertEqual(video.clips.map(\.position), [0, 1])
        XCTAssertEqual(video.clips.map(\.seed), [500, 501])
        XCTAssertTrue(video.images.isEmpty)
        for clip in video.clips {
            XCTAssertEqual(clip.width, 448); XCTAssertEqual(clip.height, 256)
            XCTAssertEqual(clip.frames, 121); XCTAssertEqual(clip.fps, 24)
            XCTAssertEqual(clip.duration ?? 0, 121.0 / 24, accuracy: 1e-9)
            XCTAssertTrue(clip.hasAudio)
            XCTAssertTrue(clip.filename.hasSuffix(".mp4"))
            try await assertVideoFile(rig.paths.clipURL(clip.filename), audio: true)
            let poster = try XCTUnwrap(clip.posterFilename)
            XCTAssertTrue(poster.hasSuffix(".jpg"))
            try assertJPEG(rig.paths.posterURL(poster))
        }
        XCTAssertEqual(rig.clipFiles.count, 2)
        XCTAssertEqual(rig.posterFiles.count, 2)
        XCTAssertFalse(rig.clipFiles.contains { $0.hasSuffix(".part") })
        XCTAssertEqual(order.withLock { clipCountsSeen }.max(), 2)
        XCTAssertTrue(order.withLock { clipCountsSeen }.contains(1), "the first clip showed up before the second")
        // The two images next to it are images, untouched by video.
        XCTAssertEqual(try rig.store.getGeneration(id: "g-img-1")?.images.count, 1)
        XCTAssertEqual(try rig.store.getGeneration(id: "g-img-1")?.medium, .image)
        XCTAssertEqual(rig.host.residentModel, "krea2-q8", "one resident family: the last image job replaced the video model")
        XCTAssertEqual(rig.host.loadedFamily, "krea2")

        // Progress of a clip job: stages of both phases, overall steps 1...11, ETA, previews, clip index.
        let snap = progressLock.withLock { progress }.filter { $0.generationID == "g-vid" }
        XCTAssertTrue(snap.allSatisfy(\.isVideo))
        XCTAssertTrue(snap.allSatisfy { $0.imageCount == 2 })
        XCTAssertEqual(Set(snap.compactMap(\.stage)), [.encode, .denoise, .upscale, .refine, .audio, .decode, .write])
        XCTAssertTrue(snap.contains { $0.stage == .refine && $0.step == 11 && $0.steps == 11 })
        XCTAssertTrue(snap.contains { $0.imageIndex == 1 && $0.step >= 1 })
        XCTAssertTrue(snap.contains { $0.step == 3 && $0.etaSeconds != nil && ($0.etaSeconds ?? 0) > 0 })
        XCTAssertTrue(snap.contains { $0.previewJPEGData != nil })
        XCTAssertTrue(snap.contains { $0.loadingComponent == .upscaler || $0.loadingComponent == .audioVAE })
        XCTAssertNil(snap.last(where: { $0.stage == .write })?.previewJPEGData ?? nil, "a finished clip clears its preview")
    }

    // MARK: - Cancel

    func testCancelAClipMidRunKeepsTheFinishedClipAndTheEngineKeepsWorking() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_STEP_DELAY_MS": "25"])
        let reachedSecondClip = expectation(description: "second clip is denoising")
        reachedSecondClip.assertForOverFulfill = false
        rig.queue.addProgressObserver { p in
            if let p, p.generationID == "cut", p.imageIndex == 1, p.step >= 2 { reachedSecondClip.fulfill() }
        }
        let g = try videoGeneration(rig, id: "cut", n: 3, createdAt: 1, seed: 40)
        try rig.queue.enqueue(g)
        await fulfillment(of: [reachedSecondClip], timeout: 30)
        try rig.queue.cancel(id: "cut")
        await rig.queue.waitUntilIdle()

        let after = try XCTUnwrap(rig.store.getGeneration(id: "cut"))
        XCTAssertEqual(after.status, .cancelled)
        XCTAssertEqual(after.clips.map(\.position), [0], "the clip that finished stays")
        XCTAssertEqual(after.clips.first?.seed, 40)
        XCTAssertEqual(rig.clipFiles.count, 1)
        XCTAssertFalse(rig.clipFiles.contains { $0.hasSuffix(".part") })
        XCTAssertEqual(rig.posterFiles.count, 1)
        try await assertVideoFile(rig.paths.clipURL(after.clips[0].filename), audio: true)

        // A queued clip job is cancelled without touching the engine.
        try rig.queue.pause()
        let queued = try videoGeneration(rig, id: "never", createdAt: 2)
        try rig.queue.enqueue(queued)
        try rig.queue.cancel(id: "never")
        XCTAssertEqual(try rig.store.getGeneration(id: "never")?.status, .cancelled)

        // The engine is still the same process and takes the next clip job.
        try rig.queue.resume()
        let next = try videoGeneration(rig, id: "after-cancel", createdAt: 3)
        try rig.queue.enqueue(next)
        await rig.queue.waitUntilIdle()
        XCTAssertEqual(try rig.store.getGeneration(id: "after-cancel")?.status, .completed)
        XCTAssertEqual(rig.host.starts, 1)
    }

    // MARK: - Crash

    func testCrashBeforeAnyClipFailsTheJobAndTheNextClipJobRunsOnARespawnedEngine() async throws {
        let marker = FileManager.default.temporaryDirectory.appendingPathComponent("qis-vq-marker-\(UUID().uuidString)").path
        let rig = try await makeRig(engine: ["FAKE_ENGINE_MODE": "sigkill_once", "FAKE_ENGINE_MARKER_FILE": marker])
        addTeardownBlock { try? FileManager.default.removeItem(atPath: marker) }
        try rig.queue.enqueue(try videoGeneration(rig, id: "dies", n: 2, createdAt: 1))
        try rig.queue.enqueue(try videoGeneration(rig, id: "survives", createdAt: 2))
        await rig.queue.waitUntilIdle()

        let dead = try XCTUnwrap(rig.store.getGeneration(id: "dies"))
        XCTAssertEqual(dead.status, .failed)
        XCTAssertEqual(dead.error, "The engine was killed by the system (out of memory?)")
        XCTAssertTrue(dead.clips.isEmpty)
        let alive = try XCTUnwrap(rig.store.getGeneration(id: "survives"))
        XCTAssertEqual(alive.status, .completed)
        XCTAssertEqual(alive.clips.count, 1)
        XCTAssertEqual(rig.host.starts, 2)
        XCTAssertEqual(rig.clipFiles, [alive.clips[0].filename], "nothing left over from the job that died")
    }

    func testCrashAfterTheFirstClipKeepsItAndRemovesTheRest() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_KILL_AFTER_CLIPS": "1"])
        try rig.queue.enqueue(try videoGeneration(rig, id: "half", n: 3, createdAt: 1))
        await rig.queue.waitUntilIdle()
        let g = try XCTUnwrap(rig.store.getGeneration(id: "half"))
        XCTAssertEqual(g.status, .failed)
        XCTAssertEqual(g.error, "The engine was killed by the system (out of memory?)")
        XCTAssertEqual(g.clips.map(\.position), [0])
        XCTAssertEqual(rig.clipFiles, [g.clips[0].filename])
        XCTAssertFalse(rig.posterFiles.contains { $0.hasSuffix(".part") })
    }

    func testClipJobsLeftRunningWhenTheAppQuitWaitAgainAtLaunchAndRunWhenTheQueueIsResumed() async throws {
        let rig = try await makeRig(started: false)
        let left = try rig.store.appendGeneration(
            projectID: rig.project.id, prompt: "x", modelID: "ltx-2.5-distilled", kind: "txt2vid", n: 1, width: 448, height: 256, steps: 11,
            params: GenerationParams(frames: 121, fps: 24, audio: true), seeds: [1], medium: .video, createdAt: 1
        )
        try rig.store.transitionGeneration(id: left.id, to: .running)
        let restored = try rig.queue.start()
        XCTAssertEqual(restored.waiting, 1)
        XCTAssertTrue(rig.queue.isPaused)
        let after = try XCTUnwrap(rig.store.getGeneration(id: left.id))
        XCTAssertEqual(after.status, .queued)
        XCTAssertNil(after.error)
        XCTAssertEqual(after.medium, .video)
        try rig.queue.enqueue(try videoGeneration(rig, id: "fresh", createdAt: 2))
        try rig.queue.resume()
        await rig.queue.waitUntilIdle()
        XCTAssertEqual(try rig.store.getGeneration(id: left.id)?.status, .completed)
        XCTAssertEqual(try rig.store.getGeneration(id: "fresh")?.status, .completed)
    }

    // MARK: - First and last frame, last frame as first frame

    func testFirstAndLastFrameGoToTheEngineSoundOffWritesASilentClipAndTheLastFrameBecomesTheNextFirstFrame() async throws {
        let rig = try await makeRig()
        let first = try makeFrame(rig, shade: 40), last = try makeFrame(rig, shade: 200)
        XCTAssertNotEqual(first, last)
        try rig.queue.enqueue(try videoGeneration(rig, id: "fl", createdAt: 1, sound: false, first: first, last: last, seed: 9, duration: 3))
        await rig.queue.waitUntilIdle()

        let req = try XCTUnwrap(rig.generateRequests().first)
        XCTAssertEqual(req["firstFrame"] as? String, rig.paths.imageURL(first).path)
        XCTAssertEqual(req["lastFrame"] as? String, rig.paths.imageURL(last).path)
        XCTAssertEqual(req["audio"] as? Bool, false)
        XCTAssertEqual(req["frames"] as? Int, 73)

        let g = try XCTUnwrap(rig.store.getGeneration(id: "fl"))
        XCTAssertEqual(g.status, .completed, g.error ?? "")
        XCTAssertEqual(g.kind, "flf2vid")
        let clip = try XCTUnwrap(g.clips.first)
        XCTAssertFalse(clip.hasAudio)
        XCTAssertEqual(clip.duration ?? 0, 73.0 / 24, accuracy: 1e-9, "3 s on the 8k+1 grid is 73 frames")
        try await assertVideoFile(rig.paths.clipURL(clip.filename), audio: false)

        // "Use last frame as first frame": a full-size PNG of the clip's last frame, stored once under its content hash.
        let lastFrame = try await ContextInputs.frame(of: clip, in: rig.paths)
        XCTAssertTrue(lastFrame.hasPrefix("ref-") && lastFrame.hasSuffix(".png"))
        let track = try await AVURLAsset(url: rig.paths.clipURL(clip.filename)).loadTracks(withMediaType: .video).first
        let natural = try await XCTUnwrap(track).load(.naturalSize)
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(rig.paths.imageURL(lastFrame) as CFURL, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        XCTAssertEqual(img.width, Int(natural.width)); XCTAssertEqual(img.height, Int(natural.height))
        let again = try await ContextInputs.frame(of: clip, in: rig.paths)
        XCTAssertEqual(again, lastFrame)
        // "Frame as reference": a chosen time, clamped into the clip.
        let early = try await ContextInputs.frame(of: clip, at: 0, in: rig.paths)
        let beyond = try await ContextInputs.frame(of: clip, at: 999, in: rig.paths)
        XCTAssertEqual(beyond, lastFrame, "past the end clamps to the last frame")
        XCTAssertNotEqual(early, lastFrame)
        // A poster at 32 px.
        let small = rig.root.appendingPathComponent("small.jpg")
        try await Posters.writeJPEG(from: rig.paths.clipURL(clip.filename), to: small, maxEdge: 32)
        try assertJPEG(small)
        let ssrc = try XCTUnwrap(CGImageSourceCreateWithURL(small as CFURL, nil))
        let simg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(ssrc, 0, nil))
        XCTAssertLessThanOrEqual(max(simg.width, simg.height), 32)

        // The continuation: Reuse settings with that frame as the first frame runs end to end.
        var next = try XCTUnwrap(VideoComposerState.reusing(settingsOf: g))
        next.firstFrame = lastFrame
        next.lastFrame = nil
        next.seed = nil
        try rig.queue.enqueue(try next.makeGeneration(projectID: rig.project.id, id: "continued", createdAt: 2))
        await rig.queue.waitUntilIdle()
        let continued = try XCTUnwrap(rig.store.getGeneration(id: "continued"))
        XCTAssertEqual(continued.status, .completed, continued.error ?? "")
        XCTAssertEqual(continued.kind, "img2vid")
        XCTAssertFalse(continued.clips.first?.hasAudio ?? true, "sound off was reused")
        XCTAssertEqual(try rig.generateRequests().last?["firstFrame"] as? String, rig.paths.imageURL(lastFrame).path)
    }

    // MARK: - Missing poster, lost clip events

    func testAMissingPosterIsMadeFromTheClipAndDoneClipsAreTheSafetyNetForLostClipEvents() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_NO_POSTER_FILES": "1", "FAKE_ENGINE_SKIP_CLIP_EVENTS": "1"])
        try rig.queue.enqueue(try videoGeneration(rig, id: "net", n: 2, createdAt: 1, seed: 7))
        await rig.queue.waitUntilIdle()
        let g = try XCTUnwrap(rig.store.getGeneration(id: "net"))
        XCTAssertEqual(g.status, .completed, g.error ?? "")
        XCTAssertEqual(g.clips.map(\.position), [0, 1], "recorded from done.clips[]")
        for clip in g.clips {
            let poster = try XCTUnwrap(clip.posterFilename, "the poster comes from the clip's first frame")
            try assertJPEG(rig.paths.posterURL(poster))
        }
        XCTAssertEqual(rig.posterFiles.count, 2)
    }

    // MARK: - Not installed, not published, errors

    func testClipJobsFailWithAPlainReasonWhenTheModelIsNotPublishedNotInstalledOrTheFrameIsGone() async throws {
        // Not in the catalogue yet: "not available yet", the engine is never started.
        let unpublished = try await makeRig(publishLTX: false)
        try unpublished.queue.enqueue(try videoGeneration(unpublished, id: "a", createdAt: 1))
        await unpublished.queue.waitUntilIdle()
        let a = try XCTUnwrap(unpublished.store.getGeneration(id: "a"))
        XCTAssertEqual(a.status, .failed)
        XCTAssertTrue(a.error?.contains("not available yet") == true, a.error ?? "")
        XCTAssertEqual(unpublished.host.starts, 0)

        // Listed, not installed.
        let notInstalled = try await makeRig(installLTX: false)
        try notInstalled.queue.enqueue(try videoGeneration(notInstalled, id: "b", createdAt: 1))
        await notInstalled.queue.waitUntilIdle()
        let b = try XCTUnwrap(notInstalled.store.getGeneration(id: "b"))
        XCTAssertEqual(b.status, .failed)
        XCTAssertTrue(b.error?.contains("is not installed") == true && b.error?.hasPrefix("code: weights") == true, b.error ?? "")
        XCTAssertEqual(notInstalled.host.starts, 0)

        // A first frame that is gone from disk.
        let rig = try await makeRig()
        try rig.queue.enqueue(try videoGeneration(rig, id: "c", createdAt: 1, first: "ref-gone.png"))
        await rig.queue.waitUntilIdle()
        let c = try XCTUnwrap(rig.store.getGeneration(id: "c"))
        XCTAssertEqual(c.status, .failed)
        XCTAssertEqual(c.error, "First frame not found on disk: ref-gone.png")

        // An unknown video model id.
        var odd = try videoGeneration(rig, id: "d", createdAt: 2)
        odd.modelID = "wan-2.2"
        try rig.queue.enqueue(odd)
        await rig.queue.waitUntilIdle()
        XCTAssertEqual(try rig.store.getGeneration(id: "d")?.status, .failed)
        XCTAssertTrue(try XCTUnwrap(rig.store.getGeneration(id: "d")?.error).contains("Unknown video model"))
    }

    func testEngineErrorOnAClipJobIsReportedWithItsCode() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_MODE": "fail", "FAKE_ENGINE_ERROR_CODE": "weights", "FAKE_ENGINE_ERROR_MESSAGE": "missing transformer/model-00001.safetensors"])
        try rig.queue.enqueue(try videoGeneration(rig, id: "bad", createdAt: 1))
        await rig.queue.waitUntilIdle()
        let g = try XCTUnwrap(rig.store.getGeneration(id: "bad"))
        XCTAssertEqual(g.status, .failed)
        XCTAssertEqual(g.error, "code: weights — missing transformer/model-00001.safetensors")
        XCTAssertTrue(g.clips.isEmpty)
        XCTAssertTrue(rig.clipFiles.isEmpty)
    }

    // MARK: - Host: video request, residency

    func testHostSendsAVideoRequestTracksTheResidentModelAndTheFakeValidatesLikePROTOCOL() async throws {
        let rig = try await makeRig(started: false)
        let host = rig.host
        let lock = NSLock()
        var events: [EngineEvent] = []
        let sink: @Sendable (EngineEvent) -> Void = { e in lock.withLock { events.append(e) } }
        func request(frames: Int = 121, first: String? = nil, last: String? = nil, extra: ((inout EngineVideoRequest) -> Void)? = nil) -> EngineVideoRequest {
            let out = rig.paths.clipURL("\(UUID().uuidString.lowercased()).mp4").path
            var r = EngineVideoRequest(
                id: "h-\(UUID().uuidString.prefix(6))", weights: TestWeights.sample(VideoCatalogue.ltx25StoreModelID), prompt: "A fox",
                width: 256, height: 128, frames: frames, fps: 24, audio: true, firstFrame: first, lastFrame: last,
                clips: [EngineClipTarget(seed: 5, out: out, poster: out.replacingOccurrences(of: ".mp4", with: ".jpg").replacingOccurrences(of: "/clips/", with: "/posters/"))],
                preview: false
            )
            extra?(&r)
            return r
        }
        XCTAssertNil(host.residentModel)

        let ok = try await host.generate(request(), onEvent: sink)
        guard case .done(let w, let h, _, _) = ok else { return XCTFail("expected done, got \(ok)") }
        XCTAssertEqual(w, 256); XCTAssertEqual(h, 128)
        XCTAssertEqual(host.residentModel, "ltx25-q8")
        XCTAssertEqual(host.loadedFamily, "ltx25")
        let seen = lock.withLock { events }
        XCTAssertTrue(seen.contains(.resident(model: "ltx25-q8", activeGB: 44.0, reason: "load")))
        XCTAssertTrue(seen.contains { if case .clip(_, 0, 5, _, _, _, 121, true, _) = $0 { return true } else { return false } })
        XCTAssertTrue(seen.contains { if case .videoDone(_, 256, 128, 121, 24, _, _, let clips) = $0 { return clips.count == 1 } else { return false } })
        XCTAssertTrue(seen.contains { if case .clipStage(_, 0, .encode) = $0 { return true } else { return false } })

        // The same family again loads nothing.
        lock.withLock { events.removeAll() }
        _ = try await host.generate(request(), onEvent: sink)
        XCTAssertFalse(lock.withLock { events }.contains { if case .loading = $0 { return true } else { return false } })

        // An image family replaces the resident video model, announced as a change.
        lock.withLock { events.removeAll() }
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let imageRequest = try Catalogue.buildGenerateRequest(
            model: krea,
            parameters: GenerationParameters(requestID: "img", prompt: "x", width: 256, height: 256, steps: 2, sampler: "er_sde"),
            weights: TestWeights.sample(), images: [EngineGenerateImageTarget(seed: 1, out: rig.paths.imageURL("i.png").path)]
        )
        try rig.paths.ensureDirectories()
        _ = try await host.generate(imageRequest, onEvent: sink)
        XCTAssertEqual(host.residentModel, "krea2-q8")
        XCTAssertTrue(lock.withLock { events }.contains(.resident(model: "krea2-q8", activeGB: 1.0, reason: "model_change")))

        try await host.unload()
        XCTAssertNil(host.residentModel)
        XCTAssertNil(host.loadedFamily)

        // The fake engine refuses what PROTOCOL refuses (the builder would have stopped these before).
        for (label, bad) in [
            ("lastFrame without firstFrame", request(last: "/abs/none.png")),
            ("frames off the grid", request(frames: 120)),
            ("missing image", request(first: rig.paths.imageURL("not-there.png").path)),
            ("duplicate out", request { r in r.clips.append(r.clips[0]) }),
            ("too many clips", request { r in r.clips = (0..<9).map { EngineClipTarget(seed: UInt64($0), out: "/tmp/qis-bad-\($0).mp4") } }),
            ("bad size", request { r in r.width = 250 }),
        ] as [(String, EngineVideoRequest)] {
            let outcome = try await host.generate(bad)
            guard case .error(let code, _, _) = outcome else { XCTFail("\(label): expected error, got \(outcome)"); continue }
            XCTAssertEqual(code, .invalid, label)
        }
        await host.stopAndWait()
    }
}
