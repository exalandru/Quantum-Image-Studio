import CoreGraphics
import Foundation
import ImageIO
import QuantumStore
import SQLite3
import XCTest
@testable import QISCore

/// Video in the core, without an engine: the store (migration, clips, library query), the LTX spec and request builder, event
/// decoding, the composer state ("Turn to video", Reuse settings) and the requirement of the LTX store model.
final class VideoStoreTests: XCTestCase {
    private func makePaths() throws -> (URL, Paths) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-video-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return (root, Paths(root: root))
    }

    private func exec(_ db: OpaquePointer?, _ sql: String, file: StaticString = #filePath, line: UInt = #line) {
        var err: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(db, sql, nil, nil, &err)
        XCTAssertEqual(rc, SQLITE_OK, err.map { String(cString: $0) } ?? "", file: file, line: line)
    }

    // MARK: - Migration

    func testMigrationFromVersion3KeepsEveryRowAsAnImageAndAddsClips() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        // A library as the app wrote it before video: migrations 1...3 only.
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(paths.databaseURL.path, &db), SQLITE_OK)
        for m in Store.migrations.prefix(3) { exec(db, m.sql) }
        exec(db, "PRAGMA user_version = 3;")
        exec(db, "INSERT INTO projects (id, title, created_at, updated_at) VALUES ('p1', 'Old', 1, 2);")
        exec(db, """
        INSERT INTO generations (id, project_id, group_id, prompt, model_id, kind, n, width, height, steps, params, seeds, status, created_at)
        VALUES ('g1', 'p1', 'g1', 'a lighthouse', 'krea-2-turbo', 'txt2img', 1, 1024, 1024, 8, '{}', '[5]', 'completed', 3);
        """)
        exec(db, "INSERT INTO images (generation_id, position, filename, seed, width, height) VALUES ('g1', 0, 'a.png', 5, 1024, 1024);")
        sqlite3_close(db)

        let store = try Store(paths: paths)
        XCTAssertEqual(Store.latestSchemaVersion, 4)
        XCTAssertEqual(try store.schemaVersion(), 4)

        let gen = try XCTUnwrap(store.getGeneration(id: "g1"))
        XCTAssertEqual(gen.medium, .image, "existing rows default to image")
        XCTAssertEqual(gen.prompt, "a lighthouse")
        XCTAssertEqual(gen.images.map(\.filename), ["a.png"])
        XCTAssertTrue(gen.clips.isEmpty)
        XCTAssertNil(gen.params.frames)
        let summary = try XCTUnwrap(store.listProjects().first)
        XCTAssertEqual(summary.imageCount, 1)
        XCTAssertEqual(summary.clipCount, 0)

        // The new table works on the migrated file.
        let video = try store.appendGeneration(
            projectID: "p1", prompt: "a fox", modelID: "ltx-2.5-distilled", kind: "txt2vid", n: 1, width: 768, height: 512, steps: 11,
            params: GenerationParams(frames: 121, fps: 24, audio: true), seeds: [9], medium: .video
        )
        XCTAssertEqual(video.medium, .video)
        try store.addClip(generationID: video.id, position: 0, filename: "c.mp4", posterFilename: "c.jpg", seed: 9, width: 768, height: 512,
                          frames: 121, fps: 24, duration: 121.0 / 24, hasAudio: true)
        let after = try XCTUnwrap(store.getGeneration(id: video.id))
        XCTAssertEqual(after.clips.count, 1)
        XCTAssertEqual(after.clips[0].duration ?? 0, 121.0 / 24, accuracy: 1e-9)
        XCTAssertEqual(after.params.frames, 121)
        XCTAssertEqual(try store.listProjects().first?.clipCount, 1)
    }

    // MARK: - Deleting

    func testDeletingAClipGenerationOrProjectRemovesItsFilesAndKeepsFramesStillInUse() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "P")
        func addVideo(_ frame: String, createdAt: Double) throws -> (Generation, String, String) {
            let g = try store.appendGeneration(
                projectID: project.id, prompt: "p", modelID: "ltx-2.5-distilled", kind: "img2vid", n: 1, width: 768, height: 512, steps: 11,
                params: GenerationParams(frames: 121, fps: 24, audio: true, firstFrame: frame), seeds: [1], contextImage: frame,
                medium: .video, createdAt: createdAt
            )
            let name = UUID().uuidString.lowercased()
            try Data("mp4".utf8).write(to: paths.clipURL("\(name).mp4"))
            try Data("jpg".utf8).write(to: paths.posterURL("\(name).jpg"))
            try store.addClip(generationID: g.id, position: 0, filename: "\(name).mp4", posterFilename: "\(name).jpg", seed: 1)
            return (g, "\(name).mp4", "\(name).jpg")
        }
        try paths.ensureDirectories()
        let shared = try ContextInputs.store(png: Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1]), in: paths)
        let (g1, mp1, jp1) = try addVideo(shared, createdAt: 1)
        let (g2, mp2, jp2) = try addVideo(shared, createdAt: 2)

        XCTAssertTrue(try store.deleteGeneration(id: g1.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.clipURL(mp1).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.posterURL(jp1).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL(shared).path), "the other clip still starts from it")

        try store.transitionGeneration(id: g2.id, to: .running)
        try store.transitionGeneration(id: g2.id, to: .completed)
        XCTAssertTrue(try store.deleteClip(generationID: g2.id, position: 0))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.clipURL(mp2).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.posterURL(jp2).path))
        XCTAssertNil(try store.getGeneration(id: g2.id), "an emptied video generation goes with its last clip")
        XCTAssertFalse(try store.deleteClip(generationID: g2.id, position: 0))

        let (_, mp3, jp3) = try addVideo(shared, createdAt: 3)
        XCTAssertTrue(try store.deleteProject(id: project.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.clipURL(mp3).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.posterURL(jp3).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.imageURL(shared).path), "nothing refers to the frame any more")
    }

    // MARK: - Library query

    func testLibraryItemsMixImagesAndClipsNewestFirstAcrossProjects() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let p1 = try store.createProject(title: "One")
        let p2 = try store.createProject(title: "Two")

        let img1 = try store.appendGeneration(projectID: p1.id, prompt: "red barn", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8,
                                              seeds: [1], createdAt: 10)
        try store.addImage(generationID: img1.id, position: 0, filename: "barn.png", seed: 1, width: 1024, height: 1024)
        let vid = try store.appendGeneration(projectID: p1.id, prompt: "barn in snow", modelID: "ltx-2.5-distilled", kind: "txt2vid", n: 2,
                                             width: 768, height: 512, steps: 11, seeds: [2, 3], medium: .video, createdAt: 20)
        try store.addClip(generationID: vid.id, position: 0, filename: "v0.mp4", posterFilename: "v0.jpg", seed: 2, width: 768, height: 512,
                          frames: 121, fps: 24, duration: 121.0 / 24, hasAudio: true)
        try store.addClip(generationID: vid.id, position: 1, filename: "v1.mp4", posterFilename: nil, seed: 3, width: 768, height: 512,
                          frames: 73, fps: 24, duration: 3, hasAudio: false)
        let img2 = try store.appendGeneration(projectID: p2.id, prompt: "blue boat", modelID: "krea-2-turbo", width: 512, height: 768, steps: 8,
                                              seeds: [4], createdAt: 30)
        try store.addImage(generationID: img2.id, position: 0, filename: "boat.png", seed: 4, width: 512, height: 768)

        let all = try store.libraryItems()
        XCTAssertEqual(all.map(\.filename), ["boat.png", "v1.mp4", "v0.mp4", "barn.png"], "newest first; later positions of a batch first")
        XCTAssertEqual(all.map(\.kind), [.image, .clip, .clip, .image])
        let clip0 = try XCTUnwrap(all.first { $0.filename == "v0.mp4" })
        XCTAssertEqual(clip0.duration ?? 0, 121.0 / 24, accuracy: 1e-9)
        XCTAssertTrue(clip0.hasAudio)
        XCTAssertEqual(clip0.previewURL, paths.posterURL("v0.jpg"))
        XCTAssertEqual(clip0.fileURL, paths.clipURL("v0.mp4"))
        XCTAssertNil(try XCTUnwrap(all.first { $0.filename == "v1.mp4" }).previewURL, "no poster recorded")
        let boat = try XCTUnwrap(all.first { $0.filename == "boat.png" })
        XCTAssertEqual(boat.previewURL, paths.thumbnailURL("boat.png"))
        XCTAssertEqual(boat.width, 512)
        XCTAssertEqual(boat.projectID, p2.id)
        XCTAssertEqual(Set(all.map(\.id)).count, 4, "ids are unique")

        XCTAssertEqual(try store.libraryItems(projectID: p1.id).map(\.filename), ["v1.mp4", "v0.mp4", "barn.png"])
        XCTAssertEqual(try store.libraryItems(kinds: [.clip]).map(\.filename), ["v1.mp4", "v0.mp4"])
        XCTAssertEqual(try store.libraryItems(kinds: [.image]).map(\.filename), ["boat.png", "barn.png"])
        XCTAssertEqual(try store.libraryItems(search: "BARN").map(\.filename), ["v1.mp4", "v0.mp4", "barn.png"])
        XCTAssertEqual(try store.libraryItems(projectID: p2.id, search: "barn"), [])
        XCTAssertEqual(try store.libraryItems(kinds: []), [])
    }

    // MARK: - LTX spec and request

    func testLTXSpecCanvasFramesAndEstimate() throws {
        let spec = VideoCatalogue.ltx25Spec
        XCTAssertEqual(spec.frames(seconds: 5), 121)
        XCTAssertEqual(spec.frames(seconds: 3), 73)
        XCTAssertEqual(spec.frames(seconds: 10), 241)
        XCTAssertTrue(spec.grid.isValid(121))
        XCTAssertFalse(spec.grid.isValid(120))
        XCTAssertEqual(spec.grid.snap(120), 121)
        XCTAssertEqual(spec.stepsNote, "Fixed: 8 + 3 steps")
        XCTAssertEqual(spec.totalSteps, 11)

        let p768 = spec.sizes[0], p512 = spec.sizes[1], p256 = spec.sizes[2]
        XCTAssertTrue(spec.canvas(aspect: .wide, size: p768) == (1344, 768))
        XCTAssertTrue(spec.canvas(aspect: .tall, size: p768) == (768, 1344))
        XCTAssertTrue(spec.canvas(aspect: .square, size: p512) == (512, 512))
        XCTAssertTrue(spec.canvas(aspect: .wide, size: p512) == (896, 512))
        XCTAssertTrue(spec.canvas(aspect: .ultrawide, size: p256) == (576, 256))
        for aspect in VideoAspect.allCases {
            for size in spec.sizes {
                let c = spec.canvas(aspect: aspect, size: size)
                XCTAssertEqual(c.width % 64, 0); XCTAssertEqual(c.height % 64, 0)
            }
        }

        // Exact at the measured 768x512x121 point: 2.4 + 24.6 + 0.3 + 36.8 + 0.8 + 7.2 s.
        let e = try XCTUnwrap(LTXEstimate.seconds(width: 768, height: 512, frames: 121, audio: true))
        XCTAssertEqual(e, 72.1, accuracy: 0.05)
        XCTAssertEqual(try XCTUnwrap(LTXEstimate.seconds(width: 768, height: 512, frames: 121, audio: false)), 71.3, accuracy: 0.05)
        XCTAssertNil(LTXEstimate.seconds(width: 32, height: 32, frames: 121))
        XCTAssertGreaterThan(try XCTUnwrap(LTXEstimate.seconds(width: 1344, height: 768, frames: 121)), e)

        XCTAssertEqual(VideoAspect.nearest(width: 1024, height: 1024), .square)
        XCTAssertEqual(VideoAspect.nearest(width: 1536, height: 864), .wide)
        XCTAssertEqual(VideoAspect.nearest(width: 600, height: 1000), .tall)
        XCTAssertEqual(VideoAspect.nearest(width: 2560, height: 1080), .ultrawide)
    }

    private func jsonObject(_ r: EngineVideoRequest) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: r.toJSONData()) as? [String: Any])
    }

    func testJobJSONForLTX25TextFirstFrameFirstAndLastSoundAndSeeds() throws {
        let w = TestWeights.sample(VideoCatalogue.ltx25StoreModelID)
        let clips = (0..<3).map { EngineClipTarget(seed: UInt64(100 + $0), out: "/data/clips/c\($0).mp4", poster: "/data/posters/c\($0).jpg") }

        // Text to video, sound on, 3 clips = 3 consecutive seeds, one request.
        let t2v = try VideoCatalogue.buildRequest(id: "v1", prompt: "A red fox", width: 768, height: 512, frames: 121, fps: 24, audio: true,
                                                  firstFrame: nil, lastFrame: nil, clips: clips, weights: w)
        let o = try jsonObject(t2v)
        XCTAssertEqual(o["cmd"] as? String, "generate")
        XCTAssertEqual(o["family"] as? String, "ltx25")
        XCTAssertEqual(o["id"] as? String, "v1")
        XCTAssertEqual(o["prompt"] as? String, "A red fox")
        XCTAssertEqual(o["width"] as? Int, 768); XCTAssertEqual(o["height"] as? Int, 512)
        XCTAssertEqual(o["frames"] as? Int, 121); XCTAssertEqual(o["fps"] as? Int, 24)
        XCTAssertEqual(o["audio"] as? Bool, true)
        XCTAssertEqual(o["preview"] as? Bool, true)
        XCTAssertNil(o["firstFrame"]); XCTAssertNil(o["lastFrame"])
        for refused in ["images", "steps", "guidance", "negativePrompt", "references", "init", "loras", "sampler", "preset", "variant", "minArea"] {
            XCTAssertNil(o[refused], "PROTOCOL refuses \(refused) for ltx25")
        }
        let wireClips = try XCTUnwrap(o["clips"] as? [[String: Any]])
        XCTAssertEqual(wireClips.map { ($0["seed"] as? NSNumber)?.uint64Value }, [100, 101, 102])
        XCTAssertEqual(wireClips.map { $0["out"] as? String }, ["/data/clips/c0.mp4", "/data/clips/c1.mp4", "/data/clips/c2.mp4"])
        XCTAssertEqual(wireClips[0]["poster"] as? String, "/data/posters/c0.jpg")
        let models = try XCTUnwrap((o["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        XCTAssertEqual(models.first?["modelId"] as? String, "ltx-2.5-distilled")

        // First frame; sound off is an explicit false (the engine's default is true).
        let i2v = try VideoCatalogue.buildRequest(id: "v2", prompt: "x", width: 768, height: 512, frames: 73, fps: 24, audio: false,
                                                  firstFrame: "/abs/first.png", lastFrame: nil, clips: [clips[0]], weights: w, preview: nil)
        let o2 = try jsonObject(i2v)
        XCTAssertEqual(o2["firstFrame"] as? String, "/abs/first.png")
        XCTAssertNil(o2["lastFrame"])
        XCTAssertEqual(o2["audio"] as? Bool, false)
        XCTAssertNil(o2["preview"])
        XCTAssertEqual((o2["clips"] as? [[String: Any]])?.count, 1)

        // First and last frame; a clip without a poster omits the key.
        let fl = try VideoCatalogue.buildRequest(id: "v3", prompt: "x", width: 512, height: 512, frames: 49, fps: 24, audio: true,
                                                 firstFrame: "/abs/a.png", lastFrame: "/abs/b.png",
                                                 clips: [EngineClipTarget(seed: 1, out: "/o/1.mp4")], weights: w)
        let o3 = try jsonObject(fl)
        XCTAssertEqual(o3["firstFrame"] as? String, "/abs/a.png")
        XCTAssertEqual(o3["lastFrame"] as? String, "/abs/b.png")
        XCTAssertNil((o3["clips"] as? [[String: Any]])?.first?["poster"])
    }

    func testRequestBuilderRefusesWhatPROTOCOLRefuses() {
        let w = TestWeights.sample(VideoCatalogue.ltx25StoreModelID)
        let ok = [EngineClipTarget(seed: 1, out: "/o/1.mp4", poster: "/o/1.jpg")]
        func build(
            prompt: String = "x", width: Int = 768, height: Int = 512, frames: Int = 121, fps: Int = 24, first: String? = nil,
            last: String? = nil, clips: [EngineClipTarget]? = nil
        ) throws -> EngineVideoRequest {
            try VideoCatalogue.buildRequest(id: "v", prompt: prompt, width: width, height: height, frames: frames, fps: fps, audio: true,
                                            firstFrame: first, lastFrame: last, clips: clips ?? ok, weights: w)
        }
        XCTAssertThrowsError(try build(prompt: "  "))
        XCTAssertThrowsError(try build(width: 770))
        XCTAssertThrowsError(try build(height: 0))
        XCTAssertThrowsError(try build(frames: 120))
        XCTAssertThrowsError(try build(frames: 1))
        XCTAssertThrowsError(try build(fps: 0))
        XCTAssertThrowsError(try build(fps: 121))
        XCTAssertThrowsError(try build(last: "/abs/b.png"), "lastFrame without firstFrame")
        XCTAssertThrowsError(try build(first: "relative.png"))
        XCTAssertThrowsError(try build(clips: []))
        XCTAssertThrowsError(try build(clips: (0..<9).map { EngineClipTarget(seed: UInt64($0), out: "/o/\($0).mp4") }), "more than 8 clips")
        XCTAssertNoThrow(try build(clips: (0..<8).map { EngineClipTarget(seed: UInt64($0), out: "/o/\($0).mp4") }))
        XCTAssertThrowsError(try build(clips: [EngineClipTarget(seed: 1, out: "/o/1.png")]), "out must be .mp4")
        XCTAssertThrowsError(try build(clips: [EngineClipTarget(seed: 1, out: "o/1.mp4")]), "out must be absolute")
        XCTAssertThrowsError(try build(clips: [EngineClipTarget(seed: 1, out: "/o/1.mp4", poster: "/o/1.png")]), "poster must be .jpg")
        XCTAssertThrowsError(try build(clips: [EngineClipTarget(seed: 1, out: "/o/1.mp4"), EngineClipTarget(seed: 2, out: "/o/1.mp4")]), "duplicate out")
    }

    // MARK: - Events

    func testVideoEventsDecode() throws {
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"stage","id":"v1","clip":2,"stage":"refine"}"#), .clipStage(id: "v1", clip: 2, stage: .refine))
        for (raw, stage) in [("upscale", EngineStage.upscale), ("audio", .audio), ("write", .write), ("encode", .encode), ("decode", .decode)] {
            XCTAssertEqual(EngineEventParser.parse(#"{"event":"stage","id":"v1","clip":0,"stage":"\#(raw)"}"#), .clipStage(id: "v1", clip: 0, stage: stage))
        }
        // Image families keep their events.
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"stage","id":"g1","stage":"denoise"}"#), .stage(id: "g1", stage: .denoise))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"step","id":"v1","clip":1,"stage":"refine","step":2,"steps":3,"seconds":4.5}"#),
                       .clipStep(id: "v1", clip: 1, stage: .refine, step: 2, steps: 3, seconds: 4.5))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"preview","id":"v1","clip":1,"step":9,"steps":11,"path":"/tmp/p.jpg"}"#),
                       .clipPreview(id: "v1", clip: 1, step: 9, steps: 11, path: "/tmp/p.jpg"))
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"clip","id":"v1","clip":0,"seed":42,"out":"/a/42.mp4","poster":"/a/42.jpg","seconds":70.5,"frames":121,"hasAudio":true}"#),
            .clip(id: "v1", clip: 0, seed: 42, out: "/a/42.mp4", poster: "/a/42.jpg", seconds: 70.5, frames: 121, hasAudio: true))
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"clip","id":"v1","clip":1,"seed":43,"out":"/a/43.mp4","seconds":1,"frames":73,"hasAudio":false}"#),
            .clip(id: "v1", clip: 1, seed: 43, out: "/a/43.mp4", poster: nil, seconds: 1, frames: 73, hasAudio: false))
        let done = #"{"event":"done","id":"v1","seconds":150.2,"peakMemoryGB":61.5,"width":768,"height":512,"frames":121,"fps":24,"# +
            #""clips":[{"clip":0,"seed":42,"out":"/a/42.mp4","poster":"/a/42.jpg","frames":121,"hasAudio":true},{"clip":1,"seed":43,"out":"/a/43.mp4","frames":121,"hasAudio":true}]}"#
        XCTAssertEqual(EngineEventParser.parse(done), .videoDone(
            id: "v1", width: 768, height: 512, frames: 121, fps: 24, seconds: 150.2, peakMemoryGB: 61.5,
            clips: [EngineClipResult(clip: 0, seed: 42, out: "/a/42.mp4", poster: "/a/42.jpg", frames: 121, hasAudio: true),
                    EngineClipResult(clip: 1, seed: 43, out: "/a/43.mp4", poster: nil, frames: 121, hasAudio: true)]))
        // An image `done` is still an image `done`.
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"done","id":"g1","width":512,"height":512,"seconds":5.5,"peakMemoryGB":32.4}"#),
                       .done(id: "g1", width: 512, height: 512, seconds: 5.5, peakMemoryGB: 32.4))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"resident","model":"ltx25-q8","activeGB":44.2,"reason":"model_change"}"#),
                       .resident(model: "ltx25-q8", activeGB: 44.2, reason: "model_change"))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"resident","model":null,"activeGB":0,"reason":"memory_pressure"}"#),
                       .resident(model: nil, activeGB: 0, reason: "memory_pressure"))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"loading","id":"v1","component":"audio_vae"}"#), .loading(id: "v1", component: .audioVAE))
        XCTAssertEqual(EngineEventParser.parse(#"{"event":"loading","id":"v1","component":"upscaler"}"#), .loading(id: "v1", component: .upscaler))
        XCTAssertNil(EngineEventParser.parse(#"{"event":"clip","id":"v1","seed":42}"#), "a clip event needs its index, file and frames")
    }

    // MARK: - Composer state

    func testTurnToVideoTakesTheImageAsFirstFrameAndItsPrompt() throws {
        let image = StoredImage(generationID: "g1", position: 0, filename: "lighthouse.png", seed: 5, width: 1536, height: 864)
        let gen = Generation(id: "g1", projectID: "p", groupID: "g1", prompt: "A lighthouse at dusk", rewrittenPrompt: "Enhanced: ...",
                             modelID: "krea-2-turbo", kind: "txt2img", n: 1, width: 1536, height: 864, steps: 8, seeds: [5], createdAt: 1,
                             images: [image])
        let state = VideoComposerState.turnToVideo(from: gen, image: image)
        XCTAssertEqual(state.modelID, VideoCatalogue.defaultModelID)
        XCTAssertEqual(state.prompt, "A lighthouse at dusk", "the typed prompt, not the rewritten one")
        XCTAssertEqual(state.firstFrame, "lighthouse.png")
        XCTAssertNil(state.lastFrame)
        XCTAssertEqual(state.aspect, .wide)
        XCTAssertEqual(state.inputMode, .image)
        XCTAssertEqual(state.durationSeconds, 5)
        XCTAssertTrue(state.sound)
        XCTAssertEqual(state.frames, 121)
        XCTAssertTrue(state.problems.isEmpty)
        XCTAssertEqual(state.seconds, 121.0 / 24, accuracy: 1e-9)
        XCTAssertEqual(state.summary, "16:9 · 1344×768 · 5 s · sound")
        XCTAssertEqual(try XCTUnwrap(state.estimateSeconds), try XCTUnwrap(LTXEstimate.seconds(width: 1344, height: 768, frames: 121, audio: true)), accuracy: 1e-9)
        var silent = state; silent.sound = false
        XCTAssertEqual(silent.summary, "16:9 · 1344×768 · 5 s · no sound")
        XCTAssertLessThan(try XCTUnwrap(silent.estimateSeconds), try XCTUnwrap(state.estimateSeconds))

        let square = VideoComposerState.turnToVideo(from: gen, image: StoredImage(generationID: "g1", position: 1, filename: "sq.png", seed: 6, width: 1024, height: 1024))
        XCTAssertEqual(square.aspect, .square)
        XCTAssertTrue(square.canvas == (768, 768))

        let queued = try state.makeGeneration(projectID: "p", id: "v1", createdAt: 5)
        XCTAssertEqual(queued.medium, .video)
        XCTAssertEqual(queued.kind, "img2vid")
        XCTAssertEqual(queued.modelID, "ltx-2.5-distilled")
        XCTAssertEqual(queued.contextImage, "lighthouse.png")
        XCTAssertEqual(queued.params.firstFrame, "lighthouse.png")
        XCTAssertEqual(queued.params.frames, 121); XCTAssertEqual(queued.params.fps, 24); XCTAssertEqual(queued.params.audio, true)
        XCTAssertEqual(queued.params.aspect, "16:9")
        XCTAssertEqual(queued.width, 1344); XCTAssertEqual(queued.height, 768); XCTAssertEqual(queued.steps, 11)
        XCTAssertTrue(queued.referenceImageFilenames.isEmpty, "a first frame is not an image-edit reference")
        XCTAssertFalse(queued.isRefinement)

        var empty = state; empty.prompt = " "
        XCTAssertEqual(empty.problems.map(\.code), [.missingPrompt])
        XCTAssertThrowsError(try empty.makeGeneration(projectID: "p"))
        var lastOnly = state; lastOnly.firstFrame = nil; lastOnly.lastFrame = "x.png"
        XCTAssertEqual(lastOnly.problems.map(\.code), [.lastWithoutFirst])
        var tooMany = state; tooMany.clipCount = 9
        XCTAssertEqual(tooMany.problems.map(\.code), [.badClipCount])
    }

    func testReuseSettingsAndPromptOfAClip() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "P")
        let original = VideoComposerState(
            prompt: "Waves, slow", aspect: .tall, sizeIndex: 1, durationSeconds: 3, sound: false, clipCount: 2,
            firstFrame: "first.png", lastFrame: "last.png", seed: 777
        )
        XCTAssertEqual(original.kind, "flf2vid")
        let made = try original.makeGeneration(projectID: project.id, id: "gv")
        XCTAssertEqual(made.seeds, [777, 778])
        let stored = try store.appendGeneration(
            id: made.id, projectID: made.projectID, prompt: made.prompt, modelID: made.modelID, kind: made.kind, n: made.n,
            width: made.width, height: made.height, steps: made.steps, params: made.params, seeds: made.seeds,
            contextImage: made.contextImage, medium: .video
        )
        XCTAssertEqual(stored.params.lastFrame, "last.png")
        XCTAssertEqual(stored.params.frames, 73)

        let reused = try XCTUnwrap(VideoComposerState.reusing(settingsOf: stored))
        XCTAssertEqual(reused, original)
        XCTAssertEqual(reused.canvas.width, 512); XCTAssertEqual(reused.canvas.height, 896)

        var other = VideoComposerState(prompt: "something else")
        other.reusePrompt(of: stored)
        XCTAssertEqual(other.prompt, "Waves, slow")
        XCTAssertEqual(other.aspect, .wide, "Reuse prompt changes the prompt only")

        let image = try store.appendGeneration(projectID: project.id, prompt: "i", modelID: "krea-2-turbo", width: 512, height: 512, steps: 8, seeds: [1])
        XCTAssertNil(VideoComposerState.reusing(settingsOf: image))
    }

    // MARK: - Footprints and requirement

    func testLTXRequirementAndPrecisionRecommendation() throws {
        let req = try XCTUnwrap(ModelSource.bundledRequirements().models.first { $0.modelId == "ltx-2.5-distilled" })
        XCTAssertTrue(req.optional)
        XCTAssertEqual(req.defaultVariant.rawValue, "q8")
        XCTAssertEqual(req.section, "Video models")
        XCTAssertEqual(req.role, "Text, first and last frame · with sound")
        XCTAssertEqual(req.minRelease, 2, "release 2 ships the DiffVAE decoder the composer's Quality choice needs")

        // 8-bit needs 59.1 GB + 8 GB headroom; 6-bit 53.5 + 8.
        func bits(_ gb: Double) -> Int? {
            PrecisionRecommendation.recommendedBits(storeModel: "ltx-2.5-distilled", offered: [8, 6], physicalMemoryGB: gb)
        }
        XCTAssertEqual(bits(96), 8)
        XCTAssertEqual(bits(128), 8)
        XCTAssertEqual(bits(64), 6)
        XCTAssertNil(bits(48))
        XCTAssertEqual(FootprintTable.shared.footprint(modelID: "ltx-2.5-distilled", bits: 8)?.convertedBytes, 44_200_000_000)
        XCTAssertEqual(FootprintTable.shared.footprint(modelID: "ltx-2.5-distilled", bits: 6)?.peakMemoryGB, 53.5)

        let need = try XCTUnwrap(ModelNeed.generation(VideoCatalogue.defaultModel, variant: nil))
        XCTAssertEqual(need.modelIds, ["ltx-2.5-distilled"])
        XCTAssertEqual(need.title, "LTX-2.5")
        // The image picker never lists the video model; history and the queue still resolve it.
        XCTAssertNil(Catalogue.models.first { $0.family == .ltx25 })
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "ltx-2.5-distilled").family, .ltx25)
    }

    @MainActor
    func testRequirementWithTheLTXEntryAbsentFromTheCatalogueIsNotAvailableNotACrash() async throws {
        // Today's published catalogue has no LTX model: the requirement is listed, the model is "not available yet".
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let need = try XCTUnwrap(ModelNeed.generation(VideoCatalogue.defaultModel, variant: nil))
        XCTAssertEqual(env.source.row(for: need)?.inCatalogue, false, "the Models sheet lists the requirement, flagged as not in the catalogue")
        XCTAssertEqual(env.source.availability(of: need), .notPublished)
        XCTAssertFalse(env.source.isInstalled(need))
        XCTAssertNil(env.source.installedVariant(for: need))
        do {
            _ = try await env.source.acquire(need)
            XCTFail("acquire must refuse a model the catalogue does not list")
        } catch {
            XCTAssertEqual(error as? ModelSourceError, .notInstalled("LTX-2.5"), "like H3-Image in this fixture: the row exists, nothing to take")
        }
        // The image models around it are untouched.
        XCTAssertNotNil(env.source.row(for: ModelNeed(modelIds: ["krea-2-turbo"], title: "Krea")))

        // Once published: listed, not installed, then installed.
        let published = try await TestStoreEnv.make(includeLTX: true); defer { published.cleanUp() }
        XCTAssertEqual(published.source.availability(of: need), .notInstalled)
        try await published.install("ltx-2.5-distilled")
        XCTAssertEqual(published.source.availability(of: need), .installed(.q8))
        let lease = try await published.source.acquire(need)
        let weights = try lease.engineWeights()
        XCTAssertEqual(weights.models.map(\.modelId), ["ltx-2.5-distilled"])
        XCTAssertEqual(weights.models[0].variant, "q8")
        XCTAssertTrue(weights.models[0].files.keys.contains("video_vae/ltx-2.5-video-vae-conv-bf16.safetensors"))
        XCTAssertTrue(weights.models[0].files.values.allSatisfy { $0.hasPrefix("/") })
        await lease.release()
    }

    // MARK: - Context inputs

    func testContextInputsAreContentAddressedAndImportAnyImage() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        let png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 7, 7, 7])
        let a = try ContextInputs.store(png: png, in: paths)
        let b = try ContextInputs.store(png: png, in: paths)
        XCTAssertEqual(a, b, "the same bytes land under the same name")
        XCTAssertTrue(a.hasPrefix("ref-") && a.hasSuffix(".png"))
        XCTAssertEqual(try Data(contentsOf: paths.imageURL(a)), png)
        XCTAssertNotEqual(try ContextInputs.store(png: png + Data([1]), in: paths), a)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: paths.imagesDir.path).count, 2)

        // A JPEG is re-encoded as PNG; garbage is refused.
        let jpg = root.appendingPathComponent("x.jpg")
        var px = [UInt8](repeating: 200, count: 8 * 8 * 4)
        let ctx = try XCTUnwrap(CGContext(data: &px, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 32, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(jpg as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        let imported = try ContextInputs.importImage(at: jpg, in: paths)
        XCTAssertEqual(try Data(contentsOf: paths.imageURL(imported)).prefix(4), Data([0x89, 0x50, 0x4E, 0x47]))
        let junk = root.appendingPathComponent("junk.txt")
        try Data("not an image".utf8).write(to: junk)
        XCTAssertThrowsError(try ContextInputs.importImage(at: junk, in: paths))
    }

    func testPathsHaveClipAndPosterDirectories() throws {
        let (root, paths) = try makePaths(); defer { try? FileManager.default.removeItem(at: root) }
        try paths.ensureDirectories()
        var isDir: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("clips").path, isDirectory: &isDir) && isDir.boolValue)
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("posters").path, isDirectory: &isDir) && isDir.boolValue)
        XCTAssertEqual(paths.clipURL("a.mp4").path, root.appendingPathComponent("clips/a.mp4").path)
        XCTAssertEqual(paths.posterURL("a.jpg").path, root.appendingPathComponent("posters/a.jpg").path)
    }
}
