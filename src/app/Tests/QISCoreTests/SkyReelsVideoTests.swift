import AVFoundation
import CoreGraphics
import ImageIO
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

/// SkyReels V3 R2V in the app: the catalogue row and its spec, the 1...4 reference images of the composer (not first frames), the refusals, the
/// `wan22` wire request with `references`, the stored generation, the store requirement row, and a clip job through the queue against the fake engine.
@MainActor
final class SkyReelsVideoTests: XCTestCase {
    private let id = VideoCatalogue.skyreelsR2VStoreModelID
    private func weights() -> EngineWeights { EngineWeights(models: []) }
    private func json(_ r: EngineVideoRequest) throws -> [String: Any] { try XCTUnwrap(JSONSerialization.jsonObject(with: r.toJSONData()) as? [String: Any]) }
    private func clip(_ n: Int = 0) -> EngineClipTarget { EngineClipTarget(seed: 5, out: "/tmp/qis-sky/c\(n).mp4", poster: "/tmp/qis-sky/c\(n).jpg") }

    func testTheRowAndItsSpec() throws {
        XCTAssertEqual(id, "skyreels-v3-r2v")
        let m = try XCTUnwrap(VideoCatalogue.model(id: id))
        XCTAssertEqual(m.family, .wan22)
        XCTAssertNil(Catalogue.models.first { $0.id == id }, "the image picker never lists video models")
        let s = try XCTUnwrap(VideoCatalogue.spec(for: m))
        XCTAssertEqual(s.label, "SkyReels V3 · R2V")
        XCTAssertEqual(s.fps, 24); XCTAssertEqual(s.multiple, 16); XCTAssertEqual(s.grid, FrameGrid(step: 4, offset: 1))
        XCTAssertEqual(s.frames(seconds: 5), 121, "the official 5 s clip at 24 fps")
        XCTAssertEqual(s.frames(seconds: 2), 49)
        XCTAssertEqual(s.sizes.map(\.label), ["480p", "720p"])
        XCTAssertTrue(s.canvas(aspect: .wide, size: s.sizes[0]) == (848, 480), "the official 480P canvas of 16:9")
        XCTAssertTrue(s.canvas(aspect: .wide, size: s.sizes[1]) == (1280, 720))
        XCTAssertEqual(s.maxReferences, 4); XCTAssertTrue(s.requiresReferences); XCTAssertFalse(s.takesFrames)
        XCTAssertFalse(s.supportsSound); XCTAssertFalse(s.supportsLastFrame); XCTAssertFalse(s.requiresFirstFrame); XCTAssertFalse(s.lightning); XCTAssertFalse(s.sendsSteps)
        XCTAssertEqual(s.stepsNote, "8 steps")
        XCTAssertEqual(s.hintWithoutFrame, "Reference images: the subject to keep — not a first frame")
        // the other rows take frames, not references
        for other in [VideoCatalogue.ltx25Spec, VideoCatalogue.wanTI2VSpec, VideoCatalogue.wanI2VLightningSpec] { XCTAssertEqual(other.maxReferences, 0); XCTAssertTrue(other.takesFrames) }
    }

    func testValidationOfReferences() {
        let s = VideoCatalogue.skyreelsR2VSpec
        func codes(refs: Int, first: String? = nil, last: String? = nil, w: Int = 848, h: Int = 480, frames: Int = 49, fps: Int = 24) -> [VideoProblem.Code] {
            s.validate(prompt: "p", width: w, height: h, frames: frames, fps: fps, firstFrame: first, lastFrame: last, references: refs).map(\.code)
        }
        XCTAssertEqual(codes(refs: 1), []); XCTAssertEqual(codes(refs: 4), [])
        XCTAssertEqual(codes(refs: 0), [.missingReferences])
        XCTAssertEqual(codes(refs: 5), [.tooManyReferences])
        XCTAssertEqual(codes(refs: 1, first: "a.png"), [.firstFrameUnsupported], "a reference is not a first frame")
        XCTAssertEqual(codes(refs: 1, w: 850), [.badSize]); XCTAssertEqual(codes(refs: 1, frames: 48), [.badFrames]); XCTAssertEqual(codes(refs: 1, fps: 16), [.badFPS])
        // the models that take frames are unchanged: no reference rules for them
        XCTAssertEqual(VideoCatalogue.wanTI2VSpec.validate(prompt: "p", width: 1280, height: 704, frames: 121, fps: 24, firstFrame: nil, lastFrame: nil).map(\.code), [])
    }

    func testComposerKeepsReferencesNotFramesAndClearsThemForOtherModels() {
        var c = VideoComposerState(prompt: "p", firstFrame: "a.png", lastFrame: "b.png")
        c.select(model: id)
        XCTAssertEqual(c.references, ["a.png"], "a lone first frame (Turn to video) becomes the first reference")
        XCTAssertNil(c.firstFrame); XCTAssertNil(c.lastFrame)
        XCTAssertEqual(c.inputMode, .references); XCTAssertEqual(c.kind, "ref2vid")
        XCTAssertEqual(c.durationSeconds, 5, "the LTX default of 5 s is one of this model's choices and stays"); XCTAssertEqual(c.frames, 121)
        c.durationSeconds = 2
        XCTAssertEqual(c.fps, 24); XCTAssertEqual(c.frames, 49)
        XCTAssertEqual(c.canvas.width, 848); XCTAssertEqual(c.canvas.height, 480)
        XCTAssertTrue(c.problems.isEmpty, "\(c.problems)")
        c.references = ["1.png", "2.png", "3.png", "4.png", "5.png"]
        XCTAssertEqual(c.blocker?.code, .tooManyReferences)
        c.select(model: id)
        XCTAssertEqual(c.references.count, 4, "re-selecting trims to the model's limit")
        c.references = []
        XCTAssertEqual(c.blocker?.code, .missingReferences, "no reference image: Generate is blocked and the note says why")
        c.references = ["1.png", "2.png"]
        c.select(model: "ltx-2.5-distilled")
        XCTAssertTrue(c.references.isEmpty, "the references are not carried to a model that does not take them")
        XCTAssertEqual(c.inputMode, .text)
    }

    func testWireRequestCarriesReferencesAndNoFirstFrameOrSteps() throws {
        let spec = VideoCatalogue.skyreelsR2VSpec
        let r = try VideoCatalogue.buildWanRequest(
            id: "s1", spec: spec, prompt: "A fox", width: 848, height: 480, frames: 49, fps: 24, steps: 8, firstFrame: nil, references: ["/tmp/a.png", "/tmp/b.png"],
            clips: [clip()], weights: weights())
        let o = try json(r)
        XCTAssertEqual(o["family"] as? String, "wan22"); XCTAssertEqual(o["references"] as? [String], ["/tmp/a.png", "/tmp/b.png"])
        for k in ["steps", "lightning", "firstFrame", "audio", "lastFrame", "videoDecoder", "guidance"] { XCTAssertNil(o[k], k) }
        XCTAssertEqual(o["preview"] as? Bool, false)
        func build(refs: [String], first: String? = nil) throws { _ = try VideoCatalogue.buildWanRequest(
            id: "s2", spec: spec, prompt: "x", width: 848, height: 480, frames: 49, fps: 24, steps: nil, firstFrame: first, references: refs, clips: [clip()], weights: weights()) }
        XCTAssertThrowsError(try build(refs: []), "needs at least one")
        XCTAssertThrowsError(try build(refs: ["/a", "/b", "/c", "/d", "/e"]), "at most four")
        XCTAssertThrowsError(try build(refs: ["a.png"]), "absolute paths only")
        XCTAssertThrowsError(try build(refs: ["/a.png"], first: "/f.png"), "no first frame next to references")
        // other models refuse references
        XCTAssertThrowsError(try VideoCatalogue.buildWanRequest(
            id: "s3", spec: VideoCatalogue.wanTI2VSpec, prompt: "x", width: 1280, height: 704, frames: 121, fps: 24, steps: nil, firstFrame: nil, references: ["/a.png"], clips: [clip()], weights: weights()))
        let ti2v = try VideoCatalogue.buildWanRequest(
            id: "s4", spec: VideoCatalogue.wanTI2VSpec, prompt: "x", width: 1280, height: 704, frames: 121, fps: 24, steps: nil, firstFrame: nil, clips: [clip()], weights: weights())
        XCTAssertNil(try json(ti2v)["references"], "no references field for the other Wan rows")
    }

    func testStoredGenerationKeepsTheReferencesAndReuseBringsThemBack() throws {
        var c = VideoComposerState(prompt: "A fox", references: ["r1.png", "r2.png"])
        c.select(model: id)
        c.durationSeconds = 2
        let g = try c.makeGeneration(projectID: "p", id: "g1", createdAt: 1)
        XCTAssertEqual(g.kind, "ref2vid"); XCTAssertEqual(g.modelID, id); XCTAssertEqual(g.steps, 8)
        XCTAssertEqual(g.params.referenceImages, ["r1.png", "r2.png"]); XCTAssertNil(g.params.firstFrame); XCTAssertNil(g.contextImage)
        XCTAssertEqual(g.params.fps, 24); XCTAssertEqual(g.params.frames, 49); XCTAssertNil(g.params.videoDecoder)
        let again = try XCTUnwrap(VideoComposerState.reusing(settingsOf: g))
        XCTAssertEqual(again.modelID, id); XCTAssertEqual(again.references, ["r1.png", "r2.png"]); XCTAssertNil(again.firstFrame)
        var none = VideoComposerState(prompt: "A fox"); none.select(model: id)
        XCTAssertThrowsError(try none.makeGeneration(projectID: "p"), "a clip without a reference image cannot be queued")
    }

    func testEstimateIsNotPromisedAndEnhanceIsAccepted() {
        var c = VideoComposerState(prompt: "A fox", references: ["r1.png"], enhance: true)
        c.select(model: id)
        XCTAssertNil(c.estimateSeconds)
        XCTAssertTrue(VideoCatalogue.skyreelsR2VSpec.supportsEnhance, "the Wan rewrite target plus the reference-subject note")
        XCTAssertTrue(c.problems.isEmpty, "Enhance on is no problem for SkyReels any more: \(c.problems.map(\.code))")
    }

    func testStoreRequirementRow() throws {
        let reqs = ModelSource.bundledRequirements().models
        let r = try XCTUnwrap(reqs.first { $0.modelId == id })
        XCTAssertEqual(r.section, "Video models"); XCTAssertEqual(r.defaultVariant.rawValue, "q8"); XCTAssertTrue(r.optional); XCTAssertEqual(r.minRelease, 1)
        XCTAssertTrue((r.role ?? "").contains("Skywork Inside"))
        let need = try XCTUnwrap(ModelNeed.generation(try XCTUnwrap(VideoCatalogue.model(id: id)), variant: nil))
        XCTAssertEqual(need.modelIds, [id])
    }

    // MARK: Through the queue and the fake engine

    private func makeRig() async throws -> (rig: WanRig, images: [String]) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-sky-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let env = try await TestStoreEnv.make(includeWan: true)
        try await env.install(id)
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        guard let fake = [products.appendingPathComponent("FakeQISEngine"), products.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")]
            .first(where: { FileManager.default.isExecutableFile(atPath: $0.path) }) else { throw XCTSkip("FakeQISEngine binary not found") }
        let log = root.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(executable: fake, logURL: paths.engineLogURL,
                                                        environment: ["FAKE_ENGINE_MODE": "succeed", "FAKE_ENGINE_STEP_DELAY_MS": "1", "FAKE_ENGINE_LOG_FILE": log.path]))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source)
        try queue.start()
        let project = try store.createProject(title: "Sky")
        addTeardownBlock { await queue.shutdown(); await env.cleanUp(); try? FileManager.default.removeItem(at: root) }
        let rig = WanRig(paths: paths, queue: queue, store: store, requestLog: log, project: project, env: env)
        try paths.ensureDirectories()
        var names: [String] = []
        for v in [100, 160] {
            var px = [UInt8](repeating: UInt8(v), count: 16 * 16 * 4)
            let ctx = try XCTUnwrap(CGContext(data: &px, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 64, space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            let out = NSMutableData()
            let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
            XCTAssertTrue(CGImageDestinationFinalize(dest))
            names.append(try ContextInputs.store(png: out as Data, in: paths))
        }
        return (rig, names)
    }

    struct WanRig {
        let paths: Paths, queue: GenerationQueue, store: Store, requestLog: URL, project: Project, env: TestStoreEnv
        func generateRequests() throws -> [[String: Any]] {
            guard let text = try? String(contentsOf: requestLog, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.filter { $0["cmd"] as? String == "generate" }
        }
    }

    func testAClipJobSendsTheReferenceImagePathsAndStoresTheClip() async throws {
        let (rig, images) = try await makeRig()
        var c = VideoComposerState(prompt: "A red fox in snow", durationSeconds: 2, references: images, seed: 11)
        c.select(model: id)
        try rig.queue.enqueue(try c.makeGeneration(projectID: rig.project.id, id: "r1", createdAt: 1))
        await rig.queue.waitUntilIdle()
        let req = try XCTUnwrap(rig.generateRequests().first)
        XCTAssertEqual(req["family"] as? String, "wan22")
        XCTAssertEqual(req["references"] as? [String], images.map { rig.paths.imageURL($0).path }, "absolute paths of the library images, in order")
        XCTAssertEqual(req["frames"] as? Int, 49); XCTAssertEqual(req["fps"] as? Int, 24); XCTAssertEqual(req["width"] as? Int, 848); XCTAssertEqual(req["height"] as? Int, 480)
        for k in ["firstFrame", "lastFrame", "audio", "lightning", "steps"] { XCTAssertNil(req[k], k) }
        let g = try XCTUnwrap(rig.store.getGeneration(id: "r1"))
        XCTAssertEqual(g.status, .completed, g.error ?? ""); XCTAssertEqual(g.kind, "ref2vid"); XCTAssertEqual(g.clips.count, 1)
        XCTAssertEqual(g.params.referenceImages, images)
    }

    func testEnhancedClipJobRewritesWithTheWanTargetAndTheReferenceSubjectFlag() async throws {
        let (rig, images) = try await makeRig()
        try await rig.env.install("stylus-4b")
        var c = VideoComposerState(prompt: "the fox runs through a snowy forest", durationSeconds: 2, references: images, seed: 5, enhance: true)
        c.select(model: id)
        let gen = try c.makeGeneration(projectID: rig.project.id, id: "r-enh", createdAt: 1)
        XCTAssertEqual(gen.params.enhance, true)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()
        let done = try XCTUnwrap(rig.store.getGeneration(id: "r-enh"))
        XCTAssertEqual(done.status, .completed, done.error ?? "")
        XCTAssertNil(done.rewriteError)
        XCTAssertEqual(done.prompt, "the fox runs through a snowy forest", "the stored prompt stays the user's text")
        let text = try String(contentsOf: rig.requestLog, encoding: .utf8)
        let reqs = text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(reqs.compactMap { $0["cmd"] as? String }, ["rewrite", "generate"])
        XCTAssertEqual(reqs[0]["target"] as? String, "wan22")
        XCTAssertEqual(reqs[0]["referenceSubject"] as? Bool, true)
        XCTAssertEqual(reqs[0]["prompt"] as? String, "the fox runs through a snowy forest", "the note is added by the engine, not by the app")
        XCTAssertEqual(reqs[1]["prompt"] as? String, done.rewrittenPrompt)
        XCTAssertEqual(reqs[1]["references"] as? [String], images.map { rig.paths.imageURL($0).path })
    }

    func testAMissingReferenceFileFailsTheJobWithAPlainReason() async throws {
        let (rig, images) = try await makeRig()
        var c = VideoComposerState(prompt: "A red fox", durationSeconds: 2, references: [images[0], "gone.png"], seed: 3)
        c.select(model: id)
        try rig.queue.enqueue(try c.makeGeneration(projectID: rig.project.id, id: "r2", createdAt: 1))
        await rig.queue.waitUntilIdle()
        let g = try XCTUnwrap(rig.store.getGeneration(id: "r2"))
        XCTAssertEqual(g.status, .failed)
        XCTAssertTrue((g.error ?? "").contains("Reference image not found on disk: gone.png"), g.error ?? "")
        XCTAssertTrue(try rig.generateRequests().isEmpty, "the engine is never called")
    }

    func testDeletingTheClipKeepsReferencesUsedByAnotherGeneration() async throws {
        let (rig, images) = try await makeRig()
        for gid in ["d1", "d2"] {
            var c = VideoComposerState(prompt: "A red fox", durationSeconds: 2, references: [images[0]], seed: 3)
            c.select(model: id)
            try rig.queue.enqueue(try c.makeGeneration(projectID: rig.project.id, id: gid, createdAt: 1))
        }
        await rig.queue.waitUntilIdle()
        _ = try rig.store.deleteGeneration(id: "d1")
        XCTAssertTrue(FileManager.default.fileExists(atPath: rig.paths.imageURL(images[0]).path), "d2 still refers to it")
        _ = try rig.store.deleteGeneration(id: "d2")
        XCTAssertFalse(FileManager.default.fileExists(atPath: rig.paths.imageURL(images[0]).path), "nothing refers to it any more")
    }
}
