import XCTest
@testable import QISCore

/// The Wan 2.2 rows of the video catalogue (TI2V-5B and I2V-A14B Lightning, the two rows of the accepted mockup): specs, canvases, frame grids, the
/// refusals, the `wan22` wire request, the composer's model switch, the store requirement rows.
final class WanVideoTests: XCTestCase {
    private func weights() -> EngineWeights { EngineWeights(models: []) }
    private func json(_ r: EngineVideoRequest) throws -> [String: Any] { try XCTUnwrap(JSONSerialization.jsonObject(with: r.toJSONData()) as? [String: Any]) }
    private func clip(_ n: Int = 0) -> EngineClipTarget { EngineClipTarget(seed: 5, out: "/tmp/qis-wan/c\(n).mp4", poster: "/tmp/qis-wan/c\(n).jpg") }

    func testTwoWanRowsAreInTheVideoCatalogueNextToLTXAndNotInTheImagePicker() {
        XCTAssertEqual(VideoCatalogue.models.map(\.id), ["ltx-2.5-distilled", "wan-2.2-ti2v-5b", "wan-2.2-i2v-a14b", "skyreels-v3-r2v"])
        XCTAssertEqual(VideoCatalogue.models.map(\.label), ["LTX-2.5", "Wan 2.2 · TI2V-5B", "Wan 2.2 · I2V-A14B Lightning", "SkyReels V3 · R2V"])
        XCTAssertNil(Catalogue.models.first { $0.family == .wan22 }, "the image picker never lists video models")
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "wan-2.2-i2v-a14b").family, .wan22)
        XCTAssertEqual(VideoCatalogue.defaultModel.id, "ltx-2.5-distilled")
        XCTAssertNil(VideoCatalogue.model(id: "wan-2.2-t2v-a14b"), "T2V-A14B has no row in the accepted mockup")
        for m in VideoCatalogue.models { XCTAssertNotNil(VideoCatalogue.spec(for: m), m.id) }
    }

    func testTI2VSpecMatchesTheMockupRowAndTheOfficialGrid() throws {
        let spec = VideoCatalogue.wanTI2VSpec
        XCTAssertEqual(spec.fps, 24)
        XCTAssertEqual(spec.grid, FrameGrid(step: 4, offset: 1))
        XCTAssertEqual(spec.frames(seconds: 5), 121, "the official TI2V-5B length")
        XCTAssertEqual(spec.frames(seconds: 3), 73)
        XCTAssertEqual(spec.durations, [3, 2, 5])
        XCTAssertEqual(spec.sizes.map(\.label), ["704p"])
        XCTAssertEqual(spec.stepsNote, "30 steps")
        XCTAssertFalse(spec.supportsSound); XCTAssertFalse(spec.supportsLastFrame); XCTAssertFalse(spec.requiresFirstFrame)
        let c = spec.canvas(aspect: .wide, size: spec.sizes[0])
        XCTAssertEqual(c.height, 704); XCTAssertEqual(c.width % 32, 0)
        for a in VideoAspect.allCases { let k = spec.canvas(aspect: a, size: spec.sizes[0]); XCTAssertEqual(k.width % 32, 0); XCTAssertEqual(k.height % 32, 0) }
    }

    func testI2VLightningSpecMatchesTheMockupRow() throws {
        let spec = VideoCatalogue.wanI2VLightningSpec
        XCTAssertEqual(spec.fps, 16)
        XCTAssertEqual(spec.frames(seconds: 5), 81, "the official A14B length")
        XCTAssertEqual(spec.durations, [3, 5])
        XCTAssertTrue(spec.canvas(aspect: .wide, size: spec.sizes[0]) == (1280, 720))
        XCTAssertTrue(spec.canvas(aspect: .tall, size: spec.sizes[0]) == (720, 1280))
        XCTAssertEqual(spec.stepsNote, "Fixed: 4 steps (Lightning), no guidance")
        XCTAssertTrue(spec.requiresFirstFrame); XCTAssertTrue(spec.lightning); XCTAssertFalse(spec.supportsSound); XCTAssertFalse(spec.supportsLastFrame)
    }

    func testValidationRefusesWhatTheEngineRefuses() {
        let ti2v = VideoCatalogue.wanTI2VSpec, a14b = VideoCatalogue.wanI2VLightningSpec
        func codes(_ s: VideoFamilySpec, w: Int = 1280, h: Int = 704, frames: Int = 121, fps: Int = 24, first: String? = nil, last: String? = nil) -> [VideoProblem.Code] {
            s.validate(prompt: "p", width: w, height: h, frames: frames, fps: fps, firstFrame: first, lastFrame: last).map(\.code)
        }
        XCTAssertEqual(codes(ti2v), [])
        XCTAssertEqual(codes(ti2v, first: "a.png"), [])
        XCTAssertEqual(codes(ti2v, w: 1290), [.badSize])
        XCTAssertEqual(codes(ti2v, frames: 120), [.badFrames])
        XCTAssertEqual(codes(ti2v, fps: 16), [.badFPS])
        XCTAssertEqual(codes(ti2v, first: "a.png", last: "b.png"), [.lastFrameUnsupported])
        XCTAssertEqual(codes(a14b, w: 1280, h: 720, frames: 81, fps: 16), [.missingFirstFrame])
        XCTAssertEqual(codes(a14b, w: 1280, h: 720, frames: 81, fps: 16, first: "a.png"), [])
        XCTAssertEqual(codes(a14b, w: 1288, h: 720, frames: 81, fps: 16, first: "a.png"), [.badSize])
    }

    func testWireRequestForTI2VCarriesStepsAndNoSoundOrDecoderOrPreview() throws {
        let r = try VideoCatalogue.buildWanRequest(
            id: "j1", spec: VideoCatalogue.wanTI2VSpec, prompt: "A fox", width: 1280, height: 704, frames: 121, fps: 24, steps: nil, firstFrame: nil, clips: [clip()], weights: weights())
        let o = try json(r)
        XCTAssertEqual(o["family"] as? String, "wan22"); XCTAssertEqual(o["cmd"] as? String, "generate")
        XCTAssertEqual(o["steps"] as? Int, 30, "the spec's default when the job has none")
        for k in ["audio", "lastFrame", "videoDecoder", "lightning", "firstFrame", "guidance", "negativePrompt"] { XCTAssertNil(o[k], k) }
        XCTAssertEqual(o["preview"] as? Bool, false)
        let withImage = try VideoCatalogue.buildWanRequest(
            id: "j2", spec: VideoCatalogue.wanTI2VSpec, prompt: "A fox", width: 1280, height: 704, frames: 73, fps: 24, steps: 20, firstFrame: "/tmp/f.png", clips: [clip()], weights: weights())
        let o2 = try json(withImage)
        XCTAssertEqual(o2["steps"] as? Int, 20); XCTAssertEqual(o2["firstFrame"] as? String, "/tmp/f.png")
    }

    func testWireRequestForTheLightningRowSendsLightningAndNoSteps() throws {
        let r = try VideoCatalogue.buildWanRequest(
            id: "j3", spec: VideoCatalogue.wanI2VLightningSpec, prompt: "It moves", width: 1280, height: 720, frames: 81, fps: 16, steps: 4, firstFrame: "/tmp/f.png",
            clips: [clip(0), clip(1)], weights: weights())
        let o = try json(r)
        XCTAssertEqual(o["lightning"] as? Bool, true)
        XCTAssertNil(o["steps"], "the Lightning schedule is fixed by the engine")
        XCTAssertNil(o["audio"])
        XCTAssertEqual((o["clips"] as? [[String: Any]])?.count, 2)
        XCTAssertThrowsError(try VideoCatalogue.buildWanRequest(
            id: "j4", spec: VideoCatalogue.wanI2VLightningSpec, prompt: "x", width: 1280, height: 720, frames: 81, fps: 16, steps: nil, firstFrame: nil, clips: [clip()], weights: weights()))
        XCTAssertThrowsError(try VideoCatalogue.buildWanRequest(
            id: "j5", spec: VideoCatalogue.wanTI2VSpec, prompt: "x", width: 1280, height: 700, frames: 121, fps: 24, steps: nil, firstFrame: nil, clips: [clip()], weights: weights()))
        XCTAssertThrowsError(try VideoCatalogue.buildWanRequest(
            id: "j6", spec: VideoCatalogue.wanTI2VSpec, prompt: "x", width: 1280, height: 704, frames: 120, fps: 24, steps: nil, firstFrame: nil, clips: [clip()], weights: weights()))
    }

    func testTheLTXRequestStillCarriesAudioAndNoWanFields() throws {
        let r = try VideoCatalogue.buildRequest(
            id: "l1", prompt: "A fox", width: 768, height: 512, frames: 121, fps: 24, audio: true, firstFrame: nil, lastFrame: nil, clips: [clip()], weights: weights())
        let o = try json(r)
        XCTAssertEqual(o["family"] as? String, "ltx25"); XCTAssertEqual(o["audio"] as? Bool, true)
        XCTAssertNil(o["steps"]); XCTAssertNil(o["lightning"])
    }

    func testSwitchingTheComposerToWanBringsTheStateInsideTheNewFamily() {
        var c = VideoComposerState(prompt: "p", sizeIndex: 2, durationSeconds: 10, sound: true, clipCount: 3, firstFrame: "a.png", lastFrame: "b.png")
        c.select(model: "wan-2.2-i2v-a14b")
        XCTAssertEqual(c.modelID, "wan-2.2-i2v-a14b")
        XCTAssertEqual(c.sizeIndex, 0); XCTAssertEqual(c.durationSeconds, 3); XCTAssertFalse(c.sound)
        XCTAssertNil(c.lastFrame, "Wan 2.2 takes no last frame"); XCTAssertEqual(c.firstFrame, "a.png")
        XCTAssertEqual(c.fps, 16); XCTAssertEqual(c.frames, 49)
        XCTAssertEqual(c.canvas.width, 1280); XCTAssertEqual(c.canvas.height, 720)
        XCTAssertTrue(c.problems.isEmpty, "\(c.problems)")
        XCTAssertNil(c.estimateSeconds, "no estimate is promised for Wan before it is measured")
        c.select(model: "ltx-2.5-distilled")
        XCTAssertEqual(c.spec.label, "LTX-2.5")
        c.select(model: "nope")
        XCTAssertEqual(c.modelID, "ltx-2.5-distilled", "an unknown id changes nothing")
    }

    func testTheGenerationRowOfAWanClipCarriesTheSpecStepsAndNoDecoderOrSound() throws {
        var c = VideoComposerState(prompt: "A fox", firstFrame: "a.png")
        c.select(model: "wan-2.2-ti2v-5b")
        c.durationSeconds = 3
        let g = try c.makeGeneration(projectID: "p1", id: "g1", createdAt: 1)
        XCTAssertEqual(g.modelID, "wan-2.2-ti2v-5b"); XCTAssertEqual(g.steps, 30); XCTAssertEqual(g.medium, .video)
        XCTAssertEqual(g.params.fps, 24); XCTAssertEqual(g.params.frames, 73)
        XCTAssertNil(g.params.videoDecoder); XCTAssertEqual(g.kind, "img2vid")
        let again = try XCTUnwrap(VideoComposerState.reusing(settingsOf: g))
        XCTAssertEqual(again.modelID, "wan-2.2-ti2v-5b"); XCTAssertEqual(again.durationSeconds, 3); XCTAssertEqual(again.fps, 24)
    }

    func testEnhanceIsSupportedForEveryWanSpecAndNeverBlocksGenerate() {
        XCTAssertTrue(VideoCatalogue.wanTI2VSpec.supportsEnhance)
        XCTAssertTrue(VideoCatalogue.wanI2VLightningSpec.supportsEnhance)
        for id in ["wan-2.2-ti2v-5b", "wan-2.2-i2v-a14b"] {
            var c = VideoComposerState(prompt: "A fox", firstFrame: "a.png", enhance: true)
            c.select(model: id)
            XCTAssertTrue(c.problems.isEmpty, id)
            XCTAssertNil(c.blocker, id)
        }
    }

    func testBlockerIsTheFirstProblemExceptAMissingPrompt() {
        var c = VideoComposerState(prompt: "", firstFrame: nil)
        c.select(model: "wan-2.2-i2v-a14b")
        XCTAssertEqual(c.problems.map(\.code).first, .missingPrompt)
        XCTAssertEqual(c.blocker?.code, .missingFirstFrame, "the note names what stops the clip, not the empty prompt")
        c.prompt = "A fox"; c.firstFrame = "a.png"
        XCTAssertNil(c.blocker)
    }

    func testStoreRequirementRowsAndNeeds() throws {
        let reqs = try ModelSource.bundledRequirements().models
        for (id, role) in [("wan-2.2-ti2v-5b", "Text or first image to video · no sound · Apache-2.0"),
                           ("wan-2.2-i2v-a14b", "First image to video · 4-step Lightning · no sound · Apache-2.0")] {
            let r = try XCTUnwrap(reqs.first { $0.modelId == id }, id)
            XCTAssertEqual(r.section, "Video models"); XCTAssertEqual(r.defaultVariant.rawValue, "q8"); XCTAssertTrue(r.optional); XCTAssertEqual(r.role, role)
            let need = try XCTUnwrap(ModelNeed.generation(try XCTUnwrap(VideoCatalogue.model(id: id)), variant: nil))
            XCTAssertEqual(need.modelIds, [id])
        }
        XCTAssertNil(reqs.first { $0.modelId == "wan-2.2-t2v-a14b" }, "no store row for the model without a mockup row")
    }
}
