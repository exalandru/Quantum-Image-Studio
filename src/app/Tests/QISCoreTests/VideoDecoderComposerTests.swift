import XCTest
@testable import QISCore

/// The LTX decoder chosen per video job in the composer (default Fast): captured at enqueue, sent as the `videoDecoder`
/// field only when the installed model has its file.
final class VideoDecoderComposerTests: XCTestCase {
    private let diffusionFile = "video_vae/ltx-2.5-video-vae-bf16.safetensors"
    private let convFile = "video_vae/ltx-2.5-video-vae-conv-bf16.safetensors"

    func testComposerDefaultsToFast() {
        XCTAssertEqual(VideoComposerState().decoder, .fast, "the default decoder is Fast")
    }

    func testOldJobWithoutDecoderKeyReadsAsFast() throws {
        // A job's params written before the decoder was captured.
        let old = Data(#"{"aspect":"16:9","frames":121,"fps":24,"audio":true}"#.utf8)
        let params = try JSONDecoder().decode(GenerationParams.self, from: old)
        XCTAssertNil(params.videoDecoder)
        XCTAssertEqual(params.effectiveVideoDecoder, .fast)
        XCTAssertEqual(params.frames, 121, "the other keys still decode")
    }

    func testJobParamsRoundTripTheDecoderAsVideoDecoderKey() throws {
        let params = GenerationParams(frames: 121, fps: 24, audio: true, videoDecoder: .quality)
        let data = try JSONEncoder().encode(params)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["video_decoder"] as? String, "quality")
        XCTAssertEqual(try JSONDecoder().decode(GenerationParams.self, from: data).effectiveVideoDecoder, .quality)
    }

    func testEnqueueCapturesTheComposerDecoder() throws {
        var composer = VideoComposerState(prompt: "A fox in the snow", decoder: .quality)
        let queued = try composer.makeGeneration(projectID: "project-1")
        XCTAssertEqual(queued.params.videoDecoder, .quality)

        // Changing the composer after enqueue does not change the queued job.
        composer.decoder = .fast
        XCTAssertEqual(queued.params.videoDecoder, .quality, "the job keeps the decoder it was queued with")
        XCTAssertEqual(try composer.makeGeneration(projectID: "project-1").params.videoDecoder, .fast)
    }

    func testReuseSettingsRestoresTheJobsDecoder() throws {
        let queued = try VideoComposerState(prompt: "A fox", decoder: .quality).makeGeneration(projectID: "project-1")
        let reused = try XCTUnwrap(VideoComposerState.reusing(settingsOf: queued))
        XCTAssertEqual(reused.decoder, .quality)
    }

    func testVideoDecoderFieldQualityFastAndUnavailableFile() {
        let both: Set<String> = [diffusionFile, convFile]
        XCTAssertEqual(VideoCatalogue.videoDecoderField(.quality, weightFiles: both), "diffusion")
        XCTAssertEqual(VideoCatalogue.videoDecoderField(.fast, weightFiles: both), "conv")

        // The model ships the conv file only: Quality cannot be honoured, so the field is omitted.
        let convOnly: Set<String> = [convFile]
        XCTAssertNil(VideoCatalogue.videoDecoderField(.quality, weightFiles: convOnly))
        XCTAssertEqual(VideoCatalogue.videoDecoderField(.fast, weightFiles: convOnly), "conv")

        XCTAssertNil(VideoCatalogue.videoDecoderField(.fast, weightFiles: []))
    }

    func testBuildRequestCarriesVideoDecoderOnlyWhenSet() throws {
        func payload(_ decoder: String?) throws -> [String: Any] {
            let request = try VideoCatalogue.buildRequest(
                id: "job-1", prompt: "A fox", width: 768, height: 512, frames: 121, fps: 24, audio: true,
                firstFrame: nil, lastFrame: nil,
                clips: [EngineClipTarget(seed: 7, out: "/tmp/qis-d8c/clip.mp4")],
                weights: EngineWeights(models: []), preview: true, videoDecoder: decoder
            )
            return try XCTUnwrap(JSONSerialization.jsonObject(with: request.toJSONData()) as? [String: Any])
        }
        XCTAssertEqual(try payload("diffusion")["videoDecoder"] as? String, "diffusion")
        XCTAssertEqual(try payload("conv")["videoDecoder"] as? String, "conv")
        XCTAssertNil(try payload(nil)["videoDecoder"], "no field when the preference cannot be honoured")
    }
}
