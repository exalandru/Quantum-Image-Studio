import Foundation
import XCTest
@testable import QISEngine

/// Video decoder selection (D8a): the DiffVAE file is found by its safetensors header, not by its name; the default and the errors
/// of `LTXSource.resolveVideoDecoder`; the residency's one-decoder rule. Synthetic one-tensor safetensors files, no GPU, no model.
final class LTXDecoderSelectionTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-ltx-decsel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { if let dir { try? FileManager.default.removeItem(at: dir) } }

    /// A valid safetensors file with one F32 tensor and the given `__metadata__`.
    private func writeVAE(_ name: String, metadata: [String: String]?) throws -> URL {
        var header: [String: Any] = ["x": ["dtype": "F32", "shape": [1], "data_offsets": [0, 4]]]
        if let metadata { header["__metadata__"] = metadata }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while json.count % 8 != 0 { json.append(0x20) }
        var len = UInt64(json.count).littleEndian
        var file = Data(bytes: &len, count: 8)
        file.append(json); file.append(Data(count: 4))
        let url = dir.appendingPathComponent(name)
        try file.write(to: url)
        return url
    }

    private func diffConfig(_ cls: String) -> [String: String] {
        ["config": #"{"vae":{"_class_name":"\#(cls)","decoder":{}}}"#]
    }

    private func source(videoVAEs: [String: URL], extra: [URL] = []) throws -> LTXSource {
        let blob = dir.appendingPathComponent("blob"); try Data("x".utf8).write(to: blob)
        var map: [String: URL] = [:]
        for k in ["transformer/m.safetensors", "text_encoder/m.safetensors", "audio_vae/a.safetensors", "upscaler/u.safetensors",
                  "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] { map[k] = blob }
        for (name, url) in videoVAEs { map["video_vae/\(name)"] = url }
        let model = JobModel(modelId: "ltx-2.5-distilled", variant: "q8", bits: 8, groupSize: 64, files: ModelFiles(map))
        return try LTXSource(job: JobWeights(models: [model]), extraVideoVAEs: extra)
    }

    func testDetectionReadsTheHeaderNotTheName() throws {
        // the names are deliberately swapped
        let diffNamedConv = try writeVAE("ltx-conv.safetensors", metadata: diffConfig("CausalDiffusionVAE"))
        let convNamedDiff = try writeVAE("ltx-diffusion-vae.safetensors", metadata: diffConfig("CausalVideoAutoencoder"))
        let noMeta = try writeVAE("plain.safetensors", metadata: nil)
        let noConfig = try writeVAE("noconfig.safetensors", metadata: ["format": "pt"])
        let badJSON = try writeVAE("bad.safetensors", metadata: ["config": "{not json"])
        let noExtension = try writeVAE("blob-00ff", metadata: diffConfig("CausalDiffusionVAE"))
        let garbage = dir.appendingPathComponent("garbage"); try Data("x".utf8).write(to: garbage)
        XCTAssertEqual(LTXVideoDecoderKind.detect(file: diffNamedConv), .diffusion)
        XCTAssertEqual(LTXVideoDecoderKind.detect(file: noExtension), .diffusion)
        XCTAssertEqual(LTXVideoDecoderKind.detect(file: convNamedDiff), .conv)
        for u in [noMeta, noConfig, badJSON, garbage] { XCTAssertEqual(LTXVideoDecoderKind.detect(file: u), .conv, u.lastPathComponent) }
    }

    func testSourceExposesBothFilesAndPrefersTheConvFileForTheEncoder() throws {
        let diff = try writeVAE("a-diffusion-named-conv.safetensors", metadata: diffConfig("CausalDiffusionVAE"))
        let conv = try writeVAE("z.safetensors", metadata: diffConfig("CausalVideoAutoencoder"))
        let both = try source(videoVAEs: ["a.safetensors": diff, "z.safetensors": conv])
        XCTAssertEqual(both.diffusionVideoVAE, diff); XCTAssertEqual(both.convVideoVAE, conv)
        XCTAssertEqual(both.videoVAE, conv, "encoder + statistics: the conv file when both are present")
        let onlyDiff = try source(videoVAEs: ["a.safetensors": diff])
        XCTAssertEqual(onlyDiff.videoVAE, diff, "the encoder reads the file that is present")
        XCTAssertNil(onlyDiff.convVideoVAE)
    }

    func testDefaultIsDiffusionWhenTheModelHasTheFileElseConv() throws {
        let diff = try writeVAE("d.safetensors", metadata: diffConfig("CausalDiffusionVAE"))
        let conv = try writeVAE("c.safetensors", metadata: nil)
        let convOnly = try source(videoVAEs: ["c.safetensors": conv])
        XCTAssertEqual(try convOnly.resolveVideoDecoder(nil).kind, .conv, "published models keep working unchanged")
        XCTAssertEqual(try convOnly.resolveVideoDecoder(nil).file, conv)
        let both = try source(videoVAEs: ["c.safetensors": conv, "d.safetensors": diff])
        XCTAssertEqual(try both.resolveVideoDecoder(nil).kind, .diffusion)
        XCTAssertEqual(try both.resolveVideoDecoder(nil).file, diff)
        XCTAssertEqual(try both.resolveVideoDecoder(.conv).file, conv)
        XCTAssertEqual(try both.resolveVideoDecoder(.diffusion).kind, .diffusion)
    }

    func testRequestingAMissingKindIsAWeightsErrorNamingTheFile() throws {
        let diff = try writeVAE("d.safetensors", metadata: diffConfig("CausalDiffusionVAE"))
        let conv = try writeVAE("c.safetensors", metadata: nil)
        let convOnly = try source(videoVAEs: ["c.safetensors": conv])
        XCTAssertThrowsError(try convOnly.resolveVideoDecoder(.diffusion)) {
            XCTAssertTrue($0 is QISWeightsError)
            let m = "\($0)"
            XCTAssertTrue(m.contains("DiffVAE") && m.contains("CausalDiffusionVAE") && m.contains("c.safetensors"), m)
        }
        let diffOnly = try source(videoVAEs: ["d.safetensors": diff])
        XCTAssertThrowsError(try diffOnly.resolveVideoDecoder(.conv)) {
            let m = "\($0)"
            XCTAssertTrue(m.contains("conv video VAE") && m.contains("d.safetensors"), m)
        }
    }

    func testExtraVideoVAEFileOutsideTheModelIsAddedToTheSource() throws {
        let conv = try writeVAE("c.safetensors", metadata: nil)
        let outside = try writeVAE("elsewhere", metadata: diffConfig("CausalDiffusionVAE"))
        let s = try source(videoVAEs: ["c.safetensors": conv], extra: [outside])
        XCTAssertEqual(s.diffusionVideoVAE, outside); XCTAssertEqual(s.convVideoVAE, conv)
        XCTAssertEqual(try s.resolveVideoDecoder(nil).kind, .diffusion)
        // the residency fingerprint changes with the extra file
        let plain = try source(videoVAEs: ["c.safetensors": conv])
        XCTAssertNotEqual(LTXResidency.identity(s)?.fingerprint, LTXResidency.identity(plain)?.fingerprint)
    }

    func testOfficialSnapshotHasOnlyTheConvFile() {
        let official = LTXSource(officialRoot: dir, tokenizerDir: dir)
        XCTAssertNil(official.diffusionVideoVAE)
        XCTAssertEqual(official.convVideoVAE, official.videoVAE)
        XCTAssertEqual(try official.resolveVideoDecoder(nil).kind, .conv)
    }

    func testJobWithNoVideoVAEIsAWeightsError() throws {
        XCTAssertThrowsError(try source(videoVAEs: [:])) { XCTAssertTrue($0 is QISWeightsError, "\($0)") }
    }

    func testResidencyKeepsOneVideoDecoderAndDropsTheOtherOnSwitch() {
        let r = LTXResidency()
        XCTAssertFalse(r.hasComponents)
        r.prepareVideoDecoder(.conv); r.prepareVideoDecoder(.diffusion)  // nothing resident: no-ops
        XCTAssertFalse(r.hasComponents)
    }

    /// The pipeline's DiffVAE decode budget (D7): 80 % of RAM - live MLX memory - 10 GB, within [6, 36] GB.
    func testDiffusionDecodeBudgetRule() {
        let gib = 1 << 30
        func budget(_ ramGB: Int, _ activeGB: Double) -> Int {
            LTXDistilledPipeline.diffusionDecodeBudget(physicalMemory: UInt64(ramGB) << 30, activeBytes: Int(activeGB * Double(gib))) / gib
        }
        XCTAssertEqual(budget(96, 1.5), 36, "bf16 snapshot, DiT already released: capped")
        XCTAssertEqual(budget(96, 45), 21, "q8 model fully resident on a 96 GB machine (0.8 x 96 - 45 - 10)")
        XCTAssertEqual(budget(64, 45), 6, "too little memory left: the floor")
        XCTAssertEqual(budget(32, 1), 14, "small machine, nothing resident")
        XCTAssertGreaterThan(budget(96, 20), budget(96, 40), "more resident, less budget")
    }
}
