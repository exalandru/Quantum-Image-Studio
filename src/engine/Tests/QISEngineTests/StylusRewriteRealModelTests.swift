import Foundation
import MLX
import XCTest
import QISTestSupport
@testable import QISEngine

/// The real Stylus 4B quant through the store-form job path (the files the app builds from a folder):
/// one prose target and one JSON target, both passing `RewriteGuarantees` (the rewrite throws when both
/// attempts fail) and the Ideogram caption verifier.
final class StylusRewriteRealModelTests: XCTestCase {
    /// `$QIS_STYLUS_DIR`, else the Stylus 4B q8 quant (the family is not published: a local folder).
    static let stylusDirectory = ProcessInfo.processInfo.environment["QIS_STYLUS_DIR"].flatMap { $0.isEmpty ? nil : $0 }
        ?? RealWeights.devData("QuantumStylus/quants/Stylus-4B-q8")

    /// The job files of a folder the way QISCore's `CustomRewriterFolder` maps them: `model/…` for config,
    /// weights, index and the `stylus.json` marker, `tokenizer/…` for the tokenizer files that are present.
    private func jobFiles() throws -> ModelFiles {
        let folder = URL(fileURLWithPath: Self.stylusDirectory)
        let tokenizerNames = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]
        var map: [String: URL] = [:]
        for name in try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted() {
            let url = folder.appendingPathComponent(name)
            if name == "config.json" || name == "stylus.json" || name == "model.safetensors.index.json"
                || name.hasSuffix(".safetensors")
            {
                map["model/" + name] = url
            } else if tokenizerNames.contains(name) {
                map["tokenizer/" + name] = url
            }
        }
        return ModelFiles(map)
    }

    func testStylusRewriteProseAndJsonTargets() async throws {
        try RealWeights.require("stylus", "Stylus 4B q8 quant (stylus.json)", URL(fileURLWithPath: Self.stylusDirectory + "/stylus.json"), variable: "QIS_STYLUS_DIR")
        let (prose, caption) = try await runBothRewrites()
        // The suite convention: heavy tests release their models and clear the cache before returning,
        // so the parity suites that follow run without the rewriter resident.
        Memory.clearCache()

        XCTAssertFalse(prose.isEmpty)
        XCTAssertTrue(RewriteGuarantees.isEnglishOutput(prose).isEnglish, "prose output not English: \(prose)")
        XCTAssertFalse(caption.isEmpty)
        XCTAssertEqual(Ideogram46CaptionVerifier().verifyRaw(caption), [], "the JSON caption must pass its verifier")

        print("[StylusRealModel] prose: \(prose.prefix(120))")
        print("[StylusRealModel] caption: \(caption.prefix(120))")
    }

    /// The two rewrites in their own scope: the session (and with it the loaded model) is released before the
    /// assertions, so the rest of the suite runs without the ~4.6 GB resident.
    private func runBothRewrites() async throws -> (prose: String, caption: String) {
        let session = try await PromptRewriterSession.load(
            files: try jobFiles(),
            bits: 8,
            groupSize: 64,
            viewName: "rewriter-stylus-real"
        )
        XCTAssertEqual(session.promptFormat, .stylus, "the folder ships the marker: the session must serve the Stylus format")

        let prosePrompt = "a lighthouse keeper's cat watching a storm from the window"
        let prose = try await session.rewrite(target: .flux3, prompt: prosePrompt)

        let jsonPrompt = "a vintage travel poster reading \"ZURICH EXPRESS\" with a red mountain train"
        let caption = try await session.rewrite(target: .ideogram46, prompt: jsonPrompt)

        session.close()
        return (prose.output, caption.output)
    }
}