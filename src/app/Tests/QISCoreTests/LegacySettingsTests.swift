import XCTest
@testable import QISCore

/// Settings written by a release whose Enhance used the Gemma 4 E4B store model still load, keep what they hold (Enhance stays on), and
/// Enhance now needs Stylus 4B.
final class LegacySettingsTests: XCTestCase {
    /// `settings.json` as the previous release wrote it (the composer's Enhance toggle on; nothing in the file names a model), plus a key a
    /// later release may add: unknown top-level keys are preserved.
    static let previousRelease = #"{"composerEnhance":true,"engineIdleSeconds":300,"queuePaused":false,"rewriterModelId":"gemma-4-e4b-it","sidebarWidth":220}"#

    func testASettingsFileOfTheGemmaReleaseDecodesAndKeepsEnhanceOn() throws {
        let s = try JSONDecoder().decode(Settings.self, from: Data(Self.previousRelease.utf8))
        XCTAssertTrue(s.composerEnhance)
        XCTAssertEqual(s.engineIdleSeconds, 300)
        XCTAssertEqual(s.sidebarWidth, 220)
        let again = try JSONSerialization.jsonObject(with: JSONEncoder().encode(s)) as? [String: Any]
        XCTAssertEqual(again?["rewriterModelId"] as? String, "gemma-4-e4b-it", "unknown keys are preserved, never interpreted")
    }

    func testEnhanceNowNeedsStylusAndNoRequirementNamesGemma() {
        XCTAssertEqual(ModelNeed.rewriter.modelIds, ["stylus-4b"])
        XCTAssertEqual(Rewriter.displayName, "Stylus 4B")
        XCTAssertFalse(ModelSource.bundledRequirements().models.contains { $0.modelId.contains("gemma") })
    }
}
