import Foundation
import QuantumModels
import QuantumStore
import XCTest
@testable import QISCore
@testable import QISUI

/// Image composer problems at view-model level: they show in the context row (hint) and disable Generate; the Generate label
/// never changes to say them. A missing prompt keeps Generate enabled; a click outlines the field and toasts "Write a prompt first".
/// Qwen-Image 2.1 is an edit model (up to 10 reference images). No GPU: the fake engine, the in-memory store.
@MainActor
final class ImageComposerHintTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-ich-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    private func makeApp(_ env: TestStoreEnv) throws -> AppModel {
        let paths = Paths(root: tmp.appendingPathComponent("app", isDirectory: true))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        app.queue.contentFilterBypass = true
        return app
    }

    func testImageProblemsShowInTheHintAndNeverReplaceTheGenerateLabel() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("qwen-image-2.1")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        app.selectModel("qwen-image-2.1")

        // Missing prompt: Generate stays enabled, the click outlines the field and toasts; the label does not change.
        app.prompt = " "
        XCTAssertFalse(app.imageGenerateDisabled, "a missing prompt keeps Generate enabled")
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        app.submitGenerate()
        XCTAssertEqual(app.generateButtonTitle, "Generate", "a problem never replaces the Generate label")
        XCTAssertEqual(app.toast, "Write a prompt first")
        XCTAssertTrue(app.promptError)
        XCTAssertTrue(try app.store.listActiveGenerations().isEmpty)
        app.prompt = "a red mug"
        XCTAssertFalse(app.promptError, "typing clears the outline")

        // Too many reference images: Generate is disabled, the hint row carries the problem, the label stays "Generate".
        app.composerReferenceFilenames = (0..<11).map { "ref-\($0).png" }
        XCTAssertEqual(app.imageBlocker, "Max 10 reference images")
        XCTAssertTrue(app.imageGenerateDisabled)
        XCTAssertEqual(app.generateButtonTitle, "Generate", "a problem never replaces the Generate label")
        XCTAssertEqual(app.contextRowHint, "Max 10 reference images", "the problem shows in the hint row")
        XCTAssertTrue(app.imageGenerateDisabled, "still disabled after the hint is read")
        app.submitGenerate()
        XCTAssertEqual(app.toast, "Max 10 reference images")
        XCTAssertTrue(try app.store.listActiveGenerations().isEmpty, "nothing is queued")

        // Back within the limit: the problem is gone and Generate is ready again.
        app.composerReferenceFilenames = Array(app.composerReferenceFilenames.prefix(10))
        XCTAssertNil(app.imageBlocker)
        XCTAssertFalse(app.imageGenerateDisabled)
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        XCTAssertEqual(app.contextRowHint, "Qwen-Image 2.1 edits with up to 10 reference images")
    }
}
