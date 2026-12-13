import Foundation
import QuantumModels
import QuantumStore
import SQLite3
import XCTest
@testable import QISCore
@testable import QISUI

// rc.3 lot I: held outputs at quit (QIS-04), per-row decoding (QIS-05), newer schema (QIS-08), filter pre-flight (QIS-16).
// No GPU, no engine, no network, no real library: temporary directories and the in-memory catalogue only.

// MARK: - QIS-04: the quit decision and the empty generation row

final class QuitGuardTests: XCTestCase {
    func testPromptTable() {
        let cases: [(running: Int, held: Int, message: String?, detailEnds: String?)] = [
            (0, 0, nil, nil),
            (3, 0, nil, nil),
            (0, 1, "1 result is hidden by the content filter", "Quitting discards it. A hidden result is saved only once you show it."),
            (0, 4, "4 results are hidden by the content filter", "Quitting discards them. A hidden result is saved only once you show it."),
            (1, 2, "2 results are hidden by the content filter", " The generation in progress is stopped."),
            (2, 1, "1 result is hidden by the content filter", " The 2 generations in progress are stopped."),
        ]
        for c in cases {
            let p = QuitGuard.prompt(runningJobs: c.running, heldCount: c.held)
            XCTAssertEqual(p?.message, c.message, "running \(c.running), held \(c.held)")
            if let end = c.detailEnds { XCTAssertTrue(p?.detail.hasSuffix(end) ?? false, "\(String(describing: p?.detail))") }
        }
    }

    func testEmptyCompletedGenerationSaysWhy() {
        func gen(_ status: GenerationStatus, images: Int, clips: Int) -> Generation {
            Generation(id: "g", projectID: "p", groupID: "g", prompt: "x", modelID: "krea-2-turbo", kind: "txt2img", n: 1, width: 64, height: 64,
                       steps: 1, params: GenerationParams(), seeds: [1], status: status, createdAt: 1,
                       images: (0..<images).map { StoredImage(generationID: "g", position: $0, filename: "f\($0).png", seed: 1, width: 64, height: 64) },
                       clips: (0..<clips).map { StoredClip(generationID: "g", position: $0, filename: "c\($0).mp4", posterFilename: nil, seed: 1, width: 64, height: 64, frames: 9, fps: 24, duration: 1, hasAudio: false) })
        }
        XCTAssertEqual(EmptyGenerationNote.text(for: gen(.completed, images: 0, clips: 0)), EmptyGenerationNote.text)
        XCTAssertNil(EmptyGenerationNote.text(for: gen(.completed, images: 1, clips: 0)))
        XCTAssertNil(EmptyGenerationNote.text(for: gen(.completed, images: 0, clips: 1)))
        XCTAssertNil(EmptyGenerationNote.text(for: gen(.running, images: 0, clips: 0)))
        XCTAssertNil(EmptyGenerationNote.text(for: gen(.failed, images: 0, clips: 0)))
    }

    func testUnreadableNoteWording() {
        XCTAssertNil(UnreadableItemsNote.text(count: 0))
        XCTAssertEqual(UnreadableItemsNote.text(count: 1), "1 item could not be read by this version of Quantum Image Studio.")
        XCTAssertEqual(UnreadableItemsNote.text(count: 3), "3 items could not be read by this version of Quantum Image Studio.")
    }
}

// MARK: - The runtime callers (AppModel)

@MainActor
final class RC3LotIAppTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-rc3i-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    private func makeApp(_ env: TestStoreEnv, bypass: Bool = false) throws -> AppModel {
        let paths = Paths(root: tmp.appendingPathComponent("data"), quarantineDir: tmp.appendingPathComponent("held"))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        app.queue.contentFilterBypass = bypass
        return app
    }

    private func hold(_ app: AppModel, count: Int) throws {
        let project = try app.store.createProject(title: "P")
        let g = try app.store.appendGeneration(projectID: project.id, prompt: "x", modelID: "krea-2-turbo", kind: "txt2img", n: count, width: 64, height: 64,
                                               steps: 1, params: GenerationParams(), seeds: Array(repeating: 1, count: count), createdAt: 1)
        for i in 0..<count {
            app.store.holdImage(generationID: g.id, position: i, filename: "h\(i).png", seed: 1, width: 64, height: 64, reason: .flagged)
        }
    }

    func testQuitAsksWhenAnOutputIsHeldAndOnlyThen() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }

        var asked: [QuitPrompt] = []
        XCTAssertEqual(app.terminateReply(ask: { asked.append($0); return true }), .terminateNow)
        XCTAssertTrue(asked.isEmpty, "nothing is held: no question")

        try hold(app, count: 2)
        XCTAssertEqual(app.store.held.count, 2)
        XCTAssertEqual(app.terminateReply(ask: { asked.append($0); return false }), .terminateCancel, "Cancel keeps the app open")
        XCTAssertEqual(asked.map(\.message), ["2 results are hidden by the content filter"])
        XCTAssertEqual(app.store.held.count, 2, "Cancel discards nothing")

        XCTAssertEqual(app.terminateReply(ask: { asked.append($0); return true }), .terminateNow, "Quit goes on")
        XCTAssertEqual(asked.count, 2)
    }

    private func submitKrea(_ app: AppModel, env: TestStoreEnv) throws {
        try app.queue.pause()
        app.selectModel("krea-2-turbo")
        app.prompt = "a red mug"
        app.submitGenerate()
    }

    func testFilterPreflightStopsAJobOfARequiredModelWhenTheFilterIsMissing() async throws {
        let env = try await TestStoreEnv.make(includeContentFilter: true); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try submitKrea(app, env: env)
        XCTAssertEqual(app.toast, FilterPreflight.sentence)
        XCTAssertTrue(app.showModels, "the existing install path opens the Models sheet on the filter")
        XCTAssertEqual(app.models.focus?.target, ContentFilterPolicy.storeModelID)
        XCTAssertTrue(try app.store.listActiveGenerations().isEmpty, "nothing is queued")
    }

    func testFilterPreflightLetsTheJobThroughWhenTheFilterIsInstalled() async throws {
        let env = try await TestStoreEnv.make(includeContentFilter: true); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install(ContentFilterPolicy.storeModelID)
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try submitKrea(app, env: env)
        XCTAssertEqual(try app.store.listActiveGenerations().count, 1)
        XCTAssertNotEqual(app.toast, FilterPreflight.sentence)
    }

    func testFilterPreflightDoesNotTouchAModelThatDoesNotRequireTheFilter() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("qwen-image-2.1")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        app.selectModel("qwen-image-2.1")
        app.prompt = "a red mug"
        app.submitGenerate()
        XCTAssertEqual(try app.store.listActiveGenerations().count, 1)
    }

    func testFilterPreflightCoversVariationAndTheRestoredQueue() async throws {
        let env = try await TestStoreEnv.make(includeContentFilter: true); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        let project = try app.store.createProject(title: "P")
        let source = try app.store.appendGeneration(projectID: project.id, prompt: "x", modelID: "krea-2-turbo", kind: "txt2img", n: 1, width: 64, height: 64,
                                                    steps: 2, params: GenerationParams(), seeds: [1], createdAt: 1)
        // Retry / duplicate path: a variation of an earlier generation (the source row itself is a waiting row of the paused queue).
        let waitingBefore = try app.store.listActiveGenerations().count
        XCTAssertNil(app.vary(from: source))
        XCTAssertEqual(app.toast, FilterPreflight.sentence)
        XCTAssertEqual(try app.store.listActiveGenerations().count, waitingBefore, "the variation was not queued")

        // Queue restore path: a waiting job (left by the last session) keeps the queue paused when its model needs the missing filter.
        app.showModels = false
        _ = try app.store.appendGeneration(projectID: project.id, prompt: "y", modelID: "krea-2-turbo", kind: "txt2img", n: 1, width: 64, height: 64,
                                           steps: 2, params: GenerationParams(), seeds: [2], createdAt: 2)
        app.queuePaused = true
        app.togglePause()
        XCTAssertTrue(app.queue.isPaused, "the restored queue does not start")
        XCTAssertTrue(app.queuePaused)
        XCTAssertTrue(app.showModels)
    }
}

final class FilterPreflightDecisionTests: XCTestCase {
    func testTable() {
        typealias A = ModelSource.Availability
        let cases: [(String, ModelFamily?, A, Bool, FilterPreflight)] = [
            ("krea-2-turbo", .krea2, .notInstalled, false, .installFilterFirst),
            ("krea-2-turbo", .krea2, .notPublished, false, .proceed),
            ("flux-3-image-klein", .flux3, .notInstalled, false, .installFilterFirst),
            ("ideogram-4.6-dev", .ideogram46, .notInstalled, false, .installFilterFirst),
            ("some-future-krea", .krea2, .notInstalled, false, .installFilterFirst),
            ("qwen-image-2.1", .qwen21, .notInstalled, false, .proceed),
            ("krea-2-turbo", .krea2, .notInstalled, true, .proceed),
        ]
        for (id, family, availability, bypass, expected) in cases {
            XCTAssertEqual(FilterPreflight.decide(modelID: id, family: family, filter: availability, bypass: bypass), expected, "\(id) \(availability) bypass \(bypass)")
        }
        XCTAssertEqual(FilterPreflight.decide(modelID: "other", family: nil, manifestRequires: true, filter: .notInstalled, bypass: false), .installFilterFirst)
    }
}

// MARK: - QIS-05 / QIS-08: a library with rows or a schema this version cannot read

final class LibraryResilienceTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-rc3i-db-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    private func sql(_ paths: Paths, _ statements: [String]) throws {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(paths.databaseURL.path, &db), SQLITE_OK)
        defer { sqlite3_close(db) }
        for s in statements {
            var err: UnsafeMutablePointer<CChar>?
            XCTAssertEqual(sqlite3_exec(db, s, nil, nil, &err), SQLITE_OK, err.map { String(cString: $0) } ?? s)
        }
    }

    private func rows(_ paths: Paths) throws -> [[String]] {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(paths.databaseURL.path, &db, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { sqlite3_close(db) }
        var stmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, "SELECT id, status, params, seeds, kind, model_id FROM generations ORDER BY id;", -1, &stmt, nil), SQLITE_OK)
        defer { sqlite3_finalize(stmt) }
        var out: [[String]] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            out.append((0..<6).map { sqlite3_column_text(stmt, Int32($0)).map { String(cString: $0) } ?? "" })
        }
        return out
    }

    private func insert(project: String, id: String, status: String, params: String = "{}", seeds: String = "[1]", kind: String = "txt2img", createdAt: Int) -> String {
        "INSERT INTO generations (id, project_id, group_id, prompt, model_id, kind, n, width, height, steps, params, seeds, status, created_at) VALUES ('\(id)', '\(project)', '\(id)', 'prompt \(id)', 'krea-2-turbo', '\(kind)', 1, 64, 64, 2, '\(params)', '\(seeds)', '\(status)', \(createdAt));"
    }

    func testUnreadableRowsAreSkippedCountedAndLeftUntouched() throws {
        let paths = Paths(root: tmp.appendingPathComponent("lib"))
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "P")
        store.close()
        let pid = project.id
        // The status column has a CHECK constraint in this schema; a newer build may have widened it, so the test switches the check off
        // for its own connection to plant a row as that build would have written it.
        try sql(paths, [
            "PRAGMA ignore_check_constraints = ON;",
            insert(project: pid, id: "a-ok", status: "completed", createdAt: 1),
            insert(project: pid, id: "b-unknown-status", status: "teleported", createdAt: 2),
            insert(project: pid, id: "c-truncated-params", status: "completed", params: "{\"aspect\": \"1:1\", \"sampl", createdAt: 3),
            insert(project: pid, id: "d-unknown-kind", status: "completed", kind: "hologram", createdAt: 4),          // a kind is free text: readable
            insert(project: pid, id: "e-bad-seeds", status: "queued", seeds: "[1, \"x\"", createdAt: 5),
            insert(project: pid, id: "f-queued-ok", status: "queued", createdAt: 6),
            insert(project: pid, id: "g-bad-enum", status: "completed", params: "{\"video_decoder\": \"balanced-from-the-future\"}", createdAt: 7),
        ])
        let before = try rows(paths)
        XCTAssertEqual(before.count, 7)
        XCTAssertEqual(before.map { $0[0] }, ["a-ok", "b-unknown-status", "c-truncated-params", "d-unknown-kind", "e-bad-seeds", "f-queued-ok", "g-bad-enum"])

        let reopened = try Store(paths: paths)
        defer { reopened.close() }
        let report = try reopened.listGenerationGroupsReport(projectID: pid)
        XCTAssertEqual(report.groups.flatMap(\.generations).map(\.id), ["a-ok", "d-unknown-kind", "f-queued-ok"], "the readable rows, in order")
        XCTAssertEqual(report.unreadable, 4, "unknown status, truncated params JSON, truncated seeds JSON, unknown enum value")
        let readable = report.groups.flatMap(\.generations).map(\.id)
        XCTAssertEqual(try reopened.listGenerationGroups(projectID: pid).flatMap(\.generations).map(\.id), readable)

        // The queue sees the readable queued row; the unreadable queued row does not stop it.
        XCTAssertEqual(try reopened.listQueuedGenerations().map(\.id), ["f-queued-ok"])
        XCTAssertEqual(try reopened.listActiveGenerations().map(\.id), ["f-queued-ok"])
        XCTAssertEqual(try reopened.nextQueuedGeneration()?.id, "f-queued-ok")

        reopened.close()
        XCTAssertEqual(try rows(paths), before, "no row was deleted or rewritten")
    }

    func testALibraryOfANewerSchemaIsRefusedUntouched() throws {
        let paths = Paths(root: tmp.appendingPathComponent("lib2"))
        let store = try Store(paths: paths)
        _ = try store.createProject(title: "P")
        store.close()
        let newer = Store.latestSchemaVersion + 1
        try sql(paths, ["PRAGMA user_version = \(newer);"])
        let before = try Data(contentsOf: paths.databaseURL)
        let sidecars = ["-wal", "-shm"].map { FileManager.default.fileExists(atPath: paths.databaseURL.path + $0) }

        XCTAssertThrowsError(try Store(paths: paths)) { error in
            XCTAssertEqual(error as? QISCore.StoreError, .newerSchema(found: newer, known: Store.latestSchemaVersion))
            XCTAssertEqual(error.localizedDescription, "This library was last opened by a newer version of Quantum Image Studio. Update the app to open it.")
        }
        XCTAssertEqual(try Data(contentsOf: paths.databaseURL), before, "the refused library is byte-for-byte unchanged")
        XCTAssertEqual(["-wal", "-shm"].map { FileManager.default.fileExists(atPath: paths.databaseURL.path + $0) }, sidecars, "no journal file appeared")

        // The same schema as this build still opens.
        try sql(paths, ["PRAGMA user_version = \(Store.latestSchemaVersion);"])
        let ok = try Store(paths: paths)
        ok.close()
    }

    @MainActor
    func testNewerLibraryTakesTheExistingTemporaryLibraryPathWithTheSentence() throws {
        let paths = Paths(root: tmp.appendingPathComponent("lib3"))
        let store = try Store(paths: paths)
        store.close()
        try sql(paths, ["PRAGMA user_version = \(Store.latestSchemaVersion + 1);"])
        let opened = AppModel.openStoreOrFallback(paths: paths)
        defer { try? FileManager.default.removeItem(at: opened.store.paths.root) }
        let message = try XCTUnwrap(opened.error)
        XCTAssertTrue(message.hasPrefix("This library was last opened by a newer version of Quantum Image Studio. Update the app to open it."), message)
        XCTAssertNotEqual(opened.store.paths.root, paths.root)
    }
}
