import XCTest
@testable import QISCore

final class StoreTests: XCTestCase {
    private func makeTempPaths() throws -> (URL, Paths) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-store-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return (root, Paths(root: root))
    }

    func testMigrationsFromEmptyDatabaseSetVersionAndWAL() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }

        let store = try Store(paths: paths)
        XCTAssertEqual(try store.schemaVersion(), Store.latestSchemaVersion)
        XCTAssertEqual(try store.journalMode().lowercased(), "wal")

        // Re-opening is idempotent
        store.close()
        let reopened = try Store(paths: paths)
        XCTAssertEqual(try reopened.schemaVersion(), Store.latestSchemaVersion)
    }

    func testProjectCRUDAndSummaryWithCoverAndCounts() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)

        let p1 = try store.createProject(title: nil, createdAt: 100)
        XCTAssertNil(p1.title)

        // Appending a generation auto-titles an untitled project
        let g1 = try store.appendGeneration(
            projectID: p1.id,
            prompt: "Golden hour over Kyoto rooftops",
            modelID: "krea-2-turbo",
            width: 1024,
            height: 1024,
            steps: 8,
            params: GenerationParams(sampler: "er_sde", stepsFromPreset: false),
            seeds: [11, 22],
            createdAt: 101
        )
        XCTAssertEqual(try store.getProject(id: p1.id)?.title, "Golden hour over Kyoto rooftops")

        try store.addImage(generationID: g1.id, position: 0, filename: "img0.png", seed: 11, width: 1024, height: 1024, now: 102)
        try store.addImage(generationID: g1.id, position: 1, filename: "img1.png", seed: 22, width: 1024, height: 1024, now: 103)

        let renamed = try store.renameProject(id: p1.id, title: "  Kyoto Study  ", now: 104)
        XCTAssertEqual(renamed?.title, "Kyoto Study")

        let summaries = try store.listProjects()
        XCTAssertEqual(summaries.count, 1)
        XCTAssertEqual(summaries[0].coverImage, "img1.png")
        XCTAssertEqual(summaries[0].generationCount, 1)
        XCTAssertEqual(summaries[0].imageCount, 2)
        XCTAssertTrue(summaries[0].isGenerating)
    }

    func testStatusTransitionsAllowedAndForbidden() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "Transitions")

        func newGen() throws -> Generation {
            try store.appendGeneration(
                projectID: project.id,
                prompt: "test",
                modelID: "krea-2-turbo",
                width: 1024,
                height: 1024,
                steps: 8,
                seeds: [1]
            )
        }

        // Valid: queued -> running -> completed
        let gComp = try newGen()
        let gCompRun = try store.transitionGeneration(id: gComp.id, to: .running, now: 200)
        XCTAssertEqual(gCompRun.status, .running)
        XCTAssertEqual(gCompRun.startedAt, 200)
        let gCompDone = try store.transitionGeneration(id: gComp.id, to: .completed, now: 210)
        XCTAssertEqual(gCompDone.status, .completed)
        XCTAssertEqual(gCompDone.finishedAt, 210)

        // Valid: queued -> running -> failed
        let gFail = try newGen()
        try store.transitionGeneration(id: gFail.id, to: .running, now: 201)
        let gFailDone = try store.transitionGeneration(id: gFail.id, to: .failed, error: "OOM", now: 211)
        XCTAssertEqual(gFailDone.status, .failed)
        XCTAssertEqual(gFailDone.error, "OOM")

        // Valid: queued -> running -> cancelled
        let gCanc = try newGen()
        try store.transitionGeneration(id: gCanc.id, to: .running, now: 202)
        let gCancDone = try store.transitionGeneration(id: gCanc.id, to: .cancelled, now: 212)
        XCTAssertEqual(gCancDone.status, .cancelled)

        // Valid: queued -> cancelled directly (cancel before running)
        let gCancQueued = try newGen()
        let gCancQueuedDone = try store.transitionGeneration(id: gCancQueued.id, to: .cancelled, now: 213)
        XCTAssertEqual(gCancQueuedDone.status, .cancelled)
        XCTAssertEqual(gCancQueuedDone.finishedAt, 213)

        // Forbidden from queued: completed, failed, queued
        let gQ = try newGen()
        for bad: GenerationStatus in [.completed, .failed, .queued] {
            XCTAssertThrowsError(try store.transitionGeneration(id: gQ.id, to: bad)) { err in
                XCTAssertEqual(err as? StoreError, .invalidStatusTransition(from: .queued, to: bad))
            }
        }

        // Forbidden from running: queued, running
        let gR = try newGen()
        try store.transitionGeneration(id: gR.id, to: .running)
        for bad: GenerationStatus in [.queued, .running] {
            XCTAssertThrowsError(try store.transitionGeneration(id: gR.id, to: bad)) { err in
                XCTAssertEqual(err as? StoreError, .invalidStatusTransition(from: .running, to: bad))
            }
        }

        // Forbidden from terminal states
        for (terminalGen, terminalStatus) in [(gCompDone, GenerationStatus.completed), (gFailDone, .failed), (gCancDone, .cancelled)] {
            for target in GenerationStatus.allCases {
                XCTAssertThrowsError(try store.transitionGeneration(id: terminalGen.id, to: target)) { err in
                    XCTAssertEqual(err as? StoreError, .invalidStatusTransition(from: terminalStatus, to: target))
                }
            }
        }
    }

    func testRestoreInterruptedQueueRequeuesRunningAtTheHeadAndKeepsOtherStates() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }
        try paths.ensureDirectories()
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "Crash Recovery")
        func add(_ prompt: String, kind: String = "txt2img", createdAt: Double) throws -> Generation {
            try store.appendGeneration(
                projectID: project.id, prompt: prompt, modelID: "krea-2-turbo", kind: kind, n: 2, width: 1024, height: 1024, steps: 8,
                seeds: [1, 2], createdAt: createdAt)
        }
        let done = try add("done", createdAt: 1)
        try store.transitionGeneration(id: done.id, to: .running)
        try store.transitionGeneration(id: done.id, to: .completed)
        let failed = try add("failed", createdAt: 2)
        try store.transitionGeneration(id: failed.id, to: .running)
        try store.transitionGeneration(id: failed.id, to: .failed, error: "boom")
        let running = try add("running", createdAt: 3)
        let waitingA = try add("waiting a", createdAt: 4)
        let waitingB = try add("waiting b", createdAt: 5)
        let legacy = try add("old upscale", kind: "upscale", createdAt: 6)
        // A reorder moved a waiting job ahead of the running one.
        try store.moveQueuedGenerationUp(id: waitingB.id)
        try store.moveQueuedGenerationUp(id: waitingB.id)
        try store.transitionGeneration(id: running.id, to: .running)
        // One finished image of the running job, with its files.
        try Data("png".utf8).write(to: paths.imageURL("partial.png"))
        try Data("png".utf8).write(to: paths.thumbnailURL("partial.png"))
        try store.addImage(generationID: running.id, position: 0, filename: "partial.png", seed: 1)

        let result = try store.restoreInterruptedQueue(now: 500)
        XCTAssertEqual(result, Store.QueueRestoration(waiting: 3, legacyFailed: 1))

        XCTAssertEqual(try store.getGeneration(id: done.id)?.status, .completed)
        XCTAssertEqual(try store.getGeneration(id: failed.id)?.status, .failed)
        XCTAssertEqual(try store.getGeneration(id: failed.id)?.error, "boom")
        XCTAssertEqual(try store.getGeneration(id: legacy.id)?.status, .failed)
        XCTAssertEqual(try store.getGeneration(id: legacy.id)?.error, Store.upscaleMovedErrorMessage)
        let restored = try XCTUnwrap(store.getGeneration(id: running.id))
        XCTAssertEqual(restored.status, .queued)
        XCTAssertNil(restored.error)
        XCTAssertNil(restored.startedAt)
        XCTAssertTrue(restored.images.isEmpty, "partial results are discarded")
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.imageURL("partial.png").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.thumbnailURL("partial.png").path))
        XCTAssertEqual(try store.listActiveGenerations().map(\.id), [running.id, waitingB.id, waitingA.id])
        XCTAssertEqual(try store.nextQueuedGeneration()?.id, running.id)
        XCTAssertEqual(try store.restoreInterruptedQueue(now: 600), Store.QueueRestoration(waiting: 3, legacyFailed: 0), "idempotent")
    }

    func testListGenerationGroupsPreservesCreationOrder() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let p = try store.createProject(title: "Groups")
        let other = try store.createProject(title: "Other")

        let g1 = try store.appendGeneration(
            projectID: p.id, prompt: "first", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [1], createdAt: 10
        )
        let g2 = try store.appendGeneration(
            projectID: p.id, prompt: "second", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [2], createdAt: 20
        )
        let g1Variation = try store.appendGeneration(
            projectID: p.id, groupID: g1.groupID, prompt: "first refined", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [3], createdAt: 30
        )

        // Grafting onto another project's group is rejected
        XCTAssertThrowsError(
            try store.appendGeneration(
                projectID: other.id, groupID: g1.groupID, prompt: "hijack", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [4]
            )
        ) { err in
            XCTAssertEqual(err as? StoreError, .groupNotInProject(groupID: g1.groupID, projectID: other.id))
        }

        let groups = try store.listGenerationGroups(projectID: p.id)
        XCTAssertEqual(groups.count, 2)
        XCTAssertEqual(groups[0].groupID, g1.groupID)
        XCTAssertEqual(groups[0].generations.map(\.id), [g1.id, g1Variation.id])
        XCTAssertEqual(groups[1].groupID, g2.groupID)
        XCTAssertEqual(groups[1].generations.map(\.id), [g2.id])
    }

    func testCascadeDeletesRemoveRowsAndFiles() throws {
        let (root, paths) = try makeTempPaths()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try Store(paths: paths)
        let fm = FileManager.default

        func touchImageAndThumb(_ name: String) throws {
            try Data([1, 2, 3]).write(to: paths.imageURL(name))
            try Data([4, 5, 6]).write(to: paths.thumbnailURL(name))
        }

        let p = try store.createProject(title: "Delete Me")
        let g1 = try store.appendGeneration(
            projectID: p.id, prompt: "g1", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [1, 2], contextImage: "ctx1.png"
        )
        try touchImageAndThumb("ctx1.png")
        try store.addImage(generationID: g1.id, position: 0, filename: "g1_0.png", seed: 1)
        try touchImageAndThumb("g1_0.png")
        try store.addImage(generationID: g1.id, position: 1, filename: "g1_1.png", seed: 2)
        try touchImageAndThumb("g1_1.png")

        let g2 = try store.appendGeneration(
            projectID: p.id, prompt: "g2", modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [3], contextImage: "ctx2.png"
        )
        try touchImageAndThumb("ctx2.png")
        try store.addImage(generationID: g2.id, position: 0, filename: "g2_0.png", seed: 3)
        try touchImageAndThumb("g2_0.png")

        // 1. deleteImage removes only g1_0.png and its thumbnail
        XCTAssertTrue(try store.deleteImage(generationID: g1.id, position: 0))
        XCTAssertFalse(fm.fileExists(atPath: paths.imageURL("g1_0.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.thumbnailURL("g1_0.png").path))
        XCTAssertTrue(fm.fileExists(atPath: paths.imageURL("g1_1.png").path))

        // 2. deleteGeneration removes g1's remaining image, context_image, and thumbnails
        XCTAssertTrue(try store.deleteGeneration(id: g1.id))
        XCTAssertNil(try store.getGeneration(id: g1.id))
        XCTAssertFalse(fm.fileExists(atPath: paths.imageURL("g1_1.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.thumbnailURL("g1_1.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.imageURL("ctx1.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.thumbnailURL("ctx1.png").path))
        XCTAssertTrue(fm.fileExists(atPath: paths.imageURL("g2_0.png").path))

        // 3. deleteProject cascades g2 and removes g2's files
        XCTAssertTrue(try store.deleteProject(id: p.id))
        XCTAssertNil(try store.getProject(id: p.id))
        XCTAssertNil(try store.getGeneration(id: g2.id))
        XCTAssertFalse(fm.fileExists(atPath: paths.imageURL("g2_0.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.thumbnailURL("g2_0.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.imageURL("ctx2.png").path))
        XCTAssertFalse(fm.fileExists(atPath: paths.thumbnailURL("ctx2.png").path))

        // Deleting non-existent project returns false
        XCTAssertFalse(try store.deleteProject(id: "does-not-exist"))
    }

    func testSearchProjectsAndQueueReorderAndActiveListing() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-store-ui-queries-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = try Store(paths: Paths(root: dir))
        let p1 = try store.createProject(title: "Synthwave")
        let p2 = try store.createProject(title: "Landscapes")
        _ = try store.appendGeneration(
            id: "g1", projectID: p1.id, prompt: "Tokyo night bridge neon",
            modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [1], createdAt: 101
        )
        _ = try store.appendGeneration(
            id: "g2", projectID: p2.id, prompt: "Alpine lake at sunrise",
            modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [2], createdAt: 201
        )
        _ = try store.appendGeneration(
            id: "g3", projectID: p2.id, prompt: "Desert dunes at dusk",
            modelID: "krea-2-turbo", width: 1024, height: 1024, steps: 8, seeds: [3], createdAt: 202
        )

        // Search by title and by prompt text
        XCTAssertEqual(try store.projectIDsMatching(query: "synth"), Set([p1.id]))
        XCTAssertEqual(try store.projectIDsMatching(query: "tokyo"), Set([p1.id]))
        XCTAssertEqual(try store.projectIDsMatching(query: "sunrise"), Set([p2.id]))
        XCTAssertEqual(try store.projectIDsMatching(query: "nomatch"), Set())

        // Transition g1 to running; active list puts running first, then queued FIFO
        _ = try store.transitionGeneration(id: "g1", to: .running, now: 300)
        XCTAssertEqual(try store.listActiveGenerations().map(\.id), ["g1", "g2", "g3"])

        // Move g3 up ahead of g2
        XCTAssertTrue(try store.moveQueuedGenerationUp(id: "g3"))
        XCTAssertEqual(try store.listQueuedGenerations().map(\.id), ["g3", "g2"])
        XCTAssertEqual(try store.listActiveGenerations().map(\.id), ["g1", "g3", "g2"])

        // Moving the first queued item up is a no-op
        XCTAssertFalse(try store.moveQueuedGenerationUp(id: "g3"))
    }
}
