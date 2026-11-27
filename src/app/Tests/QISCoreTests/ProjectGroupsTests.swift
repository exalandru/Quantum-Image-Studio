import Foundation
import QISCore
import XCTest

final class ProjectGroupsTests: XCTestCase {
    private func makeGen(
        id: String,
        groupID: String? = nil,
        prompt: String = "a fox in the snow",
        rewrittenPrompt: String? = nil,
        modelID: String = "krea-2-turbo",
        kind: String = "txt2img",
        n: Int = 1,
        width: Int = 512,
        height: Int = 512,
        steps: Int = 8,
        status: GenerationStatus = .completed,
        error: String? = nil,
        images: [StoredImage] = []
    ) -> Generation {
        Generation(
            id: id,
            projectID: "p1",
            groupID: groupID ?? id,
            prompt: prompt,
            rewrittenPrompt: rewrittenPrompt,
            modelID: modelID,
            kind: kind,
            n: n,
            width: width,
            height: height,
            steps: steps,
            seeds: images.map(\.seed),
            status: status,
            error: error,
            createdAt: 1,
            startedAt: 1,
            finishedAt: status.isTerminal ? 2 : nil,
            images: images
        )
    }

    /// Ported from QDS `PlaygroundApp.lighttable.test.tsx`:
    /// An upscale joins its source lineage; its `ProjectGroupImage` must carry its own model/size/steps
    /// while inheriting the root's prompt and rewrittenPrompt.
    func testUpscaleCarriesOwnFactsAndRootPrompt() {
        let g1 = makeGen(
            id: "g1",
            groupID: "g1",
            prompt: "a fox in the snow",
            rewrittenPrompt: "a red fox curled in deep powder",
            modelID: "qwen-image-2512",
            kind: "txt2img",
            n: 2,
            width: 512,
            height: 512,
            steps: 6,
            images: [
                StoredImage(generationID: "g1", position: 0, filename: "f1.png", seed: 1, width: 512, height: 512),
                StoredImage(generationID: "g1", position: 1, filename: "f2.png", seed: 2, width: 512, height: 512),
            ]
        )
        let g2 = makeGen(
            id: "g2",
            groupID: "g1",
            prompt: "a fox in the snow",
            modelID: "realesrgan-x4plus",
            kind: "upscale",
            n: 1,
            width: 4096,
            height: 4096,
            steps: 0,
            images: [
                StoredImage(generationID: "g2", position: 0, filename: "f2-up.png", seed: 2, width: 4096, height: 4096),
            ]
        )

        let groups = ProjectGroups.groups(from: [g1, g2])
        XCTAssertEqual(groups.count, 1)
        XCTAssertEqual(groups[0].requested, 3)
        XCTAssertEqual(groups[0].images.map(\.storedImage.filename), ["f1.png", "f2.png", "f2-up.png"])

        let upscaled = groups[0].images[2]
        XCTAssertEqual(upscaled.generation.modelID, "realesrgan-x4plus")
        XCTAssertEqual(upscaled.width, 4096)
        XCTAssertEqual(upscaled.height, 4096)
        XCTAssertEqual(upscaled.generation.steps, 0)
        XCTAssertEqual(upscaled.root.prompt, "a fox in the snow")
        XCTAssertEqual(upscaled.root.rewrittenPrompt, "a red fox curled in deep powder")
    }

    /// Pending slots: queued/running emit `n - images.count` slots, only the first carriesStatus & live.
    func testPendingSlotsForRunningBatch() {
        let running = makeGen(
            id: "run1",
            n: 3,
            width: 1024,
            height: 576,
            status: .running,
            images: [
                StoredImage(generationID: "run1", position: 0, filename: "r1.png", seed: 10, width: 1024, height: 576),
            ]
        )

        let groups = ProjectGroups.groups(from: [running])
        XCTAssertEqual(groups.count, 1)
        XCTAssertEqual(groups[0].pending.count, 2)

        XCTAssertEqual(groups[0].pending[0].index, 2)
        XCTAssertTrue(groups[0].pending[0].live)
        XCTAssertTrue(groups[0].pending[0].carriesStatus)

        XCTAssertEqual(groups[0].pending[1].index, 3)
        XCTAssertFalse(groups[0].pending[1].live)
        XCTAssertFalse(groups[0].pending[1].carriesStatus)

        // Gallery shows both owed slots + the completed image; Light Table shows 1 carriesStatus pending frame + 1 image.
        let gallery = ProjectGroups.galleryTiles(from: groups, newestFirst: true)
        XCTAssertEqual(gallery.count, 3)

        let frames = ProjectGroups.lightTableFrames(from: groups, newestFirst: true)
        XCTAssertEqual(frames.count, 2)
    }

    /// Newest-first ordering for Gallery and Light Table.
    func testNewestFirstOrdering() {
        let g1 = makeGen(
            id: "g1",
            prompt: "first",
            images: [StoredImage(generationID: "g1", position: 0, filename: "a.png", seed: 1)]
        )
        let g2 = makeGen(
            id: "g2",
            prompt: "second",
            images: [StoredImage(generationID: "g2", position: 0, filename: "b.png", seed: 2)]
        )
        let groups = ProjectGroups.groups(from: [g1, g2])

        let tiles = ProjectGroups.galleryTiles(from: groups, newestFirst: true)
        XCTAssertEqual(tiles.map(\.id), ["img:b.png", "img:a.png"])

        let frames = ProjectGroups.lightTableFrames(from: groups, newestFirst: true)
        XCTAssertEqual(frames.map(\.id), ["b.png", "a.png"])
    }

    /// Ported from QDS `PlaygroundApp.lighttable.test.tsx`:
    /// - Failed runs do not preempt finished pictures on the stage.
    /// - A genuinely running/queued run DOES preempt when nothing is held.
    /// - A project with ONLY a failed run still shows the failure.
    func testLightTableDefaultFrameResolution() {
        let ok = makeGen(
            id: "g1",
            images: [StoredImage(generationID: "g1", position: 0, filename: "ok.png", seed: 1)]
        )
        let failed = makeGen(
            id: "g2",
            status: .failed,
            error: "Interrupted",
            images: []
        )
        let running = makeGen(
            id: "g3",
            status: .running,
            images: []
        )

        // Failed newest + finished older -> stage selects the finished image, not the failure.
        let framesWithFailure = ProjectGroups.lightTableFrames(
            from: ProjectGroups.groups(from: [ok, failed]),
            newestFirst: true
        )
        let idx1 = ProjectGroups.resolveLightTableIndex(frames: framesWithFailure, heldID: nil)
        XCTAssertEqual(idx1, 1)
        XCTAssertEqual(framesWithFailure[idx1!].id, "ok.png")

        // Only a failure -> stage falls back to index 0.
        let onlyFailure = ProjectGroups.lightTableFrames(
            from: ProjectGroups.groups(from: [failed]),
            newestFirst: true
        )
        XCTAssertEqual(ProjectGroups.resolveLightTableIndex(frames: onlyFailure, heldID: nil), 0)

        // Running newest + finished older -> stage prefers the running frame.
        let framesWithRunning = ProjectGroups.lightTableFrames(
            from: ProjectGroups.groups(from: [ok, running]),
            newestFirst: true
        )
        let idxRunning = ProjectGroups.resolveLightTableIndex(frames: framesWithRunning, heldID: nil)
        XCTAssertEqual(idxRunning, 0)
        XCTAssertTrue(framesWithRunning[idxRunning!].isInFlight)

        // Explicit heldID wins over default.
        let idxHeld = ProjectGroups.resolveLightTableIndex(frames: framesWithRunning, heldID: "ok.png")
        XCTAssertEqual(idxHeld, 1)
    }
}
