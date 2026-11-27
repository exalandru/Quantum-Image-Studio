import CoreGraphics
import ImageIO
import XCTest
@testable import QISCore

final class RealEngineIntegrationTests: XCTestCase {
    private static func repoRootURL() -> URL {
        // src/app/Tests/QISCoreTests/RealEngineIntegrationTests.swift -> repo root is 4 levels up
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // QISCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // app
            .deletingLastPathComponent() // src
            .deletingLastPathComponent() // repo root
    }

    private static func builtEngineURL() -> URL {
        repoRootURL().appendingPathComponent("src/engine/.build/release/qis-engine", isDirectory: false)
    }

    func testRealKrea2BatchAndCancelRecovery() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path); build src/engine release first")
        }

        let defaultSettings = Settings()
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let resolved = WeightsResolver.resolve(model: krea, settings: defaultSettings)
        guard resolved.isRunnable else {
            let missing = resolved.missingFiles.map(\.relativePath).joined(separator: ", ")
            throw XCTSkip("Krea 2 Turbo weights absent (\(missing)); skipping real-engine integration test")
        }

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-e2e-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot)
        try paths.ensureDirectories()
        try defaultSettings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)
        try queue.start()

        let project = try store.createProject(title: "Real Krea 2 Integration")

        // Track encode stages for the n=2 job to verify it ran as ONE request (encoded once).
        let stageLock = NSLock()
        var n2EncodeStages = 0
        var n2JobID = ""

        var cancelJobID = ""
        let cancelStep1 = expectation(description: "cancelable job reached step 1")
        cancelStep1.assertForOverFulfill = false

        queue.addProgressObserver { p in
            guard let p else { return }
            if p.generationID == n2JobID && p.stage == .encode && p.step == 0 {
                stageLock.lock()
                n2EncodeStages += 1
                stageLock.unlock()
            }
            if p.generationID == cancelJobID && p.step >= 1 {
                cancelStep1.fulfill()
            }
        }

        // 1. Enqueue 2 Krea 2 jobs: 512x512, 4 steps, n=1 and n=2
        let tStart = CFAbsoluteTimeGetCurrent()
        let g1 = try store.appendGeneration(
            projectID: project.id,
            prompt: "a red ceramic teapot on a wooden table, studio lighting",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [1001],
            createdAt: 10
        )
        let g2 = try store.appendGeneration(
            projectID: project.id,
            prompt: "a calm alpine lake at sunrise, misty mountains",
            modelID: "krea-2-turbo",
            n: 2,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [2001],
            createdAt: 20
        )
        n2JobID = g2.id

        try queue.enqueue(g1)
        try queue.enqueue(g2)
        await queue.waitUntilIdle()
        let batchElapsed = CFAbsoluteTimeGetCurrent() - tStart

        // Verify 3 images on disk, completed rows, seeds, thumbnails, single engine start, n=2 = 1 request
        let r1 = try XCTUnwrap(store.getGeneration(id: g1.id))
        let r2 = try XCTUnwrap(store.getGeneration(id: g2.id))
        XCTAssertEqual(r1.status, .completed, "g1 error: \(r1.error ?? "none")")
        XCTAssertEqual(r2.status, .completed, "g2 error: \(r2.error ?? "none")")
        XCTAssertEqual(r1.seeds, [1001])
        XCTAssertEqual(r2.seeds, [2001, 2002])
        XCTAssertEqual(r1.images.count, 1)
        XCTAssertEqual(r2.images.count, 2)
        XCTAssertEqual(r1.images.map(\.seed), [1001])
        XCTAssertEqual(r2.images.map(\.seed), [2001, 2002])

        let allImages = r1.images + r2.images
        XCTAssertEqual(allImages.count, 3)
        for img in allImages {
            let imgURL = paths.imageURL(img.filename)
            let thumbURL = paths.thumbnailURL(img.filename)
            XCTAssertTrue(FileManager.default.fileExists(atPath: imgURL.path), "Missing image \(img.filename)")
            XCTAssertTrue(FileManager.default.fileExists(atPath: thumbURL.path), "Missing thumbnail for \(img.filename)")
            let src = try XCTUnwrap(CGImageSourceCreateWithURL(thumbURL as CFURL, nil))
            let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any])
            let tw = (props[kCGImagePropertyPixelWidth] as? Int) ?? 0
            let th = (props[kCGImagePropertyPixelHeight] as? Int) ?? 0
            XCTAssertGreaterThan(tw, 0)
            XCTAssertLessThanOrEqual(max(tw, th), ThumbnailGenerator.longestEdge)
        }

        XCTAssertEqual(host.starts, 1, "Engine process must be started once")
        let encodesForN2 = stageLock.withLock { n2EncodeStages }
        XCTAssertEqual(encodesForN2, 1, "n=2 job must be one engine request (prompt encoded once)")

        // 2. Cancel a running job and verify the next job still runs on the same engine process
        let tCancelStart = CFAbsoluteTimeGetCurrent()
        let gCancel = try store.appendGeneration(
            projectID: project.id,
            prompt: "a sprawling futuristic city in rain, neon reflections",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 8,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [3001],
            createdAt: 30
        )
        cancelJobID = gCancel.id

        let gFollowUp = try store.appendGeneration(
            projectID: project.id,
            prompt: "a minimalist white cube on gray paper",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [4001],
            createdAt: 40
        )

        try queue.enqueue(gCancel)
        try queue.enqueue(gFollowUp)

        await fulfillment(of: [cancelStep1], timeout: 60.0)
        try queue.cancel(id: gCancel.id)
        await queue.waitUntilIdle()
        let cancelElapsed = CFAbsoluteTimeGetCurrent() - tCancelStart

        let rCancel = try XCTUnwrap(store.getGeneration(id: gCancel.id))
        let rFollowUp = try XCTUnwrap(store.getGeneration(id: gFollowUp.id))
        XCTAssertEqual(rCancel.status, .cancelled, "Expected cancelled, got \(rCancel.status) err=\(rCancel.error ?? "nil")")
        XCTAssertEqual(rFollowUp.status, .completed, "Follow-up job failed: \(rFollowUp.error ?? "nil")")
        XCTAssertEqual(rFollowUp.images.count, 1)
        XCTAssertEqual(host.starts, 1, "Engine process must stay warm across cancel + recovery")

        print(String(
            format: "[RealEngineIntegration] batch(n=1+n=2, 512^2, 4 steps)=%.2fs cancel+recovery=%.2fs starts=%d",
            batchElapsed, cancelElapsed, host.starts
        ))

        await queue.shutdown()
    }
}
