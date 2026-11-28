import CoreGraphics
import ImageIO
import XCTest
@testable import QISCore

final class RealEngineIntegrationTests: XCTestCase {
    private static func repoRootURL() -> URL {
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

    /// Brief Q2 real-engine integration test:
    /// 1. Install Krea 2 Turbo at 8 bits from the read-only source cache into a temp models dir through the real `qis-engine` (no network).
    /// 2. Verify manifest SHA-256s and that the source cache is untouched.
    /// 3. Generate one 512x512 image with the installed converted model through the real `GenerationQueue`.
    func testRealInstallKrea2FromSourceCacheAndGenerate() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path); build src/engine release first")
        }

        let sourceCache = "$QUANTUM_DEV_DATA/AI Models/Diffusion"
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-q2-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let tempModelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(
            modelsDirectory: tempModelsDir.path,
            sourceCacheDirectory: sourceCache
        )

        guard let cached = WeightsResolver.resolveSourceCache(model: krea, settings: settings),
              cached.isComplete
        else {
            throw XCTSkip("Krea 2 Turbo source snapshot not present in \(sourceCache); skipping real install+generate test")
        }

        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))

        let installer = ModelInstaller(engine: host)
        let progressLock = NSLock()
        var sawConvertProgress = false

        let tInstallStart = CFAbsoluteTimeGetCurrent()
        let installed = try await installer.install(
            model: krea,
            bits: 8,
            settings: settings
        ) { prog in
            if prog.phase == .converting && prog.convertTensor > 0 {
                progressLock.withLock { sawConvertProgress = true }
            }
        }
        let installElapsed = CFAbsoluteTimeGetCurrent() - tInstallStart

        XCTAssertEqual(installed.modelID, "krea-2-turbo")
        XCTAssertEqual(installed.bits, 8)
        XCTAssertTrue(progressLock.withLock { sawConvertProgress }, "Expected convert_progress events from real engine")
        XCTAssertTrue(WeightsResolver.resolve(model: krea, settings: settings).isRunnable)
        XCTAssertTrue(
            WeightsResolver.resolveSourceCache(model: krea, settings: settings)?.isComplete == true,
            "Read-only source cache must remain untouched"
        )

        // Generate one 512x512 image using the converted model in the real GenerationQueue
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)
        try queue.start()

        let project = try store.createProject(title: "Real Q2 Converted Krea 2")
        let tGenStart = CFAbsoluteTimeGetCurrent()
        let gen = try store.appendGeneration(
            projectID: project.id,
            prompt: "a red ceramic teapot on a wooden table, studio lighting",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let genElapsed = CFAbsoluteTimeGetCurrent() - tGenStart

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "Generation failed: \(done.error ?? "none")")
        XCTAssertEqual(done.images.count, 1)
        let img = done.images[0]
        let imgURL = paths.imageURL(img.filename)
        let thumbURL = paths.thumbnailURL(img.filename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: imgURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: thumbURL.path))
        XCTAssertEqual(host.starts, 1, "Single engine process handles convert + generate")

        print(String(
            format: "[RealEngineQ2] convert(krea2 q8)=%.2fs bytes=%lld generate(512^2, 4 steps)=%.2fs starts=%d",
            installElapsed, installed.totalBytes, genElapsed, host.starts
        ))

        await queue.shutdown()
    }

    /// Brief P2 real-engine test 1: Krea 2 generation with Enhance on through the real `qis-engine` in `GenerationQueue`.
    func testRealEnhanceKrea2ThroughQueue() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path)")
        }
        let modelsDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/models", isDirectory: true)
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let settings = Settings(modelsDirectory: modelsDir.path)
        guard WeightsResolver.resolve(model: krea, settings: settings).isRunnable else {
            throw XCTSkip("Krea 2 Turbo converted weights not installed in \(modelsDir.path)")
        }
        guard Rewriter.isInstalled(in: modelsDir) else {
            throw XCTSkip("Gemma 4 E4B rewriter not installed in \(modelsDir.path)")
        }

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-p2-krea2-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let phaseLock = NSLock()
        var sawEnhancing = false
        var sawStep = false
        queue.addProgressObserver { prog in
            guard let prog else { return }
            phaseLock.withLock {
                if prog.isEnhancing { sawEnhancing = true }
                if !prog.isEnhancing && prog.step > 0 { sawStep = true }
            }
        }

        let proj = try store.createProject(title: "Real P2 Krea2 Enhance")
        let t0 = CFAbsoluteTimeGetCurrent()
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "a neon sign reading \"QUANTUM STUDIO\" in a rainy Tokyo alley",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let elapsed = CFAbsoluteTimeGetCurrent() - t0

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "Krea2 enhanced generation failed: \(done.error ?? "none")")
        let rewritten = try XCTUnwrap(done.rewrittenPrompt, "Expected rewrittenPrompt to be persisted")
        XCTAssertFalse(rewritten.isEmpty)
        XCTAssertTrue(rewritten.contains("QUANTUM STUDIO"), "Verbatim quoted text must be preserved: \(rewritten)")
        XCTAssertNil(done.rewriteError)
        XCTAssertEqual(done.images.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL(done.images[0].filename).path))
        XCTAssertTrue(phaseLock.withLock { sawEnhancing })
        XCTAssertTrue(phaseLock.withLock { sawStep })
        XCTAssertEqual(host.starts, 1)

        print(String(format: "[RealEngineP2-Krea2] total=%.2fs rewrittenLen=%d", elapsed, rewritten.count))
        await queue.shutdown()
    }

    /// Brief P2 real-engine test 2: Ideogram 4 generation with plain text prompt -> Gemma 4 E4B writes JSON caption
    /// -> Ideogram 4 8-bit renders PNG through the real `qis-engine` in `GenerationQueue`.
    func testRealEnhanceIdeogram4ThroughQueue() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path)")
        }
        let modelsDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/models", isDirectory: true)
        let ideo = try XCTUnwrap(Catalogue.model(id: "ideogram-4"))
        let settings = Settings(modelsDirectory: modelsDir.path)
        guard WeightsResolver.resolve(model: ideo, settings: settings).isRunnable else {
            throw XCTSkip("Ideogram 4 converted weights not installed in \(modelsDir.path)")
        }
        guard Rewriter.isInstalled(in: modelsDir) else {
            throw XCTSkip("Gemma 4 E4B rewriter not installed in \(modelsDir.path)")
        }

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-p2-ideo4-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Real P2 Ideogram4 Enhance")
        let t0 = CFAbsoluteTimeGetCurrent()
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "a vintage travel poster reading \"ZURICH EXPRESS\" with a red mountain train",
            modelID: "ideogram-4",
            n: 1,
            width: 512,
            height: 512,
            steps: 12,
            params: GenerationParams(preset: "V4_TURBO_12", enhance: true),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let elapsed = CFAbsoluteTimeGetCurrent() - t0

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "Ideogram4 enhanced generation failed: \(done.error ?? "none")")
        let caption = try XCTUnwrap(done.rewrittenPrompt, "Expected Ideogram 4 JSON caption in rewrittenPrompt")
        XCTAssertTrue(IdeogramCaptionHelper.isValidCaptionJSON(caption), "Caption must be valid Ideogram 4 JSON: \(caption)")
        XCTAssertTrue(caption.contains("ZURICH EXPRESS"))
        XCTAssertNil(done.rewriteError)
        XCTAssertEqual(done.images.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL(done.images[0].filename).path))
        XCTAssertEqual(host.starts, 1)

        print(String(format: "[RealEngineP2-Ideogram4] total=%.2fs captionLen=%d", elapsed, caption.count))
        await queue.shutdown()
    }

    /// Brief F1 real-engine smoke test: converts Fibo 2.0 (4-bit) into a temporary directory under
    /// `$QUANTUM_DEV_DATA/QIS/converted/fibo2/smoke-models`, runs one Turbo 512x512 generation through
    /// the real `qis-engine` in the real `GenerationQueue`, and deletes the temporary converted weights.
    func testRealFibo2TurboSmokeThroughQueue() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path); build src/engine release first")
        }

        let sourceCache = "$QUANTUM_DEV_DATA/AI Models/Diffusion"
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-f1-\(UUID().uuidString)", isDirectory: true)
        let tempModelsDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/fibo2/smoke-models", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: tempModelsDir)
        try FileManager.default.createDirectory(at: tempModelsDir, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: tempRoot)
            try? FileManager.default.removeItem(at: tempModelsDir)
        }

        let settings = Settings(
            modelsDirectory: tempModelsDir.path,
            sourceCacheDirectory: sourceCache
        )
        guard let cached = WeightsResolver.resolveSourceCache(model: fibo, settings: settings),
              cached.isComplete
        else {
            throw XCTSkip("Fibo 2.0 source snapshots not present in \(sourceCache); skipping smoke test")
        }

        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))

        let installer = ModelInstaller(engine: host)
        let tConv = CFAbsoluteTimeGetCurrent()
        let installed = try await installer.install(model: fibo, bits: 4, settings: settings)
        let convSec = CFAbsoluteTimeGetCurrent() - tConv
        XCTAssertEqual(installed.modelID, "fibo-2")
        XCTAssertEqual(installed.bits, 4)

        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Real F1 Fibo 2.0 Turbo Smoke")
        let tGen = CFAbsoluteTimeGetCurrent()
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "A red vintage bicycle leaning against a whitewashed Mediterranean wall in morning sunlight.",
            modelID: "fibo-2",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(variant: "turbo", guidance: 1.0, enhance: false),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let genSec = CFAbsoluteTimeGetCurrent() - tGen

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "Fibo 2.0 Turbo smoke failed: \(done.error ?? "none")")
        XCTAssertEqual(done.images.count, 1)
        let imgURL = paths.imageURL(done.images[0].filename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: imgURL.path))
        let imgData = try Data(contentsOf: imgURL)
        XCTAssertGreaterThan(imgData.count, 1024)
        print(String(format: "[RealEngineF1-Fibo2Turbo] convert=%.2fs generate=%.2fs bytes=%d", convSec, genSec, imgData.count))
        await queue.shutdown()
    }

    /// Brief M1 real-engine smoke test: converts MOSS-Image (4-bit) into a temporary directory under
    /// `$QUANTUM_DEV_DATA/QIS/converted/moss/smoke-models`, runs one 512x512 generation through the
    /// real `qis-engine` in the real `GenerationQueue`, and deletes the temporary converted weights.
    func testRealMossSmokeThroughQueue() async throws {
        let engineURL = Self.builtEngineURL()
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("Built qis-engine not found at \(engineURL.path); build src/engine release first")
        }

        let sourceCache = "$QUANTUM_DEV_DATA/AI Models/Diffusion"
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-real-m1-\(UUID().uuidString)", isDirectory: true)
        let tempModelsDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/moss/smoke-models", isDirectory: true)
        let mossConvParent = tempModelsDir.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: tempModelsDir)
        try FileManager.default.createDirectory(at: tempModelsDir, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: tempRoot)
            try? FileManager.default.removeItem(at: mossConvParent)
        }

        let settings = Settings(
            modelsDirectory: tempModelsDir.path,
            sourceCacheDirectory: sourceCache
        )
        guard let cached = WeightsResolver.resolveSourceCache(model: moss, settings: settings),
              cached.isComplete
        else {
            throw XCTSkip("MOSS-Image-SFT source snapshot not present in \(sourceCache); skipping smoke test")
        }

        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        try settings.save(to: paths.settingsURL)

        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))

        let installer = ModelInstaller(engine: host)
        let tConv = CFAbsoluteTimeGetCurrent()
        let installed = try await installer.install(model: moss, bits: 4, settings: settings)
        let convSec = CFAbsoluteTimeGetCurrent() - tConv
        XCTAssertEqual(installed.modelID, "moss-image")
        XCTAssertEqual(installed.bits, 4)

        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Real M1 MOSS-Image Smoke")
        let tGen = CFAbsoluteTimeGetCurrent()
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "A cozy Kyoto tea shop at dusk with a wooden sign reading \"MOSS TEA\" beside Chinese calligraphy \"青苔茶室\".",
            modelID: "moss-image",
            n: 1,
            width: 512,
            height: 512,
            steps: 6,
            params: GenerationParams(guidance: 3.0, enhance: false),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let genSec = CFAbsoluteTimeGetCurrent() - tGen

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed, "MOSS-Image smoke failed: \(done.error ?? "none")")
        XCTAssertEqual(done.images.count, 1)
        let imgURL = paths.imageURL(done.images[0].filename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: imgURL.path))
        let imgData = try Data(contentsOf: imgURL)
        XCTAssertGreaterThan(imgData.count, 1024)
        print(String(format: "[RealEngineM1-Moss] convert=%.2fs generate=%.2fs bytes=%d", convSec, genSec, imgData.count))
        await queue.shutdown()
    }
}
