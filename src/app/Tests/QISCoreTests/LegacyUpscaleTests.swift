import Foundation
import XCTest
@testable import QISCore
@testable import QISUI
import QuantumModels

/// Library records written by versions that upscaled in the app, and the control that replaced the upscaler.
@MainActor
final class LegacyUpscaleTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-legacy-upscale-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
        try super.tearDownWithError()
    }

    /// A library on disk holding one image and its old upscale (job kind `upscale`, model key, link to the source image).
    private func makeOldLibrary(upscaleModelKey: String = "realesrgan-x4plus", paramsModel: String? = "photo") throws -> (Paths, String) {
        let paths = Paths(root: tmp.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let store = try Store(paths: paths)
        let project = try store.createProject(title: "Old")
        let src = try store.appendGeneration(
            projectID: project.id, prompt: "a fox", modelID: "krea-2-turbo", n: 1, width: 1024, height: 1024, steps: 8, seeds: [5])
        _ = try store.transitionGeneration(id: src.id, to: .running)
        _ = try store.addImage(generationID: src.id, position: 0, filename: "src.png", seed: 5, width: 1024, height: 1024)
        _ = try store.transitionGeneration(id: src.id, to: .completed)
        let up = try store.appendGeneration(
            projectID: project.id, groupID: src.id, prompt: "a fox", modelID: upscaleModelKey, kind: "upscale", n: 1, width: 4096, height: 4096,
            steps: 0, params: GenerationParams(upscaleScale: 4, upscaleModel: paramsModel, sourceGenerationID: src.id, sourceImageFilename: "src.png"),
            seeds: [5], contextImage: "src.png")
        _ = try store.transitionGeneration(id: up.id, to: .running)
        _ = try store.addImage(generationID: up.id, position: 0, filename: "up.png", seed: 5, width: 4096, height: 4096, sourceFilename: "src.png")
        _ = try store.transitionGeneration(id: up.id, to: .completed)
        return (paths, project.id)
    }

    func testOldUpscaledImageLoadsShowsItsTagOpensInTheLightTableAndOffersNoRerun() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (paths, projectID) = try makeOldLibrary()
        let app = AppModel(paths: paths, modelSource: env.source)
        app.selectProject(projectID)

        let images = app.projectGroups.flatMap(\.images)
        let up = try XCTUnwrap(images.first { $0.storedImage.filename == "up.png" })
        XCTAssertEqual(up.generation.kind, "upscale")
        XCTAssertEqual(up.width, 4096)
        XCTAssertEqual(app.upscaleBadgeText(for: up.generation), "×4 · Photo")
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: up.generation.modelID).label, "Real-ESRGAN ×4")
        XCTAssertEqual(app.sourceGeneration(for: up).images.first?.filename, "src.png", "the link to the source image survives")
        XCTAssertNil(app.upscaleBadgeText(for: try XCTUnwrap(images.first { $0.storedImage.filename == "src.png" }).generation))

        app.openLightTable(filename: "up.png")
        let frames = app.lightTableFrames
        let held = try XCTUnwrap(ProjectGroups.resolveLightTableIndex(frames: frames, heldID: app.lightTableHeldFrameID))
        XCTAssertEqual(frames[held].id, "up.png")

        XCTAssertFalse(app.canRefine(up), "an old upscale cannot be refined or re-run")
    }

    func testTagLabelsOfTheTwoOldModelKeys() {
        XCTAssertEqual(LegacyUpscale.tagLabel(scale: 4, modelID: "photo"), "×4 · Photo")
        XCTAssertEqual(LegacyUpscale.tagLabel(scale: 2, modelID: "realesrgan-x4plus"), "×2 · Photo")
        XCTAssertEqual(LegacyUpscale.tagLabel(scale: 4, modelID: "illustration"), "×4 · Illustration")
        XCTAssertEqual(LegacyUpscale.tagLabel(scale: 2, modelID: "realesrgan-x4plus-anime"), "×2 · Illustration")
        XCTAssertEqual(LegacyUpscale.tagLabel(scale: 4, modelID: "something-else"), "×4 · Photo")
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "realesrgan-x4plus-anime").label, "Real-ESRGAN ×4 anime")
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "illustration").label, "Real-ESRGAN ×4 anime")
        XCTAssertEqual(LegacyUpscale.rowDetail(scale: 4, width: 4096, height: 2048), "Real-ESRGAN ×4 · 1024×512 → 4096×2048")
    }

    func testAQueuedUpscaleFoundAtLaunchFailsWithTheMovedMessageAndOtherJobsWait() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (paths, projectID) = try makeOldLibrary()
        let store = try Store(paths: paths)
        let queuedUpscale = try store.appendGeneration(
            projectID: projectID, prompt: "a fox", modelID: "realesrgan-x4plus", kind: "upscale", n: 1, width: 4096, height: 4096, steps: 0,
            params: GenerationParams(upscaleScale: 4, upscaleModel: "photo", sourceImageFilename: "src.png"), seeds: [5], contextImage: "src.png")
        let queuedImage = try store.appendGeneration(
            projectID: projectID, prompt: "a cat", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 8, seeds: [1])

        let app = AppModel(paths: paths, modelSource: env.source)
        _ = app
        let reopened = try Store(paths: paths)
        let up = try XCTUnwrap(reopened.getGeneration(id: queuedUpscale.id))
        XCTAssertEqual(up.status, .failed)
        XCTAssertEqual(up.error, "Upscaling moved to Quantum Upscaler")
        let img = try XCTUnwrap(reopened.getGeneration(id: queuedImage.id))
        XCTAssertEqual(img.status, .queued, "other jobs wait again, the queue paused")
        XCTAssertNil(img.error)
        XCTAssertTrue(app.queuePaused)
    }

    // MARK: - The control

    @MainActor
    private final class FakeLauncher: SuiteAppLauncher {
        var installed: Set<String> = []
        var opened: [(URL, String)] = []
        var appsOpened: [String] = []
        var pages: [URL] = []
        func isInstalled(bundleId: String) -> Bool { installed.contains(bundleId) }
        func open(file: URL, inAppWithBundleId bundleId: String) { opened.append((file, bundleId)) }
        func openApp(bundleId: String) { appsOpened.append(bundleId) }
        func openWebPage(_ url: URL) { pages.append(url) }
    }

    private func appWithImage(_ env: TestStoreEnv, createFile: Bool) throws -> (AppModel, ProjectGroupImage, FakeLauncher, Paths) {
        let (paths, projectID) = try makeOldLibrary()
        if createFile { try Data([1, 2, 3]).write(to: paths.imageURL("up.png")) }
        let app = AppModel(paths: paths, modelSource: env.source)
        app.selectProject(projectID)
        let launcher = FakeLauncher()
        app.suiteLauncher = launcher
        let item = try XCTUnwrap(app.projectGroups.flatMap(\.images).first { $0.storedImage.filename == "up.png" })
        return (app, item, launcher, paths)
    }

    func testInstalledUpscalerGetsTheFileAndNothingElseChanges() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (app, item, launcher, paths) = try appWithImage(env, createFile: true)
        launcher.installed = [UpscalerApps.upscalerBundleId]
        let before = try Store(paths: paths).listProjects().count
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        XCTAssertEqual(launcher.opened.map(\.0), [paths.imageURL("up.png")])
        XCTAssertEqual(launcher.opened.map(\.1), ["com.exalandru.qu"])
        XCTAssertNil(app.upscalerOffer)
        XCTAssertNil(app.toast, "no toast")
        XCTAssertTrue(app.activeGenerations.isEmpty, "no job")
        XCTAssertEqual(try Store(paths: paths).listProjects().count, before)
    }

    func testInstalledUpscalerWithTheFileMissingUsesTheShowInFinderMessage() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (app, item, launcher, _) = try appWithImage(env, createFile: false)
        launcher.installed = [UpscalerApps.upscalerBundleId]
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        XCTAssertTrue(launcher.opened.isEmpty)
        XCTAssertEqual(app.toast, "Image file not found on disk")
    }

    func testMissingUpscalerWithThePortalOpensThePopoverAndItsButtonOpensThePortal() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (app, item, launcher, _) = try appWithImage(env, createFile: true)
        launcher.installed = [UpscalerApps.portalBundleId]
        app.upscaleInQuantumUpscaler(image: item, controlID: "feed.tileAction.upscale", anchor: CGRect(x: 1, y: 2, width: 28, height: 28))
        XCTAssertEqual(app.upscalerOffer?.handoff, .offerPortal)
        XCTAssertEqual(app.upscalerOffer?.controlID, "feed.tileAction.upscale")
        XCTAssertTrue(launcher.opened.isEmpty)
        app.confirmUpscalerOffer()
        XCTAssertNil(app.upscalerOffer, "the primary button closes the popover")
        XCTAssertEqual(launcher.appsOpened, ["com.exalandru.portal"])
        XCTAssertTrue(launcher.pages.isEmpty)
    }

    func testMissingUpscalerWithoutThePortalOffersTheDownloadPage() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (app, item, launcher, _) = try appWithImage(env, createFile: true)
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        XCTAssertEqual(app.upscalerOffer?.handoff, .offerDownload)
        app.confirmUpscalerOffer()
        XCTAssertNil(app.upscalerOffer)
        XCTAssertEqual(launcher.pages, [SuiteApp.qu.website])
        XCTAssertTrue(launcher.appsOpened.isEmpty)
        // Cancel closes it without opening anything.
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        app.closeUpscalerOffer()
        XCTAssertNil(app.upscalerOffer)
        XCTAssertEqual(launcher.pages.count, 1)
    }

    func testInstallationIsReadAtEveryClick() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let (app, item, launcher, _) = try appWithImage(env, createFile: true)
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        XCTAssertNotNil(app.upscalerOffer)
        app.closeUpscalerOffer()
        launcher.installed = [UpscalerApps.upscalerBundleId]
        app.upscaleInQuantumUpscaler(image: item, controlID: "lt.action.upscale", anchor: nil)
        XCTAssertNil(app.upscalerOffer)
        XCTAssertEqual(launcher.opened.count, 1)
    }
}
