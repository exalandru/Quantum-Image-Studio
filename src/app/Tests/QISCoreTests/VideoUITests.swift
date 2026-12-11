import CoreGraphics
import Foundation
import ImageIO
import QuantumModels
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore
@testable import QISUI

/// Video in the UI at view-model level (brief C3b): the Image | Video selector's state, availability, "Turn to video", the reference
/// picker → frame chips, the Gallery filter's counts, and one clip made through the fake engine and used again (last frame → first
/// frame, frame as reference, Reuse settings, delete). No GPU: the engine is `FakeQISEngine`, the store is in memory.
@MainActor
final class VideoUITests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-vui-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    private func makeApp(_ env: TestStoreEnv, name: String = "app") throws -> AppModel {
        let paths = Paths(root: tmp.appendingPathComponent(name, isDirectory: true))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        app.queue.contentFilterBypass = true   // these tests are about clips, not the content filter (ContentFilterTests)
        return app
    }

    private func fakeEngineURL() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = products.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        let alt = products.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) { return alt }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    /// A real PNG in `images/` (an image of the library, a first or last frame).
    private func makePNG(_ paths: Paths, shade: UInt8) throws -> String {
        var px = [UInt8](repeating: shade, count: 16 * 16 * 4)
        let ctx = try XCTUnwrap(CGContext(
            data: &px, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 64, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return try ContextInputs.store(png: out as Data, in: paths)
    }

    /// A finished image generation with one picture per file.
    @discardableResult
    private func addImages(_ app: AppModel, project: Project, prompt: String, shades: [UInt8], at t: Double) throws -> Generation {
        let g = try app.store.appendGeneration(
            projectID: project.id, prompt: prompt, modelID: "krea-2-turbo", n: shades.count, width: 1536, height: 864, steps: 8,
            params: GenerationParams(aspect: "16:9"), seeds: shades.indices.map { Int64($0) + 1 }, createdAt: t)
        _ = try app.store.transitionGeneration(id: g.id, to: .running, now: t + 1)
        for (i, shade) in shades.enumerated() {
            let name = try makePNG(app.paths, shade: shade)
            try app.store.addImage(generationID: g.id, position: i, filename: name, seed: Int64(i) + 1, width: 1536, height: 864)
        }
        _ = try app.store.transitionGeneration(id: g.id, to: .completed, now: t + 2)
        return try XCTUnwrap(try app.store.getGeneration(id: g.id))
    }

    // MARK: - Enhance for video

    func testEnhanceIsAvailableInTheVideoComposerWithItsOwnTooltipAndNeverLockedByTheImageModel() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }

        app.selectModel("ideogram-4.6-dev")
        app.setComposerMedium(.video)
        XCTAssertEqual(app.enhanceToggleTooltip, AppModel.videoEnhanceTooltip)
        XCTAssertNotEqual(AppModel.videoEnhanceTooltip, "Enhance is not available for video yet")

        app.composerEnhance = false
        XCTAssertFalse(app.isEnhanceEffectiveOn)
        app.composerEnhance = true
        XCTAssertTrue(app.isEnhanceEffectiveOn)
        // The toggle turns off again in video (no lock).
        app.toggleEnhance()
        XCTAssertFalse(app.composerEnhance)
    }

    func testReuseOfAnEnhancedClipRestoresTheEnhanceToggle() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        let gen = try VideoComposerState(prompt: "a fox", enhance: true).makeGeneration(projectID: "p")
        app.reuseVideoSettings(from: gen)
        XCTAssertTrue(app.composerEnhance)
        XCTAssertTrue(app.videoComposer.enhance)
    }

    // MARK: - Image | Video

    func testMediumSwitchSwapsModelListSettingsStepperPlaceholderAndContextTitle() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }

        XCTAssertEqual(app.composerMedium, .image, "the composer starts in Image")
        XCTAssertEqual(app.composerPickerModels.map(\.id), app.pickerModels.map(\.id))
        XCTAssertEqual(app.composerMenuTitle, "Image models")
        XCTAssertEqual(app.composerPlaceholder, "Describe the image…")
        XCTAssertEqual(app.contextRowTitle, "References")
        XCTAssertEqual(app.composerCountMax, 16)
        app.adjustComposerCount(1)
        XCTAssertEqual(app.imageCount, 2)

        app.prompt = "a lighthouse"
        app.showModelMenu = true
        app.setComposerMedium(.video)
        XCTAssertEqual(app.composerMedium, .video)
        XCTAssertFalse(app.showModelMenu, "switching closes the menus")
        XCTAssertEqual(app.prompt, "a lighthouse", "the prompt stays")
        XCTAssertEqual(app.composerPickerModels.map(\.id), ["ltx-2.5-distilled", "wan-2.2-ti2v-5b", "wan-2.2-i2v-a14b"], "Video models = LTX-2.5 and the two Wan 2.2 rows of the mockup")
        XCTAssertEqual(app.composerModel.label, "LTX-2.5")
        XCTAssertEqual(app.composerMenuTitle, "Video models")
        XCTAssertEqual(app.composerPlaceholder, "Describe the scene…")
        XCTAssertEqual(app.contextRowTitle, "Context")
        XCTAssertEqual(app.composerSettingsLabel, "16:9 · 1344×768 · 5 s · sound")
        XCTAssertEqual(app.composerSettingsHelp, "Aspect, size, duration, sound, seed")
        XCTAssertFalse(app.modelDescription(app.composerModel).isEmpty)
        XCTAssertTrue(app.modelDescription(app.composerModel).contains("8 + 3 steps"))

        // The stepper counts clips (1...8) and leaves the image count alone; the unit is in the tooltip.
        XCTAssertEqual(app.composerCount, 1)
        XCTAssertEqual(app.composerCountMax, 8)
        app.adjustComposerCount(1)
        XCTAssertEqual(app.videoComposer.clipCount, 2)
        XCTAssertEqual(app.imageCount, 2)
        XCTAssertEqual(app.composerCountHelp, "2 clips per prompt (one seed each)")
        for _ in 0..<20 { app.adjustComposerCount(1) }
        XCTAssertEqual(app.videoComposer.clipCount, 8)
        XCTAssertEqual(app.videoContextRowHint, "Drop, paste or pick from the library · LTX-2.5 can open on a first frame and end on a last frame")
        XCTAssertNil(app.videoModeTag)

        // Settings: duration, aspect, size and sound reach the request; the label follows.
        app.videoComposer.durationSeconds = 8
        app.videoComposer.aspect = .square
        app.videoComposer.sizeIndex = 1
        app.videoComposer.sound = false
        XCTAssertEqual(app.composerSettingsLabel, "1:1 · 512×512 · 8 s · no sound")
        XCTAssertEqual(app.videoComposer.frames, 193, "8 s on the 8k+1 grid")
        app.resetVideoSettings()
        XCTAssertEqual(app.composerSettingsLabel, "16:9 · 1344×768 · 5 s · sound")

        app.setComposerMedium(.image)
        XCTAssertEqual(app.composerPickerModels.map(\.id), app.pickerModels.map(\.id))
        XCTAssertEqual(app.composerPlaceholder, "Describe the image…")
        XCTAssertEqual(app.composerCountHelp, "2 images per prompt (one seed each)")
        XCTAssertEqual(app.videoComposer.clipCount, 1, "reset to defaults")
    }

    func testImageSettingsLabelFollowsTheMockupRow() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        app.selectModel("krea-2-turbo")
        app.aspect = "16:9"
        app.resolutionMP = 2.0
        let size = app.resolvedSize()
        XCTAssertEqual(app.composerSettingsLabel, "16:9 · \(size.width)×\(size.height)", "default steps are not repeated in the row")
        app.steps = 5
        XCTAssertEqual(app.composerSettingsLabel, app.composerSettingsSummary, "a changed step count is shown")
        app.selectModel("anima")
        XCTAssertEqual(app.composerSettingsLabel, app.composerSettingsSummary, "variant models keep their detail")
    }

    func testVideoModelShowsNotAvailableWhenNotPublishedAndGetWhenNotInstalledThenGenerate() async throws {
        // LTX-2.5 absent from the catalogue.
        let bare = try await TestStoreEnv.make(); defer { bare.cleanUp() }
        let a1 = try makeApp(bare, name: "bare"); defer { a1.shutdownOnQuit() }
        a1.setComposerMedium(.video)
        XCTAssertTrue(a1.isModelNotPublished(a1.composerModel))
        XCTAssertEqual(a1.installState(for: a1.composerModel), .notDownloaded)
        XCTAssertEqual(a1.generateButtonTitle, "Get LTX-2.5…")
        a1.prompt = "a fox"
        a1.submitGenerate()
        XCTAssertTrue(a1.showModels, "Generate opens the Models sheet on the missing row")
        XCTAssertTrue(try a1.store.listActiveGenerations().isEmpty, "nothing is queued")

        // Published, not installed, then installed.
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env, name: "pub"); defer { app.shutdownOnQuit() }
        app.setComposerMedium(.video)
        XCTAssertFalse(app.isModelNotPublished(app.composerModel))
        XCTAssertEqual(app.installState(for: app.composerModel), .notDownloaded)
        XCTAssertEqual(app.generateButtonTitle, "Get LTX-2.5…")
        try await env.install("ltx-2.5-distilled")
        XCTAssertEqual(app.installState(for: app.composerModel), .onDisk)
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        XCTAssertNotNil(app.installedBits(for: app.composerModel))
    }

    func testGenerateInVideoNamesWhatIsMissingAndQueuesAClipJob() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        try await env.install("ltx-2.5-distilled")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        app.setComposerMedium(.video)

        app.prompt = " "
        app.submitGenerate()
        XCTAssertNil(app.generateErrorLabel, "a problem never replaces the Generate label")
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        XCTAssertEqual(app.toast, "Write a prompt first")
        XCTAssertTrue(app.promptError)

        app.prompt = "A red fox in snow"
        app.videoComposer.lastFrame = "x.png"
        app.submitGenerate()
        XCTAssertNil(app.generateErrorLabel, "a problem never replaces the Generate label")
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        XCTAssertEqual(app.videoBlocker?.code, .lastWithoutFirst, "the button is disabled, the hint row carries the note")
        XCTAssertTrue(try app.store.listActiveGenerations().isEmpty)
        app.videoComposer.lastFrame = nil

        app.videoSeedRandom = false
        app.videoSeedText = "40"
        app.videoComposer.clipCount = 2
        app.submitGenerate()
        let queued = try XCTUnwrap(try app.store.listActiveGenerations().first)
        XCTAssertEqual(queued.medium, .video)
        XCTAssertEqual(queued.kind, "txt2vid")
        XCTAssertEqual(queued.modelID, "ltx-2.5-distilled")
        XCTAssertEqual(queued.n, 2)
        XCTAssertEqual(queued.seeds, [40, 41], "consecutive seeds, one per clip")
        XCTAssertEqual(queued.params.frames, 121)
        XCTAssertEqual(queued.params.audio, true)
        XCTAssertEqual(queued.prompt, "A red fox in snow")
        XCTAssertEqual(app.queueClipDescription(queued), "clip from text · 1344×768 · 5 s")
        let slots = ProjectGroups.groups(from: app.groups).flatMap(\.pending)
        XCTAssertEqual(slots.count, 2, "two clips owed, none finished")
    }

    // MARK: - Turn to video

    func testTurnToVideoPutsTheImageInTheComposerAndQueuesNothingUntilGenerate() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        try await env.install("ltx-2.5-distilled")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        let project = try XCTUnwrap(app.createNewProject(title: "Synth"))
        let gen = try addImages(app, project: project, prompt: "A lighthouse at dusk", shades: [90, 150], at: 10)
        app.selectProject(project.id)
        app.prompt = "something else"
        let item = try XCTUnwrap(app.projectGroups.flatMap(\.images).first { $0.storedImage.filename == gen.images[1].filename })

        app.videoComposer.durationSeconds = 8
        app.videoComposer.sound = false
        app.turnToVideo(item: item)

        XCTAssertEqual(app.composerMedium, .video)
        XCTAssertEqual(app.videoComposer.modelID, VideoCatalogue.defaultModelID, "the default video model")
        XCTAssertEqual(app.videoComposer.firstFrame, item.storedImage.filename)
        XCTAssertNil(app.videoComposer.lastFrame)
        XCTAssertTrue(app.videoFirstFromImage)
        XCTAssertEqual(app.prompt, "A lighthouse at dusk", "the image's prompt, prefilled")
        XCTAssertEqual(app.videoComposer.aspect, .wide, "the aspect follows the image")
        XCTAssertEqual(app.videoComposer.durationSeconds, 8, "the user's duration and sound carry over")
        XCTAssertFalse(app.videoComposer.sound)
        XCTAssertEqual(app.videoChipLabel(.first), "First frame · from image")
        XCTAssertEqual(app.videoChipLabel(.last), "Last frame")
        XCTAssertEqual(app.videoModeTag, "Mode · First frame")
        XCTAssertEqual(app.videoContextRowHint, "From the image · say what moves")
        XCTAssertEqual(app.composerPlaceholder, "What happens next?")
        XCTAssertEqual(app.toast, "Turn to video · first frame and prompt taken from the image")
        XCTAssertTrue(try app.store.listActiveGenerations().isEmpty, "nothing is generated until Generate")
        XCTAssertEqual(app.groups.flatMap(\.generations).count, 1)

        // Another picture as first frame drops "from image"; removing a frame empties the slot.
        app.placeVideoFrames([item.storedImage.filename])
        app.setVideoFrame(.first, filename: gen.images[0].filename)
        XCTAssertFalse(app.videoFirstFromImage)
        XCTAssertEqual(app.videoChipLabel(.first), "First frame")
        app.removeVideoFrame(.first)
        XCTAssertNil(app.videoComposer.firstFrame)

        // Generate queues one img2vid job holding the first frame.
        app.turnToVideo(item: item)
        app.submitGenerate()
        let queued = try XCTUnwrap(try app.store.listActiveGenerations().first)
        XCTAssertEqual(queued.kind, "img2vid")
        XCTAssertEqual(queued.medium, .video)
        XCTAssertEqual(queued.contextImage, item.storedImage.filename)
        XCTAssertEqual(queued.params.firstFrame, item.storedImage.filename)
        XCTAssertEqual(app.queueClipDescription(queued), "clip from an image · 1344×768 · 8 s")
    }

    // MARK: - Reference picker → chips

    func testPickerSelectionBecomesReferencesInImageAndFramesInVideo() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        let p1 = try XCTUnwrap(app.createNewProject(title: "One"))
        let g1 = try addImages(app, project: p1, prompt: "a red mug on a table", shades: [40, 80], at: 10)
        let p2 = try XCTUnwrap(app.createNewProject(title: "Two"))
        let g2 = try addImages(app, project: p2, prompt: "a blue whale", shades: [200], at: 20)
        app.selectProject(p1.id)

        app.openRefPicker()
        XCTAssertTrue(app.showRefPicker)
        XCTAssertEqual(app.refPickerTab, .library, "Library is the default tab")
        XCTAssertEqual(app.refPickerScope, .thisProject)
        XCTAssertEqual(app.refPickerItems.count, 2, "this project only")
        app.setRefPickerScope(.allProjects)
        XCTAssertEqual(app.refPickerItems.count, 3)
        XCTAssertEqual(app.refPickerItems.first?.filename, g2.images[0].filename, "newest first")
        app.refPickerSearch = "mug"
        XCTAssertEqual(app.refPickerItems.count, 2, "prompt search")
        app.refPickerSearch = "nothing like it"
        XCTAssertTrue(app.refPickerItems.isEmpty)
        app.refPickerSearch = ""
        XCTAssertEqual(app.refPickerItems.count, 3)

        // Multi-select, numbered in pick order; clicking again unpicks and renumbers.
        let ids = app.refPickerItems.map(\.id)
        app.toggleRefPick(ids[2]); app.toggleRefPick(ids[0])
        XCTAssertEqual(app.refPickNumber(ids[2]), 1)
        XCTAssertEqual(app.refPickNumber(ids[0]), 2)
        XCTAssertNil(app.refPickNumber(ids[1]))
        XCTAssertEqual(app.refPickerAddTitle, "Add 2 images")
        XCTAssertFalse(app.refPickerHasClip)
        app.toggleRefPick(ids[2])
        XCTAssertEqual(app.refPickNumber(ids[0]), 1)
        XCTAssertEqual(app.refPickerAddTitle, "Add 1 image")
        app.toggleRefPick(ids[2])

        // Image medium: the picks join the References, in pick order.
        let picked = app.refPickerSelection.compactMap { id in app.refPickerItems.first { $0.id == id } }
        app.closeRefPicker()
        XCTAssertFalse(app.showRefPicker)
        XCTAssertTrue(app.refPickerSelection.isEmpty)
        await app.addPickedLibraryItems(picked, clipFrame: .last)
        XCTAssertEqual(app.composerReferenceFilenames, [g2.images[0].filename, g1.images[0].filename], "pick order, not library order")

        // Video medium: the picks become the first and the last frame; a third is ignored.
        app.clearComposerReferences()
        app.setComposerMedium(.video)
        app.openRefPicker()
        let two = Array(app.refPickerItems.prefix(2))
        await app.addPickedLibraryItems(two, clipFrame: .last)
        XCTAssertEqual(app.videoComposer.firstFrame, two[0].filename)
        XCTAssertEqual(app.videoComposer.lastFrame, two[1].filename)
        XCTAssertEqual(app.videoModeTag, "Mode · First + last frame")
        XCTAssertEqual(app.videoContextRowHint, "LTX-2.5 opens on the first frame and ends on the last")
        let three = Array(app.refPickerItems.prefix(3))
        await app.addPickedLibraryItems(three, clipFrame: .last)
        XCTAssertTrue(app.toast?.contains("ignored") == true, "extra pictures are reported")
        app.removeVideoFrame(.first)
        XCTAssertEqual(app.videoModeTag, "Mode · Last frame")
        XCTAssertTrue(app.videoContextHintIsWarning)
        XCTAssertEqual(app.videoContextRowHint, "A last frame needs a first frame")
    }

    func testFilesDroppedOrChosenBecomeFramesInVideoAndReferencesInImage() async throws {
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        let png = try makePNG(app.paths, shade: 33)
        let file = tmp.appendingPathComponent("drop.png")
        try FileManager.default.copyItem(at: app.paths.imageURL(png), to: file)

        app.setComposerMedium(.video)
        let added = app.importReferenceImages(from: [file])
        XCTAssertEqual(added.count, 1)
        XCTAssertEqual(app.videoComposer.firstFrame, added[0], "the first picture opens the clip")
        XCTAssertTrue(app.composerReferenceFilenames.isEmpty, "not an image reference")
        app.importReferenceImages(from: [file, file])
        XCTAssertNotNil(app.videoComposer.lastFrame, "the next one ends it")
        XCTAssertEqual(app.videoComposer.firstFrame, app.videoComposer.lastFrame, "content-addressed: the same picture is one file")

        app.setComposerMedium(.image)
        app.importReferenceImages(from: [file])
        XCTAssertEqual(app.composerReferenceFilenames.count, 1)
    }

    // MARK: - Gallery filter and counts

    func testGalleryFilterCountsTilesAndMixedProjectCounts() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        try app.queue.pause()
        let project = try XCTUnwrap(app.createNewProject(title: "Mixed"))
        try addImages(app, project: project, prompt: "images", shades: [10, 20, 30], at: 10)
        // Two clips of one finished video generation, plus a waiting one.
        let v = try app.store.appendGeneration(
            projectID: project.id, prompt: "clips", modelID: "ltx-2.5-distilled", kind: "txt2vid", n: 2, width: 768, height: 512, steps: 11,
            params: GenerationParams(frames: 121, fps: 24, audio: true), seeds: [1, 2], medium: .video, createdAt: 20)
        _ = try app.store.transitionGeneration(id: v.id, to: .running, now: 21)
        for i in 0..<2 {
            try app.store.addClip(generationID: v.id, position: i, filename: "c\(i).mp4", posterFilename: "c\(i).jpg", seed: Int64(i), width: 768, height: 512,
                                  frames: 121, fps: 24, duration: 5.04, hasAudio: true)
        }
        _ = try app.store.transitionGeneration(id: v.id, to: .completed, now: 22)
        _ = try app.store.appendGeneration(
            projectID: project.id, prompt: "waiting clip", modelID: "ltx-2.5-distilled", kind: "txt2vid", n: 3, width: 768, height: 512, steps: 11,
            params: GenerationParams(frames: 121, fps: 24), seeds: [5, 6, 7], medium: .video, createdAt: 30)
        app.reloadFromStore()
        app.selectProject(project.id)

        XCTAssertEqual(app.selectedProject?.imageCount, 3)
        XCTAssertEqual(app.selectedProject?.clipCount, 2)
        XCTAssertEqual(AppModel.mediaCountsLabel(images: 3, clips: 2), "3 images · 2 clips")
        XCTAssertEqual(AppModel.mediaCountsLabel(images: 1, clips: 0), "1 image")
        XCTAssertEqual(AppModel.mediaCountsLabel(images: 0, clips: 1), "1 clip")
        XCTAssertEqual(app.selectedProject?.coverPoster, "c1.jpg", "a project with clips has a poster for its rail cover")

        let counts = app.galleryCounts
        XCTAssertEqual(counts.all, 5)
        XCTAssertEqual(counts.images, 3)
        XCTAssertEqual(counts.clips, 2)

        app.galleryFilter = .all
        let all = app.galleryTiles
        XCTAssertEqual(all.filter { if case .image = $0 { return true } else { return false } }.count, 3)
        XCTAssertEqual(all.filter { if case .clip = $0 { return true } else { return false } }.count, 2)
        XCTAssertEqual(all.filter { if case .pending = $0 { return true } else { return false } }.count, 3, "the waiting clip job owes three")
        app.galleryFilter = .images
        XCTAssertEqual(app.galleryTiles.count, 3, "images only: no clip, no clip placeholder")
        app.galleryFilter = .clips
        let clipTiles = app.galleryTiles
        XCTAssertEqual(clipTiles.count, 5, "two clips and the three waiting ones")
        XCTAssertTrue(clipTiles.allSatisfy { tile in
            switch tile {
            case .clip: return true
            case .pending(let slot): return slot.generation.medium == .video
            case .image: return false
            }
        })

        // Light Table frames hold clips too and a held clip resolves.
        let frames = app.lightTableFrames
        XCTAssertTrue(frames.contains { if case .clip = $0 { return true } else { return false } })
        app.openLightTable(filename: "c0.mp4")
        if case .clip(let item)? = app.currentLightTableFrame {
            XCTAssertEqual(item.storedClip.filename, "c0.mp4")
            XCTAssertEqual(item.seconds, 5.04, accuracy: 1e-9)
        } else {
            XCTFail("the held frame is the clip")
        }
    }

    // MARK: - A clip through the fake engine, then used again

    func testClipMadeByTheFakeEngineFeedsLastFrameFrameReferenceReuseAndDelete() async throws {
        let engine = try fakeEngineURL()
        setenv("QIS_ENGINE_PATH", engine.path, 1)
        setenv("FAKE_ENGINE_MODE", "succeed", 1)
        setenv("FAKE_ENGINE_STEP_DELAY_MS", "2", 1)
        defer { unsetenv("QIS_ENGINE_PATH"); unsetenv("FAKE_ENGINE_MODE"); unsetenv("FAKE_ENGINE_STEP_DELAY_MS") }
        let env = try await TestStoreEnv.make(includeLTX: true); defer { env.cleanUp() }
        try await env.install("ltx-2.5-distilled")
        let app = try makeApp(env); defer { app.shutdownOnQuit() }
        let project = try XCTUnwrap(app.createNewProject(title: "Clips"))
        app.selectProject(project.id)

        app.setComposerMedium(.video)
        app.prompt = "A red fox in snow"
        app.videoComposer.sizeIndex = 2          // 256p, the wiring-test size
        app.videoComposer.durationSeconds = 3
        app.videoComposer.sound = false
        app.submitGenerate()
        let queued = try XCTUnwrap(try app.store.listActiveGenerations().first)

        var done: Generation?
        for _ in 0..<400 {
            if let g = try app.store.getGeneration(id: queued.id), g.status.isTerminal { done = g; break }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        let gen = try XCTUnwrap(done)
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        XCTAssertEqual(gen.clips.count, 1)
        app.reloadFromStore()
        app.selectProject(project.id)
        XCTAssertEqual(app.selectedProject?.clipCount, 1)
        XCTAssertEqual(app.galleryCounts.clips, 1)
        let clip = try XCTUnwrap(app.projectGroups.flatMap(\.clips).first)
        XCTAssertTrue(FileManager.default.fileExists(atPath: app.clipURL(clip).path))
        XCTAssertNotNil(app.posterURL(clip))
        XCTAssertGreaterThan(clip.seconds, 2.9)

        // Last frame → first frame.
        await app.setLastFrameAsFirst(clip)
        let first = try XCTUnwrap(app.videoComposer.firstFrame)
        XCTAssertTrue(FileManager.default.fileExists(atPath: app.inputURL(first).path))
        XCTAssertFalse(app.videoFirstFromImage)
        XCTAssertEqual(app.composerMedium, .video)

        // The picker offers the clip; its first frame becomes the first frame.
        app.videoComposer.firstFrame = nil
        app.openRefPicker()
        let item = try XCTUnwrap(app.refPickerItems.first { $0.kind == .clip })
        app.toggleRefPick(item.id)
        XCTAssertTrue(app.refPickerHasClip, "a picked clip offers First | Last frame")
        await app.addPickedLibraryItems([item], clipFrame: .first)
        XCTAssertNotNil(app.videoComposer.firstFrame)
        app.closeRefPicker()

        // Frame as reference: back to Image, one reference.
        await app.addClipFrameAsReference(clip, at: 0.5)
        XCTAssertEqual(app.composerMedium, .image)
        XCTAssertEqual(app.composerReferenceFilenames.count, 1)

        // Reuse settings / prompt of the clip.
        app.prompt = ""
        app.videoComposer.durationSeconds = 8
        app.reuseSettings(from: gen)
        XCTAssertEqual(app.composerMedium, .video)
        XCTAssertEqual(app.prompt, "A red fox in snow")
        XCTAssertEqual(app.videoComposer.durationSeconds, 3)
        XCTAssertEqual(app.videoComposer.sizeIndex, 2)
        XCTAssertFalse(app.videoComposer.sound)
        app.setComposerMedium(.image)
        app.prompt = ""
        app.reuseClipPrompt("A red fox in snow")
        XCTAssertEqual(app.composerMedium, .video, "Reuse prompt on a clip lands in the Video composer")
        XCTAssertEqual(app.prompt, "A red fox in snow")

        // Delete.
        app.confirmDeleteClip(clip)
        XCTAssertEqual(app.clipPendingDelete?.id, clip.id)
        app.performDeleteClip(clip)
        XCTAssertNil(app.clipPendingDelete)
        XCTAssertFalse(FileManager.default.fileExists(atPath: app.clipURL(clip).path))
        XCTAssertEqual(app.galleryCounts.clips, 0)
    }
}
