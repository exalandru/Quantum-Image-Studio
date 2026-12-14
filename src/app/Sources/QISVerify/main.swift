import AppKit
import Foundation
import QISCore
import QISUI
import SwiftUI

/// Dev-only verification executable (`qis-verify`, never copied into the app bundle).
/// Supports:
///   1. `qis-verify <output-dir>`
///      Full workspace capture at 1440x900.
///   2. `QIS_DATA_ROOT=<library copy> qis-verify --readme-shots <project-title-prefix> <out-dir>`
///      The README screenshots.
///   4. `QP_STORE_ROOT=<temp store> qis-verify --styles-shots <out-dir>`
///      The composer with the Style button, the styles popover and a feed entry with style tags (`styles-*.png`), on a fresh
///      data root. Generates nothing.
///   5. `QP_STORE_ROOT=<temp store> qis-verify --video-shots <out-dir>`
///      The merged window's video states (`feed`, `turn-video`, `refpick`, `video-models`, `gallery`, `lt-v`, `queue`…, named like the
///      mockup's states) on a fresh data root filled with the mockup's pictures and real MP4s. Generates nothing.
///   3. `QP_STORE_ROOT=<temp store> qis-verify --models-shots <out-dir>`
///      The Models sheet (`models.png`) and the sheet opened from the composer by a missing model (`models-needed.png`),
///      through the same `AppModel` calls the toolbar and the Generate button make. Loads no model.
///   7. `QP_STORE_ROOT=<temp store> qis-verify --filter-shots <out-dir>`
///      The content filter (mockups in `$QIS_VERIFY_MOCKUPS`): the Gallery with three blurred tiles, the Light Table on a hidden
///      image, the Settings switch, the model menu note (`filter-*.png`). A fake classifier flags three of the mockup's own ordinary
///      pictures; fresh data root, nothing is generated and no model is read.
///   6. `QP_STORE_ROOT=<temp store> qis-verify --upscale-shots <out-dir>`
///      The "Upscale in Quantum Upscaler" control: Light Table panels, tile hovers and the "not installed" popovers (`upscale-*.png`),
///      on a fresh data root with the video fixtures; a fake launcher stands for what is installed. Generates nothing.
@main
@MainActor
enum QISVerifyCLI {
    static func main() {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            fputs("Usage: qis-verify <output-dir> | --readme-shots <project-title-prefix> <out-dir> | --models-shots <out-dir>\n", stderr)
            exit(2)
        }

        let mode: VerifyMode
        if args[1] == "--readme-shots" {
            guard args.count >= 4 else {
                fputs("Usage: QIS_DATA_ROOT=<library copy> qis-verify --readme-shots <project-title-prefix> <out-dir>\n", stderr)
                exit(2)
            }
            mode = .readmeShots(projectTitlePrefix: args[2], outDir: URL(fileURLWithPath: args[3], isDirectory: true))
        } else if args[1] == "--styles-shots" {
            guard args.count >= 3 else {
                fputs("Usage: QP_STORE_ROOT=<temp store> qis-verify --styles-shots <out-dir>\n", stderr)
                exit(2)
            }
            mode = .stylesShots(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--video-shots" {
            guard args.count >= 3 else {
                fputs("Usage: QP_STORE_ROOT=<temp store> qis-verify --video-shots <out-dir>\n", stderr)
                exit(2)
            }
            mode = .videoShots(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--filter-shots" {
            guard args.count >= 3 else {
                fputs("Usage: QP_STORE_ROOT=<temp store> qis-verify --filter-shots <out-dir>\n", stderr)
                exit(2)
            }
            mode = .filterShots(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--upscale-shots" {
            guard args.count >= 3 else {
                fputs("Usage: QP_STORE_ROOT=<temp store> qis-verify --upscale-shots <out-dir>\n", stderr)
                exit(2)
            }
            mode = .upscaleShots(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--models-shots" {
            guard args.count >= 3 else {
                fputs("Usage: QP_STORE_ROOT=<temp store> qis-verify --models-shots <out-dir>\n", stderr)
                exit(2)
            }
            mode = .modelsShots(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else {
            mode = .fullWorkspace(outDir: URL(fileURLWithPath: args[1], isDirectory: true))
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        let delegate = VerifyDelegate(mode: mode)
        app.delegate = delegate
        app.run()
    }
}

/// What the upscale captures install: a fake desktop that records what the control asked it to open.
@MainActor
final class FakeSuiteLauncher: SuiteAppLauncher {
    var installed: Set<String> = []
    var opened: [URL] = []
    func isInstalled(bundleId: String) -> Bool { installed.contains(bundleId) }
    func open(file: URL, inAppWithBundleId bundleId: String) { opened.append(file) }
    func openApp(bundleId: String) {}
    func openWebPage(_ url: URL) {}
}

/// The repository root: `QIS_REPO_ROOT`, else derived from this source file's location
/// (`<root>/src/app/Sources/QISVerify/main.swift`), so a renamed checkout keeps working.
enum RepoPaths {
    static let root: URL = {
        if let env = ProcessInfo.processInfo.environment["QIS_REPO_ROOT"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }()

    /// The design mockups (HTML and pictures) the `--filter-shots` / `--video-shots` fixtures read: `$QIS_VERIFY_MOCKUPS`; they are not in
    /// the repository, so without the variable those two modes fail with a missing-file error.
    static var mockupsRoot: URL {
        let env = ProcessInfo.processInfo.environment["QIS_VERIFY_MOCKUPS"].flatMap { $0.isEmpty ? nil : $0 }
        return URL(fileURLWithPath: env ?? "QIS_VERIFY_MOCKUPS-unset", isDirectory: true)
    }
}

enum VerifyMode {
    case fullWorkspace(outDir: URL)
    case readmeShots(projectTitlePrefix: String, outDir: URL)
    case modelsShots(outDir: URL)
    case stylesShots(outDir: URL)
    case videoShots(outDir: URL)
    case upscaleShots(outDir: URL)
    case filterShots(outDir: URL)
}

@MainActor
final class VerifyDelegate: NSObject, NSApplicationDelegate {
    let mode: VerifyMode
    var window: NSWindow?
    var model: AppModel?
    var tempRoot: URL?

    init(mode: VerifyMode) {
        self.mode = mode
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let modelPaths: Paths
        var freshRoot = false
        if case .modelsShots = mode { freshRoot = true }
        if case .stylesShots = mode { freshRoot = true }
        if case .videoShots = mode { freshRoot = true }
        if case .upscaleShots = mode { freshRoot = true }
        if case .filterShots = mode { freshRoot = true }
        if freshRoot {
            // A fresh app data root: no library, no generations.
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("qis-verify-\(UUID().uuidString)", isDirectory: true)
            tempRoot = tmp
            modelPaths = Paths(root: tmp)
            try? modelPaths.ensureDirectories()
        } else {
            modelPaths = Paths.standard()
        }
        let model = AppModel(paths: modelPaths)
        self.model = model

        let rootView = MainView(app: model)
            .frame(minWidth: 1024, minHeight: 680)

        let hosting = NSHostingView(rootView: rootView)
        let win = NSWindow(
            contentRect: NSRect(x: 40, y: 100, width: 1440, height: 900),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.titlebarAppearsTransparent = true
        win.titleVisibility = .hidden
        win.contentView = hosting
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = win

        Task { @MainActor in
            switch mode {
            case .fullWorkspace(let outDir):
                await runFullWorkspaceCapture(app: model, win: win, outputDir: outDir)
            case .readmeShots(let prefix, let outDir):
                await runReadmeShotsCapture(app: model, win: win, projectTitlePrefix: prefix, outputDir: outDir)
            case .modelsShots(let outDir):
                await runModelsShotsCapture(app: model, win: win, outputDir: outDir)
            case .stylesShots(let outDir):
                await runStylesShotsCapture(app: model, win: win, outputDir: outDir)
            case .videoShots(let outDir):
                await runVideoShotsCapture(app: model, win: win, outputDir: outDir)
            case .upscaleShots(let outDir):
                await runUpscaleShotsCapture(app: model, win: win, outputDir: outDir)
            case .filterShots(let outDir):
                await runFilterShotsCapture(app: model, win: win, outputDir: outDir)
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        model?.shutdownOnQuit()
        if let tempRoot { try? FileManager.default.removeItem(at: tempRoot) }
    }

    /// The content filter states of the accepted mockup (`#gallery`, a blurred tile's Light Table, the gear's Settings, the model menu).
    private func runFilterShotsCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        await app.modelSource.start()
        try? app.queue.pause()
        let lib: FilterFixtures.Library
        do { lib = try FilterFixtures.build(app: app) } catch {
            fputs("[qis-verify] filter fixtures failed: \(error)\n", stderr)
            NSApp.terminate(nil)
            return
        }
        app.reloadFromStore()
        app.selectProject(lib.project.id)
        app.previewBaseModelReady = true
        app.selectModel("krea-2-turbo")
        app.aspect = "16:9"
        app.resolutionMP = 2.0
        app.prompt = ""

        func shot(_ name: String, wait: UInt64 = 1_000_000_000) async {
            try? await Task.sleep(nanoseconds: wait)
            app.toast = nil
            try? await Task.sleep(nanoseconds: 150_000_000)
            captureWindowRegion(win: win, to: outputDir.appendingPathComponent("\(name).png"))
            fputs("[qis-verify] captured \(name).png\n", stderr)
        }
        let hiddenName = lib.filenames[3]
        // #gallery
        app.setWorkspaceTab(.gallery)
        app.galleryFilter = .all
        await shot("filter-gallery", wait: 1_800_000_000)
        // click a blurred tile: #lt on a hidden image
        app.openLightTable(filename: hiddenName)
        await shot("filter-lt-hidden")
        // the same stage when the filter model is missing: fail closed, with the Install action
        let g14 = lib.heldPositions[14]!
        let img14 = app.store.holdImage(
            generationID: g14.generationID, position: g14.position, filename: lib.filenames[14], seed: 1, width: 1920, height: 1072,
            reason: .filterNotInstalled)
        app.reloadFromStore()
        app.openLightTable(filename: img14.filename)
        await shot("filter-lt-not-installed")
        // Show anyway on #3: it is in the library now
        if let item = app.projectGroups.flatMap(\.images).first(where: { $0.storedImage.filename == hiddenName }) {
            app.revealHeld(image: item)
        }
        app.openLightTable(filename: hiddenName)
        await shot("filter-lt-shown")
        // the model menu: Krea 2 with "content filter always on"
        app.setWorkspaceTab(.prompts)
        app.showModelMenu = true
        await shot("filter-model-menu")
        app.showModelMenu = false
        // Settings (the app's Settings window)
        let settings = NSWindow(
            contentRect: NSRect(x: 80, y: 120, width: 520, height: 560), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        settings.title = "Quantum Image Studio Settings"
        settings.contentView = NSHostingView(rootView: SettingsView(app: app))
        settings.makeKeyAndOrderFront(nil)
        try? await Task.sleep(nanoseconds: 900_000_000)
        captureWindowRegion(win: settings, to: outputDir.appendingPathComponent("filter-settings.png"))
        fputs("[qis-verify] captured filter-settings.png\n", stderr)
        app.contentFilterEnabled = false
        try? await Task.sleep(nanoseconds: 500_000_000)
        captureWindowRegion(win: settings, to: outputDir.appendingPathComponent("filter-settings-off.png"))
        app.contentFilterEnabled = true
        settings.close()

        fputs("[qis-verify] captured filter shots (project \(lib.project.id))\n", stderr)
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    /// The Models sheet from the toolbar button, then from a composer Generate with Krea 2 Turbo not installed.
    private func runModelsShotsCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        await app.modelSource.start()
        app.openModels()
        try? await Task.sleep(nanoseconds: 1_500_000_000)
        captureWindowRegion(win: win, to: outputDir.appendingPathComponent("models.png"))
        fputs("[qis-verify] captured models.png (rows: \(app.models.rows.map(\.id)))\n", stderr)
        app.closeModels()
        try? await Task.sleep(nanoseconds: 400_000_000)
        app.selectModel("krea-2-turbo")
        app.prompt = "a red mug on a wooden table"
        app.submitGenerate()
        try? await Task.sleep(nanoseconds: 1_500_000_000)
        captureWindowRegion(win: win, to: outputDir.appendingPathComponent("models-needed.png"))
        fputs("[qis-verify] captured models-needed.png (focus: \(app.models.focus?.target ?? "nil") — \(app.models.focus?.reason ?? "nil"))\n", stderr)
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    /// The Krea styles: composer (no style), the popover with two styles applied, the composer with them, and a feed entry
    /// with its style tags. A fresh data root and the store at `QP_STORE_ROOT`; nothing is generated.
    private func runStylesShotsCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        await app.modelSource.start()
        app.selectModel("krea-2-turbo")
        // A finished generation that used two styles, with a small image, for the feed entry's tags.
        if let project = app.createNewProject(title: "Styles"),
           let gen = try? app.store.appendGeneration(
               projectID: project.id, prompt: "a lighthouse at dusk", modelID: "krea-2-turbo", n: 1, width: 1024, height: 1024, steps: 8,
               params: GenerationParams(aspect: "1:1", orientation: "landscape", enhance: false), seeds: [7],
               styles: [AppliedStyle(modelId: "retroanime", weight: 1.0), AppliedStyle(modelId: "sunsetblur", weight: 0.6)]) {
            _ = try? app.store.transitionGeneration(id: gen.id, to: .running)
            let name = "\(UUID().uuidString.lowercased()).png"
            if let src = app.styleCatalogue.styles.first.flatMap({ app.styleCatalogue.previewURL($0) }),
               let img = NSImage(contentsOf: src), let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
               let png = rep.representation(using: .png, properties: [:]) {
                try? FileManager.default.createDirectory(at: app.paths.imagesDir, withIntermediateDirectories: true)
                try? png.write(to: app.paths.imagesDir.appendingPathComponent(name))
                _ = try? app.store.addImage(generationID: gen.id, position: 0, filename: name, seed: 7, width: 320, height: 320)
            }
            _ = try? app.store.transitionGeneration(id: gen.id, to: .completed)
            app.selectProject(project.id)
        }
        app.prompt = "a lighthouse at dusk"
        try? await Task.sleep(nanoseconds: 1_200_000_000)
        app.toast = nil
        captureWindowRegion(win: win, to: outputDir.appendingPathComponent("styles-1-composer.png"))
        app.toggleStyle("retroanime")
        app.toggleStyle("sunsetblur")
        app.setStyleWeight("sunsetblur", 0.6)
        // The three states of the one `krea-2-styles` model, shown through the preview seam (no download runs here).
        app.previewBaseModelReady = true
        let states: [(String, AppModel.StylesInstallState)] = [
            ("2-popover-not-installed", .notInstalled), ("3-popover-downloading", .downloading(0.42)), ("4-popover-installed", .installed),
        ]
        for (name, state) in states {
            app.previewStylesState = state
            app.showStylePopover = true
            try? await Task.sleep(nanoseconds: 900_000_000)
            captureWindowRegion(win: win, to: outputDir.appendingPathComponent("styles-\(name).png"))
            fputs("[qis-verify] \(name): generate button = \(app.generateButtonTitle)\n", stderr)
            app.showStylePopover = false
            try? await Task.sleep(nanoseconds: 400_000_000)
            captureWindowRegion(win: win, to: outputDir.appendingPathComponent("styles-\(name)-composer.png"))
        }
        app.previewStylesState = nil
        app.previewBaseModelReady = false
        fputs("[qis-verify] captured styles shots (styles: \(app.composerStyles.map(\.modelId)), button: \(app.generateButtonTitle))\n", stderr)
        app.clearStyles()
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    /// The merged window's video states, named like the mockup's (`#feed`, `#turn-video`, `#refpick`, `#video-models`, `#gallery`, `#lt,v`…),
    /// on a fresh data root with the mockup's pictures and real MP4s (`VideoFixtures`). The queue stays paused; nothing is generated.
    private func runVideoShotsCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        fputs("[qis-verify] video shots: start\n", stderr)
        await app.modelSource.start()
        fputs("[qis-verify] model source started\n", stderr)
        try? app.queue.pause()
        let lib: VideoFixtures.Library
        do {
            lib = try await VideoFixtures.build(app: app)
        } catch {
            fputs("[qis-verify] fixtures failed: \(error)\n", stderr)
            NSApp.terminate(nil)
            return
        }
        app.reloadFromStore()
        app.selectProject(lib.synthwave.id)
        app.previewBaseModelReady = true
        app.previewStylesState = .installed
        app.selectModel("krea-2-turbo")
        app.toggleStyle("retroanime")
        app.aspect = "16:9"
        app.resolutionMP = 2.0
        app.imageCount = 2
        app.prompt = "Night drive poster, a convertible on a neon highway, palm silhouettes, chrome sun"
        let preview = try? Data(contentsOf: VideoFixtures.mockupImages.appendingPathComponent("lora_retroanime.jpg"))
        app.progress = QueueProgress(
            generationID: lib.runningGenerationID, imageIndex: 0, imageCount: 2, step: 5, steps: 8, stage: .denoise, loadingComponent: nil,
            etaSeconds: 40, previewJPEGData: preview, previewStep: 5)
        app.setWorkspaceTab(.prompts)
        // The queue is paused here so nothing runs; the toolbar shows the running state of the mockup.
        app.queuePaused = false

        func shot(_ name: String, wait: UInt64 = 1_000_000_000, keepToast: Bool = false) async {
            try? await Task.sleep(nanoseconds: wait)
            if !keepToast { app.toast = nil }
            app.queuePaused = false
            try? await Task.sleep(nanoseconds: 150_000_000)
            captureWindowRegion(win: win, to: outputDir.appendingPathComponent("\(name).png"))
            fputs("[qis-verify] captured \(name).png\n", stderr)
        }
        let groups = app.projectGroups
        let motoGroup = groups.first { $0.images.count == 2 && $0.root.prompt.contains("lone woman") }
        let moto = motoGroup?.images.first
        let foxItem = groups.flatMap(\.clips).first { $0.id == lib.foxClipFilename }

        // #feed
        await shot("feed", wait: 1_800_000_000)
        // #feed,hover — the first image tile of the moto entry shows Turn to video.
        if let motoGroup, let moto {
            app.forceScrollGroupID = motoGroup.id
            app.forceHoverTileFilename = moto.storedImage.filename
            await shot("feed-hover", wait: 1_200_000_000)
            app.forceHoverTileFilename = nil
        }
        // clip entry with a hovered tile
        if let foxItem, let foxGroup = groups.first(where: { $0.clips.contains { $0.id == foxItem.id } }) {
            app.forceScrollGroupID = foxGroup.id
            app.forceHoverClipID = foxItem.id
            await shot("feed-clip-hover", wait: 1_200_000_000)
            app.forceHoverClipID = nil
        }
        app.forceScrollGroupID = nil
        app.selectProject(lib.synthwave.id)
        // #turn-video
        if let moto {
            app.turnToVideo(item: moto)
            await shot("turn-video", wait: 900_000_000, keepToast: true)
        }
        // #video-settings (extra)
        app.showSettingsPopover = true
        await shot("video-settings")
        app.showSettingsPopover = false
        // #video-models
        app.showModelMenu = true
        await shot("video-models")
        app.showModelMenu = false
        // #video-models without the model installed
        app.previewBaseModelReady = false
        app.showModelMenu = true
        await shot("video-models-missing")
        app.showModelMenu = false
        app.previewBaseModelReady = true

        // #refpick (Image): Qwen-Image takes pictures; two are picked, one is a clip.
        app.setComposerMedium(.image)
        app.selectModel("qwen-image-2.1")
        app.prompt = "Put the cassette from picture 1 on the dashboard of the car in picture 2"
        app.addReferenceImage(filename: lib.cassImageFilename)
        app.openRefPicker()
        let ids = app.refPickerItems.map(\.id)
        if ids.count > 5 {
            app.toggleRefPick(ids[3])
            app.toggleRefPick(ids[5])
        }
        await shot("refpick")
        // #refpick,v (Video): a clip is picked, its frame choice appears.
        app.closeRefPicker()
        app.clearComposerReferences()
        app.setComposerMedium(.video)
        app.prompt = "The fox runs out of frame, the snow settles"
        app.openRefPicker()
        if let foxItem = app.refPickerItems.first(where: { $0.filename == foxItem?.storedClip.filename }) {
            app.toggleRefPick(foxItem.id)
        }
        await shot("refpick-v")
        // #refpick,file
        app.refPickerTab = .file
        await shot("refpick-file")
        app.closeRefPicker()
        app.refPickerTab = .library

        // #gallery, #gallery,f=vid
        app.setComposerMedium(.image)
        app.selectModel("krea-2-turbo")
        app.prompt = "Night drive poster, a convertible on a neon highway, palm silhouettes, chrome sun"
        app.setWorkspaceTab(.gallery)
        app.galleryFilter = .all
        await shot("gallery")
        app.galleryFilter = .clips
        await shot("gallery-fvid")
        app.galleryFilter = .all
        // #lt (image), #lt,v (clip)
        if let moto {
            app.openLightTable(filename: moto.storedImage.filename)
            await shot("lt")
        }
        if let foxItem {
            app.setComposerMedium(.video)
            app.prompt = "A close-up of a red fox walking through fresh snow at dawn, soft golden light"
            app.openLightTable(filename: foxItem.id)
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            app.player.seek(to: 2.13)
            await shot("lt-v", wait: 900_000_000)
        }
        // #queue
        app.setComposerMedium(.image)
        app.prompt = "Night drive poster, a convertible on a neon highway, palm silhouettes, chrome sun"
        app.setWorkspaceTab(.prompts)
        app.showQueuePopover = true
        await shot("queue")
        app.showQueuePopover = false

        fputs("[qis-verify] captured video shots (project \(lib.synthwave.id))\n", stderr)
        app.clearStyles()
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    /// "Upscale in Quantum Upscaler": the Light Table panels of an image and a clip, a hovered image tile and clip tile, and the two
    /// "not installed" popovers (`#lt,noqu,portal`, `#lt,noqu`), on a fresh data root with the video fixtures. What is installed
    /// comes from a fake launcher (nothing is uninstalled, opened or downloaded), which also records what the control opened.
    private func runUpscaleShotsCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        await app.modelSource.start()
        try? app.queue.pause()
        let lib: VideoFixtures.Library
        do {
            lib = try await VideoFixtures.build(app: app)
        } catch {
            fputs("[qis-verify] fixtures failed: \(error)\n", stderr)
            NSApp.terminate(nil)
            return
        }
        let launcher = FakeSuiteLauncher()
        app.suiteLauncher = launcher
        app.reloadFromStore()
        app.selectProject(lib.synthwave.id)
        app.previewBaseModelReady = true
        app.previewStylesState = .installed
        app.selectModel("krea-2-turbo")
        app.prompt = "Night drive poster, a convertible on a neon highway, palm silhouettes, chrome sun"
        app.queuePaused = false

        func shot(_ name: String, wait: UInt64 = 1_000_000_000) async {
            try? await Task.sleep(nanoseconds: wait)
            app.toast = nil
            capture(win: win, to: outputDir.appendingPathComponent("\(name).png"))
            fputs("[qis-verify] captured \(name).png\n", stderr)
        }
        func frameLine(_ id: String) {
            if let f = ControlFrameRegistry.shared.controlFrame(id) ?? ControlFrameRegistry.shared.frames[id] {
                fputs(String(format: "[qis-verify] FRAME %@: x=%.1f y=%.1f w=%.1f h=%.1f\n", id, f.minX, f.minY, f.width, f.height), stderr)
            }
        }
        let groups = app.projectGroups
        let moto = groups.first { $0.images.count == 2 && $0.root.prompt.contains("lone woman") }?.images.first
        let foxItem = groups.flatMap(\.clips).first { $0.id == lib.foxClipFilename }
        guard let moto, let foxItem else {
            fputs("[qis-verify] fixture image or clip missing\n", stderr)
            NSApp.terminate(nil)
            return
        }

        // Tile hovers: the image tile (Prompts feed) and the clip tile.
        app.setWorkspaceTab(.prompts)
        if let g = groups.first(where: { $0.images.contains { $0.id == moto.id } }) { app.forceScrollGroupID = g.id }
        app.forceHoverTileFilename = moto.storedImage.filename
        await shot("upscale-tile-image-hover", wait: 1_500_000_000)
        frameLine("feed.tileAction.upscale")
        app.forceHoverTileFilename = nil
        if let g = groups.first(where: { $0.clips.contains { $0.id == foxItem.id } }) { app.forceScrollGroupID = g.id }
        app.forceHoverClipID = foxItem.id
        await shot("upscale-tile-clip-hover", wait: 1_500_000_000)
        frameLine("clip.tileAction.upscale")
        app.forceHoverClipID = nil
        app.forceScrollGroupID = nil

        // The popover from a tile (QU and Portal both missing: the Download variant).
        launcher.installed = []
        app.forceHoverTileFilename = nil
        if let g = groups.first(where: { $0.images.contains { $0.id == moto.id } }) { app.forceScrollGroupID = g.id }
        try? await Task.sleep(nanoseconds: 1_500_000_000)
        app.forceHoverTileFilename = moto.storedImage.filename
        try? await Task.sleep(nanoseconds: 800_000_000)
        app.upscaleInQuantumUpscaler(image: moto, controlID: "feed.tileAction.upscale", anchor: ControlFrameRegistry.shared.controlFrame("feed.tileAction.upscale"))
        await shot("upscale-tile-popover-download")
        app.closeUpscalerOffer()
        app.forceHoverTileFilename = nil
        app.forceScrollGroupID = nil

        // Light Table, image panel.
        app.openLightTable(filename: moto.storedImage.filename)
        await shot("upscale-lt-image", wait: 1_200_000_000)
        frameLine("lt.action.upscale")
        launcher.installed = [UpscalerApps.portalBundleId]
        app.upscaleInQuantumUpscaler(image: moto, controlID: "lt.action.upscale", anchor: ControlFrameRegistry.shared.controlFrame("lt.action.upscale"))
        await shot("upscale-lt-noqu-portal")
        frameLine("upscaleOffer.popover")
        frameLine("upscaleOffer.cancel")
        frameLine("upscaleOffer.primary")
        app.closeUpscalerOffer()
        launcher.installed = []
        app.upscaleInQuantumUpscaler(image: moto, controlID: "lt.action.upscale", anchor: ControlFrameRegistry.shared.controlFrame("lt.action.upscale"))
        await shot("upscale-lt-noqu")
        app.closeUpscalerOffer()

        // Light Table, clip panel.
        app.setComposerMedium(.video)
        app.prompt = "A close-up of a red fox walking through fresh snow at dawn, soft golden light"
        app.openLightTable(filename: foxItem.id)
        try? await Task.sleep(nanoseconds: 1_200_000_000)
        app.player.seek(to: 2.13)
        await shot("upscale-lt-clip", wait: 900_000_000)
        frameLine("lt.clip.action.upscale")
        launcher.installed = [UpscalerApps.portalBundleId]
        app.upscaleInQuantumUpscaler(clip: foxItem, controlID: "lt.clip.action.upscale", anchor: ControlFrameRegistry.shared.controlFrame("lt.clip.action.upscale"))
        await shot("upscale-lt-clip-noqu-portal")
        app.closeUpscalerOffer()

        // Quantum Upscaler installed: the control opens the files and does nothing else.
        launcher.installed = [UpscalerApps.upscalerBundleId]
        app.upscaleInQuantumUpscaler(image: moto, controlID: "lt.action.upscale", anchor: nil)
        app.upscaleInQuantumUpscaler(clip: foxItem, controlID: "lt.clip.action.upscale", anchor: nil)
        fputs("[qis-verify] opened in Quantum Upscaler: \(launcher.opened.map { $0.lastPathComponent })\n", stderr)
        fputs("[qis-verify] popover open after installed click: \(app.upscalerOffer != nil); toast: \(app.toast ?? "nil")\n", stderr)

        app.clearStyles()
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runFullWorkspaceCapture(app: AppModel, win: NSWindow, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        app.toast = nil
        capture(win: win, to: outputDir.appendingPathComponent("1440-prompts.png"))
        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key }) {
            fputs(String(format: "[qis-verify] FRAME %@: w=%.1f h=%.1f\n", k, rect.width, rect.height), stderr)
        }
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    /// README screenshots (`assets/screenshots/*.png`): the three workspaces of one project of the library at
    /// `QIS_DATA_ROOT` (a copy of a real library, never the live one), the sidebar listing the other projects.
    /// The project is the one whose title starts with `projectTitlePrefix` and holds the most generations.
    private func runReadmeShotsCapture(app: AppModel, win: NSWindow, projectTitlePrefix: String, outputDir: URL) async {
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        app.toast = nil
        let candidates = app.projects.filter { ($0.project.title ?? "").hasPrefix(projectTitlePrefix) }
        guard let project = candidates.max(by: { $0.generationCount < $1.generationCount }) else {
            fputs("[qis-verify] no project titled \"\(projectTitlePrefix)…\" in \(app.paths.root.path)\n", stderr)
            NSApp.terminate(nil)
            return
        }
        app.selectProject(project.id)
        let shots: [(WorkspaceTab, String)] = [(.prompts, "prompts.png"), (.gallery, "gallery.png"), (.lightTable, "light-table.png")]
        for (tab, name) in shots {
            app.activeTab = tab
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            app.toast = nil
            capture(win: win, to: outputDir.appendingPathComponent(name))
            fputs("[qis-verify] captured \(tab.rawValue) -> \(outputDir.appendingPathComponent(name).path)\n", stderr)
        }
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func setWindowSize(_ win: NSWindow, width: CGFloat, height: CGFloat) {
        let origin = NSPoint(x: 40, y: max(40, (NSScreen.main?.frame.height ?? 1080) - height - 60))
        win.setFrame(NSRect(origin: origin, size: NSSize(width: width, height: height)), display: true, animate: false)
        WindowConfigurator.centreLights(win)
    }

    private func capture(win: NSWindow, to url: URL) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        p.arguments = ["-x", "-o", "-l", String(win.windowNumber), url.path]
        try? p.run()
        p.waitUntilExit()
    }

    private func captureWindowRegion(win: NSWindow, to url: URL) {
        let frame = win.frame
        let screenHeight = NSScreen.screens.first?.frame.height ?? 1080
        let x = Int(frame.origin.x.rounded())
        let y = Int((screenHeight - frame.origin.y - frame.height).rounded())
        let w = Int(frame.width.rounded())
        let h = Int(frame.height.rounded())
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        p.arguments = ["-x", "-o", "-R", "\(x),\(y),\(w),\(h)", url.path]
        try? p.run()
        p.waitUntilExit()
    }
}
