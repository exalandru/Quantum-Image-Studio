import AppKit
import Foundation
import QISCore
import QISUI
import SwiftUI

/// Dev-only verification executable (`qis-verify`, never copied into the app bundle).
/// Supports:
///   1. `qis-verify --install-sheet <state:a|b|c|d|e> <out.png>`
///      Captures the install model sheet in the requested state at 1440x900 and prints measured control heights.
///      For states B/E, pass `QIS_FAKE_RAM_GB=16`; for state D, pass `QIS_FAKE_FREE_GB=21`.
///   2. `qis-verify --install-model <model-id> <bits>`
///      Installs a model through `ModelInstaller` using the user's real `settings.json` (no UI window).
///   3. `qis-verify <output-dir>`
///      Original P3-B full workspace capture mode.
@main
@MainActor
enum QISVerifyCLI {
    static func main() {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            fputs("Usage: qis-verify <output-dir> | --install-sheet <a|b|c|d|e|f|g|h> <out.png> | --install-model <model-id> <bits>\n", stderr)
            exit(2)
        }

        if args[1] == "--install-model" {
            guard args.count >= 4, let bits = Int(args[3]) else {
                fputs("Usage: qis-verify --install-model <model-id> <bits>\n", stderr)
                exit(2)
            }
            let modelID = args[2]
            let sema = DispatchSemaphore(value: 0)
            var exitCode: Int32 = 0
            Task.detached {
                do {
                    try await runCLIInstall(modelID: modelID, bits: bits)
                } catch {
                    fputs("[qis-verify] ERROR: \(error.localizedDescription)\n", stderr)
                    exitCode = 1
                }
                sema.signal()
            }
            sema.wait()
            exit(exitCode)
        }

        if args[1] == "--install-rewriter" {
            let sema = DispatchSemaphore(value: 0)
            var exitCode: Int32 = 0
            Task.detached {
                do {
                    try await runCLIInstallRewriter()
                } catch {
                    fputs("[qis-verify] ERROR: \(error.localizedDescription)\n", stderr)
                    exitCode = 1
                }
                sema.signal()
            }
            sema.wait()
            exit(exitCode)
        }

        let mode: VerifyMode
        if args[1] == "--install-sheet" {
            guard args.count >= 4 else {
                fputs("Usage: qis-verify --install-sheet <a|b|c|d|e|f|g|h> <out.png>\n", stderr)
                exit(2)
            }
            mode = .installSheet(state: args[2].lowercased(), outURL: URL(fileURLWithPath: args[3]))
        } else if args[1] == "--popover-portrait" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --popover-portrait <out.png>\n", stderr)
                exit(2)
            }
            mode = .popoverPortrait(outURL: URL(fileURLWithPath: args[2]))
        } else if args[1] == "--popover-anima" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --popover-anima <out.png>\n", stderr)
                exit(2)
            }
            mode = .popoverAnima(outURL: URL(fileURLWithPath: args[2]))
        } else if args[1] == "--live-preview" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --live-preview <out-dir>\n", stderr)
                exit(2)
            }
            mode = .livePreview(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--upscale-verify" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --upscale-verify <out-dir>\n", stderr)
                exit(2)
            }
            mode = .upscaleVerify(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--refine-verify" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --refine-verify <out-dir>\n", stderr)
                exit(2)
            }
            mode = .refineVerify(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--edit-verify" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --edit-verify <out-dir>\n", stderr)
                exit(2)
            }
            mode = .editVerify(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--enhance-verify" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --enhance-verify <out-dir>\n", stderr)
                exit(2)
            }
            mode = .enhanceVerify(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--u2-verify" {
            guard args.count >= 3 else {
                fputs("Usage: qis-verify --u2-verify <out-dir>\n", stderr)
                exit(2)
            }
            mode = .u2Verify(outDir: URL(fileURLWithPath: args[2], isDirectory: true))
        } else if args[1] == "--readme-shots" {
            guard args.count >= 4 else {
                fputs("Usage: QIS_DATA_ROOT=<library copy> qis-verify --readme-shots <project-title-prefix> <out-dir>\n", stderr)
                exit(2)
            }
            mode = .readmeShots(projectTitlePrefix: args[2], outDir: URL(fileURLWithPath: args[3], isDirectory: true))
        } else {
            mode = .fullWorkspace(outDir: URL(fileURLWithPath: args[1], isDirectory: true))
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        let delegate = VerifyDelegate(mode: mode)
        app.delegate = delegate
        app.run()
    }

    nonisolated static func runCLIInstall(modelID: String, bits: Int) async throws {
        let paths = Paths.standard()
        let settings = try QISCore.Settings.load(from: paths.settingsURL)
        guard let model = Catalogue.model(id: modelID) else {
            throw ModelInstallError.modelNotAvailable(modelID: modelID)
        }
        let engineURL = resolveEngineURLForCLI()
        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))
        let installer = ModelInstaller(engine: host)
        fputs("[qis-verify] Installing \(model.label) (\(bits) bits) -> \(settings.modelsDirectory) (cache=\(settings.sourceCacheDirectory ?? "nil"))\n", stderr)
        let t0 = CFAbsoluteTimeGetCurrent()
        var lastComp = ""
        let info = try await installer.install(model: model, bits: bits, settings: settings) { prog in
            if prog.phase == .converting, let comp = prog.convertComponent, comp != lastComp {
                lastComp = comp
                fputs("[qis-verify]   converting \(comp) (\(prog.convertTensors) tensors)...\n", stderr)
            }
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        fputs(String(format: "[qis-verify] Installed %@ q%d at %@ (%.2f GB) in %.2fs\n",
                     info.modelID, info.bits, info.directory.path, Double(info.totalBytes) / 1e9, elapsed), stderr)
        await host.stopAndWait()
    }

    nonisolated static func runCLIInstallRewriter() async throws {
        let paths = Paths.standard()
        let settings = try QISCore.Settings.load(from: paths.settingsURL)
        let installer = RewriterInstaller()
        fputs("[qis-verify] Installing Gemma 4 E4B rewriter -> \(Rewriter.weightsDirectory(in: settings.modelsDirectoryURL).path)\n", stderr)
        let t0 = CFAbsoluteTimeGetCurrent()
        let dir = try await installer.install(settings: settings) { prog in
            if prog.phase == .copyingLocal || prog.phase == .downloading {
                fputs("[qis-verify]   \(prog.phase.rawValue): \(prog.currentFile)\n", stderr)
            }
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let size = Rewriter.installedSizeBytes(in: settings.modelsDirectoryURL)
        fputs(String(format: "[qis-verify] Installed rewriter at %@ (%.2f GB) in %.2fs\n",
                     dir.path, Double(size) / 1e9, elapsed), stderr)
    }

    nonisolated private static func resolveEngineURLForCLI() -> URL {
        let candidates = [
            "/Applications/Quantum Image Studio.app/Contents/MacOS/qis-engine",
            RepoPaths.root.appendingPathComponent("dist/Quantum Image Studio.app/Contents/MacOS/qis-engine").path,
            RepoPaths.root.appendingPathComponent("src/engine/.build/release/qis-engine").path,
        ]
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return URL(fileURLWithPath: candidates.last!)
    }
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
}

enum VerifyMode {
    case installSheet(state: String, outURL: URL)
    case popoverPortrait(outURL: URL)
    case popoverAnima(outURL: URL)
    case livePreview(outDir: URL)
    case upscaleVerify(outDir: URL)
    case refineVerify(outDir: URL)
    case editVerify(outDir: URL)
    case enhanceVerify(outDir: URL)
    case u2Verify(outDir: URL)
    case fullWorkspace(outDir: URL)
    case readmeShots(projectTitlePrefix: String, outDir: URL)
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
        switch mode {
        case .refineVerify, .editVerify, .enhanceVerify, .u2Verify:
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("qis-verify-\(UUID().uuidString)", isDirectory: true)
            tempRoot = tmp
            modelPaths = Paths(root: tmp)
            try? modelPaths.ensureDirectories()
            if case .editVerify = mode {
                let stdSettings = Paths.standard().settingsURL
                if FileManager.default.fileExists(atPath: stdSettings.path) {
                    try? FileManager.default.copyItem(at: stdSettings, to: modelPaths.settingsURL)
                }
            } else if case .enhanceVerify = mode {
                let stdSettings = Paths.standard().settingsURL
                if FileManager.default.fileExists(atPath: stdSettings.path) {
                    try? FileManager.default.copyItem(at: stdSettings, to: modelPaths.settingsURL)
                }
            } else if case .u2Verify = mode {
                let stdSettings = Paths.standard().settingsURL
                if FileManager.default.fileExists(atPath: stdSettings.path) {
                    try? FileManager.default.copyItem(at: stdSettings, to: modelPaths.settingsURL)
                }
            }
        default:
            modelPaths = Paths.standard()
        }
        // Install-sheet renders never touch the Keychain: state "h" pretends a token is stored.
        let model: AppModel
        if case .installSheet(let state, _) = mode {
            model = AppModel(paths: modelPaths, tokens: MemoryTokenStore(token: state == "h" ? "hf_render" : nil))
        } else {
            model = AppModel(paths: modelPaths)
        }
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
            case .installSheet(let state, let outURL):
                await runInstallSheetCapture(app: model, win: win, state: state, outURL: outURL)
            case .popoverPortrait(let outURL):
                await runPopoverPortraitCapture(app: model, win: win, outURL: outURL)
            case .popoverAnima(let outURL):
                await runPopoverAnimaCapture(app: model, win: win, outURL: outURL)
            case .livePreview(let outDir):
                await runLivePreviewCapture(app: model, win: win, outDir: outDir)
            case .upscaleVerify(let outDir):
                await runUpscaleVerifyCapture(app: model, win: win, outDir: outDir)
            case .refineVerify(let outDir):
                await runRefineVerifyCapture(app: model, win: win, outDir: outDir)
            case .editVerify(let outDir):
                await runEditVerifyCapture(app: model, win: win, outDir: outDir)
            case .enhanceVerify(let outDir):
                await runEnhanceVerifyCapture(app: model, win: win, outDir: outDir)
            case .u2Verify(let outDir):
                await runU2VerifyCapture(app: model, win: win, outDir: outDir)
            case .fullWorkspace(let outDir):
                await runFullWorkspaceCapture(app: model, win: win, outputDir: outDir)
            case .readmeShots(let prefix, let outDir):
                await runReadmeShotsCapture(app: model, win: win, projectTitlePrefix: prefix, outputDir: outDir)
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        model?.shutdownOnQuit()
    }

    private func runInstallSheetCapture(app: AppModel, win: NSWindow, state: String, outURL: URL) async {
        try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 400_000_000)
        app.toast = nil

        // Make sure sourceCacheDirectory is nil for states A/B/D/E so download size matches mockup
        app.settings.sourceCacheDirectory = nil

        switch state {
        case "a":
            if let qwen = Catalogue.model(id: "qwen-image-2.1") {
                app.openInstallSheet(for: qwen)
            }
        case "b":
            // With QIS_FAKE_RAM_GB=16, FLUX 3 Image Klein has 8/6 too heavy -> 4 bits offered (State B)
            if let flux = Catalogue.model(id: "flux-3-image-klein") {
                app.openInstallSheet(for: flux)
            }
        case "c":
            if let qwen = Catalogue.model(id: "qwen-image-2.1") {
                app.installProgress = InstallProgress(
                    modelID: qwen.id,
                    bits: 8,
                    phase: .converting,
                    fromSourceCache: false,
                    downloadDone: true,
                    bytesDownloaded: qwen.downloadSizeBytes,
                    downloadTotalBytes: qwen.downloadSizeBytes,
                    downloadFileIndex: 12,
                    downloadFileCount: 12,
                    convertDone: false,
                    convertComponent: "transformer",
                    convertTensor: 611,
                    convertTensors: 1932,
                    convertComponentProgress: [
                        "text_encoder": (398, 398),
                        "transformer": (611, 1932),
                    ],
                    convertBytesWritten: 11_400_000_000,
                    etaSeconds: 180,
                    verifyDone: false,
                    freedBytes: qwen.downloadSizeBytes
                )
                app.openInstallSheet(for: qwen)
            }
        case "d":
            if let qwen = Catalogue.model(id: "qwen-image-2.1") {
                app.openInstallSheet(for: qwen)
            }
        case "e":
            if let h3 = Catalogue.model(id: "h3-image") {
                app.openInstallSheet(for: h3)
            }
        case "f":
            // Gated model, nothing checked yet: explanation + token field.
            if let krea = Catalogue.model(id: "krea-2-turbo") {
                app.openInstallSheet(for: krea)
            }
        case "g":
            // Gated model, token valid but the licence is not accepted (403).
            if let krea = Catalogue.model(id: "krea-2-turbo") {
                app.openInstallSheet(for: krea)
                app.accessState = .licenceNotAccepted
                app.accessGate = krea.gates.first
            }
        case "h":
            // Fibo 2.0: the first licence is accepted, the companion repository's is not (403); a token is in the store.
            if let fibo = Catalogue.model(id: "fibo-2") {
                app.openInstallSheet(for: fibo)
                app.accessState = .licenceNotAccepted
                app.accessGate = fibo.gates.last
            }
        default:
            fputs("[qis-verify] Unknown install sheet state: \(state)\n", stderr)
        }

        try? await Task.sleep(nanoseconds: 500_000_000)
        capture(win: win, to: outURL)
        fputs("[qis-verify] captured state=\(state) -> \(outURL.path)\n", stderr)
        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key }) where k.hasPrefix("install.") {
            fputs(String(format: "[qis-verify] FRAME %@: w=%.1f h=%.1f\n", k, rect.width, rect.height), stderr)
        }

        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runPopoverPortraitCapture(app: AppModel, win: NSWindow, outURL: URL) async {
        try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 400_000_000)
        app.toast = nil
        app.selectModel("krea-2-turbo")
        app.aspect = "16:9"
        app.orientation = .portrait
        app.resolutionMP = 2.0
        app.showSettingsPopover = true
        try? await Task.sleep(nanoseconds: 500_000_000)
        capture(win: win, to: outURL)
        fputs("[qis-verify] captured popover-portrait (\(app.composerSettingsSummary)) -> \(outURL.path)\n", stderr)
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runPopoverAnimaCapture(app: AppModel, win: NSWindow, outURL: URL) async {
        try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 400_000_000)
        app.toast = nil
        app.selectModel("anima")
        app.setAnimaVariant("aesthetic")
        app.aspect = "16:9"
        app.orientation = .landscape
        app.resolutionMP = 2.0
        app.showSettingsPopover = true
        try? await Task.sleep(nanoseconds: 500_000_000)
        capture(win: win, to: outURL)
        fputs("[qis-verify] captured popover-anima (\(app.composerSettingsSummary)) -> \(outURL.path)\n", stderr)
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runLivePreviewCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 400_000_000)
        app.toast = nil

        // Create a temporary project for the live preview run and delete it afterwards so user library stays clean.
        let prevProjectID = app.selectedProjectID
        guard let tempProj = app.createNewProject(title: "A1 Live Preview Verify") else {
            fputs("[qis-verify] ERROR: failed to create temp project\n", stderr)
            NSApp.terminate(nil)
            return
        }

        app.selectModel("anima")
        app.setAnimaVariant("turbo")
        app.aspect = "1:1"
        app.orientation = .landscape
        app.resolutionMP = 1.0
        app.imageCount = 1
        app.prompt = "2D vector illustration, 80s synthwave night drive poster, neon sun over coastal highway, palm silhouettes"
        app.submitGenerate()

        var capturedEarly = false
        var capturedMid = false
        var capturedLate = false
        let deadline = CFAbsoluteTimeGetCurrent() + 180.0

        while CFAbsoluteTimeGetCurrent() < deadline {
            if let prog = app.progress, prog.previewJPEGData != nil {
                if !capturedEarly && prog.previewStep >= 1 && prog.previewStep <= 3 {
                    try? await Task.sleep(nanoseconds: 120_000_000)
                    capture(win: win, to: outDir.appendingPathComponent("preview-early.png"))
                    fputs("[qis-verify] captured preview-early at step \(prog.previewStep)/\(prog.steps)\n", stderr)
                    capturedEarly = true
                } else if !capturedMid && prog.previewStep >= 5 && prog.previewStep <= 7 {
                    try? await Task.sleep(nanoseconds: 120_000_000)
                    capture(win: win, to: outDir.appendingPathComponent("preview-mid.png"))
                    fputs("[qis-verify] captured preview-mid at step \(prog.previewStep)/\(prog.steps)\n", stderr)
                    capturedMid = true
                } else if !capturedLate && prog.previewStep >= 9 {
                    try? await Task.sleep(nanoseconds: 120_000_000)
                    capture(win: win, to: outDir.appendingPathComponent("preview-late.png"))
                    fputs("[qis-verify] captured preview-late at step \(prog.previewStep)/\(prog.steps)\n", stderr)
                    capturedLate = true
                }
            }
            if app.activeGenerations.isEmpty && (capturedEarly || capturedMid || capturedLate) {
                break
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }

        // Clean up temp project
        _ = try? app.store.deleteProject(id: tempProj.id)
        if let prev = prevProjectID {
            app.selectProject(prev)
        }
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runUpscaleVerifyCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 500_000_000)
        app.toast = nil

        // Pick a project that has images (prefer Synthwave if present, else first project with images)
        let targetProj = app.projects.first(where: { ($0.project.title ?? "").localizedCaseInsensitiveContains("Synthwave") && $0.imageCount > 0 })
            ?? app.projects.first(where: { $0.imageCount > 0 })
        if let targetProj {
            app.selectProject(targetProj.id)
            try? await Task.sleep(nanoseconds: 350_000_000)
        }

        // 1. Gallery with upscale popover open on a tile (showing "First use downloads 9 MB." for Illustration if absent)
        app.setWorkspaceTab(.gallery)
        try? await Task.sleep(nanoseconds: 450_000_000)
        if let firstImg = app.galleryTiles.compactMap({ tile -> ProjectGroupImage? in
            if case .image(let img) = tile { return img }
            return nil
        }).first {
            // Anchor near top-left tile hover area matching v2-upscale-pop.png
            let anchor = CGRect(x: 385, y: 120, width: 28, height: 28)
            app.openUpscalePopover(for: firstImg, anchor: anchor)
            app.upscaleScale = 4
            app.upscaleModel = .illustration
            app.upscalerInstalledByID[Upscalers.illustration.id] = false
            try? await Task.sleep(nanoseconds: 400_000_000)
            capture(win: win, to: outDir.appendingPathComponent("u1-gallery-popover.png"))
            fputs("[qis-verify] captured u1-gallery-popover.png\n", stderr)
            app.closeUpscalePopover()
        }

        // 2. Light Table with upscale popover open from the info panel "Upscale…" button
        app.setWorkspaceTab(.lightTable)
        try? await Task.sleep(nanoseconds: 450_000_000)
        if case .image(let ltItem) = app.currentLightTableFrame {
            let ltAnchor = ControlFrameRegistry.shared.frames["lt.action.upscale"]
                ?? CGRect(x: 1140, y: 420, width: 260, height: 32)
            app.openUpscalePopover(for: ltItem, anchor: ltAnchor)
            app.upscaleScale = 4
            app.upscaleModel = .photo
            try? await Task.sleep(nanoseconds: 400_000_000)
            capture(win: win, to: outDir.appendingPathComponent("u1-lt-popover.png"))
            fputs("[qis-verify] captured u1-lt-popover.png\n", stderr)
            app.closeUpscalePopover()
        }

        // 3. Create a temporary project with a real 1024x1024 image, run a REAL upscale x4 through the real engine,
        //    capture the queue popover during the upscale, and capture the 4096x4096 result in Light Table!
        let prevProjectID = app.selectedProjectID
        if let tempProj = app.createNewProject(title: "U1 Upscale Verify") {
            let srcGen = try? app.store.appendGeneration(
                projectID: tempProj.id,
                prompt: "retro audio cassette on a neon grid, synthwave album art",
                modelID: "krea-2-turbo",
                n: 1,
                width: 1024,
                height: 1024,
                steps: 8,
                seeds: [4242],
                createdAt: Date().timeIntervalSince1970 - 10
            )
            if let srcGen {
                _ = try? app.store.transitionGeneration(id: srcGen.id, to: .running)
                let srcFilename = "u1-verify-src-\(UUID().uuidString.prefix(8)).png"
                let srcURL = app.paths.imageURL(srcFilename)
                // Prefer copying an existing 1024x1024 PNG from the library if one exists, else use golden source
                let golden1024 = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/goldens/esrgan/source_1024x576.png")
                if FileManager.default.fileExists(atPath: golden1024.path) {
                    try? FileManager.default.copyItem(at: golden1024, to: srcURL)
                    _ = try? ThumbnailGenerator.generate(from: srcURL, to: app.paths.thumbnailURL(srcFilename))
                    _ = try? app.store.addImage(
                        generationID: srcGen.id,
                        position: 0,
                        filename: srcFilename,
                        seed: 4242,
                        width: 1024,
                        height: 576
                    )
                }
                _ = try? app.store.transitionGeneration(id: srcGen.id, to: .completed)
                app.selectProject(tempProj.id)
                app.setWorkspaceTab(.lightTable)
                try? await Task.sleep(nanoseconds: 400_000_000)

                if case .image(let srcItem) = app.currentLightTableFrame {
                    app.submitUpscale(for: srcItem, scale: 4, model: .photo)
                    app.showQueuePopover = true

                    var capturedQueue = false
                    let deadline = CFAbsoluteTimeGetCurrent() + 90.0
                    while CFAbsoluteTimeGetCurrent() < deadline {
                        if !capturedQueue, let prog = app.progress, prog.isUpscale, prog.tile >= 2 {
                            try? await Task.sleep(nanoseconds: 80_000_000)
                            capture(win: win, to: outDir.appendingPathComponent("u1-queue-upscale.png"))
                            fputs("[qis-verify] captured u1-queue-upscale.png at tile \(prog.tile)/\(prog.tiles)\n", stderr)
                            capturedQueue = true
                            app.showQueuePopover = false
                        }
                        if app.activeGenerations.isEmpty && capturedQueue {
                            break
                        }
                        try? await Task.sleep(nanoseconds: 80_000_000)
                    }

                    // 4. Capture the completed upscaled result in Light Table
                    app.showQueuePopover = false
                    app.toast = nil
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    capture(win: win, to: outDir.appendingPathComponent("u1-lt-result.png"))
                    fputs("[qis-verify] captured u1-lt-result.png\n", stderr)
                }
            }
            _ = try? app.store.deleteProject(id: tempProj.id)
            if let prev = prevProjectID {
                app.selectProject(prev)
            }
        }

        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key }) where k.hasPrefix("upscale.") {
            fputs(String(format: "[qis-verify] FRAME %@: w=%.1f h=%.1f\n", k, rect.width, rect.height), stderr)
        }

        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runRefineVerifyCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        defer {
            if let tmp = tempRoot {
                try? FileManager.default.removeItem(at: tmp)
            }
        }
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)

        let repoRoot = RepoPaths.root
        let srcCandidate = repoRoot.appendingPathComponent("build/agents/s3-bench-1024x1024.png")
        let refCandidate = repoRoot.appendingPathComponent("tools/goldens/fixtures/img2img_512.png")

        if let proj = try? app.store.createProject(title: "Coastal Highway") {
            let srcFilename = "r1-src.png"
            let refFilename = "r1-refined.png"
            if FileManager.default.fileExists(atPath: srcCandidate.path) {
                try? FileManager.default.copyItem(at: srcCandidate, to: app.paths.imageURL(srcFilename))
                _ = try? ThumbnailGenerator.generate(from: app.paths.imageURL(srcFilename), to: app.paths.thumbnailURL(srcFilename))
            }
            let refinedSrc = FileManager.default.fileExists(atPath: refCandidate.path) ? refCandidate : srcCandidate
            if FileManager.default.fileExists(atPath: refinedSrc.path) {
                try? FileManager.default.copyItem(at: refinedSrc, to: app.paths.imageURL(refFilename))
                _ = try? ThumbnailGenerator.generate(from: app.paths.imageURL(refFilename), to: app.paths.thumbnailURL(refFilename))
            }

            if let srcGen = try? app.store.appendGeneration(
                projectID: proj.id,
                prompt: "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes",
                modelID: "krea-2-turbo",
                n: 1,
                width: 1024,
                height: 1024,
                steps: 8,
                params: GenerationParams(sampler: "er_sde"),
                seeds: [42],
                createdAt: Date().timeIntervalSince1970 - 60
            ) {
                _ = try? app.store.transitionGeneration(id: srcGen.id, to: .running)
                _ = try? app.store.addImage(generationID: srcGen.id, position: 0, filename: srcFilename, seed: 42, width: 1024, height: 1024)
                _ = try? app.store.transitionGeneration(id: srcGen.id, to: .completed)

                if let refGen = try? app.store.appendGeneration(
                    projectID: proj.id,
                    prompt: srcGen.prompt,
                    modelID: "krea-2-turbo",
                    kind: "img2img",
                    n: 1,
                    width: 1024,
                    height: 1024,
                    steps: 8,
                    params: GenerationParams(
                        sampler: "er_sde",
                        imageStrength: Catalogue.defaultRefineStrength,
                        sourceGenerationID: srcGen.id,
                        sourceImageFilename: srcFilename
                    ),
                    seeds: [9012],
                    contextImage: srcFilename,
                    createdAt: Date().timeIntervalSince1970 - 10
                ) {
                    _ = try? app.store.transitionGeneration(id: refGen.id, to: .running)
                    _ = try? app.store.addImage(generationID: refGen.id, position: 0, filename: refFilename, seed: 9012, width: 1024, height: 1024)
                    _ = try? app.store.transitionGeneration(id: refGen.id, to: .completed)
                }
            }

            app.selectProject(proj.id)
            app.toast = nil

            // 1. Gallery with forced hover actions showing Refine
            app.setWorkspaceTab(.gallery)
            app.forceHoverTileFilename = srcFilename
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("r1-hover-refine.png"))
            fputs("[qis-verify] captured r1-hover-refine.png\n", stderr)

            // 2. Prompts feed showing refined entry with its "Refined from" thumbnail chip
            app.forceHoverTileFilename = nil
            app.setWorkspaceTab(.prompts)
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("r1-refined-entry.png"))
            fputs("[qis-verify] captured r1-refined-entry.png\n", stderr)

            // 3. Light Table on refined image showing Refined from chip + Refine action
            app.openLightTable(filename: refFilename)
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("r1-lt-refine.png"))
            fputs("[qis-verify] captured r1-lt-refine.png\n", stderr)
        }

        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key })
            where k.contains("refine") || k.contains("Refined")
        {
            fputs(String(format: "[qis-verify] FRAME %@: w=%.1f h=%.1f\n", k, rect.width, rect.height), stderr)
        }

        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runEditVerifyCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        defer {
            if let tmp = tempRoot {
                try? FileManager.default.removeItem(at: tmp)
            }
        }
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)

        let repoRoot = RepoPaths.root
        let ref1Src = repoRoot.appendingPathComponent("tools/goldens/fixtures/edit_ref_landscape.png")
        let ref2Src = repoRoot.appendingPathComponent("tools/goldens/fixtures/edit_ref_portrait.png")
        let editedSrc = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/goldens/qwen21/edit_2ref_e2e_512x512.png")

        if let proj = try? app.store.createProject(title: "Editorial Reference Study") {
            let ref1Name = "e1-ref-landscape.png"
            let ref2Name = "e1-ref-portrait.png"
            let editedName = "e1-edited-result.png"

            for (src, dstName) in [(ref1Src, ref1Name), (ref2Src, ref2Name), (editedSrc, editedName)] {
                if FileManager.default.fileExists(atPath: src.path) {
                    let dst = app.paths.imageURL(dstName)
                    try? FileManager.default.copyItem(at: src, to: dst)
                    _ = try? ThumbnailGenerator.generate(from: dst, to: app.paths.thumbnailURL(dstName))
                }
            }

            if let editGen = try? app.store.appendGeneration(
                projectID: proj.id,
                prompt: "place the ceramic subject from the first reference inside the sunlit studio from the second reference, editorial photography",
                modelID: "qwen-image-2.1",
                kind: "edit",
                n: 1,
                width: 1024,
                height: 1024,
                steps: 40,
                params: GenerationParams(referenceImages: [ref1Name, ref2Name]),
                seeds: [42],
                contextImage: ref1Name,
                createdAt: Date().timeIntervalSince1970 - 30
            ) {
                _ = try? app.store.transitionGeneration(id: editGen.id, to: .running)
                _ = try? app.store.addImage(
                    generationID: editGen.id,
                    position: 0,
                    filename: editedName,
                    seed: 42,
                    width: 1024,
                    height: 1024
                )
                _ = try? app.store.transitionGeneration(id: editGen.id, to: .completed)
            }

            app.selectProject(proj.id)
            app.setWorkspaceTab(.prompts)
            app.toast = nil

            // 1. Edited entry with its 2 reference chips (composer Context row empty)
            app.composerReferenceFilenames = []
            app.prompt = ""
            app.selectModel("qwen-image-2.1")
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("e1-edited-entry-chips.png"))
            fputs("[qis-verify] captured e1-edited-entry-chips.png\n", stderr)

            // 2. Context row with 2 reference chips for Qwen-Image 2.1
            app.composerReferenceFilenames = [ref1Name, ref2Name]
            app.prompt = "combine both references into a warm afternoon architectural still life"
            app.selectModel("qwen-image-2.1")
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("e1-context-qwen-2chips.png"))
            fputs("[qis-verify] captured e1-context-qwen-2chips.png (hint=\(app.contextRowHint))\n", stderr)

            // 3. Context row with 2 reference chips for Ideogram 4 (hint + non-disabled Generate button)
            app.selectModel("ideogram-4")
            try? await Task.sleep(nanoseconds: 450_000_000)
            capture(win: win, to: outDir.appendingPathComponent("e1-context-ideogram-hint.png"))
            fputs("[qis-verify] captured e1-context-ideogram-hint.png (hint=\(app.contextRowHint), btn=\(app.generateButtonTitle))\n", stderr)
        }

        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runEnhanceVerifyCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        defer {
            if let tmp = tempRoot {
                try? FileManager.default.removeItem(at: tmp)
            }
        }
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)

        let repoRoot = RepoPaths.root
        let sampleSrc = repoRoot.appendingPathComponent("build/agents/s3-bench-1024x1024.png")

        if let proj = try? app.store.createProject(title: "Prompt Enhance Study") {
            let imgName = "p2-sample.png"
            if FileManager.default.fileExists(atPath: sampleSrc.path) {
                let dst = app.paths.imageURL(imgName)
                try? FileManager.default.copyItem(at: sampleSrc, to: dst)
                _ = try? ThumbnailGenerator.generate(from: dst, to: app.paths.thumbnailURL(imgName))
            }

            if let enhGen = try? app.store.appendGeneration(
                projectID: proj.id,
                prompt: "a neon sign reading \"QUANTUM STUDIO\" in a rainy Tokyo alleyway at night",
                rewrittenPrompt: "A glowing crimson neon sign reading \"QUANTUM STUDIO\" mounted in weathered dark aluminium lettering above a narrow rain-slicked Tokyo alleyway at night, reflections shimmering across wet dark asphalt and puddles, warm tungsten glow spilling from shuttered shopfronts, fine mist drifting through cool night air, moody cinematic atmosphere, medium-wide street-level framing with deep perspective.",
                modelID: "krea-2-turbo",
                n: 1,
                width: 1024,
                height: 1024,
                steps: 8,
                params: GenerationParams(sampler: "er_sde", enhance: true),
                seeds: [42],
                createdAt: Date().timeIntervalSince1970 - 30
            ) {
                _ = try? app.store.transitionGeneration(id: enhGen.id, to: .running)
                _ = try? app.store.addImage(generationID: enhGen.id, position: 0, filename: imgName, seed: 42, width: 1024, height: 1024)
                _ = try? app.store.transitionGeneration(id: enhGen.id, to: .completed)

                app.selectProject(proj.id)
                app.setWorkspaceTab(.prompts)
                app.toast = nil

                // 1. Composer with Enhance on
                app.selectModel("krea-2-turbo")
                app.composerEnhance = true
                app.prompt = "a red ceramic mug on a weathered oak table, warm morning sunlight"
                app.forceExpandEnhancedPromptGroupID = nil
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outDir.appendingPathComponent("p2-composer-enhance-on.png"))
                fputs("[qis-verify] captured p2-composer-enhance-on.png\n", stderr)

                // 2. Entry with "Enhanced prompt" open
                app.forceExpandEnhancedPromptGroupID = enhGen.groupID
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outDir.appendingPathComponent("p2-entry-enhanced-open.png"))
                fputs("[qis-verify] captured p2-entry-enhanced-open.png\n", stderr)

                // 3. Ideogram 4 selected (locked Enhance toggle)
                app.forceExpandEnhancedPromptGroupID = nil
                app.selectModel("ideogram-4")
                app.prompt = "a vintage travel poster reading \"ZURICH EXPRESS\" with a red mountain train"
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outDir.appendingPathComponent("p2-ideogram-locked.png"))
                fputs("[qis-verify] captured p2-ideogram-locked.png\n", stderr)

                // 4. Component install sheet
                app.openRewriterInstallSheet(pendingAction: .enableEnhance)
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outDir.appendingPathComponent("p2-rewriter-sheet.png"))
                fputs("[qis-verify] captured p2-rewriter-sheet.png\n", stderr)
                app.closeRewriterInstallSheet()
            }
        }

        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key })
            where k.contains("enhance") || k.contains("rewriter")
        {
            fputs(String(format: "[qis-verify] FRAME %@: w=%.1f h=%.1f\n", k, rect.width, rect.height), stderr)
        }

        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 150_000_000)
        NSApp.terminate(nil)
    }

    private func runU2VerifyCapture(app: AppModel, win: NSWindow, outDir: URL) async {
        defer {
            if let tmp = tempRoot {
                try? FileManager.default.removeItem(at: tmp)
            }
        }
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)
        app.toast = nil

        // Create a sample project so the main window isn't empty behind the picker/alert
        if let proj = try? app.store.createProject(title: "Studio") {
            app.selectProject(proj.id)
        }
        app.refreshWeightsAndDisk()

        // Pick an installed model that has original weights in the source cache (prefer fibo-2 or krea-2-turbo)
        let targetModel = Catalogue.models.first(where: { $0.id == "fibo-2" && app.canDeleteOriginalWeights(for: $0) })
            ?? Catalogue.models.first(where: { app.canDeleteOriginalWeights(for: $0) })
            ?? Catalogue.model(id: "krea-2-turbo")!

        // 1. Row menu with "Delete original weights…"
        app.showModelMenu = true
        app.forceOpenRowMenuModelID = targetModel.id
        try? await Task.sleep(nanoseconds: 450_000_000)
        capture(win: win, to: outDir.appendingPathComponent("u2-row-menu.png"))
        fputs("[qis-verify] captured u2-row-menu.png (model=\(targetModel.id), canDelete=\(app.canDeleteOriginalWeights(for: targetModel)))\n", stderr)

        // 2. Confirmation alert (read-only plan only — NEVER deletes anything!)
        app.forceOpenRowMenuModelID = nil
        app.showModelMenu = false
        app.confirmDeleteOriginalWeights(targetModel)
        try? await Task.sleep(nanoseconds: 550_000_000)
        captureWindowRegion(win: win, to: outDir.appendingPathComponent("u2-delete-alert.png"))
        fputs("[qis-verify] captured u2-delete-alert.png (pending=\(app.originalWeightsPendingDelete != nil))\n", stderr)
        app.originalWeightsPendingDelete = nil
        try? await Task.sleep(nanoseconds: 250_000_000)

        // 3. Settings window showing Upscalers section
        let settingsHosting = NSHostingView(rootView: SettingsView(app: app).preferredColorScheme(.dark))
        let settingsWin = NSWindow(
            contentRect: NSRect(x: 200, y: 120, width: 520, height: 640),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        settingsWin.title = "Settings"
        settingsWin.appearance = NSAppearance(named: .darkAqua)
        settingsWin.contentView = settingsHosting
        settingsWin.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        try? await Task.sleep(nanoseconds: 500_000_000)
        capture(win: settingsWin, to: outDir.appendingPathComponent("u2-settings-upscalers.png"))
        fputs("[qis-verify] captured u2-settings-upscalers.png\n", stderr)
        settingsWin.close()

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
