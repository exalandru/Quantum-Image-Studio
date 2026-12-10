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
///   3. `QP_STORE_ROOT=<temp store> qis-verify --models-shots <out-dir>`
///      The Models sheet (`models.png`) and the sheet opened from the composer by a missing model (`models-needed.png`),
///      through the same `AppModel` calls the toolbar and the Generate button make. Loads no model.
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
    case fullWorkspace(outDir: URL)
    case readmeShots(projectTitlePrefix: String, outDir: URL)
    case modelsShots(outDir: URL)
    case stylesShots(outDir: URL)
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
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        model?.shutdownOnQuit()
        if let tempRoot { try? FileManager.default.removeItem(at: tempRoot) }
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
