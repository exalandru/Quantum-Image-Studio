import AppKit
import Foundation
import QISCore
import QISUI
import SwiftUI

/// Dev-only verification executable (`qis-verify`, never copied into `dist/QIS.app`).
/// Runs `MainView` in a real `NSWindow` against an isolated data root (`QIS_DATA_ROOT`),
/// captures all P3-B screenshots at 1440×900 and 2800×900, measures control heights in-process,
/// verifies per-project workspace persistence and retired-model handling, and runs a live
/// Krea 2 Turbo Vary from the Light Table in a temporary test project that is deleted afterwards.
@main
@MainActor
enum QISVerifyCLI {
    static func main() {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            fputs("Usage: qis-verify <output-dir>\n", stderr)
            exit(2)
        }
        let outDir = URL(fileURLWithPath: args[1], isDirectory: true)

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        let delegate = VerifyDelegate(outputDir: outDir)
        app.delegate = delegate
        app.run()
    }
}

@MainActor
final class VerifyDelegate: NSObject, NSApplicationDelegate {
    let outputDir: URL
    var window: NSWindow?
    var model: AppModel?

    init(outputDir: URL) {
        self.outputDir = outputDir
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let model = AppModel(paths: Paths.standard())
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
            await runVerification(app: model, win: win, outputDir: outputDir)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        model?.shutdownOnQuit()
    }

    private func runVerification(app: AppModel, win: NSWindow, outputDir: URL) async {
        let fm = FileManager.default
        try? fm.createDirectory(at: outputDir, withIntermediateDirectories: true)
        var logLines: [String] = []
        func log(_ msg: String) {
            logLines.append(msg)
            fputs("[qis-verify] \(msg)\n", stderr)
        }

        log("data_root=\(app.paths.root.path)")
        log("projects_count=\(app.projects.count)")

        // Wait for initial layout and dismiss initial QDS import toast before taking screenshots
        try? await Task.sleep(nanoseconds: 500_000_000)
        app.toast = nil

        // Select Synthwave (imported from QDS into temp root)
        if let synth = app.projects.first(where: { $0.project.title == "Synthwave" }) {
            app.selectProject(synth.id)
            log("selected_project=Synthwave images=\(synth.imageCount)")
        } else if let first = app.projects.first {
            app.selectProject(first.id)
            log("selected_project=\(first.project.title ?? first.id) images=\(first.imageCount)")
        }

        // --- 1. Gallery at 1440x900 & 2800x900 ---
        app.setWorkspaceTab(.gallery)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-gallery.png"))
        log("captured 1440-gallery.png tiles=\(app.galleryTiles.count)")

        // Gallery with search ("tokyo")
        app.searchQuery = "tokyo"
        try? await Task.sleep(nanoseconds: 350_000_000)
        log("gallery_search_tokyo_matches=\(app.filteredProjects.count)")
        capture(win: win, to: outputDir.appendingPathComponent("1440-gallery-search.png"))

        setWindowSize(win, width: 2800, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("2800-gallery-search.png"))

        app.searchQuery = ""
        try? await Task.sleep(nanoseconds: 350_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("2800-gallery.png"))

        // --- 2. Per-project workspace persistence check ---
        if let synth = app.projects.first(where: { $0.project.title == "Synthwave" }),
           let other = app.projects.first(where: { $0.id != synth.id }) {
            app.selectProject(other.id)
            let otherTab = app.activeTab
            app.selectProject(synth.id)
            let synthRestoredTab = app.activeTab
            log("workspace_persistence: other=\(otherTab.rawValue) synth_restored=\(synthRestoredTab.rawValue)")
        }

        // --- 3. Light Table at 1440x900 & 2800x900 ---
        app.setWorkspaceTab(.lightTable)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-lt.png"))
        log("captured 1440-lt.png frames=\(app.lightTableFrames.count)")

        // Test retired-model Reuse settings & Vary toast across imported projects
        outerRetired: for proj in app.projects {
            app.selectProject(proj.id)
            for frame in app.lightTableFrames {
                if case .image(let item) = frame {
                    let modelEntry = Catalogue.resolveForHistory(modelID: item.generation.modelID)
                    if modelEntry.status == .retired {
                        let prevModel = app.selectedModelID
                        app.reuseSettings(from: item.generation)
                        let reuseToast = app.toast ?? "nil"
                        let varied = app.vary(from: item.generation, rootPrompt: item.root.prompt)
                        let varyToast = app.toast ?? "nil"
                        log("retired_model_check: model=\(modelEntry.id) modelChanged=\(app.selectedModelID != prevModel) reuseToast='\(reuseToast)' varyEnqueued=\(varied != nil) varyToast='\(varyToast)'")
                        app.toast = nil
                        break outerRetired
                    }
                }
            }
        }
        // Re-select Synthwave in Light Table for 2800x900 shot
        if let synth = app.projects.first(where: { $0.project.title == "Synthwave" }) {
            app.selectProject(synth.id)
            app.setWorkspaceTab(.lightTable)
        }

        setWindowSize(win, width: 2800, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("2800-lt.png"))

        // --- 4. Light Table with a portrait image (height > width) ---
        var portraitFound = false
        for proj in app.projects {
            app.selectProject(proj.id)
            app.setWorkspaceTab(.lightTable)
            if let portrait = app.lightTableFrames.first(where: { frame in
                if case .image(let img) = frame { return img.height > img.width }
                return false
            }) {
                app.selectLightTableFrame(id: portrait.id)
                setWindowSize(win, width: 1440, height: 900)
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("1440-lt-portrait.png"))
                setWindowSize(win, width: 2800, height: 900)
                try? await Task.sleep(nanoseconds: 450_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("2800-lt-portrait.png"))
                if case .image(let img) = portrait {
                    log("captured lt-portrait: project=\(proj.project.title ?? proj.id) size=\(img.width)x\(img.height)")
                }
                portraitFound = true
                break
            }
        }
        if !portraitFound {
            log("WARNING: no portrait image found in imported projects")
        }

        // --- 5. Filmstrip scrolled on Synthwave (select frame near end) ---
        if let synth = app.projects.first(where: { $0.project.title == "Synthwave" }) {
            app.selectProject(synth.id)
            app.setWorkspaceTab(.lightTable)
            let frames = app.lightTableFrames
            if frames.count > 10 {
                let targetIdx = frames.count - 3
                app.selectLightTableFrame(id: frames[targetIdx].id)
                setWindowSize(win, width: 1440, height: 900)
                try? await Task.sleep(nanoseconds: 500_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("1440-lt-scrolled.png"))
                setWindowSize(win, width: 2800, height: 900)
                try? await Task.sleep(nanoseconds: 500_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("2800-lt-scrolled.png"))
                log("captured lt-scrolled: index=\(targetIdx + 1)/\(frames.count)")
            }
        }

        // Collect all measured control frames so far (1440x900)
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)
        log("=== MEASURED CONTROL FRAMES ===")
        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key }) {
            log(String(format: "FRAME %@: w=%.1f h=%.1f", k, rect.width, rect.height))
        }

        // --- 6. Live Krea 2 Turbo generation in Gallery + Vary from Light Table ---
        guard let testProject = app.createNewProject(title: "P3B Vary Verification") else {
            log("ERROR: could not create test project")
            writeLog(logLines, to: outputDir)
            app.shutdownOnQuit()
            NSApp.terminate(nil)
            return
        }
        log("created_test_project=\(testProject.id)")

        app.setWorkspaceTab(.gallery)
        app.selectModel("krea-2-turbo")
        app.aspect = "1:1"
        app.resolutionMP = 0.25 // 512x512
        app.imageCount = 1
        app.prompt = "minimalist geometric lighthouse on a dark volcanic coast, crisp vector illustration"
        if app.queuePaused { app.togglePause() }

        log("submitting_initial_krea2: size=512x512 steps=\(app.effectiveStepsForSelectedModel)")
        app.submitGenerate()

        // Capture running generation in Gallery at 1440 and 2800
        var capturedRunning = false
        var initialGen: Generation?
        let start1 = Date()
        while Date().timeIntervalSince(start1) < 120 {
            if !capturedRunning, let prog = app.progress, prog.step >= 2 {
                setWindowSize(win, width: 1440, height: 900)
                try? await Task.sleep(nanoseconds: 180_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("1440-gallery-running.png"))
                setWindowSize(win, width: 2800, height: 900)
                try? await Task.sleep(nanoseconds: 220_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("2800-gallery-running.png"))
                setWindowSize(win, width: 1440, height: 900)
                log("captured_gallery_running: step=\(prog.step)/\(prog.steps) eta=\(String(describing: prog.etaSeconds))")
                capturedRunning = true
            }
            if let g = app.groups.first?.generations.first, g.status.isTerminal {
                initialGen = g
                log("initial_krea2_terminal: status=\(g.status.rawValue) images=\(g.images.count) seed=\(g.images.first?.seed ?? -1)")
                break
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }

        // Open the Krea 2 image in Light Table and trigger Vary!
        if let g = initialGen, let firstImg = g.images.first {
            app.openLightTable(filename: firstImg.filename)
            try? await Task.sleep(nanoseconds: 350_000_000)
            if let variedGen = app.vary(from: g, rootPrompt: g.prompt) {
                log("vary_enqueued: id=\(variedGen.id) groupID=\(variedGen.groupID) sameGroup=\(variedGen.groupID == g.groupID)")
                let start2 = Date()
                while Date().timeIntervalSince(start2) < 120 {
                    if let updated = try? app.store.getGeneration(id: variedGen.id), updated.status.isTerminal {
                        let newSeed = updated.images.first?.seed ?? -1
                        log("vary_terminal: status=\(updated.status.rawValue) images=\(updated.images.count) seed=\(newSeed) seedChanged=\(newSeed != firstImg.seed)")
                        break
                    }
                    try? await Task.sleep(nanoseconds: 250_000_000)
                }
                try? await Task.sleep(nanoseconds: 350_000_000)
                log("lt_frames_after_vary=\(app.lightTableFrames.count) current=\(app.currentLightTableFrame?.id ?? "nil")")
            } else {
                log("ERROR: vary returned nil")
            }
        }

        // Delete the temporary test project
        if let summary = app.projects.first(where: { $0.id == testProject.id }) {
            app.performDeleteProject(summary)
            let stillThere = (try? app.store.getProject(id: testProject.id)) != nil
            log("deleted_test_project: stillExists=\(stillThere) remainingProjects=\(app.projects.count)")
        }

        writeLog(logLines, to: outputDir)
        app.shutdownOnQuit()
        try? await Task.sleep(nanoseconds: 300_000_000)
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

    private func writeLog(_ lines: [String], to dir: URL) {
        let url = dir.appendingPathComponent("qis-verify.log")
        try? (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }
}
