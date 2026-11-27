import AppKit
import Foundation
import QISCore

/// Opt-in in-process verification harness invoked only via `--verify-e2e <output-dir>`.
/// Captures screenshots at 1440 pt and 2800 pt, measures live NSAccessibility control frames,
/// runs a real end-to-end Krea 2 Turbo 2-image 512x512 generation + cancel of a second job,
/// and cleans up the temporary test project afterwards.
@MainActor
enum QISVerifyHarness {
    static func measureOnly() async {
        for _ in 0..<30 {
            if !ControlFrameRegistry.shared.frames.isEmpty { break }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        try? await Task.sleep(nanoseconds: 300_000_000)
        for (k, rect) in ControlFrameRegistry.shared.frames.sorted(by: { $0.key < $1.key }) {
            print(String(format: "FRAME %@: w=%.1f h=%.1f", k, rect.width, rect.height))
        }
        fflush(stdout)
        NSApp.terminate(nil)
    }

    static func run(app: AppModel, outputDir: URL) async {
        let fm = FileManager.default
        try? fm.createDirectory(at: outputDir, withIntermediateDirectories: true)
        var logLines: [String] = []
        func log(_ msg: String) {
            logLines.append(msg)
            fputs("[verify] \(msg)\n", stderr)
        }

        // Wait for the main window to appear and settle
        var window: NSWindow?
        for _ in 0..<40 {
            if let w = NSApp.windows.first(where: { $0.isVisible && $0.frame.width >= 400 }) {
                window = w
                break
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        guard let win = window else {
            log("ERROR: main window not found")
            NSApp.terminate(nil)
            return
        }

        NSApp.activate(ignoringOtherApps: true)
        win.makeKeyAndOrderFront(nil)

        // Select Synthwave if imported so shots match the mockup directly
        if let synth = app.projects.first(where: { $0.project.title == "Synthwave" }) {
            app.selectProject(synth.id)
        }

        // 1. 1440x900 shots
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 400_000_000)
        log("window_1440=\(Int(win.frame.width))x\(Int(win.frame.height)) wid=\(win.windowNumber)")
        capture(win: win, to: outputDir.appendingPathComponent("1440-prompts.png"))

        // Measure Accessibility frames at 1440x900
        let heights = measureControlHeights(in: win)
        log("=== ACCESSIBILITY CONTROL HEIGHTS ===")
        for (k, v) in heights.sorted(by: { $0.key < $1.key }) {
            log("AX \(k): \(v)")
        }

        // 2. Collapsed rail at 1440
        app.sidebarCollapsed = true
        try? await Task.sleep(nanoseconds: 350_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-collapsed.png"))
        app.sidebarCollapsed = false
        try? await Task.sleep(nanoseconds: 350_000_000)

        // 3. Search with a match ("tokyo")
        app.searchQuery = "tokyo"
        try? await Task.sleep(nanoseconds: 300_000_000)
        log("search_tokyo_matches=\(app.filteredProjects.count)")
        capture(win: win, to: outputDir.appendingPathComponent("1440-search.png"))
        app.searchQuery = ""
        try? await Task.sleep(nanoseconds: 250_000_000)

        // 4. Model menu open
        app.showModelMenu = true
        try? await Task.sleep(nanoseconds: 250_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-mmenu.png"))
        app.showModelMenu = false
        try? await Task.sleep(nanoseconds: 200_000_000)

        // 5. Generation settings popover open
        app.showSettingsPopover = true
        try? await Task.sleep(nanoseconds: 250_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-pop.png"))
        app.showSettingsPopover = false
        try? await Task.sleep(nanoseconds: 200_000_000)

        // 6. 2800x900 wide shots
        setWindowSize(win, width: 2800, height: 900)
        try? await Task.sleep(nanoseconds: 450_000_000)
        log("window_2800=\(Int(win.frame.width))x\(Int(win.frame.height))")
        capture(win: win, to: outputDir.appendingPathComponent("2800-prompts.png"))

        app.sidebarCollapsed = true
        try? await Task.sleep(nanoseconds: 350_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("2800-collapsed.png"))
        app.sidebarCollapsed = false

        // Restore 1440x900 for live E2E generation
        setWindowSize(win, width: 1440, height: 900)
        try? await Task.sleep(nanoseconds: 350_000_000)

        // 7. Live end-to-end: new test project, Krea 2 Turbo, 2 images, 512x512, Generate
        guard let testProject = app.createNewProject(title: "P3A E2E Verification") else {
            log("ERROR: could not create test project")
            writeLog(logLines, to: outputDir)
            NSApp.terminate(nil)
            return
        }
        log("created_test_project=\(testProject.id)")

        app.selectModel("krea-2-turbo")
        app.aspect = "1:1"
        app.resolutionMP = 0.25 // 512x512
        app.imageCount = 2
        app.prompt = "80s synthwave sunset over a coastal highway, neon grid, crisp vector art"
        if app.queuePaused { app.togglePause() }

        let sz = app.resolvedSize()
        log("submitting_job1: model=\(app.selectedModelID) n=\(app.imageCount) size=\(sz.width)x\(sz.height) steps=\(app.effectiveStepsForSelectedModel)")
        app.submitGenerate()

        // Capture while running (wait for step >= 2 or up to 45s)
        var capturedRunning = false
        var job1Done = false
        let startTime = Date()
        while Date().timeIntervalSince(startTime) < 120 {
            if !capturedRunning, let prog = app.progress, prog.step >= 2 {
                try? await Task.sleep(nanoseconds: 150_000_000)
                capture(win: win, to: outputDir.appendingPathComponent("1440-running.png"))
                log("captured_running: step=\(prog.step)/\(prog.steps) image=\(prog.imageNumber)/\(prog.imageCount) eta=\(String(describing: prog.etaSeconds))")
                capturedRunning = true
            }
            if let g = app.groups.last?.generations.first, g.status.isTerminal {
                job1Done = true
                log("job1_terminal: status=\(g.status.rawValue) images=\(g.images.count) engineState=\(app.engineState)")
                break
            }
            try? await Task.sleep(nanoseconds: 250_000_000)
        }

        try? await Task.sleep(nanoseconds: 400_000_000)
        capture(win: win, to: outputDir.appendingPathComponent("1440-feed-images.png"))
        log("after_job1: activeGenerations=\(app.activeGenerations.count) engineState=\(app.engineState) loadedModelID=\(String(describing: app.loadedModelID))")

        // 8. Enqueue a second job and cancel it from the queue popover
        if job1Done {
            app.prompt = "second job to cancel from queue popover"
            app.imageCount = 2
            app.submitGenerate()
            try? await Task.sleep(nanoseconds: 800_000_000)
            app.showQueuePopover = true
            try? await Task.sleep(nanoseconds: 400_000_000)
            capture(win: win, to: outputDir.appendingPathComponent("1440-qpop.png"))

            if let secondJob = app.activeGenerations.first {
                log("cancelling_job2: id=\(secondJob.id) status=\(secondJob.status.rawValue)")
                app.cancelGeneration(id: secondJob.id)
                let cancelStart = Date()
                while Date().timeIntervalSince(cancelStart) < 30 {
                    if let g = try? app.store.getGeneration(id: secondJob.id), g.status.isTerminal {
                        log("job2_after_cancel: status=\(g.status.rawValue)")
                        break
                    }
                    try? await Task.sleep(nanoseconds: 200_000_000)
                }
            }
            app.showQueuePopover = false
        }

        // 9. Delete the test project (never touch imported projects)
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

    private static func setWindowSize(_ win: NSWindow, width: CGFloat, height: CGFloat) {
        let origin = NSPoint(x: 40, y: max(40, (NSScreen.main?.frame.height ?? 1080) - height - 60))
        win.setFrame(NSRect(origin: origin, size: NSSize(width: width, height: height)), display: true, animate: false)
        WindowConfigurator.centreLights(win)
    }

    private static func capture(win: NSWindow, to url: URL) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        p.arguments = ["-x", "-o", "-l", String(win.windowNumber), url.path]
        try? p.run()
        p.waitUntilExit()
    }

    private static func measureControlHeights(in win: NSWindow) -> [String: String] {
        var found: [String: String] = [:]
        var visited = Set<ObjectIdentifier>()

        func inspect(_ obj: Any) {
            if let ref = obj as AnyObject? {
                let oid = ObjectIdentifier(ref)
                if !visited.insert(oid).inserted { return }
            }
            if let el = obj as? NSAccessibilityProtocol {
                let ident = el.accessibilityIdentifier() ?? ""
                let frame = el.accessibilityFrame()
                if !ident.isEmpty && frame.height > 0 && found[ident] == nil {
                    found[ident] = String(format: "w=%.1f h=%.1f", frame.width, frame.height)
                }
                if let children = el.accessibilityChildren() {
                    for c in children { inspect(c) }
                }
                if let navChildren = el.accessibilityChildrenInNavigationOrder() {
                    for c in navChildren { inspect(c) }
                }
            }
            if let view = obj as? NSView {
                for sub in view.subviews { inspect(sub) }
            }
        }

        inspect(win)
        if let root = win.contentView {
            inspect(root)
        }
        return found
    }

    private static func writeLog(_ lines: [String], to dir: URL) {
        let url = dir.appendingPathComponent("verify-e2e.log")
        try? (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }
}
