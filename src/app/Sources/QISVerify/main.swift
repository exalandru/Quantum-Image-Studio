import AppKit
import Foundation
import QISCore
import QISUI
import SwiftUI

/// Dev-only verification executable (`qis-verify`, never copied into `dist/QIS.app`).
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
            fputs("Usage: qis-verify <output-dir> | --install-sheet <a|b|c|d|e> <out.png> | --install-model <model-id> <bits>\n", stderr)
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

        let mode: VerifyMode
        if args[1] == "--install-sheet" {
            guard args.count >= 4 else {
                fputs("Usage: qis-verify --install-sheet <a|b|c|d|e> <out.png>\n", stderr)
                exit(2)
            }
            mode = .installSheet(state: args[2].lowercased(), outURL: URL(fileURLWithPath: args[3]))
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

    nonisolated private static func resolveEngineURLForCLI() -> URL {
        let candidates = [
            "/Applications/QIS.app/Contents/MacOS/qis-engine",
            "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/dist/QIS.app/Contents/MacOS/qis-engine",
            "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/src/engine/.build/release/qis-engine",
        ]
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return URL(fileURLWithPath: candidates.last!)
    }
}

enum VerifyMode {
    case installSheet(state: String, outURL: URL)
    case fullWorkspace(outDir: URL)
}

@MainActor
final class VerifyDelegate: NSObject, NSApplicationDelegate {
    let mode: VerifyMode
    var window: NSWindow?
    var model: AppModel?

    init(mode: VerifyMode) {
        self.mode = mode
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
            switch mode {
            case .installSheet(let state, let outURL):
                await runInstallSheetCapture(app: model, win: win, state: state, outURL: outURL)
            case .fullWorkspace(let outDir):
                await runFullWorkspaceCapture(app: model, win: win, outputDir: outDir)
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
}
