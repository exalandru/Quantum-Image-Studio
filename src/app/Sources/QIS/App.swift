import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--verify-e2e"), idx + 1 < args.count {
            let outDir = URL(fileURLWithPath: args[idx + 1], isDirectory: true)
            Task { @MainActor in
                await QISVerifyHarness.run(app: AppModel.shared, outputDir: outDir)
            }
        } else if args.contains("--measure-only") {
            Task { @MainActor in
                await QISVerifyHarness.measureOnly()
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            AppModel.shared.shutdownOnQuit()
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        // Reserved for future file-drop / Open With handling.
        _ = urls
    }
}

@main
struct QISApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel.shared

    var body: some Scene {
        Window("Quantum Image Studio", id: "main") {
            MainView(app: model)
                .frame(minWidth: 1024, minHeight: 680)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project") {
                    model.createNewProject()
                }
                .keyboardShortcut("n", modifiers: .command)
            }
            CommandGroup(after: .sidebar) {
                Button(model.sidebarCollapsed ? "Show Sidebar" : "Hide Sidebar") {
                    model.toggleSidebar()
                }
                .keyboardShortcut("0", modifiers: .command)
            }
            CommandGroup(after: .textEditing) {
                Button("Search Projects") {
                    model.focusSearch()
                }
                .keyboardShortcut("f", modifiers: .command)
            }
            CommandMenu("Generation") {
                Button("Generate") {
                    model.submitGenerate()
                }
                .keyboardShortcut(.return, modifiers: .command)

                Button(model.queuePaused ? "Resume Queue" : "Pause Queue") {
                    model.togglePause()
                }
                .keyboardShortcut(".", modifiers: [.command, .shift])
            }
        }

        Settings {
            SettingsView(app: model)
        }
    }
}
