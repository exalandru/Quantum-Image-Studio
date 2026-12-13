import AppKit
import QISUI
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Outputs hidden by the content filter are discarded at quit: ask first. Then a model downloading: warn (Quit pauses it, the next
    /// launch offers Resume; Keep downloading stays).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated { AppModel.shared.terminateReply() }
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
                Button("Image") {
                    model.setComposerMedium(.image)
                }
                .keyboardShortcut("1", modifiers: .command)

                Button("Video") {
                    model.setComposerMedium(.video)
                }
                .keyboardShortcut("2", modifiers: .command)

                Divider()

                Button("Models…") {
                    model.openModels()
                }
                .keyboardShortcut("m", modifiers: [.command, .shift])

                Divider()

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
