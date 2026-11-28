import AppKit
import QISCore
import SwiftUI

public struct SettingsView: View {
    @Bindable var app: AppModel

    public init(app: AppModel) {
        self.app = app
    }

    public var body: some View {
        Form {
            Section("Model Weights") {
                HStack {
                    TextField("Models directory (converted)", text: $app.settings.modelsDirectory)
                        .onSubmit { app.saveSettings() }
                    Button("Choose…") {
                        if let url = chooseFolder(initial: app.settings.modelsDirectory) {
                            app.settings.modelsDirectory = url.path
                            app.saveSettings()
                        }
                    }
                }

                HStack {
                    TextField(
                        "Source cache (optional, read-only HF cache)",
                        text: Binding(
                            get: { app.settings.sourceCacheDirectory ?? "" },
                            set: {
                                let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
                                app.settings.sourceCacheDirectory = trimmed.isEmpty ? nil : trimmed
                            }
                        )
                    )
                    .onSubmit { app.saveSettings() }
                    Button("Choose…") {
                        if let url = chooseFolder(initial: app.settings.sourceCacheDirectory ?? app.settings.modelsDirectory) {
                            app.settings.sourceCacheDirectory = url.path
                            app.saveSettings()
                        }
                    }
                }

                HStack {
                    TextField("H3 text-encoder directory", text: $app.settings.h3TextEncoderDirectory)
                        .onSubmit { app.saveSettings() }
                    Button("Choose…") {
                        if let url = chooseFolder(initial: app.settings.h3TextEncoderDirectory) {
                            app.settings.h3TextEncoderDirectory = url.path
                            app.saveSettings()
                        }
                    }
                }
            }

            Section("Engine") {
                Stepper(
                    value: Binding(
                        get: { app.settings.engineIdleSeconds },
                        set: {
                            app.settings.engineIdleSeconds = max(30, $0)
                            app.saveSettings()
                        }
                    ),
                    in: 30...3600,
                    step: 30
                ) {
                    Text("Idle unload timeout: \(app.settings.engineIdleSeconds) s")
                }
            }

            Section("Prompt Rewriter (Enhance)") {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(Rewriter.displayName)
                        if app.rewriterInstalled {
                            Text("\(InstallModelSheet.formatGB(app.rewriterInstalledBytes)) on disk · \(Rewriter.licenceName)")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        } else {
                            Text("Not installed · 4.9 GB download · \(Rewriter.licenceName)")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    if app.rewriterInstalled {
                        Button("Remove", role: .destructive) {
                            app.confirmRemoveRewriter()
                        }
                    } else {
                        Button("Install…") {
                            app.openRewriterInstallSheet()
                        }
                    }
                }
            }

            Section("Import") {
                HStack {
                    Button("Import from Quantum Diffusion Server…") {
                        app.runQDSImport()
                    }
                    Spacer()
                }
                if let report = app.lastImportReport {
                    Text(report)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                if let err = app.lastImportError {
                    Text(err)
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520, height: 400)
        .onAppear {
            app.refreshWeightsAndDisk()
        }
        .onDisappear {
            app.saveSettings()
        }
    }

    private func chooseFolder(initial: String) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: initial, isDirectory: true)
        return panel.runModal() == .OK ? panel.url : nil
    }
}
