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
            Section("Models") {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Shared model store")
                        Text("\(app.models.storePath) · installs, removal and licences are in the Models sheet")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Models…") {
                        app.openModels()
                        NSApp.windows.first { $0.title == "Quantum Image Studio" }?.makeKeyAndOrderFront(nil)
                    }
                    .accessibilityIdentifier("settings.models")
                }

                Toggle("Use custom rewriter", isOn: $app.customRewriterEnabled)
                if app.customRewriterEnabled {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(app.customRewriterFolder ?? "No folder chosen")
                                .font(.footnote)
                                .foregroundStyle(app.customRewriterFolder == nil ? .secondary : .primary)
                            if let error = app.customRewriterFolderError {
                                Text(error)
                                    .font(.footnote)
                                    .foregroundStyle(.red)
                            }
                        }
                        Spacer()
                        Button("Choose…") {
                            app.chooseCustomRewriterFolder()
                        }
                        .accessibilityIdentifier("settings.rewriterFolder.choose")
                        Button("Clear") {
                            app.clearCustomRewriterFolder()
                        }
                        .disabled(app.customRewriterFolder == nil)
                        .accessibilityIdentifier("settings.rewriterFolder.clear")
                    }
                }
            }

            Section("Updates") {
                Toggle("Tell me when a new version is available", isOn: Binding(get: { app.updates.isEnabled }, set: { app.updates.isEnabled = $0 }))
                    .accessibilityIdentifier("settings.updateCheck")
                Toggle("Include test versions (release candidates)", isOn: Binding(get: { app.updates.testVersions }, set: { app.updates.testVersions = $0 }))
                    .disabled(!app.updates.isEnabled)
                    .accessibilityIdentifier("settings.updateTestVersions")
                Text("Once a day Quantum Image Studio asks GitHub for the latest release. Nothing else is sent; it never installs anything.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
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
        .frame(width: 520, height: 440)
        .onDisappear {
            app.saveSettings()
        }
    }
}
