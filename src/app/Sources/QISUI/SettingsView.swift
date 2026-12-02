import AppKit
import QISCore
import SwiftUI

public struct SettingsView: View {
    @Bindable var app: AppModel

    public init(app: AppModel) {
        self.app = app
    }

    private var tokenTagText: String {
        guard app.tokenIsSet else { return "Not set" }
        switch app.tokenAccess {
        case .ok: return "Set · access ok"
        case .tokenInvalid: return "Set · rejected"
        default: return "Set"
        }
    }

    private func saveTokenDraft() {
        app.saveToken(app.tokenDraft ?? "")
        app.tokenDraft = nil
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
                    TextField(
                        "H3 text-encoder directory (optional dev source, read-only)",
                        text: Binding(
                            get: { app.settings.h3TextEncoderDirectory ?? "" },
                            set: {
                                let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
                                app.settings.h3TextEncoderDirectory = trimmed.isEmpty ? nil : trimmed
                            }
                        )
                    )
                    .onSubmit { app.saveSettings() }
                    Button("Choose…") {
                        if let url = chooseFolder(initial: app.settings.h3TextEncoderDirectory ?? app.settings.modelsDirectory) {
                            app.settings.h3TextEncoderDirectory = url.path
                            app.saveSettings()
                        }
                    }
                }
            }

            Section("Hugging Face") {
                if app.tokenDraft != nil {
                    HStack {
                        SecureField(
                            "Access token (read)",
                            text: Binding(get: { app.tokenDraft ?? "" }, set: { app.tokenDraft = $0 })
                        )
                        .font(Theme.mono)
                        .onSubmit { saveTokenDraft() }
                        Button("Save") { saveTokenDraft() }
                            .accessibilityIdentifier("settings.saveToken")
                        Button("Cancel") { app.tokenDraft = nil }
                            .accessibilityIdentifier("settings.cancelToken")
                    }
                    Text("Saving an empty field removes the token from the Keychain.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Access token")
                            Text("For licence-gated models (Krea 2, FLUX.3 klein, Ideogram 4, Fibo 2.0) · stored in the Keychain")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Tag(text: tokenTagText, style: app.tokenIsSet ? .live : .plain)
                        Button("Change…") { app.tokenDraft = "" }
                            .accessibilityIdentifier("settings.changeToken")
                    }
                }
            }
            .onAppear { app.refreshTokenState() }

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

            Section("Upscalers") {
                ForEach(Upscalers.all) { entry in
                    let state = app.upscalerSettingsState(for: entry)
                    HStack(alignment: .center, spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(entry.label) · \(entry.displayName)")
                            Text(state.statusSummary)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                            if state.isInstalling {
                                Group {
                                    if let frac = state.progressFraction {
                                        ProgressView(value: frac)
                                    } else {
                                        ProgressView()
                                    }
                                }
                                .progressViewStyle(.linear)
                                .frame(maxWidth: 220)
                                .padding(.top, 2)
                            }
                            if let err = app.upscalerInstallErrorByID[entry.id] {
                                Text(err)
                                    .font(.footnote)
                                    .foregroundStyle(.red)
                            }
                        }
                        Spacer()
                        if state.isInstalling {
                            Button("Cancel") {
                                app.cancelUpscalerInstall(entry)
                            }
                        } else if state.isInstalled {
                            Button("Remove", role: .destructive) {
                                app.confirmRemoveUpscaler(entry)
                            }
                        } else {
                            Button("Install") {
                                app.startUpscalerInstall(entry)
                            }
                        }
                    }
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("settings.upscaler.\(entry.id)")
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
        .frame(width: 520, height: 640)
        .onAppear {
            app.refreshWeightsAndDisk()
        }
        .onDisappear {
            app.saveSettings()
        }
        .alert(
            "Remove upscaler?",
            isPresented: Binding(
                get: { app.upscalerPendingRemove != nil },
                set: { if !$0 { app.upscalerPendingRemove = nil } }
            ),
            presenting: app.upscalerPendingRemove
        ) { item in
            Button("Remove", role: .destructive) {
                app.performRemoveUpscaler(item)
            }
            Button("Cancel", role: .cancel) {
                app.upscalerPendingRemove = nil
            }
        } message: { item in
            let freed = Upscalers.formatMB(item.bytes)
            Text("Remove \(item.entry.label) (\(item.entry.displayName))? This will free \(freed) on disk. Upscaling with \(item.entry.label) will download it again on first use.")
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
