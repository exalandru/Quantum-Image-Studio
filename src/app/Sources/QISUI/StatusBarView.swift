import QISCore
import SwiftUI

struct StatusBarView: View {
    @Bindable var app: AppModel

    private var availableModels: [ModelEntry] {
        Catalogue.models.filter { $0.status == .available }
    }

    var body: some View {
        HStack(spacing: Theme.s3) {
            // Engine state
            HStack(spacing: Theme.s1) {
                Circle()
                    .fill(engineDotColor)
                    .frame(width: 8, height: 8)
                Text(engineStateText)
                    .foregroundStyle(Theme.muted)
            }

            // Available models with colour dots and installed precision
            ForEach(availableModels) { model in
                let bits = app.installedBits(for: model)
                let installed = bits != nil
                HStack(spacing: Theme.s1) {
                    ModelDot(color: installed ? Theme.modelColor(for: model.family) : Theme.faint)
                    Text(installed ? "\(model.label) · \(bits!)b" : "\(model.label) · not installed")
                        .foregroundStyle(installed ? Theme.muted : Theme.faint)
                }
            }

            // Active model installation progress (background or foreground)
            if let inst = app.installProgress {
                HStack(spacing: Theme.s1) {
                    QISSpinner()
                    Button {
                        if let m = Catalogue.model(id: inst.modelID) {
                            app.openInstallSheet(for: m)
                        }
                    } label: {
                        Text(installStatusText(inst))
                            .foregroundStyle(Theme.accent)
                    }
                    .buttonStyle(.qisPlain)
                    .help("Show installation progress")

                    Button {
                        app.cancelInstall()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Theme.muted)
                    }
                    .buttonStyle(.qisPlain)
                    .help("Cancel installation")
                }
            }

            Spacer(minLength: Theme.s2)

            Text("Models \(abbreviatedPath(app.settings.modelsDirectory)) · \(app.freeDiskGB) GB free")
                .foregroundStyle(Theme.muted)
        }
        .font(Theme.fontXS())
        .lineLimit(1)
        .padding(.horizontal, Theme.s3)
        .frame(height: Theme.statusH)
        .background(Theme.panel)
        .overlay(Rectangle().fill(Theme.line).frame(height: 1), alignment: .top)
    }

    private var engineDotColor: Color {
        switch app.engineState {
        case .stopped: return Theme.faint
        case .loading: return Theme.warn
        case .ready: return Theme.live
        case .generating: return Theme.accent
        }
    }

    private var engineStateText: String {
        switch app.engineState {
        case .stopped:
            return "Stopped"
        case .loading(let label):
            return "Loading \(label)…"
        case .ready(let label):
            if let label {
                return "Ready · \(label) loaded"
            }
            return "Ready"
        case .generating(let label):
            return "Generating · \(label)"
        }
    }

    private func installStatusText(_ inst: InstallProgress) -> String {
        let modelLabel = Catalogue.model(id: inst.modelID)?.label ?? inst.modelID
        let pct = Int((inst.overallFraction * 100.0).rounded())
        switch inst.phase {
        case .checkingDisk:
            return "Checking disk for \(modelLabel)…"
        case .downloading:
            return "Downloading \(modelLabel) (\(inst.downloadFileIndex + 1)/\(max(1, inst.downloadFileCount))) · \(pct)%"
        case .waitingForGPU:
            return "Waiting for GPU to convert \(modelLabel)…"
        case .converting:
            if let comp = inst.convertComponent, inst.convertTensors > 0 {
                return "Converting \(modelLabel) (\(inst.bits)b) · \(comp.replacingOccurrences(of: "_", with: " ")) \(inst.convertTensor)/\(inst.convertTensors)"
            }
            return "Converting \(modelLabel) (\(inst.bits)b) · \(pct)%"
        case .verifying:
            return "Verifying \(modelLabel)…"
        case .cleaningUp:
            return "Cleaning up \(modelLabel)…"
        case .completed, .cancelled, .failed:
            return modelLabel
        }
    }

    private func abbreviatedPath(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if path.hasPrefix(home) {
            return "~" + path.dropFirst(home.count)
        }
        return path
    }
}
