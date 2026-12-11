import QISCore
import QuantumModels
import QuantumStore
import QuantumUpdates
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

            // The running download, visible while the Models sheet is closed
            if !app.showModels, let d = app.activeDownload {
                HStack(spacing: Theme.s1) {
                    QISSpinner()
                    Button {
                        app.openModels()
                    } label: {
                        Text("Downloading \(d.row.title) · \(Int((d.progress.fraction * 100).rounded())) %…")
                            .foregroundStyle(Theme.accent)
                    }
                    .buttonStyle(.qisPlain)
                    .help("Show the Models sheet")

                    Button {
                        app.models.cancel()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Theme.muted)
                    }
                    .buttonStyle(.qisPlain)
                    .help("Cancel the download")
                }
            }

            Spacer(minLength: Theme.s2)

            if let update = app.updates.available { UpdateNotice(notifier: app.updates, update: update) }

            Text("Models \(abbreviatedPath(app.models.storePath)) · \(app.freeDiskGB) GB free")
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

    private func abbreviatedPath(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if path.hasPrefix(home) {
            return "~" + path.dropFirst(home.count)
        }
        return path
    }
}

/// "Update available": one small accent item, no window. Click opens Quantum Portal when installed, else the app's download page;
/// right-click hides this release's notice.
struct UpdateNotice: View {
    let notifier: UpdateNotifier
    let update: AvailableUpdate

    var body: some View {
        Button {
            switch notifier.destination {
            case .portal:
                if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: QuantumPortal.bundleId) {
                    NSWorkspace.shared.openApplication(at: url, configuration: NSWorkspace.OpenConfiguration())
                }
            case .downloadPage(let url): NSWorkspace.shared.open(url)
            }
        } label: {
            HStack(spacing: Theme.s1) {
                Image(systemName: "arrow.down.circle").font(.system(size: 11))
                Text("Update available · \(update.version)")
            }
            .foregroundStyle(Theme.accent)
        }
        .buttonStyle(.qisPlain)
        .help("Quantum Image Studio \(update.version) is available. Opens \(notifier.destination == .portal ? "Quantum Portal" : "the download page").")
        .contextMenu { Button("Hide this notice") { notifier.dismiss() } }
        .fixedSize().layoutPriority(2)   // never the part that gets truncated
        .accessibilityIdentifier("status.update")
    }
}
