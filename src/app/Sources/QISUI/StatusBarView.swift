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

            // Available models with colour dots
            ForEach(availableModels) { model in
                let installed = app.weightsByModelID[model.id]?.allFilesPresent ?? false
                HStack(spacing: Theme.s1) {
                    ModelDot(color: installed ? Theme.modelColor(for: model.family) : Theme.faint)
                    Text(installed ? model.label : "\(model.label) · not downloaded")
                        .foregroundStyle(installed ? Theme.muted : Theme.faint)
                }
            }

            // Active weight download progress
            if let dl = app.downloadProgress {
                HStack(spacing: Theme.s1) {
                    QISSpinner()
                    Text(downloadStatusText(dl))
                        .foregroundStyle(Theme.accent)
                    Button {
                        app.cancelDownload()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Theme.muted)
                    }
                    .buttonStyle(.plain)
                    .help("Cancel download")
                }
            }

            Spacer(minLength: Theme.s2)

            Text("Library \(abbreviatedPath(app.paths.root.path)) · \(app.freeDiskGB) GB free")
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

    private func downloadStatusText(_ dl: WeightsDownloadProgress) -> String {
        let modelLabel = Catalogue.model(id: dl.modelID)?.label ?? dl.modelID
        let mb = Double(dl.bytesDownloaded) / 1_048_576.0
        if let total = dl.totalBytes, total > 0 {
            let pct = Int((Double(dl.bytesDownloaded) / Double(total) * 100.0).rounded())
            return "Downloading \(modelLabel) (\(dl.fileIndex + 1)/\(dl.fileCount)) · \(pct)%"
        }
        return String(format: "Downloading %@ (%d/%d) · %.0f MB", modelLabel, dl.fileIndex + 1, dl.fileCount, mb)
    }

    private func abbreviatedPath(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if path.hasPrefix(home) {
            return "~" + path.dropFirst(home.count)
        }
        return path
    }
}
