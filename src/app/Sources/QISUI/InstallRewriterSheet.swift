import AppKit
import QISCore
import SwiftUI

/// Small component install sheet in the `InstallModelSheet` style for the local prompt rewriter (Gemma 4 E4B).
struct InstallRewriterSheet: View {
    @Bindable var app: AppModel

    private var isInstalling: Bool {
        if let prog = app.rewriterInstallProgress {
            switch prog.phase {
            case .checkingDisk, .copyingLocal, .downloading, .verifying:
                return true
            case .completed, .cancelled, .failed:
                return false
            }
        }
        return false
    }

    private var diskCheck: RewriterDiskCheck {
        RewriterDiskCheck.evaluate(settings: app.settings)
    }

    var body: some View {
        ZStack(alignment: .top) {
            Color(hex: 0x05070a, opacity: 0.62)
                .ignoresSafeArea()
                .onTapGesture {
                    if !isInstalling {
                        app.closeRewriterInstallSheet()
                    }
                }

            VStack(alignment: .leading, spacing: 0) {
                headerRow

                if isInstalling, let prog = app.rewriterInstallProgress {
                    progressSection(prog)
                } else {
                    diskSection
                    if !diskCheck.hasEnoughSpace {
                        notEnoughDiskNote
                    } else {
                        infoNote
                    }
                    if let err = app.rewriterInstallError {
                        errorNote(err)
                    }
                }

                footerRow
            }
            .padding(Theme.s4)
            .frame(width: 560)
            .background(
                RoundedRectangle(cornerRadius: Theme.radiusLg)
                    .fill(Theme.panel)
                    .shadow(color: .black.opacity(0.75), radius: 32, y: 12)
            )
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radiusLg)
                    .stroke(Theme.line, lineWidth: 1)
            )
            .padding(.top, Theme.toolbarH)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rewriter.sheet")
    }

    // MARK: - Header

    private var headerRow: some View {
        HStack(alignment: .center, spacing: Theme.s3) {
            ZStack {
                RoundedRectangle(cornerRadius: Theme.radius)
                    .fill(Theme.accentTint)
                    .frame(width: 40, height: 40)
                Image(systemName: "sparkles")
                    .font(.system(size: Theme.icon, weight: .semibold))
                    .foregroundStyle(Theme.accent)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text("Install Enhance component")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(Theme.text)
                Text("Enhance uses a local language model (Gemma 4 E4B, 4.9 GB download)")
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Tag(
                text: diskCheck.fromLocalSource ? "Local source" : "4.9 GB",
                style: diskCheck.fromLocalSource ? .live : .plain,
                mono: true
            )
            .trackControlFrame("rewriter.headerTag")
        }
        .padding(.bottom, Theme.s3)
    }

    // MARK: - Disk Section

    private var diskSection: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Disk · \(diskCheck.volumeName) (QIS models folder) · \(InstallModelSheet.formatGB(diskCheck.freeBytes)) free")

            VStack(spacing: 4) {
                diskRow(
                    label: diskCheck.fromLocalSource
                        ? "Gemma 4 E4B (copying from local source)"
                        : "Gemma 4 E4B (4-bit MLX weights)",
                    value: "4.9 GB"
                )
                diskRow(
                    label: "Destination",
                    value: "rewriter/\(Rewriter.id)"
                )
                Divider()
                    .overlay(Theme.line)
                    .padding(.vertical, 2)
                diskRow(
                    label: "Needed on disk",
                    value: InstallModelSheet.formatGB(diskCheck.neededBytes),
                    emphasize: true
                )
            }
            .padding(.horizontal, Theme.s3)
            .padding(.vertical, Theme.s2)
            .background(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(Theme.lineSoft, lineWidth: 1)
            )
        }
    }

    private func diskRow(label: String, value: String, emphasize: Bool = false) -> some View {
        HStack {
            Text(label)
                .font(Theme.fontSM(emphasize ? .medium : .regular))
                .foregroundStyle(emphasize ? Theme.text : Theme.muted)
            Spacer()
            Text(value)
                .font(Theme.mono)
                .foregroundStyle(emphasize ? Theme.text : Theme.muted)
        }
    }

    // MARK: - Progress Section

    private func progressSection(_ prog: RewriterInstallProgress) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: prog.fromLocalSource ? "Installing from local source" : "Downloading Gemma 4 E4B")

            HStack(spacing: Theme.s2) {
                QISSpinner()
                    .frame(width: 16, height: 16)
                VStack(alignment: .leading, spacing: 2) {
                    Text(progressTitle(prog))
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.text)
                    if !prog.currentFile.isEmpty {
                        Text(prog.currentFile)
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.muted)
                            .lineLimit(1)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                Text("\(InstallModelSheet.formatGB(prog.bytesCompleted)) / \(InstallModelSheet.formatGB(prog.totalBytes))")
                    .font(Theme.mono)
                    .foregroundStyle(Theme.muted)
            }

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Theme.sunken)
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Theme.accent)
                        .frame(width: max(4, geo.size.width * prog.fraction))
                }
            }
            .frame(height: 6)
            .padding(.top, Theme.s1)
        }
    }

    private func progressTitle(_ prog: RewriterInstallProgress) -> String {
        switch prog.phase {
        case .checkingDisk: return "Checking disk space…"
        case .copyingLocal: return "Copying Gemma 4 E4B files…"
        case .downloading: return "Downloading Gemma 4 E4B…"
        case .verifying: return "Verifying files…"
        case .completed: return "Installed"
        case .cancelled: return "Cancelled"
        case .failed: return "Failed"
        }
    }

    // MARK: - Notes

    private var infoNote: some View {
        noteBanner(
            symbol: "info.circle",
            tint: Theme.accentTint,
            foreground: Color(hex: 0xcfe8ff),
            boldPrefix: "",
            rest: "Runs locally on this Mac to expand prompts for each image model and write structured captions for Ideogram 4. Nothing is uploaded. You can remove it any time in Settings."
        )
    }

    private var notEnoughDiskNote: some View {
        let needed = InstallModelSheet.formatGB(diskCheck.neededBytes)
        let free = InstallModelSheet.formatGB(diskCheck.freeBytes)
        let short = InstallModelSheet.formatGB(diskCheck.shortfallBytes)
        return noteBanner(
            symbol: "internaldrive",
            tint: Theme.downTint,
            foreground: Color(hex: 0xfecaca),
            boldPrefix: "Not enough space on \(diskCheck.volumeName): \(needed) needed, \(free) free. ",
            rest: "Free \(short) or choose another models folder in Settings."
        )
    }

    private func errorNote(_ message: String) -> some View {
        noteBanner(
            symbol: "exclamationmark.triangle",
            tint: Theme.downTint,
            foreground: Color(hex: 0xfecaca),
            boldPrefix: "Installation failed: ",
            rest: message
        )
    }

    private func noteBanner(
        symbol: String,
        tint: Color,
        foreground: Color,
        boldPrefix: String,
        rest: String
    ) -> some View {
        HStack(alignment: .top, spacing: Theme.s2) {
            Image(systemName: symbol)
                .font(.system(size: Theme.icon, weight: .regular))
                .foregroundStyle(foreground)
                .frame(width: Theme.icon, height: Theme.icon)
                .padding(.top, 1)

            (Text(boldPrefix).fontWeight(.semibold) + Text(rest))
                .font(Theme.fontSM())
                .foregroundStyle(foreground)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, Theme.s3)
        .padding(.vertical, Theme.s2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(tint))
        .padding(.top, Theme.s3)
    }

    // MARK: - Footer

    private var footerRow: some View {
        HStack(spacing: Theme.s2) {
            HStack(spacing: 4) {
                Text("Licence: \(Rewriter.licenceName)")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                if let url = URL(string: Rewriter.licenceURL) {
                    Text("·")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.faint)
                    Button("read") {
                        NSWorkspace.shared.open(url)
                    }
                    .buttonStyle(.qisPlain)
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.accent)
                }
            }

            Spacer(minLength: Theme.s2)

            if isInstalling {
                Button("Cancel") {
                    app.cancelRewriterInstall()
                }
                .buttonStyle(QISButtonStyle(kind: .danger, size: .l))
                .accessibilityIdentifier("rewriter.cancel")
                .trackControlFrame("rewriter.cancel")
            } else if !diskCheck.hasEnoughSpace {
                Button("Cancel") {
                    app.closeRewriterInstallSheet()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("rewriter.cancel")
                .trackControlFrame("rewriter.cancel")

                Button("Choose another folder…") {
                    app.chooseModelsDirectoryAndSave()
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .accessibilityIdentifier("rewriter.chooseFolder")
                .trackControlFrame("rewriter.chooseFolder")
            } else {
                Button("Cancel") {
                    app.closeRewriterInstallSheet()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("rewriter.cancel")
                .trackControlFrame("rewriter.cancel")

                Button(diskCheck.fromLocalSource ? "Install" : "Download (4.9 GB)") {
                    app.startRewriterInstall()
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .accessibilityIdentifier("rewriter.confirm")
                .trackControlFrame("rewriter.confirm")
            }
        }
        .padding(.top, Theme.s4)
    }
}
