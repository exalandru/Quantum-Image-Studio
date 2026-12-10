import AppKit
import QISCore
import SwiftUI

/// Style button right beside the model picker (Krea 2 Turbo): `paintpalette` + "Style", or the first applied style's
/// thumbnail and name (+N). Opens the styles popover upward.
struct StyleButton: View {
    @Bindable var app: AppModel
    /// The Light Table's compact composer: the icon (or the first style's thumbnail) alone.
    var compact: Bool = false

    private var applied: [AppliedStyle] { app.composerStyles }

    var body: some View {
        Button {
            app.showStylePopover.toggle()
            app.showModelMenu = false
            app.showSettingsPopover = false
            app.showQueuePopover = false
        } label: {
            HStack(spacing: Theme.s1) {
                if let first = applied.first, let style = app.styleCatalogue.style(first.modelId) {
                    StyleThumb(style: style, catalogue: app.styleCatalogue)
                        .frame(width: 18, height: 18)
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                    if !compact {
                        Text(applied.count == 1 ? style.displayName : "\(style.displayName) +\(applied.count - 1)")
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.text)
                            .lineLimit(1)
                    }
                } else {
                    Image(systemName: "paintpalette")
                        .font(.system(size: Theme.icon, weight: .regular))
                        .foregroundStyle(Theme.muted)
                    if !compact {
                        Text("Style")
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.text)
                    }
                }
                if !compact {
                    Image(systemName: "chevron.down")
                        .font(.system(size: Theme.iconSm, weight: .regular))
                        .foregroundStyle(Theme.muted)
                }
            }
        }
        .buttonStyle(QISButtonStyle(kind: applied.isEmpty ? .normal : .on, size: .l, iconOnly: compact))
        .fixedSize(horizontal: true, vertical: false)
        .accessibilityIdentifier("composer.style")
        .trackControlFrame("composer.style")
        .help("Krea style LoRAs")
        .overlay(alignment: .bottomLeading) {
            if app.showStylePopover {
                StylePopover(app: app)
                    .offset(y: -(Theme.controlH + 8))
                    .zIndex(25)
            }
        }
    }
}

/// The style's thumbnail from the app resources (a flat tile when the file is missing).
struct StyleThumb: View {
    let style: KreaStyle
    let catalogue: KreaStyleCatalogue

    var body: some View {
        if let url = catalogue.previewURL(style), let image = NSImage(contentsOf: url) {
            Image(nsImage: image)
                .resizable()
                .aspectRatio(contentMode: .fill)
        } else {
            Rectangle().fill(Theme.raised)
        }
    }
}

/// 600 pt popover: 3x3 cards, the applied styles with weight sliders, the trigger note, None.
struct StylePopover: View {
    @Bindable var app: AppModel

    private var catalogue: KreaStyleCatalogue { app.styleCatalogue }
    private let columns = Array(repeating: GridItem(.flexible(), spacing: Theme.s2), count: 3)

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2 + 2) {
            HStack(spacing: Theme.s2) {
                Text("Styles for \(app.selectedModel.label)")
                    .font(Theme.fontSM(.semibold))
                    .foregroundStyle(Theme.text)
                Text("Krea\u{2019}s LoRA collection · applied on top of the model, any precision")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                    .lineLimit(1)
            }

            StylesDownloadHeader(app: app)

            LazyVGrid(columns: columns, spacing: Theme.s2) {
                ForEach(catalogue.styles) { style in
                    StyleCard(app: app, style: style)
                }
            }

            if app.composerStyles.isEmpty {
                Text("No style: \(app.selectedModel.label) as is.")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                    .accessibilityIdentifier("style.none.note")
            } else {
                VStack(alignment: .leading, spacing: Theme.s1) {
                    HeaderLabel(text: "Applied · in this order")
                    ForEach(app.composerStyles, id: \.modelId) { applied in
                        if let style = catalogue.style(applied.modelId) {
                            AppliedStyleRow(app: app, style: style, applied: applied)
                        }
                    }
                    Text("Each style\u{2019}s trigger phrase is added at the end of the prompt when you generate. Weight 1.0 is what Krea\u{2019}s previews use.")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.faint)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("style.trigger.note")
                }
            }

            HStack(spacing: Theme.s2) {
                Text("The nine styles download together (\(app.stylesSizeLabel)) into the shared model store")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                    .lineLimit(1)
                Spacer(minLength: Theme.s1)
                Button("None") { app.clearStyles() }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                    .disabled(app.composerStyles.isEmpty)
                    .accessibilityIdentifier("style.none")
            }
        }
        .padding(Theme.s2 + 4)
        .frame(width: 600)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.75), radius: 28, y: 12)
        )
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("style.popover")
    }
}

/// Under the title: "Styles not downloaded · 2.1 GB" + Download, the progress while it downloads, the error + Retry when
/// it failed. Nothing once the styles are installed.
private struct StylesDownloadHeader: View {
    @Bindable var app: AppModel

    var body: some View {
        switch app.stylesState {
        case .installed:
            EmptyView()
        case .notInstalled:
            row {
                Text("Styles not downloaded · \(app.stylesSizeLabel)")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.muted)
                Spacer(minLength: Theme.s1)
                Button("Download") { app.installStyles() }
                    .buttonStyle(QISButtonStyle(kind: .primary, size: .s))
                    .accessibilityIdentifier("style.download")
            }
        case .downloading(let fraction):
            row {
                Text("Downloading styles · \(Int((fraction * 100).rounded())) %")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.muted)
                    .accessibilityIdentifier("style.download.status")
                ProgressView(value: fraction)
                    .progressViewStyle(.linear)
                    .tint(Theme.accent)
                    .controlSize(.mini)
                    .accessibilityIdentifier("style.progress")
            }
        case .waiting:
            row {
                Text("Styles are waiting for the running download")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                    .accessibilityIdentifier("style.download.status")
                Spacer(minLength: 0)
            }
        case .failed(let message):
            row {
                Text(message)
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.warn)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .accessibilityIdentifier("style.error")
                Spacer(minLength: Theme.s1)
                Button("Retry") { app.installStyles() }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                    .accessibilityIdentifier("style.retry")
            }
        }
    }

    private func row<C: View>(@ViewBuilder _ content: () -> C) -> some View {
        HStack(spacing: Theme.s2) { content() }
            .padding(.horizontal, Theme.s2)
            .padding(.vertical, 6)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
            .accessibilityIdentifier("style.header")
    }
}

private struct StyleCard: View {
    @Bindable var app: AppModel
    let style: KreaStyle
    @State private var hover = false

    private var isOn: Bool { app.appliedStyle(style.id) != nil }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Color.clear
                .aspectRatio(1.7, contentMode: .fit)
                .overlay { StyleThumb(style: style, catalogue: app.styleCatalogue) }
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(alignment: .topTrailing) {
                    if isOn {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 18))
                            .foregroundStyle(Theme.accent, Color.black.opacity(0.55))
                            .padding(5)
                    }
                }
            Text(style.displayName)
                .font(Theme.fontSM(.medium))
                .foregroundStyle(Theme.text)
                .lineLimit(1)
            Text("\u{201C}\(style.trigger)\u{201D}")
                .font(Theme.fontXS())
                .foregroundStyle(Theme.faint)
                .lineLimit(1)
        }
        .padding(6)
        .background(
            RoundedRectangle(cornerRadius: Theme.radius)
                .fill(isOn ? Theme.accentTint : (hover ? Theme.hoverOnRaised : Theme.sunken))
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(isOn ? Theme.accent : Theme.line, lineWidth: 1)
        )
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .onHover { hover = $0 }
        .pointerCursor()
        .onTapGesture { app.toggleStyle(style.id) }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isButton)
        .accessibilityLabel(style.displayName)
        .accessibilityValue(isOn ? "applied" : "not applied")
        .accessibilityIdentifier("style.card.\(style.id)")
    }
}

private struct AppliedStyleRow: View {
    @Bindable var app: AppModel
    let style: KreaStyle
    let applied: AppliedStyle

    var body: some View {
        HStack(spacing: Theme.s2) {
            StyleThumb(style: style, catalogue: app.styleCatalogue)
                .frame(width: 24, height: 24)
                .clipShape(RoundedRectangle(cornerRadius: 4))
            Text(style.displayName)
                .font(Theme.fontSM())
                .foregroundStyle(Theme.text)
                .frame(width: 120, alignment: .leading)
                .lineLimit(1)
            Slider(
                value: Binding(
                    get: { applied.weight },
                    set: { app.setStyleWeight(style.id, $0) }
                ),
                in: KreaStyleCatalogue.weightRange,
                step: 0.05
            )
            .tint(Theme.accent)
            .accessibilityIdentifier("style.weight.\(style.id)")
            Text(String(format: "%.2f", applied.weight))
                .font(Theme.mono)
                .foregroundStyle(Theme.muted)
                .frame(width: 36, alignment: .trailing)
            Button {
                app.removeStyle(style.id)
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: Theme.iconSm, weight: .regular))
                    .foregroundStyle(Theme.muted)
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.qisPlain)
            .help("Remove")
            .accessibilityIdentifier("style.remove.\(style.id)")
        }
    }
}
