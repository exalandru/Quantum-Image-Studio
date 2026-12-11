import AppKit
import QISCore
import SwiftUI

// ADR 0008 / mockup `.hermes/mockups/qis-content-filter.html`: what a hidden output looks like. The picture behind is the 40 px
// stand-in `ImageCache` returns for held files (`HeldBlur`), blurred again and darkened; the real pixels are never loaded.

/// The eye-slash disc, the title, (the detail on the stage), "Show anyway" and, when the filter is missing, "Install".
struct HeldOverlay: View {
    enum Style { case tile, stage }
    let style: Style
    let reason: HoldReason
    let onShow: () -> Void
    var onInstall: (() -> Void)?
    var onRetry: (() -> Void)?

    @ViewBuilder private var buttons: some View {
        Button(action: onShow) { Text("Show anyway").lineLimit(1).fixedSize() }
            .buttonStyle(QISButtonStyle(kind: .normal, size: style == .stage ? .l : .s))
            .accessibilityIdentifier(style == .stage ? "lt.held.show" : "tile.held.show")
        if reason.offersInstall, let onInstall {
            Button(action: onInstall) { Text("Install").lineLimit(1).fixedSize() }
                .buttonStyle(QISButtonStyle(kind: .primary, size: style == .stage ? .l : .s))
                .accessibilityIdentifier(style == .stage ? "lt.held.install" : "tile.held.install")
        }
        if reason.offersRetry, let onRetry {
            Button(action: onRetry) { Text("Retry check").lineLimit(1).fixedSize() }
                .buttonStyle(QISButtonStyle(kind: .primary, size: style == .stage ? .l : .s))
                .accessibilityIdentifier(style == .stage ? "lt.held.retry" : "tile.held.retry")
        }
    }

    var body: some View {
        VStack(spacing: 8) {
            Image(systemName: "eye.slash")
                .font(.system(size: 17, weight: .regular))
                .foregroundStyle(Theme.text)
                .frame(width: 34, height: 34)
                .background(Circle().fill(Theme.bg.opacity(0.55)))
            Text(reason.title)
                .font(style == .stage ? Theme.fontMD(.semibold) : Theme.fontSM(.semibold))
                .foregroundStyle(Theme.text)
                .shadow(color: .black.opacity(0.6), radius: 4, y: 1)
                .multilineTextAlignment(.center)
            if style == .stage {
                Text(reason.detail)
                    .font(Theme.fontXS())
                    .foregroundStyle(Color(hex: 0xe6edf3).opacity(0.75))
                    .shadow(color: .black.opacity(0.6), radius: 4, y: 1)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 260)
            }
            // Side by side when they fit, stacked on a narrow tile: a label is never cut ("Show a…").
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) { buttons }
                VStack(spacing: 6) { buttons }
            }
            .padding(.top, 4)
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The blurred stand-in, scaled up so the blur's soft edge stays outside the frame (mockup: blur 34, saturate .8, brightness .75, scale 1.12).
/// Takes the size it is offered (a `GeometryReader`), so the oversized fill never pushes the layout around it.
struct HeldBackdrop: View {
    let image: NSImage?
    var blur: CGFloat = 10

    var body: some View {
        GeometryReader { geo in
            Group {
                if let image {
                    Image(nsImage: image).resizable().interpolation(.high).scaledToFill()
                } else {
                    Theme.sunken
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .saturation(0.9)
            .brightness(-0.1)
            .blur(radius: blur)
            .scaleEffect(1.12)
            .clipped()
        }
    }
}

/// A gallery / feed tile of a hidden image: blurred, centred title, "Show anyway"; no hover actions (mockup `.tile.flag`).
struct HeldImageTile: View {
    @Bindable var app: AppModel
    let item: ProjectGroupImage
    let reason: HoldReason
    let width: Double
    let height: Double

    var body: some View {
        ZStack {
            HeldBackdrop(image: ImageCache.thumbnail(for: item.storedImage.filename, paths: app.paths), blur: 6)
                .frame(width: width, height: height)
            HeldOverlay(
                style: .tile, reason: reason,
                onShow: { app.revealHeld(image: item) },
                onInstall: { app.installContentFilter() },
                onRetry: { app.retryContentFilterCheck() })
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .pointerCursor()
        .onTapGesture { app.openLightTable(filename: item.storedImage.filename) }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("tile.held")
    }
}
