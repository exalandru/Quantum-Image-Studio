import AppKit
import QISCore
import QuantumModels
import SwiftUI

/// The popover of "Upscale in Quantum Upscaler" when Quantum Upscaler is not installed (`.mg-noqu` of the merge mockup):
/// its icon and title, one sentence, Cancel and one primary button. Cancel, Esc and a click outside close it.
struct UpscalerOfferView: View {
    @Bindable var app: AppModel
    let offer: UpscalerOffer
    let width: CGFloat

    private var sentence: String {
        let how = offer.handoff == .offerPortal ? "Install it from Quantum Portal" : "Download it"
        return "Upscaling is done in Quantum Upscaler, a free app of the Quantum suite. \(how), then use this button again."
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HStack(spacing: 10) {
                if let icon = SuiteApp.qu.icon {
                    Image(nsImage: icon)
                        .resizable()
                        .frame(width: 40, height: 40)
                        .clipShape(RoundedRectangle(cornerRadius: 9))
                }
                Text("Quantum Upscaler is not installed")
                    .font(Theme.fontSM(.semibold))
                    .foregroundStyle(Theme.text)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text(sentence)
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
                .lineSpacing(3)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Spacer(minLength: 0)
                Button("Cancel") { app.closeUpscalerOffer() }
                    .lineLimit(1)
                    .fixedSize()
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("upscaleOffer.cancel")
                    .trackControlFrame("upscaleOffer.cancel")
                Button(offer.handoff == .offerPortal ? "Open Quantum Portal" : "Download") { app.confirmUpscalerOffer() }
                    .lineLimit(1)
                    .fixedSize()
                    .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                    .accessibilityIdentifier("upscaleOffer.primary")
                    .trackControlFrame("upscaleOffer.primary")
            }
            .padding(.top, 4)
        }
        .padding(Theme.s3)
        .frame(width: width)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.7), radius: 28, y: 12)
        )
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
        .accessibilityIdentifier("upscaleOffer.popover")
        .trackControlFrame("upscaleOffer.popover")
    }
}

/// Places the popover over the window: above the control (below when there is no room), as wide as a panel button, else 300 pt.
struct UpscalerOfferOverlay: View {
    @Bindable var app: AppModel
    let offer: UpscalerOffer

    var body: some View {
        GeometryReader { geo in
            let win = geo.frame(in: .global)
            let anchor = offer.anchor ?? CGRect(x: win.midX - 14, y: win.minY + 140, width: 28, height: 28)
            let isPanelButton = anchor.width >= 200
            let width: CGFloat = isPanelButton ? max(anchor.width, 280) : 300
            let relX = (isPanelButton ? anchor.minX : anchor.maxX - width) - win.minX
            let x = min(max(12, relX), max(12, geo.size.width - width - 12))
            let spaceAbove = anchor.minY - win.minY - 8
            let above = spaceAbove >= 260

            ZStack(alignment: .topLeading) {
                Color.black.opacity(0.001)
                    .ignoresSafeArea()
                    .onTapGesture { app.closeUpscalerOffer() }
                if above {
                    // Bottom edge 8 pt over the control.
                    VStack(spacing: 0) {
                        Spacer(minLength: 0)
                        UpscalerOfferView(app: app, offer: offer, width: width)
                    }
                    .frame(height: spaceAbove)
                    .offset(x: x, y: 0)
                } else {
                    UpscalerOfferView(app: app, offer: offer, width: width)
                        .offset(x: x, y: anchor.maxY - win.minY + 8)
                }
            }
        }
    }
}

/// Reads where a control is in the window at the moment it is asked (a scrolled tile moves without any layout pass reporting it).
final class FrameProbe {
    weak var view: NSView?

    /// The probed view's frame in the same top-left window coordinates as SwiftUI's `.global` space; nil while it is not on screen.
    var windowFrame: CGRect? {
        guard let view, let content = view.window?.contentView else { return nil }
        let r = view.convert(view.bounds, to: content)
        return content.isFlipped ? r : CGRect(x: r.minX, y: content.bounds.height - r.maxY, width: r.width, height: r.height)
    }
}

private struct FrameProbeView: NSViewRepresentable {
    let probe: FrameProbe
    var registryID: String?

    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        probe.view = v
        return v
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        probe.view = nsView
        if let registryID { MainActor.assumeIsolated { ControlFrameRegistry.shared.probes[registryID] = probe } }
    }
}

extension View {
    /// Lets `probe` answer where this view is, at any time. With `registryID` the probe is also listed in `ControlFrameRegistry`.
    func probeFrame(_ probe: FrameProbe, registryID: String? = nil) -> some View {
        background(FrameProbeView(probe: probe, registryID: registryID))
    }
}
