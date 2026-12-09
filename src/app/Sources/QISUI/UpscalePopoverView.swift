import QISCore
import SwiftUI

/// In-window upscale popover matching `.hermes/mockups/shots/v2-upscale-pop.png`.
struct UpscalePopoverView: View {
    @Bindable var app: AppModel
    let item: ProjectGroupImage

    private var selectedEntry: UpscalerEntry {
        Upscalers.entry(for: app.upscaleModel)
    }

    private var isInstalled: Bool {
        app.isUpscalerInstalled(selectedEntry)
    }

    private var validationError: String? {
        app.upscaleValidationError(for: item)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Factor row
            HStack(alignment: .top, spacing: Theme.s2) {
                Text("Factor")
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.muted)
                    .frame(width: 70, height: Theme.controlH, alignment: .leading)

                VStack(alignment: .leading, spacing: Theme.s1) {
                    SegmentedPill(
                        options: Upscalers.supportedScales,
                        label: { "×\($0)" },
                        selection: Binding(
                            get: { app.upscaleScale },
                            set: { app.setUpscaleScale($0) }
                        )
                    )
                    .accessibilityIdentifier("upscale.factor")
                    .trackControlFrame("upscale.factor")

                    Text("×2 is a ×4 resampled down — the same wait either way.")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            // Model row
            HStack(alignment: .top, spacing: Theme.s2) {
                Text("Model")
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.muted)
                    .frame(width: 70, height: Theme.controlH, alignment: .leading)

                VStack(alignment: .leading, spacing: Theme.s1) {
                    SegmentedPill(
                        options: UpscalerID.allCases,
                        label: { Upscalers.entry(for: $0).label },
                        selection: Binding(
                            get: { app.upscaleModel },
                            set: { app.setUpscaleModel($0) }
                        )
                    )
                    .accessibilityIdentifier("upscale.model")
                    .trackControlFrame("upscale.model")

                    Text(
                        isInstalled
                            ? selectedEntry.detailSubtitle
                            : "Not installed · Upscale opens Models… (\(selectedEntry.sizeMB) MB)."
                    )
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
                }
            }

            // Engine input-size guard refusal (shown before queuing)
            if let err = validationError {
                HStack(alignment: .top, spacing: Theme.s1) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: Theme.iconSm))
                        .foregroundStyle(Theme.down)
                    Text(err)
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.down)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(Theme.s2)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.downTint))
            }

            // Footer actions
            HStack(spacing: Theme.s2) {
                Spacer()
                Button("Cancel") {
                    app.closeUpscalePopover()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("upscale.cancel")
                .trackControlFrame("upscale.cancel")

                Button("Upscale ×\(app.upscaleScale)") {
                    app.submitUpscale(for: item, scale: app.upscaleScale, model: app.upscaleModel)
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .disabled(validationError != nil)
                .opacity(validationError != nil ? 0.45 : 1.0)
                .accessibilityIdentifier("upscale.submit")
                .trackControlFrame("upscale.submit")
            }
        }
        .padding(Theme.s3)
        .frame(width: 360)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.7), radius: 28, y: 12)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.line, lineWidth: 1)
        )
        .accessibilityIdentifier("upscale.popover")
        .trackControlFrame("upscale.popover")
    }
}
