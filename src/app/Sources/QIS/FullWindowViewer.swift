import AppKit
import QISCore
import SwiftUI

/// Simple full-window image viewer (← / → / Esc) until Light Table arrives in P3-B.
struct FullWindowViewer: View {
    @Bindable var app: AppModel
    @State private var keyMonitor: Any?

    private var currentItem: ViewerItem? {
        guard let idx = app.viewerIndex, app.viewerItems.indices.contains(idx) else { return nil }
        return app.viewerItems[idx]
    }

    var body: some View {
        ZStack {
            Color.black.opacity(0.92)
                .ignoresSafeArea()
                .onTapGesture { app.closeViewer() }

            if let item = currentItem, let idx = app.viewerIndex {
                Group {
                    if let nsImg = ImageCache.fullImage(for: item.filename, paths: app.paths)
                        ?? ImageCache.thumbnail(for: item.filename, paths: app.paths) {
                        Image(nsImage: nsImg)
                            .resizable()
                            .scaledToFit()
                            .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
                            .padding(Theme.s5)
                    } else {
                        Text("Image unavailable")
                            .font(Theme.fontMD())
                            .foregroundStyle(Theme.muted)
                    }
                }

                // Top bar overlay
                VStack {
                    HStack(spacing: Theme.s2) {
                        let model = Catalogue.resolveForHistory(modelID: item.modelID)
                        HStack(spacing: Theme.s1) {
                            ModelDot(color: Theme.modelColor(for: model.family))
                            Text(model.label)
                                .font(Theme.fontXS(.semibold))
                                .foregroundStyle(Theme.text)
                            Text("\(item.width)×\(item.height) · seed \(item.seed) · \(idx + 1) / \(app.viewerItems.count)")
                                .font(Theme.mono)
                                .foregroundStyle(Theme.muted)
                        }
                        .padding(.horizontal, Theme.s2)
                        .frame(height: Theme.controlSm)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.82)))

                        Spacer()

                        Button {
                            app.closeViewer()
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: Theme.icon, weight: .regular))
                        }
                        .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
                        .help("Close (Esc)")
                    }
                    .padding(Theme.s3)
                    Spacer()
                }

                // Left / right navigation arrows
                if app.viewerItems.count > 1 {
                    HStack {
                        Button {
                            app.stepViewer(-1)
                        } label: {
                            Image(systemName: "chevron.left")
                                .font(.system(size: Theme.icon, weight: .regular))
                        }
                        .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
                        .help("Previous (←)")

                        Spacer()

                        Button {
                            app.stepViewer(1)
                        } label: {
                            Image(systemName: "chevron.right")
                                .font(.system(size: Theme.icon, weight: .regular))
                        }
                        .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
                        .help("Next (→)")
                    }
                    .padding(.horizontal, Theme.s3)
                }
            }
        }
        .onAppear {
            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
                switch event.keyCode {
                case 53: // Esc
                    app.closeViewer()
                    return nil
                case 123: // Left arrow
                    app.stepViewer(-1)
                    return nil
                case 124: // Right arrow
                    app.stepViewer(1)
                    return nil
                default:
                    return event
                }
            }
        }
        .onDisappear {
            if let monitor = keyMonitor {
                NSEvent.removeMonitor(monitor)
                keyMonitor = nil
            }
        }
    }
}
