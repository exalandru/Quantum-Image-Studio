import AppKit
import Combine
import QISCore
import SwiftUI

struct WindowConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            guard let w = view.window else { return }
            w.titlebarAppearsTransparent = true
            w.titleVisibility = .hidden
            w.isMovableByWindowBackground = true
            w.backgroundColor = NSColor(Theme.bg)
            w.appearance = NSAppearance(named: .darkAqua)
            w.title = "Quantum Image Studio"
            Self.centreLights(w)
            NotificationCenter.default.addObserver(
                forName: NSWindow.didResizeNotification,
                object: w,
                queue: .main
            ) { _ in Task { @MainActor in Self.centreLights(w) } }
            NotificationCenter.default.addObserver(
                forName: NSWindow.didExitFullScreenNotification,
                object: w,
                queue: .main
            ) { _ in Task { @MainActor in Self.centreLights(w) } }
        }
        return view
    }

    /// Re-centres the traffic lights vertically inside the 52 pt title-bar row.
    @MainActor static func centreLights(_ w: NSWindow) {
        guard let close = w.standardWindowButton(.closeButton), let bar = close.superview else { return }
        let targetY = bar.bounds.height - (Theme.toolbarH / 2.0)
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let b = w.standardWindowButton(kind) else { continue }
            b.setFrameOrigin(NSPoint(x: b.frame.origin.x, y: targetY - b.frame.height / 2.0))
        }
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}

struct TitleBarDoubleClick: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { DoubleClickView() }
    func updateNSView(_ nsView: NSView, context: Context) {}

    final class DoubleClickView: NSView {
        override func mouseDown(with event: NSEvent) {
            guard event.clickCount == 2, let w = window else {
                return super.mouseDown(with: event)
            }
            switch UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") {
            case "None": break
            case "Minimize": w.miniaturize(nil)
            default: w.zoom(nil)
            }
        }
    }
}

struct MainView: View {
    @Bindable var app: AppModel
    @State private var statusTimer = Timer.publish(every: 10, on: .main, in: .common).autoconnect()

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    RailView(app: app)
                        .frame(width: app.sidebarCollapsed ? Theme.railWCollapsed : Theme.railW)

                    Rectangle()
                        .fill(Theme.line)
                        .frame(width: 1)

                    ZStack(alignment: .topTrailing) {
                        VStack(spacing: 0) {
                            ToolbarView(app: app)

                            ZStack(alignment: .bottom) {
                                PromptsWorkspaceView(app: app)

                                // Dismiss popovers when clicking outside
                                if app.showModelMenu || app.showSettingsPopover || app.showQueuePopover {
                                    Color.black.opacity(0.001)
                                        .ignoresSafeArea()
                                        .onTapGesture {
                                            app.showModelMenu = false
                                            app.showSettingsPopover = false
                                            app.showQueuePopover = false
                                        }
                                }

                                ComposerView(app: app)
                                    .padding(.horizontal, Theme.s4)
                                    .padding(.bottom, Theme.s3)
                            }
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                        }

                        if app.showQueuePopover {
                            QueuePopoverView(app: app)
                                .padding(.top, Theme.toolbarH - 4)
                                .padding(.trailing, 150)
                                .zIndex(20)
                        }

                        if let toast = app.toast {
                            HStack {
                                Spacer()
                                Text(toast)
                                    .font(Theme.fontSM())
                                    .foregroundStyle(Theme.text)
                                    .padding(.horizontal, 14)
                                    .frame(height: Theme.controlH)
                                    .background(
                                        RoundedRectangle(cornerRadius: Theme.radius)
                                            .fill(Theme.raised.opacity(0.95))
                                            .shadow(color: .black.opacity(0.55), radius: 14, y: 6)
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: Theme.radius)
                                            .stroke(Theme.line, lineWidth: 1)
                                    )
                                Spacer()
                            }
                            .padding(.top, Theme.toolbarH + Theme.s2)
                            .allowsHitTesting(false)
                            .zIndex(30)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                StatusBarView(app: app)
            }

            if app.viewerIndex != nil {
                FullWindowViewer(app: app)
                    .zIndex(50)
            }
        }
        .background(Theme.bg)
        .background(WindowConfigurator())
        .foregroundStyle(Theme.text)
        .preferredColorScheme(.dark)
        .ignoresSafeArea(.container, edges: .top)
        .onReceive(statusTimer) { _ in
            app.refreshWeightsAndDisk()
            app.syncEngineState()
        }
        .alert(
            "Delete project?",
            isPresented: Binding(
                get: { app.projectPendingDelete != nil },
                set: { if !$0 { app.projectPendingDelete = nil } }
            ),
            presenting: app.projectPendingDelete
        ) { summary in
            Button("Delete", role: .destructive) {
                app.performDeleteProject(summary)
            }
            Button("Cancel", role: .cancel) {
                app.projectPendingDelete = nil
            }
        } message: { summary in
            let title = summary.project.title ?? "Untitled project"
            Text("Delete “\(title)” and all \(summary.imageCount) images in it? This cannot be undone.")
        }
    }
}
