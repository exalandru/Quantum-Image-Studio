import AppKit
import Combine
import QISCore
import SwiftUI

public struct WindowConfigurator: NSViewRepresentable {
    public init() {}
    public func makeNSView(context: Context) -> NSView {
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
    @MainActor public static func centreLights(_ w: NSWindow) {
        guard let close = w.standardWindowButton(.closeButton), let bar = close.superview else { return }
        let targetY = bar.bounds.height - (Theme.toolbarH / 2.0)
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let b = w.standardWindowButton(kind) else { continue }
            b.setFrameOrigin(NSPoint(x: b.frame.origin.x, y: targetY - b.frame.height / 2.0))
        }
    }

    public func updateNSView(_ nsView: NSView, context: Context) {}
}

/// Invisible 9 pt grab zone centred on the rail divider: drag to resize the project sidebar
/// within `Settings.sidebarWidthRange`, double-click to restore the default width.
struct SidebarResizeHandle: View {
    @Bindable var app: AppModel
    @State private var dragStartWidth: CGFloat?
    @State private var hover = false

    var body: some View {
        Rectangle()
            .fill(hover || dragStartWidth != nil ? Theme.accentLine : .clear)
            .frame(width: 2)
            .frame(width: 9)
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .padding(.top, Theme.toolbarH)
            .onHover { hover = $0 }
            .horizontalResizeCursor()
            .onTapGesture(count: 2) { app.resetSidebarWidth() }
            .gesture(
                DragGesture(minimumDistance: 1, coordinateSpace: .global)
                    .onChanged { value in
                        let start = dragStartWidth ?? app.sidebarWidth
                        if dragStartWidth == nil { dragStartWidth = start }
                        app.resizeSidebar(to: start + value.translation.width)
                    }
                    .onEnded { _ in
                        dragStartWidth = nil
                        app.commitSidebarWidth()
                    }
            )
            .animation(.easeOut(duration: 0.12), value: hover)
    }
}

struct TitleBarDoubleClick: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { DoubleClickView() }
    func updateNSView(_ nsView: NSView, context: Context) {}

    /// Title-bar backdrop: a drag moves the window, a double-click applies the system action.
    final class DoubleClickView: NSView {
        override var mouseDownCanMoveWindow: Bool { true }

        override func mouseDown(with event: NSEvent) {
            guard let w = window else { return super.mouseDown(with: event) }
            guard event.clickCount == 2 else {
                w.performDrag(with: event)
                return
            }
            switch UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") {
            case "None": break
            case "Minimize": w.miniaturize(nil)
            default: w.zoom(nil)
            }
        }
    }
}

public struct MainView: View {
    @Bindable var app: AppModel
    @State private var statusTimer = Timer.publish(every: 10, on: .main, in: .common).autoconnect()

    public init(app: AppModel) {
        self.app = app
    }

    public var body: some View {
        ZStack {
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    RailView(app: app)
                        .frame(width: app.sidebarCollapsed ? Theme.railWCollapsed : app.sidebarWidth)

                    Rectangle()
                        .fill(Theme.line)
                        .frame(width: 1)
                        .overlay {
                            if !app.sidebarCollapsed {
                                SidebarResizeHandle(app: app)
                            }
                        }
                        .zIndex(10)

                    ZStack(alignment: .topTrailing) {
                        VStack(spacing: 0) {
                            ToolbarView(app: app)

                            ZStack(alignment: .bottom) {
                                Group {
                                    switch app.activeTab {
                                    case .prompts:
                                        PromptsWorkspaceView(app: app)
                                    case .gallery:
                                        GalleryWorkspaceView(app: app)
                                    case .lightTable:
                                        LightTableWorkspaceView(app: app)
                                    }
                                }
                                .frame(maxWidth: .infinity, maxHeight: .infinity)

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
                                    .padding(.leading, app.activeTab == .lightTable ? Theme.s3 : Theme.s4)
                                    .padding(.trailing, app.activeTab == .lightTable ? (300 + Theme.s3 * 2) : Theme.s4)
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

            if let sheetModel = app.installSheetModel {
                InstallModelSheet(app: app, model: sheetModel)
                    .zIndex(50)
            }

            if app.showRewriterInstallSheet {
                InstallRewriterSheet(app: app)
                    .zIndex(50)
            }

            if let target = app.upscaleTarget {
                GeometryReader { geo in
                    let winFrame = geo.frame(in: .global)
                    let anchor = app.upscaleAnchor ?? CGRect(
                        x: winFrame.midX - 180,
                        y: winFrame.minY + 140,
                        width: 28,
                        height: 28
                    )
                    let popW: CGFloat = 360
                    let popH: CGFloat = app.upscaleValidationError(for: target) != nil ? 270 : 210
                    let relX = anchor.minX - winFrame.minX
                    let relBottomY = anchor.maxY - winFrame.minY
                    let relTopY = anchor.minY - winFrame.minY
                    let clampedX = min(max(12, relX), max(12, geo.size.width - popW - 12))
                    let belowY = relBottomY + 8
                    let posY: CGFloat = (belowY + popH <= geo.size.height - 36)
                        ? belowY
                        : max(Theme.toolbarH + 8, relTopY - popH - 8)

                    ZStack(alignment: .topLeading) {
                        Color.black.opacity(0.001)
                            .ignoresSafeArea()
                            .onTapGesture {
                                app.closeUpscalePopover()
                            }

                        UpscalePopoverView(app: app, item: target)
                            .offset(x: clampedX, y: posY)
                    }
                }
                .zIndex(40)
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
        .alert(
            "Delete image?",
            isPresented: Binding(
                get: { app.imagePendingDelete != nil },
                set: { if !$0 { app.imagePendingDelete = nil } }
            ),
            presenting: app.imagePendingDelete
        ) { item in
            Button("Delete", role: .destructive) {
                app.performDeleteImage(item)
            }
            Button("Cancel", role: .cancel) {
                app.imagePendingDelete = nil
            }
        } message: { item in
            Text(verbatim: "Delete this \(item.width)×\(item.height) image (seed \(item.storedImage.seed))? This cannot be undone.")
        }
        .alert(
            "Remove model?",
            isPresented: Binding(
                get: { app.modelPendingRemove != nil },
                set: { if !$0 { app.modelPendingRemove = nil } }
            ),
            presenting: app.modelPendingRemove
        ) { item in
            Button("Remove", role: .destructive) {
                app.performRemoveModel(item)
            }
            Button("Cancel", role: .cancel) {
                app.modelPendingRemove = nil
            }
        } message: { item in
            let freed = InstallModelSheet.formatGB(item.bytes)
            Text("Remove \(item.model.label) (\(item.bits) bits)? This will free \(freed) on disk. You can install it again later.")
        }
        .alert(
            "Delete original weights?",
            isPresented: Binding(
                get: { app.originalWeightsPendingDelete != nil },
                set: { if !$0 { app.originalWeightsPendingDelete = nil } }
            ),
            presenting: app.originalWeightsPendingDelete
        ) { item in
            Button("Delete", role: .destructive) {
                app.performDeleteOriginalWeights(item)
            }
            Button("Cancel", role: .cancel) {
                app.originalWeightsPendingDelete = nil
            }
        } message: { item in
            let repos = AppModel.formatRepoList(item.plan.presentRepoIDs)
            let freed = AppModel.formatByteSize(item.plan.freedBytes)
            Text("Delete \(repos) from the source cache? This will free \(freed) on disk. QIS keeps working; changing precision will download the model again.")
        }
        .alert(
            "Remove Prompt Rewriter?",
            isPresented: $app.confirmRemoveRewriterAlert
        ) {
            Button("Remove", role: .destructive) {
                app.performRemoveRewriter()
            }
            Button("Cancel", role: .cancel) {
                app.confirmRemoveRewriterAlert = false
            }
        } message: {
            let freed = InstallModelSheet.formatGB(app.rewriterInstalledBytes)
            Text("Remove Gemma 4 E4B? This will free \(freed) on disk. You can install it again later.")
        }
    }
}
