import QISCore
import SwiftUI

struct ToolbarView: View {
    @Bindable var app: AppModel
    @Environment(\.openSettings) private var openSettings

    private var projectTitle: String {
        let raw = app.selectedProject?.project.title?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return raw.isEmpty ? "Quantum Image Studio" : raw
    }

    private var countsLabel: String {
        AppModel.mediaCountsLabel(images: app.selectedProject?.imageCount ?? 0, clips: app.selectedProject?.clipCount ?? 0)
    }

    private var runningCount: Int {
        app.activeGenerations.filter { $0.status == .running }.count
    }

    private var waitingCount: Int {
        app.activeGenerations.filter { $0.status == .queued }.count
    }

    var body: some View {
        HStack(spacing: Theme.s2) {
            // Sidebar toggle (always visible, never moves)
            Button {
                app.toggleSidebar()
            } label: {
                Image(systemName: "sidebar.left")
                    .font(.system(size: Theme.icon, weight: .regular))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .accessibilityIdentifier("toolbar.sidebarToggle")
            .trackControlFrame("toolbar.sidebarToggle")
            .help(app.sidebarCollapsed ? "Show sidebar (⌘0)" : "Hide sidebar (⌘0)")

            Text(projectTitle)
                .font(Theme.fontMD(.semibold))
                .foregroundStyle(Theme.text)
                .lineLimit(1)
                .truncationMode(.tail)
                .layoutPriority(-1)
                .padding(.leading, 4)
                .allowsHitTesting(false)

            if app.selectedProject != nil {
                Tag(text: countsLabel, mono: true)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("toolbar.countTag")
            }

            Spacer(minLength: 0)

            // Segmented workspace switcher: Prompts / Gallery / Light Table
            SegmentedPill(
                options: WorkspaceTab.allCases,
                label: \.rawValue,
                selection: Binding(
                    get: { app.activeTab },
                    set: { app.setWorkspaceTab($0) }
                )
            )
            .accessibilityIdentifier("toolbar.segmented")
            .trackControlFrame("toolbar.segmented")

            Spacer(minLength: 0)

            HStack(spacing: Theme.s2) {
                // Queue status pill
                Button {
                    app.showQueuePopover.toggle()
                    app.showModelMenu = false
                    app.showSettingsPopover = false
                    app.showStylePopover = false
                } label: {
                    HStack(spacing: 8) {
                        if runningCount > 0 {
                            QISSpinner()
                        }
                        queueSummaryText
                            .lineLimit(1)
                            .fixedSize()
                        if let eta = app.progress?.etaSeconds, runningCount > 0 {
                            Tag(text: "est. \(AppModel.formatDuration(eta))", mono: true)
                        }
                        Image(systemName: "chevron.down")
                            .font(.system(size: Theme.iconSm, weight: .regular))
                            .foregroundStyle(Theme.muted)
                    }
                    .padding(.horizontal, 12)
                    .frame(height: Theme.controlH)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                }
                .buttonStyle(.qisPlain)
                .accessibilityIdentifier("toolbar.queuePill")
                .trackControlFrame("toolbar.queuePill")
                .help("Generation queue")

                // Pause / Resume button
                Button {
                    app.togglePause()
                } label: {
                    HStack(spacing: Theme.s1) {
                        Image(systemName: app.queuePaused ? "play.fill" : "pause.fill")
                            .font(.system(size: Theme.icon, weight: .regular))
                        Text(app.queuePaused ? "Resume" : "Pause")
                            .lineLimit(1)
                    }
                    .fixedSize()
                }
                .buttonStyle(QISButtonStyle(kind: app.queuePaused ? .on : .normal, size: .l))
                .fixedSize()
                .accessibilityIdentifier("toolbar.pause")
                .trackControlFrame("toolbar.pause")
                .help(app.queuePaused ? "Resume queue" : "Pause queue")

                // Models… opens the shared Models sheet
                Button {
                    app.showQueuePopover = false
                    app.showModelMenu = false
                    app.openModels()
                } label: {
                    HStack(spacing: Theme.s1) {
                        Image(systemName: "square.stack.3d.up")
                            .font(.system(size: Theme.icon, weight: .regular))
                        Text("Models…")
                            .lineLimit(1)
                    }
                    .fixedSize()
                }
                .buttonStyle(QISButtonStyle(kind: app.showModels ? .on : .normal, size: .l))
                .fixedSize()
                .accessibilityIdentifier("toolbar.models")
                .trackControlFrame("toolbar.models")
                .help("Models")

                // Settings button (⌘,)
                Button {
                    openSettings()
                } label: {
                    Image(systemName: "gearshape")
                        .font(.system(size: Theme.icon, weight: .regular))
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
                .accessibilityIdentifier("toolbar.settings")
                .trackControlFrame("toolbar.settings")
                .help("Settings (⌘,)")
            }
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: Theme.toolbarH)
        // The drag view must sit ABOVE the fill: an opaque SwiftUI colour in front of it swallows the
        // mouse-down, which left only scattered spots of the bar able to move the window.
        .background(TitleBarDoubleClick())
        .background(Theme.bg)
        .overlay(Rectangle().fill(Theme.lineSoft).frame(height: 1), alignment: .bottom)
    }

    @ViewBuilder
    private var queueSummaryText: some View {
        if runningCount == 0 && waitingCount == 0 {
            Text(app.queuePaused ? "Queue paused" : "Queue idle")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
        } else if runningCount > 0 && waitingCount > 0 {
            (Text("\(runningCount)").fontWeight(.semibold).foregroundColor(Theme.text)
                + Text(" generating · \(waitingCount) waiting").foregroundColor(Theme.muted))
                .font(Theme.fontSM())
        } else if runningCount > 0 {
            (Text("\(runningCount)").fontWeight(.semibold).foregroundColor(Theme.text)
                + Text(" generating").foregroundColor(Theme.muted))
                .font(Theme.fontSM())
        } else {
            (Text("\(waitingCount)").fontWeight(.semibold).foregroundColor(Theme.text)
                + Text(" waiting").foregroundColor(Theme.muted))
                .font(Theme.fontSM())
        }
    }
}

struct QueuePopoverView: View {
    @Bindable var app: AppModel

    private var runningJobs: [Generation] {
        app.activeGenerations.filter { $0.status == .running }
    }

    private var waitingJobs: [Generation] {
        app.activeGenerations.filter { $0.status == .queued }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            if runningJobs.isEmpty && waitingJobs.isEmpty {
                Text("No active or waiting generations.")
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.faint)
                    .padding(Theme.s2)
            } else {
                if !runningJobs.isEmpty {
                    HeaderLabel(text: "Generating")
                        .padding(.horizontal, 4)
                    ForEach(runningJobs) { job in
                        QueueJobRow(app: app, job: job, isRunning: true, canMoveUp: false)
                    }
                }
                if !waitingJobs.isEmpty {
                    HeaderLabel(text: "Waiting")
                        .padding(.horizontal, 4)
                    ForEach(Array(waitingJobs.enumerated()), id: \.element.id) { idx, job in
                        QueueJobRow(app: app, job: job, isRunning: false, canMoveUp: idx > 0)
                    }
                }
            }
        }
        .padding(Theme.s2)
        .frame(width: 400)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.7), radius: 28, y: 12)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.line, lineWidth: 1)
        )
    }
}

private struct QueueJobRow: View {
    @Bindable var app: AppModel
    let job: Generation
    let isRunning: Bool
    let canMoveUp: Bool
    @State private var hover = false

    private var modelEntry: ModelEntry {
        Catalogue.resolveForHistory(modelID: job.modelID)
    }

    var body: some View {
        ZStack(alignment: .trailing) {
            HStack(spacing: Theme.s2) {
                // Thumbnail placeholder, source image (for upscale), or latest completed image in this batch
                Group {
                    if job.medium == .video {
                        // The clip's first frame (a text-to-video job has none yet: its latest poster, else the icon below).
                        if let first = job.params.firstFrame ?? job.contextImage,
                           let img = PosterCache.shared.image(at: app.inputURL(first), maxEdge: 240) {
                            Image(nsImage: img).resizable().scaledToFill()
                        } else if let poster = job.clips.last.flatMap({ app.paths.posterURL($0.posterFilename ?? "") }),
                                  let img = PosterCache.shared.image(at: poster, maxEdge: 240) {
                            Image(nsImage: img).resizable().scaledToFill()
                        } else {
                            ZStack {
                                Theme.fieldset
                                if isRunning {
                                    QISSpinner()
                                } else {
                                    Image(systemName: "video")
                                        .font(.system(size: Theme.iconSm))
                                        .foregroundStyle(Theme.faint)
                                }
                            }
                        }
                    } else if let first = job.images.last,
                       let img = ImageCache.thumbnail(for: first.filename, paths: app.paths) {
                        Image(nsImage: img)
                            .resizable()
                            .scaledToFill()
                    } else if job.kind == "upscale",
                              let ctx = job.contextImage,
                              let img = ImageCache.thumbnail(for: ctx, paths: app.paths) {
                        Image(nsImage: img)
                            .resizable()
                            .scaledToFill()
                    } else {
                        ZStack {
                            Theme.fieldset
                            if isRunning {
                                QISSpinner()
                            } else {
                                Image(systemName: "photo.on.rectangle")
                                    .font(.system(size: Theme.iconSm))
                                    .foregroundStyle(Theme.faint)
                            }
                        }
                    }
                }
                .frame(width: 72, height: 48)
                .clipShape(RoundedRectangle(cornerRadius: Theme.radius))

                VStack(alignment: .leading, spacing: 3) {
                    Text(job.kind == "upscale" ? "Upscale · \(job.prompt)" : job.prompt)
                        .font(Theme.fontSM(.semibold))
                        .foregroundStyle(Theme.text)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .padding(.trailing, hover ? 64 : 0)

                    HStack(spacing: Theme.s1) {
                        ModelDot(color: job.kind == "upscale" ? Theme.modelEsr : Theme.modelColor(for: modelEntry.family))
                        Text(subtitle)
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.muted)
                            .lineLimit(1)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(Theme.s1)
            .frame(height: 60)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))

            if hover {
                HStack(spacing: 4) {
                    if !isRunning && canMoveUp {
                        OverlayIconButton(symbol: "arrow.up", help: "Move up") {
                            app.moveQueuedJobUp(id: job.id)
                        }
                    }
                    OverlayIconButton(
                        symbol: "xmark",
                        help: isRunning ? "Cancel" : "Remove",
                        danger: true
                    ) {
                        app.cancelGeneration(id: job.id)
                    }
                }
                .padding(.trailing, 8)
            }
        }
        .onHover { hover = $0 }
    }

    private var subtitle: String {
        if job.kind == "upscale" {
            let scale = job.params.upscaleScale ?? 4
            let upEntry = Upscalers.entry(forAnyID: job.params.upscaleModel ?? job.modelID) ?? Upscalers.photo
            if isRunning, let prog = app.progress, prog.generationID == job.id {
                var parts = ["Real-ESRGAN ×\(scale) (\(upEntry.label))"]
                if prog.tiles > 0 {
                    parts.append("tile \(prog.tile) / \(prog.tiles)")
                } else {
                    parts.append("starting")
                }
                if let eta = prog.etaSeconds {
                    parts.append("\(AppModel.formatDuration(eta)) left")
                }
                return parts.joined(separator: " · ")
            }
            let srcW = max(1, job.width / max(1, scale))
            let srcH = max(1, job.height / max(1, scale))
            return "Real-ESRGAN ×\(scale) · \(srcW)×\(srcH) → \(job.width)×\(job.height)"
        }
        if job.medium == .video {
            if isRunning, let prog = app.progress, prog.generationID == job.id, prog.isVideo {
                var parts = [modelEntry.label, VideoFmt.stageLine(prog) ?? "starting"]
                if let eta = prog.etaSeconds { parts.append(VideoFmt.left(eta)) }
                return parts.joined(separator: " · ")
            }
            return "\(modelEntry.label) · \(app.queueClipDescription(job))"
        }
        if isRunning, let prog = app.progress, prog.generationID == job.id {
            var parts = [modelEntry.label]
            if prog.isEnhancing {
                parts.append("Enhancing…")
            } else if prog.loadingComponent != nil {
                parts.append("loading")
            } else if prog.step > 0 {
                parts.append("step \(prog.step) / \(prog.steps)")
            } else {
                parts.append("starting")
            }
            if let eta = prog.etaSeconds {
                parts.append("\(AppModel.formatDuration(eta)) left")
            }
            return parts.joined(separator: " · ")
        }
        return "\(modelEntry.label) · \(job.width)×\(job.height) · \(job.n) image\(job.n == 1 ? "" : "s")"
    }
}
