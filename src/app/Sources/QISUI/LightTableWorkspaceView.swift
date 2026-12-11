import AppKit
import QISCore
import SwiftUI

struct LightTableWorkspaceView: View {
    @Bindable var app: AppModel
    @State private var keyMonitor: Any?
    @State private var stageHover = false
    @State private var promptExpanded = false
    @State private var enhancedExpanded = false
    @State private var upscaleProbe = FrameProbe()

    var body: some View {
        let frames = app.lightTableFrames
        let currentIndex = ProjectGroups.resolveLightTableIndex(
            frames: frames,
            heldID: app.lightTableHeldFrameID
        )

        Group {
            if let idx = currentIndex, frames.indices.contains(idx) {
                let current = frames[idx]
                HStack(alignment: .top, spacing: Theme.s3) {
                    // Left column: Stage + Filmstrip, with bottom room for floating composer
                    VStack(spacing: Theme.s3) {
                        stageView(
                            frame: current,
                            index: idx,
                            total: frames.count
                        )
                        .frame(maxWidth: .infinity, maxHeight: .infinity)

                        if case .clip(let clip) = current, clip.storedClip.hold == nil {
                            ClipTransportRow(app: app, item: clip)
                        }

                        filmstripView(frames: frames, currentID: current.id)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .padding(.bottom, 152)

                    // Right column: 300 pt Info panel (extends full height)
                    Group {
                        if case .clip(let clip) = current {
                            ClipInfoPanel(app: app, item: clip)
                        } else {
                            infoPanel(frame: current)
                        }
                    }
                        .frame(width: 300)
                        .frame(maxHeight: .infinity)
                        .accessibilityIdentifier("lt.info.panel")
                        .trackControlFrame("lt.info.panel")
                }
                .padding(Theme.s3)
                .onChange(of: current.id) { _, _ in
                    promptExpanded = false
                    enhancedExpanded = false
                    if case .clip = current {} else { app.player.unload() }
                }
            } else {
                emptyState
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.bg)
        .onAppear {
            installKeyMonitor()
        }
        .onDisappear {
            removeKeyMonitor()
            app.player.unload()
        }
    }

    // MARK: - Stage

    @ViewBuilder
    private func stageView(frame: LightTableFrame, index: Int, total: Int) -> some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.radiusXl)
                .fill(Color.black)
                .shadow(color: .black.opacity(0.6), radius: 24, y: 8)

            switch frame {
            case .image(let item):
                stageImageContent(item: item)
            case .clip(let item):
                ClipStageContent(app: app, item: item)
            case .pending(let slot):
                stagePendingContent(slot: slot)
            }

            // Top-left label (S = 28 pt)
            VStack {
                HStack {
                    stageLabel(frame: frame, index: index, total: total)
                        .accessibilityIdentifier("lt.stage.label")
                        .trackControlFrame("lt.stage.label")

                    Spacer()

                    // Top-right zoom to fit / 100 % toggle (L = 32×32)
                    if case .clip(let clip) = frame {
                        ClipSoundLabel(hasAudio: clip.storedClip.hasAudio)
                    }
                    if case .image(let zoomable) = frame, zoomable.storedImage.hold == nil {
                        OverlayIconButton(
                            symbol: "arrow.up.left.and.arrow.down.right",
                            help: app.lightTableZoomed ? "Zoom to fit" : "Zoom to 100 %",
                            size: .l,
                            active: app.lightTableZoomed
                        ) {
                            app.toggleLightTableZoom()
                        }
                        .opacity(stageHover || app.lightTableZoomed ? 1 : 0)
                        .animation(.easeOut(duration: 0.15), value: stageHover)
                        .accessibilityIdentifier("lt.stage.zoom")
                        .trackControlFrame("lt.stage.zoom")
                    }
                }
                .padding(14)
                Spacer()
            }

            // Left / Right L overlay chevrons (32×32)
            HStack {
                OverlayIconButton(
                    symbol: "chevron.left",
                    help: "Previous (←)",
                    size: .l,
                    disabled: index <= 0
                ) {
                    app.stepLightTable(-1)
                }
                .accessibilityIdentifier("lt.stage.prev")
                .trackControlFrame("lt.stage.prev")

                Spacer()

                OverlayIconButton(
                    symbol: "chevron.right",
                    help: "Next (→)",
                    size: .l,
                    disabled: index >= total - 1
                ) {
                    app.stepLightTable(1)
                }
                .accessibilityIdentifier("lt.stage.next")
                .trackControlFrame("lt.stage.next")
            }
            .padding(.horizontal, 14)
        }
        .clipShape(RoundedRectangle(cornerRadius: Theme.radiusXl))
        .onHover { stageHover = $0 }
    }

    @ViewBuilder
    private func stageImageContent(item: ProjectGroupImage) -> some View {
        let fullImg = ImageCache.fullImage(for: item.storedImage.filename, paths: app.paths)
            ?? ImageCache.thumbnail(for: item.storedImage.filename, paths: app.paths)
        if let reason = item.storedImage.hold {
            // ADR 0008: hidden by the content filter: the blurred stand-in and "Show anyway" (mockup `.stage.flag`).
            ZStack {
                HeldBackdrop(image: fullImg, blur: 14)
                HeldOverlay(
                    style: .stage, reason: reason,
                    onShow: { app.revealHeld(image: item) },
                    onInstall: { app.installContentFilter() },
                    onRetry: { app.retryContentFilterCheck() })
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .accessibilityIdentifier("lt.stage.held")
        } else if let nsImg = fullImg {
            if app.lightTableZoomed {
                let pixelSize = pixelDimensions(of: nsImg, fallbackW: item.width, fallbackH: item.height)
                ScrollView([.horizontal, .vertical]) {
                    Image(nsImage: nsImg)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: pixelSize.width, height: pixelSize.height)
                }
                .onTapGesture(count: 2) {
                    app.toggleLightTableZoom()
                }
            } else {
                Image(nsImage: nsImg)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .onTapGesture(count: 2) {
                        app.toggleLightTableZoom()
                    }
            }
        } else {
            VStack(spacing: Theme.s2) {
                Image(systemName: "photo.on.rectangle")
                    .font(.system(size: 32))
                    .foregroundStyle(Theme.faint)
                Text("Image unavailable")
                    .font(Theme.fontMD())
                    .foregroundStyle(Theme.muted)
            }
        }
    }

    private func pixelDimensions(of image: NSImage, fallbackW: Int, fallbackH: Int) -> CGSize {
        if let rep = image.representations.first, rep.pixelsWide > 0, rep.pixelsHigh > 0 {
            return CGSize(width: CGFloat(rep.pixelsWide), height: CGFloat(rep.pixelsHigh))
        }
        if fallbackW > 0, fallbackH > 0 {
            return CGSize(width: CGFloat(fallbackW), height: CGFloat(fallbackH))
        }
        return image.size
    }

    @ViewBuilder
    private func stagePendingContent(slot: PendingSlot) -> some View {
        VStack(spacing: Theme.s3) {
            if slot.generation.status == .running && slot.generation.medium == .video {
                RunningClipTile(
                    app: app, generation: slot.generation, clipIndex: slot.index,
                    width: 420, height: max(180, min(320, 420 / max(0.4, slot.aspect)))
                )
            } else if slot.generation.status == .queued && slot.generation.medium == .video {
                WaitingClipTile(
                    generation: slot.generation, clipIndex: slot.index,
                    width: 420, height: max(180, min(320, 420 / max(0.4, slot.aspect)))
                )
            } else if slot.generation.status == .running {
                RunningSlotView(
                    app: app,
                    generation: slot.generation,
                    imageIndex: slot.index,
                    imageCount: slot.generation.n,
                    width: 420,
                    height: max(180, min(320, 420 / max(0.4, slot.aspect)))
                )
            } else if slot.generation.status == .queued {
                WaitingSlotView(
                    imageIndex: slot.index,
                    imageCount: slot.generation.n,
                    width: 420,
                    height: max(180, min(320, 420 / max(0.4, slot.aspect)))
                )
            } else if slot.generation.status == .failed {
                VStack(spacing: Theme.s2) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 28))
                        .foregroundStyle(Theme.down)
                    Text(slot.generation.error ?? "Generation failed")
                        .font(Theme.fontMD())
                        .foregroundStyle(Theme.down)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }
            } else {
                Text("Generation cancelled")
                    .font(Theme.fontMD())
                    .foregroundStyle(Theme.faint)
            }
        }
    }

    private func stageLabel(frame: LightTableFrame, index: Int, total: Int) -> some View {
        let gen: Generation
        let dimText: String
        switch frame {
        case .image(let item):
            gen = item.generation
            dimText = "\(item.width)×\(item.height) · \(index + 1) / \(total)"
        case .clip(let item):
            gen = item.generation
            dimText = "\(item.width)×\(item.height) · \(index + 1) / \(total)"
        case .pending(let slot):
            gen = slot.generation
            dimText = "\(slot.generation.width)×\(slot.generation.height) · \(index + 1) / \(total)"
        }
        let model = Catalogue.resolveForHistory(modelID: gen.modelID)
        let titleText = app.upscaleBadgeText(for: gen) ?? model.label
        return HStack(spacing: Theme.s1 + 2) {
            ModelDot(color: Theme.modelColor(for: model.family))
            Text(titleText)
                .font(Theme.fontXS(.semibold))
                .foregroundStyle(Theme.text)
            Text(dimText)
                .font(Theme.mono)
                .foregroundStyle(Theme.muted)
            if app.lightTableZoomed {
                Text("100 %")
                    .font(Theme.mono)
                    .foregroundStyle(Theme.accent)
            }
        }
        .padding(.horizontal, Theme.s2)
        .frame(height: Theme.controlSm)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.75)))
    }

    // MARK: - Filmstrip (64 pt tall, true aspect)

    private func filmstripView(frames: [LightTableFrame], currentID: String) -> some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: true) {
                HStack(spacing: Theme.s1) {
                    ForEach(frames) { frame in
                        let isCurrent = frame.id == currentID
                        let tileW = max(36, round(64.0 * frame.aspect))
                        FilmstripTile(
                            app: app,
                            frame: frame,
                            width: tileW,
                            isCurrent: isCurrent
                        ) {
                            app.selectLightTableFrame(id: frame.id)
                        }
                        .id(frame.id)
                        .trackControlFrame(isCurrent ? "lt.filmstrip.current" : "lt.filmstrip.item")
                    }
                }
                .padding(.vertical, 4)
                .padding(.horizontal, 2)
            }
            .frame(height: 76)
            .onAppear {
                DispatchQueue.main.async {
                    proxy.scrollTo(currentID, anchor: .center)
                }
            }
            .onChange(of: currentID) { _, newID in
                DispatchQueue.main.async {
                    withAnimation(.easeOut(duration: 0.18)) {
                        proxy.scrollTo(newID, anchor: .center)
                    }
                }
            }
        }
    }

    // MARK: - Info Panel (300 pt)

    private func infoPanel(frame: LightTableFrame) -> some View {
        let generation: Generation
        let root: Generation
        let imageItem: ProjectGroupImage?
        switch frame {
        case .image(let item):
            generation = item.generation
            root = item.root
            imageItem = item
        case .clip(let item):
            generation = item.generation
            root = item.root
            imageItem = nil
        case .pending(let slot):
            generation = slot.generation
            root = slot.root
            imageItem = nil
        }
        let model = Catalogue.resolveForHistory(modelID: generation.modelID)

        return ScrollView {
            VStack(alignment: .leading, spacing: Theme.s4) {
                // Prompt section
                VStack(alignment: .leading, spacing: Theme.s2) {
                    HeaderLabel(text: "Prompt")
                    Text(root.prompt)
                        .font(Theme.fontSM())
                        .lineSpacing(3)
                        .foregroundStyle(Theme.text)
                        .lineLimit(promptExpanded ? nil : 7)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                        .pointerCursor()
                        .onTapGesture { promptExpanded.toggle() }
                        .help(promptExpanded ? "Click to collapse" : "Click to show full prompt")

                    if let rewritten = root.rewrittenPrompt,
                       !rewritten.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        EnhancedPromptDisclosureView(
                            rewrittenPrompt: rewritten,
                            isExpanded: $enhancedExpanded,
                            onUsePrompt: { app.reusePrompt(rewritten) }
                        )
                    }
                    if let rewriteErr = root.rewriteError,
                       !rewriteErr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        Text("Enhance failed: \(rewriteErr)")
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.muted)
                    }
                }

                // Settings section (key/value, values monospace)
                VStack(alignment: .leading, spacing: Theme.s2) {
                    HeaderLabel(text: "Settings")
                    VStack(alignment: .leading, spacing: Theme.s1 + 2) {
                        // Model
                        kvRow("Model") {
                            HStack(spacing: Theme.s1) {
                                ModelDot(color: Theme.modelColor(for: model.family))
                                Text(generation.kind == "upscale" ? LegacyUpscale.engineName : model.label)
                                    .font(Theme.fontSM())
                                    .foregroundStyle(Theme.text)
                                    .lineLimit(1)
                                    .fixedSize()
                                if generation.kind == "upscale" {
                                    EmptyView()
                                } else if model.status == .retired {
                                    Tag(text: "Retired", style: .warn)
                                } else if model.status == .planned {
                                    Tag(text: "Planned", style: .plain)
                                }
                            }
                        }

                        // Size
                        let w = imageItem?.width ?? generation.width
                        let h = imageItem?.height ?? generation.height
                        // An upscale says what it did on its own row: next to the model name the tag
                        // squeezed "Real-ESRGAN" down to an ellipsis in the 300 pt panel.
                        if let badge = app.upscaleBadgeText(for: generation) {
                            kvRow("Upscale") { Tag(text: badge, style: .live) }
                        }
                        if let sourceFile = generation.refineSourceFilename {
                            kvRow("Refined from") {
                                Button {
                                    app.revealRefinedSource(filename: sourceFile)
                                } label: {
                                    HStack(spacing: Theme.s1) {
                                        if let nsImg = ImageCache.thumbnail(for: sourceFile, paths: app.paths) {
                                            Image(nsImage: nsImg)
                                                .resizable()
                                                .scaledToFill()
                                                .frame(width: 18, height: 18)
                                                .clipShape(RoundedRectangle(cornerRadius: 4))
                                        }
                                        Text("View source")
                                            .font(Theme.fontXS(.medium))
                                            .foregroundStyle(Theme.text)
                                    }
                                    .padding(.leading, 4)
                                    .padding(.trailing, 8)
                                    .frame(height: Theme.controlSm)
                                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                                }
                                .buttonStyle(.qisPlain)
                                .accessibilityIdentifier("lt.refinedFromChip")
                            }
                            if let strength = generation.params.imageStrength {
                                kvMonoRow("Strength", String(format: "%.2g", strength))
                            }
                        }
                        kvMonoRow("Size", "\(w)×\(h)")

                        // Steps (omit if 0, e.g. upscale)
                        if generation.steps > 0 {
                            kvMonoRow("Steps", "\(generation.steps)")
                        }

                        // Seed (only for finished images)
                        if let item = imageItem {
                            kvMonoRow("Seed", "\(item.storedImage.seed)")
                        }

                        // Sampler / Preset
                        if let sampler = generation.params.sampler, !sampler.isEmpty {
                            kvMonoRow("Sampler", sampler)
                        }
                        if let preset = generation.params.preset, !preset.isEmpty {
                            kvMonoRow("Preset", app.presetDisplayName(preset))
                        }

                        // Time (duration)
                        if let start = generation.startedAt,
                           let end = generation.finishedAt,
                           end >= start {
                            kvMonoRow("Time", "\(AppModel.formatDuration(end - start)) (measured)")
                        }

                        // Created
                        kvMonoRow("Created", AppModel.formatTimestamp(generation.createdAt))
                    }
                }

                // Actions section (column of full-width L buttons, Delete last & red)
                if let item = imageItem {
                    VStack(alignment: .leading, spacing: Theme.s2) {
                        HeaderLabel(text: "Actions")
                        VStack(spacing: Theme.s1) {
                            actionButton(
                                id: "lt.action.turnToVideo",
                                symbol: "film.fill.badge.plus",
                                title: "Turn to video",
                                kind: .primary,
                                disabled: item.storedImage.hold != nil
                            ) {
                                app.turnToVideo(item: item)
                            }

                            actionButton(
                                id: "lt.action.reusePrompt",
                                symbol: "text.quote",
                                title: "Reuse prompt"
                            ) {
                                app.reusePrompt(root.prompt)
                            }

                            actionButton(
                                id: "lt.action.reuseSettings",
                                symbol: "arrow.uturn.backward",
                                title: "Reuse settings"
                            ) {
                                app.reuseSettings(from: app.sourceGeneration(for: item))
                            }

                            if app.canRefine(item) {
                                actionButton(
                                    id: "lt.action.refine",
                                    symbol: "sparkles",
                                    title: "Refine",
                                    disabled: item.storedImage.hold != nil
                                ) {
                                    app.refine(item: item)
                                }
                            }

                            actionButton(
                                id: "lt.action.vary",
                                symbol: "arrow.clockwise",
                                title: "Vary"
                            ) {
                                app.vary(from: app.sourceGeneration(for: item), rootPrompt: root.prompt)
                            }

                            actionButton(
                                id: "lt.action.useAsReference",
                                symbol: "photo.badge.plus",
                                title: "Use as reference",
                                disabled: item.storedImage.hold != nil
                            ) {
                                app.addReferenceImage(filename: item.storedImage.filename)
                            }

                            actionButton(
                                id: "lt.action.upscale",
                                symbol: "arrow.up.left.and.arrow.down.right",
                                title: "Upscale in Quantum Upscaler",
                                kind: app.upscalerOffer?.controlID == "lt.action.upscale" ? .on : .normal,
                                disabled: item.storedImage.hold != nil
                            ) {
                                app.upscaleInQuantumUpscaler(
                                    image: item, controlID: "lt.action.upscale",
                                    anchor: upscaleProbe.windowFrame)
                            }
                            .probeFrame(upscaleProbe, registryID: "lt.action.upscale")

                            actionButton(
                                id: "lt.action.finder",
                                symbol: "folder",
                                title: "Show in Finder",
                                disabled: item.storedImage.hold != nil
                            ) {
                                app.showInFinder(filename: item.storedImage.filename)
                            }

                            actionButton(
                                id: "lt.action.copy",
                                symbol: "doc.on.doc",
                                title: "Copy image",
                                disabled: item.storedImage.hold != nil
                            ) {
                                app.copyImageToClipboard(filename: item.storedImage.filename)
                            }

                            actionButton(
                                id: "lt.action.delete",
                                symbol: "trash",
                                title: "Delete",
                                kind: .danger
                            ) {
                                app.confirmDeleteImage(item)
                            }
                        }
                        if let reason = item.storedImage.hold {
                            Text(reason.panelNote)
                                .font(Theme.fontXS())
                                .foregroundStyle(Theme.muted)
                                .lineSpacing(2)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("lt.info.heldNote")
                        }
                    }
                }
            }
            .padding(Theme.s3)
        }
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.lineSoft, lineWidth: 1)
        )
    }

    private func kvRow<Content: View>(_ label: String, @ViewBuilder value: () -> Content) -> some View {
        HStack(alignment: .center, spacing: Theme.s2) {
            Text(label)
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
                .frame(width: 64, alignment: .leading)
            value()
            Spacer(minLength: 0)
        }
    }

    private func kvMonoRow(_ label: String, _ value: String) -> some View {
        kvRow(label) {
            Text(value)
                .font(Theme.mono)
                .foregroundStyle(Theme.muted)
                .textSelection(.enabled)
                .lineLimit(1)
        }
    }

    private func actionButton(
        id: String,
        symbol: String,
        title: String,
        kind: QISButtonStyle.Kind = .normal,
        disabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: Theme.s2) {
                SymbolImage(name: symbol, size: Theme.icon)
                Text(title)
            }
        }
        .buttonStyle(QISButtonStyle(kind: kind, size: .l, fill: true, leading: true))
        .disabled(disabled)
        .opacity(disabled ? 0.4 : 1)
        .accessibilityIdentifier(id)
        .trackControlFrame(id)
    }

    // MARK: - Empty state

    private var emptyState: some View {
        VStack(spacing: Theme.s2) {
            Image(systemName: "photo.on.rectangle")
                .font(.system(size: 32))
                .foregroundStyle(Theme.faint)
            Text("Nothing generated in this project yet")
                .font(Theme.fontMD(.medium))
                .foregroundStyle(Theme.muted)
            Text("Type a prompt below and press ⌘↩ to generate.")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Keyboard navigation (← / →)

    private func installKeyMonitor() {
        removeKeyMonitor()
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            // Do not intercept arrow keys while editing text (prompt, search, seed, rename).
            if let responder = NSApp.keyWindow?.firstResponder,
               responder is NSTextView || responder is NSTextField {
                return event
            }
            switch event.keyCode {
            case 49: // Space plays / pauses the clip on the stage
                if case .clip = app.currentLightTableFrame {
                    app.player.toggle()
                    return nil
                }
                return event
            case 123: // Left arrow
                app.stepLightTable(-1)
                return nil
            case 124: // Right arrow
                app.stepLightTable(1)
                return nil
            default:
                return event
            }
        }
    }

    private func removeKeyMonitor() {
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }
    }
}

private struct FilmstripTile: View {
    @Bindable var app: AppModel
    let frame: LightTableFrame
    let width: CGFloat
    let isCurrent: Bool
    let onTap: () -> Void
    @State private var hover = false

    var body: some View {
        Button(action: onTap) {
            Group {
                switch frame {
                case .image(let item):
                    if let nsImg = ImageCache.thumbnail(for: item.storedImage.filename, paths: app.paths) {
                        Image(nsImage: nsImg)
                            .resizable()
                            .scaledToFill()
                            // Hidden by the content filter: blurred and dimmed (mockup: blur 6px, brightness .7).
                            .blur(radius: item.storedImage.hold != nil ? 6 : 0)
                            .brightness(item.storedImage.hold != nil ? -0.3 : 0)
                    } else {
                        Theme.sunken
                    }
                case .clip(let item):
                    FillImage(
                        image: item.storedClip.hold != nil
                            ? ImageCache.heldPoster(named: item.storedClip.posterFilename, paths: app.paths)
                            : PosterCache.shared.image(at: app.posterURL(item), maxEdge: 300),
                        blur: item.storedClip.hold != nil ? 6 : 0)
                        .overlay(alignment: .bottomTrailing) {
                            if item.storedClip.hasAudio {
                                Image(systemName: "speaker.wave.2.fill")
                                    .font(.system(size: 9))
                                    .foregroundStyle(Theme.text)
                                    .padding(4)
                            }
                        }
                case .pending(let slot):
                    ZStack {
                        Theme.sunken
                        if slot.generation.status == .running {
                            QISSpinner()
                        } else if slot.generation.status == .failed {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: Theme.iconSm))
                                .foregroundStyle(Theme.down)
                        } else {
                            Image(systemName: "clock")
                                .font(.system(size: Theme.iconSm))
                                .foregroundStyle(Theme.faint)
                        }
                    }
                }
            }
            .frame(width: width, height: 64)
            .clipped()
            .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
            .opacity(isCurrent ? 1.0 : (hover ? 0.85 : 0.55))
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(isCurrent ? Theme.accent : .clear, lineWidth: isCurrent ? 2 : 0)
                    .padding(-1)
            )
        }
        .buttonStyle(.qisPlain)
        .onHover { hover = $0 }
    }
}
