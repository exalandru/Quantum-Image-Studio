import QISCore
import SwiftUI

struct PromptsWorkspaceView: View {
    @Bindable var app: AppModel
    @State private var viewportWidth: CGFloat = 1000

    var body: some View {
        GeometryReader { geo in
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: Theme.s3) {
                        if app.groups.isEmpty {
                            emptyState
                        } else {
                            let contentW = max(240, geo.size.width - 2 * Theme.s4)
                            ForEach(app.groups) { group in
                                Group {
                                    if group.generations.first?.medium == .video {
                                        ClipEntryCard(app: app, group: group, containerWidth: contentW)
                                    } else {
                                        FeedEntryCard(
                                            app: app,
                                            group: group,
                                            containerWidth: contentW
                                        )
                                    }
                                }
                                .id(group.id)
                            }
                        }
                        Color.clear
                            .frame(height: 1)
                            .id("feed-bottom")
                    }
                    .padding(.top, Theme.s4)
                    .padding(.horizontal, Theme.s4)
                    .padding(.bottom, 190)
                }
                .onAppear {
                    viewportWidth = geo.size.width
                    scrollToBottom(proxy: proxy, animated: false)
                }
                .onChange(of: geo.size.width) { _, newW in
                    viewportWidth = newW
                }
                .onChange(of: app.scrollToBottomToken) { _, _ in
                    scrollToBottom(proxy: proxy, animated: true)
                }
                .onChange(of: app.selectedProjectID) { _, _ in
                    scrollToBottom(proxy: proxy, animated: false)
                }
                .onChange(of: app.forceScrollGroupID) { _, id in
                    guard let id else { return }
                    DispatchQueue.main.async { proxy.scrollTo(id, anchor: .top) }
                }
            }
        }
        .background(Theme.bg)
    }

    private func scrollToBottom(proxy: ScrollViewProxy, animated: Bool) {
        DispatchQueue.main.async {
            if animated {
                withAnimation(.easeOut(duration: 0.2)) {
                    proxy.scrollTo("feed-bottom", anchor: .bottom)
                }
            } else {
                proxy.scrollTo("feed-bottom", anchor: .bottom)
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: Theme.s2) {
            Image(systemName: "photo.on.rectangle")
                .font(.system(size: 32))
                .foregroundStyle(Theme.faint)
            Text("No prompts in this project yet")
                .font(Theme.fontMD(.medium))
                .foregroundStyle(Theme.muted)
            Text("Type a prompt below and press ⌘↩ to generate.")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 80)
    }
}

private enum FeedSlot: Justifiable, Equatable, Identifiable {
    case image(gen: Generation, img: StoredImage, aspect: Double)
    case running(gen: Generation, imageIndex: Int, imageCount: Int, aspect: Double)
    case waiting(gen: Generation, imageIndex: Int, imageCount: Int, aspect: Double)

    var id: String {
        switch self {
        case .image(let g, let img, _): return "img-\(g.id)-\(img.position)-\(img.filename)"
        case .running(let g, let idx, _, _): return "run-\(g.id)-\(idx)"
        case .waiting(let g, let idx, _, _): return "wait-\(g.id)-\(idx)"
        }
    }

    var aspect: Double {
        switch self {
        case .image(_, _, let a), .running(_, _, _, let a), .waiting(_, _, _, let a):
            return a
        }
    }
}

private struct FeedEntryCard: View {
    @Bindable var app: AppModel
    let group: GenerationGroup
    let containerWidth: CGFloat

    @State private var expanded = false
    @State private var enhancedExpanded = false
    @State private var hover = false

    private var root: Generation {
        group.generations.first!
    }

    private var rootModel: ModelEntry {
        Catalogue.resolveForHistory(modelID: root.modelID)
    }

    private var accentColor: Color {
        Theme.modelColor(for: rootModel.family)
    }

    private var uniqueModels: [ModelEntry] {
        var seen = Set<String>()
        var out: [ModelEntry] = []
        for g in group.generations {
            if seen.insert(g.modelID).inserted {
                out.append(Catalogue.resolveForHistory(modelID: g.modelID))
            }
        }
        return out
    }

    private var totalImagesCount: Int {
        let completed = group.generations.reduce(0) { $0 + $1.images.count }
        let requested = group.generations.reduce(0) { $0 + max($1.n, $1.images.count) }
        return completed > 0 ? completed : requested
    }

    private var activeMember: Generation? {
        group.generations.first(where: { $0.status.isActive })
    }

    private var failedMembers: [Generation] {
        group.generations.filter { $0.status == .failed }
    }

    private var cancelledMembers: [Generation] {
        group.generations.filter { $0.status == .cancelled && $0.images.isEmpty }
    }

    private var durationSeconds: Double? {
        guard let start = root.startedAt, let end = root.finishedAt, end >= start else {
            return nil
        }
        return end - start
    }

    private var slots: [FeedSlot] {
        var out: [FeedSlot] = []
        for gen in group.generations {
            let genAspect = Double(max(1, gen.width)) / Double(max(1, gen.height))
            for img in gen.images {
                let a: Double
                if let w = img.width, let h = img.height, w > 0, h > 0 {
                    a = Double(w) / Double(h)
                } else {
                    a = genAspect
                }
                out.append(.image(gen: gen, img: img, aspect: a))
            }
            if gen.status == .running || gen.status == .queued {
                let owed = max(0, gen.n - gen.images.count)
                for offset in 0..<owed {
                    let imgIdx = gen.images.count + offset + 1
                    if gen.status == .running && offset == 0 {
                        out.append(.running(gen: gen, imageIndex: imgIdx, imageCount: gen.n, aspect: genAspect))
                    } else {
                        out.append(.waiting(gen: gen, imageIndex: imgIdx, imageCount: gen.n, aspect: genAspect))
                    }
                }
            }
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            // Prompt text (clamped to 2 lines, click expands)
            Text(root.prompt)
                .font(Theme.fontMD())
                .lineSpacing(3)
                .foregroundStyle(Theme.text)
                .lineLimit(expanded ? nil : 2)
                .frame(maxWidth: 980, alignment: .leading)
                .contentShape(Rectangle())
                .pointerCursor()
                .onTapGesture { expanded.toggle() }
                .help(expanded ? "Click to collapse" : "Click to show full prompt")

            // Collapsible "Enhanced prompt" disclosure (supports Ideogram readable fields + Show JSON + Use this prompt)
            if let rewritten = root.rewrittenPrompt,
               !rewritten.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                EnhancedPromptDisclosureView(
                    rewrittenPrompt: rewritten,
                    isExpanded: Binding(
                        get: { enhancedExpanded || app.forceExpandEnhancedPromptGroupID == group.id },
                        set: { enhancedExpanded = $0 }
                    ),
                    onUsePrompt: { app.reusePrompt(rewritten) }
                )
            }

            // Quiet note when Enhance failed and generation fell back to the original prompt
            if let rewriteErr = root.rewriteError,
               !rewriteErr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                HStack(spacing: Theme.s1) {
                    Image(systemName: "sparkles")
                        .font(.system(size: Theme.iconSm - 2))
                        .foregroundStyle(Theme.warn)
                    Text("Enhance failed: \(rewriteErr)")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.muted)
                        .lineLimit(2)
                }
                .accessibilityIdentifier("feed.rewriteErrorNote")
            }

            // Tags + hover actions row
            HStack(alignment: .center, spacing: Theme.s1) {
                FlowTags(spacing: Theme.s1) {
                    if let sourceFilename = root.refineSourceFilename {
                        Button {
                            app.revealRefinedSource(filename: sourceFilename)
                        } label: {
                            HStack(spacing: Theme.s1) {
                                if let nsImg = ImageCache.thumbnail(for: sourceFilename, paths: app.paths) {
                                    Image(nsImage: nsImg)
                                        .resizable()
                                        .scaledToFill()
                                        .frame(width: 18, height: 18)
                                        .clipShape(RoundedRectangle(cornerRadius: 4))
                                } else {
                                    RoundedRectangle(cornerRadius: 4)
                                        .fill(Theme.bg)
                                        .frame(width: 18, height: 18)
                                }
                                Text("Refined from")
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
                        .help("Reveal source image")
                        .accessibilityIdentifier("feed.refinedFromChip")
                        .trackControlFrame("feed.refinedFromChip")
                    }
                    if root.isReferenceEdit {
                        ForEach(Array(root.referenceImageFilenames.enumerated()), id: \.offset) { idx, refFile in
                            Button {
                                app.revealRefinedSource(filename: refFile)
                            } label: {
                                HStack(spacing: Theme.s1) {
                                    if let nsImg = ImageCache.thumbnail(for: refFile, paths: app.paths) {
                                        Image(nsImage: nsImg)
                                            .resizable()
                                            .scaledToFill()
                                            .frame(width: 20, height: 20)
                                            .clipShape(RoundedRectangle(cornerRadius: 4))
                                    } else {
                                        RoundedRectangle(cornerRadius: 4)
                                            .fill(Theme.bg)
                                            .frame(width: 20, height: 20)
                                    }
                                    Text("Ref \(idx + 1)")
                                        .font(Theme.fontXS(.medium))
                                        .foregroundStyle(Theme.muted)
                                }
                                .padding(.leading, 4)
                                .padding(.trailing, 8)
                                .frame(height: Theme.controlSm)
                                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                            }
                            .buttonStyle(.qisPlain)
                            .help("Reference image \(idx + 1)")
                            .accessibilityIdentifier("feed.referenceChip.\(idx)")
                            .trackControlFrame("feed.referenceChip.\(idx)")
                        }
                    }
                    ForEach(uniqueModels) { m in
                        Tag(text: m.label, dotColor: Theme.modelColor(for: m.family))
                    }
                    if let variant = root.params.variant {
                        Tag(text: app.variantDisplayName(variant))
                    }
                    ForEach(root.styles, id: \.modelId) { st in
                        Tag(text: app.styleCatalogue.tagLabel(st), style: .acc, systemImage: "paintpalette")
                            .accessibilityIdentifier("feed.style.\(st.modelId)")
                    }
                    Tag(text: "\(root.width)×\(root.height)", mono: true)
                    if root.steps > 0 {
                        Tag(text: "\(root.steps) steps", mono: true)
                    }
                    if let rw = root.rewrittenPrompt, !rw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        Tag(text: "enhanced", style: .acc)
                    }
                    if let dur = durationSeconds {
                        Tag(text: "\(AppModel.formatDuration(dur)) · measured", mono: true)
                            .help("Measured on this Mac")
                    }
                    Tag(text: "\(totalImagesCount) image\(totalImagesCount == 1 ? "" : "s")", mono: true)
                }

                Spacer(minLength: Theme.s2)

                HStack(spacing: Theme.s1) {
                    if let active = activeMember {
                        Button {
                            app.cancelGeneration(id: active.id)
                        } label: {
                            HStack(spacing: Theme.s1) {
                                Image(systemName: "xmark")
                                    .font(.system(size: Theme.iconSm))
                                Text("Cancel")
                            }
                        }
                        .buttonStyle(QISButtonStyle(kind: .danger, size: .s))
                    }

                    Button {
                        app.reusePrompt(root.prompt)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "text.quote")
                                .font(.system(size: Theme.iconSm))
                            Text("Reuse prompt")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))

                    Button {
                        app.reuseSettings(from: root)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "arrow.uturn.backward")
                                .font(.system(size: Theme.iconSm))
                            Text("Reuse settings")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))

                    Button {
                        app.deleteGroup(group)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "trash")
                                .font(.system(size: Theme.iconSm))
                            Text("Delete")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .danger, size: .s))
                }
                .opacity(hover || activeMember != nil ? 1 : 0)
                .animation(.easeOut(duration: 0.15), value: hover)
            }
            .frame(minHeight: Theme.controlSm)

            // Justified image / pending rows
            let innerWidth = Double(max(200, containerWidth - 2 * Theme.s3))
            let rows = Justify.justifyRows(
                slots,
                options: JustifyOptions(containerWidth: innerWidth, targetHeight: 280, gap: 8)
            )
            if !rows.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                        HStack(spacing: 8) {
                            ForEach(row.items) { slot in
                                let tileW = max(48, floor(slot.aspect * row.height))
                                let tileH = max(48, floor(row.height))
                                slotView(slot, width: tileW, height: tileH)
                            }
                        }
                    }
                }
            }

            // Failed / cancelled messages in plain words
            ForEach(failedMembers) { failed in
                HStack(spacing: Theme.s2) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: Theme.iconSm))
                        .foregroundStyle(Theme.down)
                    Text(failed.error ?? "Generation failed")
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.down)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, Theme.s2)
                .padding(.vertical, Theme.s1)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.downTint))
            }

            ForEach(cancelledMembers) { _ in
                Text("Generation cancelled")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
            }
        }
        .padding(Theme.s3)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.lineSoft, lineWidth: 1)
        )
        .overlay(alignment: .leading) {
            UnevenRoundedRectangle(
                topLeadingRadius: 0,
                bottomLeadingRadius: 0,
                bottomTrailingRadius: 3,
                topTrailingRadius: 3
            )
            .fill(accentColor)
            .frame(width: 3)
            .padding(.vertical, 14)
        }
        .onHover { hover = $0 }
    }

    @ViewBuilder
    private func slotView(_ slot: FeedSlot, width: Double, height: Double) -> some View {
        switch slot {
        case .image(let gen, let img, _):
            ImageTileView(
                app: app,
                item: ProjectGroupImage(storedImage: img, generation: gen, root: root),
                width: width,
                height: height
            )
        case .running(let gen, let imageIndex, let imageCount, _):
            RunningSlotView(
                app: app,
                generation: gen,
                imageIndex: imageIndex,
                imageCount: imageCount,
                width: width,
                height: height
            )
        case .waiting(_, let imageIndex, let imageCount, _):
            WaitingSlotView(
                imageIndex: imageIndex,
                imageCount: imageCount,
                width: width,
                height: height
            )
        }
    }
}

private struct ImageTileView: View {
    @Bindable var app: AppModel
    let item: ProjectGroupImage
    let width: Double
    let height: Double
    @State private var hover = false
    @State private var upscaleFrame: CGRect = .zero

    private var upscaleBadge: String? {
        app.upscaleBadgeText(for: item.generation)
    }

    private var showHover: Bool {
        hover || app.forceHoverTileFilename == item.storedImage.filename
    }

    var body: some View {
        ZStack {
            Group {
                if let nsImg = ImageCache.thumbnail(for: item.storedImage.filename, paths: app.paths) {
                    Image(nsImage: nsImg)
                        .resizable()
                        .scaledToFill()
                } else {
                    Theme.sunken
                }
            }
            .frame(width: width, height: height)
            .clipped()

            // Persistent bottom-left badge for upscaled images
            if let badge = upscaleBadge, !showHover {
                VStack {
                    Spacer()
                    HStack {
                        HStack(spacing: Theme.s1) {
                            ModelDot(color: Theme.modelEsr)
                            Text(verbatim: "\(badge) · \(item.width)×\(item.height)")
                                .font(Theme.mono)
                                .foregroundStyle(Theme.text)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 9)
                        .frame(height: Theme.tagH)
                        .background(Capsule().fill(Theme.bg.opacity(0.82)))
                        .fixedSize()
                        Spacer()
                    }
                    .padding(.leading, Theme.s2)
                    .padding(.bottom, Theme.s2)
                }
                .allowsHitTesting(false)
            }

            // Hover gradient + top-right actions + bottom-left tag
            ZStack {
                LinearGradient(
                    colors: [.black.opacity(0.35), .clear, .clear, .black.opacity(0.55)],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .allowsHitTesting(false)

                VStack {
                    HStack(spacing: 4) {
                        Spacer()
                        OverlayIconButton(
                            symbol: "photo.badge.plus",
                            help: "Use as reference"
                        ) {
                            app.addReferenceImage(filename: item.storedImage.filename)
                        }
                        .accessibilityIdentifier("feed.tileAction.useAsReference")
                        .trackControlFrame("feed.tileAction.useAsReference")

                        if app.canRefine(item) {
                            OverlayIconButton(
                                symbol: "sparkles",
                                help: "Refine (image-to-image)"
                            ) {
                                app.refine(item: item)
                            }
                            .accessibilityIdentifier("feed.tileAction.refine")
                            .trackControlFrame("feed.tileAction.refine")
                        }

                        OverlayIconButton(
                            symbol: "film.fill.badge.plus",
                            help: "Turn to video · opens it in the composer"
                        ) {
                            app.turnToVideo(item: item)
                        }
                        .accessibilityIdentifier("feed.tileAction.turnToVideo")
                        .trackControlFrame("feed.tileAction.turnToVideo")

                        OverlayIconButton(
                            symbol: "arrow.clockwise",
                            help: "Vary (same settings, new seed)"
                        ) {
                            app.vary(from: app.sourceGeneration(for: item), rootPrompt: item.root.prompt)
                        }

                        OverlayIconButton(
                            symbol: "arrow.up.left.and.arrow.down.right",
                            help: "Upscale…"
                        ) {
                            app.openUpscalePopover(for: item, anchor: upscaleFrame == .zero ? nil : upscaleFrame)
                        }
                        .background(
                            GeometryReader { g in
                                Color.clear
                                    .onAppear { upscaleFrame = g.frame(in: .global) }
                                    .onChange(of: g.frame(in: .global)) { _, f in upscaleFrame = f }
                            }
                        )

                        OverlayIconButton(
                            symbol: "arrow.uturn.backward",
                            help: "Reuse settings"
                        ) {
                            app.reuseSettings(from: app.sourceGeneration(for: item))
                        }

                        OverlayIconButton(
                            symbol: "folder",
                            help: "Show in Finder"
                        ) {
                            app.showInFinder(filename: item.storedImage.filename)
                        }

                        OverlayIconButton(
                            symbol: "trash",
                            help: "Delete",
                            danger: true
                        ) {
                            app.confirmDeleteImage(item)
                        }
                    }
                    .padding(.top, Theme.s1 + 2)
                    .padding(.trailing, Theme.s1 + 2)

                    Spacer()

                    HStack {
                        if let badge = upscaleBadge {
                            HStack(spacing: Theme.s1) {
                                ModelDot(color: Theme.modelEsr)
                                Text(verbatim: "\(badge) · \(item.width)×\(item.height)")
                                    .font(Theme.mono)
                                    .foregroundStyle(Theme.text)
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 9)
                            .frame(height: Theme.tagH)
                            .background(Capsule().fill(Theme.bg.opacity(0.82)))
                            .fixedSize()
                        } else {
                            Tag(text: "seed \(item.storedImage.seed)", mono: true)
                        }
                        Spacer()
                    }
                    .padding(.leading, Theme.s2)
                    .padding(.bottom, Theme.s2)
                }
            }
            .opacity(showHover ? 1 : 0)
            .allowsHitTesting(showHover)
            .animation(.easeOut(duration: 0.15), value: showHover)
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .onHover { hover = $0 }
        .pointerCursor()
        .onTapGesture {
            app.openLightTable(filename: item.storedImage.filename)
        }
    }
}

struct RunningSlotView: View {
    @Bindable var app: AppModel
    let generation: Generation
    let imageIndex: Int
    let imageCount: Int
    let width: Double
    let height: Double

    private var progress: QueueProgress? {
        guard let p = app.progress, p.generationID == generation.id else { return nil }
        return p
    }

    private var fraction: Double {
        guard let p = progress else { return 0 }
        if p.isUpscale {
            if p.tiles > 0 {
                return min(1.0, max(0.0, Double(p.tile) / Double(p.tiles)))
            }
            return 0
        }
        guard p.steps > 0 else { return 0 }
        return min(1.0, max(0.0, Double(p.step) / Double(p.steps)))
    }

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.radius)
                .fill(Theme.sunken)

            if generation.kind == "upscale",
               let ctx = generation.contextImage,
               let nsImg = ImageCache.thumbnail(for: ctx, paths: app.paths) {
                Image(nsImage: nsImg)
                    .resizable()
                    .scaledToFill()
                    .frame(width: width, height: height)
                    .opacity(0.45)
                    .clipped()
            } else if let data = progress?.previewJPEGData, let nsImg = NSImage(data: data) {
                let stepVal = progress?.step ?? 0
                let totalVal = progress?.steps ?? 0
                let blur = PreviewBlur.previewBlurPx(step: stepVal, total: totalVal)
                let scale = PreviewBlur.previewScale(blurPx: blur)
                Image(nsImage: nsImg)
                    .resizable()
                    .scaledToFill()
                    .frame(width: width, height: height)
                    .scaleEffect(scale)
                    .blur(radius: blur)
                    .clipped()
            }

            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(Theme.line, lineWidth: 1)

            VStack(alignment: .leading) {
                // Top-left status pill (S height = 28)
                HStack(spacing: Theme.s1) {
                    QISSpinner()
                    statusLabel
                }
                .padding(.horizontal, Theme.s2)
                .frame(height: Theme.controlSm)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.82)))

                Spacer()

                // Bottom progress bar + ETA label
                HStack(spacing: Theme.s2) {
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule()
                                .fill(generation.kind == "upscale" ? Theme.modelEsr : Theme.accent)
                                .frame(width: g.size.width * fraction)
                        }
                    }
                    .frame(height: 4)

                    if let eta = progress?.etaSeconds {
                        Text("\(AppModel.formatDuration(eta)) left")
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.muted)
                            .padding(.horizontal, Theme.s2)
                            .frame(height: Theme.controlSm)
                            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.82)))
                    }
                }
            }
            .padding(Theme.s2)
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
    }

    @ViewBuilder
    private var statusLabel: some View {
        let imgSuffix = imageCount > 1 ? " · image \(progress?.imageNumber ?? imageIndex) / \(imageCount)" : ""
        if generation.kind == "upscale" {
            if let p = progress {
                if p.tiles > 0 {
                    (Text("Upscaling ").fontWeight(.semibold).foregroundColor(Theme.text)
                        + Text("tile \(p.tile) / \(p.tiles)").foregroundColor(Theme.muted))
                        .font(Theme.fontXS())
                } else {
                    Text("Upscaling…")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.muted)
                }
            } else {
                Text("Upscaling…")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.muted)
            }
        } else if let p = progress {
            if p.isEnhancing {
                if p.loadingComponent == .rewriter {
                    (Text("Loading ").fontWeight(.semibold).foregroundColor(Theme.text)
                        + Text("rewriter…").foregroundColor(Theme.muted))
                        .font(Theme.fontXS())
                } else {
                    Text("Enhancing…")
                        .font(Theme.fontXS(.semibold))
                        .foregroundStyle(Theme.text)
                }
            } else if let comp = p.loadingComponent {
                (Text("Loading ").fontWeight(.semibold).foregroundColor(Theme.text)
                    + Text(componentName(comp) + imgSuffix).foregroundColor(Theme.muted))
                    .font(Theme.fontXS())
            } else if p.step > 0 {
                (Text("Generating ").fontWeight(.semibold).foregroundColor(Theme.text)
                    + Text("step \(p.step) / \(p.steps)\(imgSuffix)").foregroundColor(Theme.muted))
                    .font(Theme.fontXS())
            } else if let stage = p.stage {
                (Text("Generating ").fontWeight(.semibold).foregroundColor(Theme.text)
                    + Text("\(stage.rawValue)\(imgSuffix)").foregroundColor(Theme.muted))
                    .font(Theme.fontXS())
            } else {
                Text("Starting\(imgSuffix)")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.muted)
            }
        } else {
            Text("Starting\(imgSuffix)")
                .font(Theme.fontXS())
                .foregroundStyle(Theme.muted)
        }
    }

    private func componentName(_ comp: EngineComponent) -> String {
        switch comp {
        case .textEncoder: return "text encoder"
        case .transformer: return "transformer"
        case .vae: return "VAE"
        case .rewriter: return "rewriter"
        case .audioVAE: return "audio decoder"
        case .upscaler: return "upscaler"
        }
    }
}

/// Shared collapsible "Enhanced prompt" disclosure used in Feed entries and Light Table info panel.
/// Displays Ideogram 4 captions as readable structured fields with a "Show JSON" toggle,
/// and provides "Use this prompt" to copy the enhanced prompt into the composer.
struct EnhancedPromptDisclosureView: View {
    let rewrittenPrompt: String
    @Binding var isExpanded: Bool
    let onUsePrompt: () -> Void
    @State private var showRawJSON = false

    private var ideogramSummary: IdeogramCaptionSummary? {
        IdeogramCaptionHelper.parseSummary(from: rewrittenPrompt)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Theme.faint)
                    Image(systemName: "sparkles")
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(Theme.accent)
                    Text("Enhanced prompt")
                        .font(Theme.fontXS(.medium))
                        .foregroundStyle(Theme.muted)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.qisPlain)
            .accessibilityIdentifier("feed.enhancedDisclosure")

            if isExpanded {
                VStack(alignment: .leading, spacing: Theme.s2) {
                    if let summary = ideogramSummary, !showRawJSON {
                        VStack(alignment: .leading, spacing: Theme.s1) {
                            if let hld = summary.highLevelDescription, !hld.isEmpty {
                                Text(hld)
                                    .font(Theme.fontSM())
                                    .lineSpacing(3)
                                    .foregroundStyle(Theme.text)
                                    .textSelection(.enabled)
                            }
                            if !summary.styleFields.isEmpty {
                                VStack(alignment: .leading, spacing: 2) {
                                    ForEach(Array(summary.styleFields.enumerated()), id: \.offset) { _, pair in
                                        HStack(alignment: .top, spacing: Theme.s1) {
                                            Text("\(pair.label):")
                                                .font(Theme.fontXS(.medium))
                                                .foregroundStyle(Theme.faint)
                                            Text(pair.value)
                                                .font(Theme.fontXS())
                                                .foregroundStyle(Theme.muted)
                                                .textSelection(.enabled)
                                        }
                                    }
                                }
                            }
                            if !summary.background.isEmpty {
                                HStack(alignment: .top, spacing: Theme.s1) {
                                    Text("Background:")
                                        .font(Theme.fontXS(.medium))
                                        .foregroundStyle(Theme.faint)
                                    Text(summary.background)
                                        .font(Theme.fontXS())
                                        .foregroundStyle(Theme.muted)
                                        .textSelection(.enabled)
                                }
                            }
                            if !summary.elements.isEmpty {
                                VStack(alignment: .leading, spacing: 3) {
                                    ForEach(Array(summary.elements.enumerated()), id: \.offset) { _, el in
                                        HStack(alignment: .top, spacing: Theme.s1) {
                                            Text(el.type == "text" ? "Text:" : "Element:")
                                                .font(Theme.fontXS(.medium))
                                                .foregroundStyle(Theme.faint)
                                            if let t = el.text, !t.isEmpty {
                                                Text("\"\(t)\" — \(el.desc)")
                                                    .font(Theme.fontXS())
                                                    .foregroundStyle(Theme.muted)
                                                    .textSelection(.enabled)
                                            } else {
                                                Text(el.desc)
                                                    .font(Theme.fontXS())
                                                    .foregroundStyle(Theme.muted)
                                                    .textSelection(.enabled)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if let summary = ideogramSummary, showRawJSON {
                        Text(summary.prettyJSON)
                            .font(Theme.mono)
                            .foregroundStyle(Theme.muted)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        Text(rewrittenPrompt)
                            .font(Theme.fontSM())
                            .lineSpacing(3)
                            .foregroundStyle(Theme.muted)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    HStack(spacing: Theme.s1) {
                        Button(action: onUsePrompt) {
                            HStack(spacing: Theme.s1) {
                                Image(systemName: "text.quote")
                                    .font(.system(size: Theme.iconSm))
                                Text("Use this prompt")
                            }
                        }
                        .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                        .accessibilityIdentifier("feed.useEnhancedPrompt")

                        if ideogramSummary != nil {
                            Button {
                                showRawJSON.toggle()
                            } label: {
                                Text(showRawJSON ? "Show summary" : "Show JSON")
                            }
                            .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                            .accessibilityIdentifier("feed.toggleIdeogramJSON")
                        }
                    }
                }
                .padding(Theme.s2)
                .frame(maxWidth: 980, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.lineSoft, lineWidth: 1))
            }
        }
    }
}

struct WaitingSlotView: View {
    let imageIndex: Int
    let imageCount: Int
    let width: Double
    let height: Double

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
            Text("Waiting · image \(imageIndex) of \(imageCount)")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
        }
        .frame(width: width, height: height)
    }
}
