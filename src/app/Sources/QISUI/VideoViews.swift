import AppKit
import QISCore
import SwiftUI

// Clip views: the feed entry, the tiles (hover scrub), the live and waiting tiles, and the Light Table's player stage,
// transport and info panel. Ported from QFM `FeedViews` / `ViewerViews` (read only there), styled with QIS's tokens.

// MARK: - Feed entry

struct ClipEntryCard: View {
    @Bindable var app: AppModel
    let group: GenerationGroup
    let containerWidth: CGFloat

    @State private var expanded = false
    @State private var enhancedExpanded = false
    @State private var hover = false

    private let tileHeight: CGFloat = 200

    private var root: Generation { group.generations.first! }
    private var model: ModelEntry { Catalogue.resolveForHistory(modelID: root.modelID) }
    private var accentColor: Color { Theme.modelColor(for: model.family) }
    private var activeMember: Generation? { group.generations.first(where: { $0.status.isActive }) }
    private var failedMembers: [Generation] { group.generations.filter { $0.status == .failed } }
    private var cancelledMembers: [Generation] { group.generations.filter { $0.status == .cancelled && $0.clips.isEmpty } }

    private var clipCount: Int {
        let done = group.generations.reduce(0) { $0 + $1.clips.count }
        let requested = group.generations.reduce(0) { $0 + max($1.n, $1.clips.count) }
        return done > 0 ? done : requested
    }

    private var frames: Int { root.params.frames ?? 0 }
    private var fps: Int { root.params.fps ?? 24 }

    /// Average generate time of a finished request (measured on this Mac).
    private var measuredSeconds: Double? {
        guard let start = root.startedAt, let end = root.finishedAt, end >= start, root.clips.count > 0 else { return nil }
        return (end - start) / Double(root.clips.count)
    }

    private var inputs: [(label: String, file: String)] {
        var out: [(String, String)] = []
        if let f = root.params.firstFrame ?? root.contextImage { out.append(("First frame", f)) }
        if let l = root.params.lastFrame { out.append(("Last frame", l)) }
        return out
    }

    private var firstFrameIsProjectImage: Bool {
        guard let f = inputs.first?.file else { return false }
        return app.projectGroups.contains { $0.images.contains { $0.storedImage.filename == f } }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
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

            // The Enhanced prompt disclosure and the Enhance-failed note, as on image cards.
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
            }

            HStack(alignment: .center, spacing: Theme.s1) {
                FlowTags(spacing: Theme.s1) {
                    Tag(text: model.label, dotColor: accentColor)
                    Tag(text: "\(root.width)×\(root.height)", mono: true)
                    Tag(text: VideoFmt.length(frames: frames, fps: fps), mono: true)
                    Tag(text: "\(fps) fps", mono: true)
                    if root.params.audio == true {
                        Tag(text: "sound", style: .acc, systemImage: "speaker.wave.2.fill")
                    } else {
                        Tag(text: "no sound")
                    }
                    Tag(text: "\(root.params.effectiveVideoDecoder.label) decoder", mono: true)
                    Tag(text: "\(clipCount) clip\(clipCount == 1 ? "" : "s")", mono: true)
                    if let t = measuredSeconds {
                        Tag(text: "\(AppModel.formatDuration(t)) · measured", mono: true)
                            .help("Measured on this Mac")
                    }
                }

                Spacer(minLength: Theme.s2)

                HStack(spacing: Theme.s1) {
                    if let active = activeMember {
                        Button {
                            app.cancelGeneration(id: active.id)
                        } label: {
                            HStack(spacing: Theme.s1) {
                                Image(systemName: "xmark").font(.system(size: Theme.iconSm))
                                Text("Cancel")
                            }
                        }
                        .buttonStyle(QISButtonStyle(kind: .danger, size: .s))
                        .accessibilityIdentifier("feed.clip.cancel")
                    }
                    Button {
                        app.reuseClipPrompt(root.prompt)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "text.quote").font(.system(size: Theme.iconSm))
                            Text("Reuse prompt")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                    .accessibilityIdentifier("feed.clip.reusePrompt")

                    Button {
                        app.reuseSettings(from: root)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "arrow.uturn.backward").font(.system(size: Theme.iconSm))
                            Text("Reuse settings")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                    .accessibilityIdentifier("feed.clip.reuseSettings")

                    Button {
                        app.deleteGroup(group)
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "trash").font(.system(size: Theme.iconSm))
                            Text("Delete")
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .danger, size: .s))
                    .accessibilityIdentifier("feed.clip.delete")
                }
                .opacity(hover || activeMember != nil ? 1 : 0)
                .animation(.easeOut(duration: 0.15), value: hover)
            }
            .frame(minHeight: Theme.controlSm)

            // Done clips, then the one being made, then the ones waiting.
            let aspect = Double(max(1, root.width)) / Double(max(1, root.height))
            let tileW = floor(tileHeight * aspect)
            FlowTags(spacing: 8) {
                ForEach(group.generations) { gen in
                    ForEach(gen.clips, id: \.filename) { clip in
                        ClipTileView(
                            app: app,
                            item: ProjectGroupClip(storedClip: clip, generation: gen, root: root),
                            width: tileW, height: tileHeight
                        )
                    }
                    if gen.status.isActive {
                        let owed = max(0, gen.n - gen.clips.count)
                        ForEach(0..<owed, id: \.self) { offset in
                            let index = gen.clips.count + offset + 1
                            if gen.status == .running && offset == 0 {
                                RunningClipTile(app: app, generation: gen, clipIndex: index, width: tileW, height: tileHeight)
                            } else {
                                WaitingClipTile(generation: gen, clipIndex: index, width: tileW, height: tileHeight)
                            }
                        }
                    }
                }
            }

            if !inputs.isEmpty {
                HStack(spacing: Theme.s1) {
                    HeaderLabel(text: inputs.map(\.label).joined(separator: " · ")).padding(.trailing, 4)
                    ForEach(inputs, id: \.file) { input in
                        FillImage(image: PosterCache.shared.image(at: app.inputURL(input.file), maxEdge: 160))
                            .frame(width: 40, height: 22)
                            .clipShape(RoundedRectangle(cornerRadius: 4))
                    }
                    if firstFrameIsProjectImage {
                        Text("from an image of this project")
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.faint)
                            .padding(.leading, 4)
                    }
                }
                .padding(.top, Theme.s1)
                .accessibilityIdentifier("feed.clip.inputs")
            }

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
            // A finished generation with nothing left to show: say why instead of an empty row.
            ForEach(group.generations.filter { EmptyGenerationNote.text(for: $0) != nil }) { _ in
                Text(EmptyGenerationNote.text)
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("feed.emptyGenerationNote")
            }
        }
        .padding(Theme.s3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(activeMember != nil ? Theme.accentLine : Theme.lineSoft, lineWidth: 1)
        )
        .overlay(alignment: .leading) {
            UnevenRoundedRectangle(topLeadingRadius: 0, bottomLeadingRadius: 0, bottomTrailingRadius: 3, topTrailingRadius: 3)
                .fill(accentColor)
                .frame(width: 3)
                .padding(.vertical, 14)
        }
        .onHover { hover = $0 || (app.forceHoverClipID.map { id in group.generations.contains { $0.clips.contains { $0.filename == id } } } ?? false) }
        .accessibilityIdentifier("feed.clipEntry")
    }
}

// MARK: - Tiles

/// A finished clip: poster, hover scrub (the pointer's x is the playhead), duration and sound tag, hover actions.
struct ClipTileView: View {
    @Bindable var app: AppModel
    let item: ProjectGroupClip
    let width: Double
    let height: Double
    @State private var hover = false
    @State private var upscaleProbe = FrameProbe()

    private var showHover: Bool { hover || app.forceHoverClipID == item.id }

    var body: some View {
        if let reason = item.storedClip.hold {
            // ADR 0008: a clip with a flagged (or unchecked) sampled frame: blurred poster, "Show anyway"; no scrubbing, no actions.
            ZStack {
                HeldBackdrop(image: ImageCache.heldPoster(named: item.storedClip.posterFilename, paths: app.paths), blur: 6)
                    .frame(width: width, height: height)
                HeldOverlay(
                    style: .tile, reason: reason,
                    onShow: { app.revealHeld(clip: item) },
                    onInstall: { app.installContentFilter() },
                    onRetry: { app.retryContentFilterCheck() })
            }
            .frame(width: width, height: height)
            .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .onTapGesture { app.openLightTable(filename: item.id) }
            .pointerCursor()
            .accessibilityIdentifier("clip.tile.held")
        } else {
            liveBody
        }
    }

    private var liveBody: some View {
        let scrubbing = app.scrub.activeClipID == item.id
        return ZStack {
            Theme.sunken
            if scrubbing, let f = app.scrub.frame {
                Image(decorative: f, scale: 1).resizable().scaledToFill().frame(width: width, height: height).clipped()
            } else {
                FillImage(image: PosterCache.shared.image(at: app.posterURL(item), maxEdge: 800))
            }
        }
        .overlay { if showHover { chrome } }
        .overlay(alignment: .bottomTrailing) {
            PictureTag(
                text: VideoFmt.clipDuration(item.seconds),
                symbol: item.storedClip.hasAudio ? "speaker.wave.2.fill" : nil
            )
            .padding(8)
            .accessibilityIdentifier("clip.durationTag")
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .onTapGesture { app.openLightTable(filename: item.id) }
        .onContinuousHover { phase in
            switch phase {
            case .active(let p):
                hover = true
                app.scrub.begin(clipID: item.id, url: app.clipURL(item), duration: max(0.1, item.seconds))
                app.scrub.move(clipID: item.id, fraction: Double(p.x / max(1, width)))
            case .ended:
                hover = false
                app.scrub.end(clipID: item.id)
            }
        }
        .pointerCursor()
        .help("Open in the Light Table")
        .accessibilityIdentifier("clip.tile")
    }

    private var chrome: some View {
        ZStack {
            LinearGradient(
                stops: [
                    .init(color: .black.opacity(0.35), location: 0), .init(color: .clear, location: 0.3),
                    .init(color: .clear, location: 0.65), .init(color: .black.opacity(0.55), location: 1),
                ],
                startPoint: .top, endPoint: .bottom
            )
            .allowsHitTesting(false)
            VStack {
                HStack(spacing: 4) {
                    Spacer()
                    OverlayIconButton(symbol: "arrow.right.to.line", help: "Use last frame as first frame of a new clip") {
                        app.useLastFrameAsFirst(item)
                    }
                    .accessibilityIdentifier("clip.tileAction.lastToFirst")
                    OverlayIconButton(symbol: "photo.badge.plus", help: "Use a frame as reference") {
                        let at = app.scrub.activeClipID == item.id ? app.scrub.progress * item.seconds : nil
                        app.useClipFrameAsReference(item, at: at)
                    }
                    .accessibilityIdentifier("clip.tileAction.frameAsReference")
                    OverlayIconButton(symbol: "arrow.up.left.and.arrow.down.right", help: "Upscale in Quantum Upscaler") {
                        app.upscaleInQuantumUpscaler(
                            clip: item, controlID: "clip.tileAction.upscale", anchor: upscaleProbe.windowFrame)
                    }
                    .probeFrame(upscaleProbe, registryID: "clip.tileAction.upscale")
                    .accessibilityIdentifier("clip.tileAction.upscale")
                    OverlayIconButton(symbol: "arrow.uturn.backward", help: "Reuse settings") {
                        app.reuseSettings(from: item.generation)
                    }
                    .accessibilityIdentifier("clip.tileAction.reuse")
                    OverlayIconButton(symbol: "folder", help: "Show in Finder") {
                        app.showInFinder(clip: item)
                    }
                    .accessibilityIdentifier("clip.tileAction.finder")
                    OverlayIconButton(symbol: "trash", help: "Delete", danger: true) {
                        app.confirmDeleteClip(item)
                    }
                    .accessibilityIdentifier("clip.tileAction.delete")
                }
                .padding(Theme.s1 + 2)
                Spacer()
            }
            OverlayIconButton(symbol: "play.fill", help: "Play", size: .l) {
                app.openLightTable(filename: item.id)
            }
            VStack {
                Spacer()
                HStack {
                    Tag(text: "seed \(item.storedClip.seed)", mono: true)
                    Spacer()
                }
                .padding(.leading, Theme.s2)
                .padding(.bottom, Theme.s2 - 1)
            }
            .allowsHitTesting(false)
            VStack {
                Spacer()
                ZStack(alignment: .leading) {
                    Rectangle().fill(Color.white.opacity(0.2))
                    Rectangle().fill(Theme.accent)
                        .frame(width: width * CGFloat(app.scrub.activeClipID == item.id ? app.scrub.progress : 0))
                }
                .frame(height: 3)
            }
            .allowsHitTesting(false)
        }
    }
}

/// The clip being made: the live preview (or the first frame) blurred, the stage line, a progress bar and the estimate.
struct RunningClipTile: View {
    @Bindable var app: AppModel
    let generation: Generation
    let clipIndex: Int
    let width: Double
    let height: Double

    private var progress: QueueProgress? {
        guard let p = app.progress, p.generationID == generation.id, p.isVideo else { return nil }
        return p
    }

    var body: some View {
        let p = progress
        let frac = p.map(VideoFmt.overallFraction) ?? 0
        ZStack {
            Theme.sunken
            if let data = p?.previewJPEGData, let img = NSImage(data: data) {
                FillImage(image: img, blur: CGFloat(3 + 9 * (1 - frac))).scaleEffect(1.12)
            } else if let first = generation.params.firstFrame ?? generation.contextImage {
                FillImage(image: PosterCache.shared.image(at: app.inputURL(first), maxEdge: 320), blur: 11).scaleEffect(1.12)
            } else {
                LinearGradient(colors: [Theme.fieldset, Theme.sunken], startPoint: .topLeading, endPoint: .bottomTrailing)
            }
        }
        .overlay(alignment: .topLeading) {
            HStack(spacing: 8) {
                QISSpinner()
                Text(verbatim: stageText(p))
                    .font(Theme.fontXS(.semibold))
                    .foregroundStyle(Theme.text)
                    .lineLimit(1)
            }
            .padding(.horizontal, Theme.s2)
            .frame(height: Theme.controlSm)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.82)))
            .padding(12)
        }
        .overlay(alignment: .bottom) {
            HStack(spacing: Theme.s2) {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.white.opacity(0.12))
                        Capsule().fill(Theme.accent).frame(width: geo.size.width * CGFloat(frac))
                    }
                }
                .frame(height: 4)
                if let e = p?.etaSeconds {
                    Text(verbatim: VideoFmt.left(e) + " · est.")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.muted)
                        .lineLimit(1)
                        .padding(.horizontal, Theme.s2)
                        .frame(height: Theme.controlSm)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.82)))
                }
            }
            .padding(12)
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        .accessibilityIdentifier("clip.runningTile")
    }

    private func stageText(_ p: QueueProgress?) -> String {
        let suffix = generation.n > 1 ? " · clip \(p?.imageNumber ?? clipIndex) / \(generation.n)" : ""
        guard let p else { return "Starting" + suffix }
        return (VideoFmt.stageLine(p) ?? "Starting") + suffix
    }
}

struct WaitingClipTile: View {
    let generation: Generation
    let clipIndex: Int
    let width: Double
    let height: Double

    var body: some View {
        let seed = generation.seeds.indices.contains(clipIndex - 1) ? "seed \(generation.seeds[clipIndex - 1])" : "clip \(clipIndex) of \(generation.n)"
        ZStack {
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
            Text(verbatim: "Waiting · \(seed)")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
        }
        .frame(width: width, height: height)
        .accessibilityIdentifier("clip.waitingTile")
    }
}

// MARK: - Light Table: stage, transport, info panel

/// The clip stage: poster under the player layer (so a paused frame and an off-screen render show the exact frame), a play button.
struct ClipStageContent: View {
    @Bindable var app: AppModel
    let item: ProjectGroupClip

    var body: some View {
        if let reason = item.storedClip.hold {
            ZStack {
                HeldBackdrop(image: ImageCache.heldPoster(named: item.storedClip.posterFilename, paths: app.paths), blur: 14)
                HeldOverlay(
                    style: .stage, reason: reason,
                    onShow: { app.revealHeld(clip: item) },
                    onInstall: { app.installContentFilter() },
                    onRetry: { app.retryContentFilterCheck() })
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .accessibilityIdentifier("lt.stage.held")
            .task(id: item.id) { app.player.unload() }
        } else {
            liveBody
        }
    }

    private var liveBody: some View {
        let p = app.player
        return ZStack {
            if let still = p.still, p.clipID == item.id {
                Image(decorative: still, scale: 1).resizable().scaledToFit()
            } else {
                Image(nsImage: PosterCache.shared.image(at: app.posterURL(item), maxEdge: 1400) ?? NSImage())
                    .resizable().scaledToFit()
            }
            if p.clipID == item.id { PlayerLayerView(player: p.player) }
            if !p.isPlaying {
                OverlayIconButton(symbol: "play.fill", help: "Play (space)", size: .l) { app.player.toggle() }
                    .accessibilityIdentifier("lt.clip.play")
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .task(id: item.id) { app.loadPlayer(for: item) }
    }
}

/// Play, frame step, scrubber with frame ticks, time, loop, mute.
struct ClipTransportRow: View {
    @Bindable var app: AppModel
    let item: ProjectGroupClip

    var body: some View {
        let p = app.player
        let total = item.seconds
        HStack(spacing: Theme.s1 + 2) {
            Button { p.toggle() } label: {
                Image(systemName: p.isPlaying ? "pause.fill" : "play.fill").font(.system(size: Theme.iconSm))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .help("Play / pause (space)")
            .accessibilityIdentifier("lt.clip.playPause")

            Button { p.step(by: -1) } label: {
                Image(systemName: "backward.frame.fill").font(.system(size: Theme.iconSm))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .help("Previous frame")
            .accessibilityIdentifier("lt.clip.framePrev")

            Button { p.step(by: 1) } label: {
                Image(systemName: "forward.frame.fill").font(.system(size: Theme.iconSm))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .help("Next frame")
            .accessibilityIdentifier("lt.clip.frameNext")

            Scrubber(
                time: Binding(get: { p.currentTime }, set: { p.seek(to: $0) }),
                duration: total,
                fps: Double(item.storedClip.fps ?? item.generation.params.fps ?? 24)
            )

            (Text(verbatim: VideoFmt.timecode(p.currentTime)).foregroundColor(Theme.text) + Text(verbatim: " / \(VideoFmt.timecode(total))"))
                .font(Theme.mono)
                .foregroundStyle(Theme.muted)
                .lineLimit(1)
                .fixedSize()
                .padding(.horizontal, 4)
                .accessibilityIdentifier("lt.clip.time")

            Button { p.loop.toggle() } label: {
                Image(systemName: "repeat").font(.system(size: Theme.iconSm))
            }
            .buttonStyle(QISButtonStyle(kind: p.loop ? .on : .normal, size: .l, iconOnly: true))
            .help("Loop")
            .accessibilityIdentifier("lt.clip.loop")

            let sound = item.storedClip.hasAudio && !p.muted
            Button { p.muted.toggle() } label: {
                Image(systemName: sound ? "speaker.wave.2.fill" : "speaker.slash.fill").font(.system(size: Theme.iconSm))
            }
            .buttonStyle(QISButtonStyle(kind: sound ? .on : .normal, size: .l, iconOnly: true))
            .disabled(!item.storedClip.hasAudio)
            .opacity(item.storedClip.hasAudio ? 1 : 0.45)
            .help(item.storedClip.hasAudio ? "Mute" : "This clip has no sound")
            .accessibilityIdentifier("lt.clip.mute")
        }
        .frame(height: Theme.controlH)
    }
}

/// Top-right label of the clip stage.
struct ClipSoundLabel: View {
    let hasAudio: Bool
    var body: some View {
        HStack(spacing: 8) {
            if hasAudio { Image(systemName: "speaker.wave.2.fill").font(.system(size: Theme.iconSm)) }
            Text(hasAudio ? "with sound" : "No sound track").font(Theme.fontXS())
        }
        .foregroundStyle(Theme.muted)
        .padding(.horizontal, Theme.s2)
        .frame(height: Theme.controlSm)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.bg.opacity(0.75)))
        .accessibilityIdentifier("lt.clip.soundLabel")
    }
}

/// The Light Table's info panel for a clip: prompt, inputs, settings, actions.
struct ClipInfoPanel: View {
    @Bindable var app: AppModel
    let item: ProjectGroupClip
    @State private var promptExpanded = false
    @State private var upscaleProbe = FrameProbe()

    private var generation: Generation { item.generation }
    private var fps: Int { item.storedClip.fps ?? generation.params.fps ?? 24 }
    private var frames: Int { item.storedClip.frames ?? generation.params.frames ?? 0 }
    private var model: ModelEntry { Catalogue.resolveForHistory(modelID: generation.modelID) }

    private var inputs: [(label: String, file: String)] {
        var out: [(String, String)] = []
        if let f = generation.params.firstFrame ?? generation.contextImage { out.append(("First frame", f)) }
        if let l = generation.params.lastFrame { out.append(("Last frame", l)) }
        return out
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.s4 - 8) {
                section("Prompt") {
                    Text(item.root.prompt)
                        .font(Theme.fontSM())
                        .lineSpacing(3)
                        .foregroundStyle(Theme.text)
                        .lineLimit(promptExpanded ? nil : 7)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                        .pointerCursor()
                        .onTapGesture { promptExpanded.toggle() }
                        .help(promptExpanded ? "Click to collapse" : "Click to show full prompt")
                }
                section("Inputs") {
                    if inputs.isEmpty {
                        Text("None · text to video").font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    } else {
                        FlowTags(spacing: 8) {
                            ForEach(inputs, id: \.file) { input in
                                VStack(alignment: .leading, spacing: 4) {
                                    FillImage(image: PosterCache.shared.image(at: app.inputURL(input.file), maxEdge: 240))
                                        .frame(width: 84, height: 48)
                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                    Text(input.label).font(Theme.fontXS()).foregroundStyle(Theme.faint)
                                }
                            }
                        }
                    }
                }
                section("Settings") {
                    VStack(alignment: .leading, spacing: Theme.s1 + 2) {
                        kv("Model") {
                            HStack(spacing: Theme.s1) {
                                ModelDot(color: Theme.modelColor(for: model.family))
                                Text(model.label).font(Theme.fontSM()).foregroundStyle(Theme.text).lineLimit(1).fixedSize()
                            }
                        }
                        mono("Size", "\(item.width)×\(item.height)")
                        mono("Length", "\(VideoFmt.length(frames: frames, fps: fps)) · \(frames) fr · \(fps) fps")
                        mono("Sound", item.storedClip.hasAudio ? "on · AAC 48 kHz" : "none")
                        mono("Seed", "\(item.storedClip.seed)")
                        if let start = generation.startedAt, let end = generation.finishedAt, end >= start {
                            mono("Time", AppModel.formatDuration((end - start) / Double(max(1, generation.clips.count))) + " (measured)")
                        }
                        mono("Created", AppModel.formatTimestamp(generation.createdAt))
                    }
                }
                section("Actions") {
                    VStack(spacing: Theme.s1) {
                        action("lt.clip.action.reuseSettings", "arrow.uturn.backward", "Reuse settings") { app.reuseSettings(from: generation) }
                        action("lt.clip.action.reusePrompt", "text.quote", "Reuse prompt") { app.reuseClipPrompt(item.root.prompt) }
                        action("lt.clip.action.lastToFirst", "arrow.right.to.line", "Last frame → first frame", disabled: item.storedClip.hold != nil) { app.useLastFrameAsFirst(item) }
                        action("lt.clip.action.frameAsReference", "photo.badge.plus", "Frame as reference", disabled: item.storedClip.hold != nil) {
                            app.useClipFrameAsReference(item, at: app.player.clipID == item.id ? app.player.currentTime : nil)
                        }
                        action(
                            "lt.clip.action.upscale", "arrow.up.left.and.arrow.down.right", "Upscale in Quantum Upscaler",
                            kind: app.upscalerOffer?.controlID == "lt.clip.action.upscale" ? .on : .normal,
                            disabled: item.storedClip.hold != nil
                        ) {
                            app.upscaleInQuantumUpscaler(
                                clip: item, controlID: "lt.clip.action.upscale", anchor: upscaleProbe.windowFrame)
                        }
                        .probeFrame(upscaleProbe, registryID: "lt.clip.action.upscale")
                        action("lt.clip.action.finder", "folder", "Show in Finder", disabled: item.storedClip.hold != nil) { app.showInFinder(clip: item) }
                        action("lt.clip.action.delete", "trash", "Delete", kind: .danger) { app.confirmDeleteClip(item) }
                    }
                    if let reason = item.storedClip.hold {
                        Text(reason.panelNote.replacingOccurrences(of: "image", with: "clip"))
                            .font(Theme.fontXS()).foregroundStyle(Theme.muted).lineSpacing(2)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("lt.info.heldNote")
                    }
                }
            }
            .padding(Theme.s3)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }

    private func section<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: title)
            content()
        }
        .padding(.bottom, 8)
    }

    private func kv<C: View>(_ label: String, @ViewBuilder _ value: () -> C) -> some View {
        HStack(alignment: .center, spacing: Theme.s2) {
            Text(label).font(Theme.fontSM()).foregroundStyle(Theme.faint).frame(width: 64, alignment: .leading)
            value()
            Spacer(minLength: 0)
        }
    }

    private func mono(_ label: String, _ value: String) -> some View {
        kv(label) {
            Text(verbatim: value).font(Theme.mono).foregroundStyle(Theme.muted).textSelection(.enabled).lineLimit(1)
        }
    }

    private func action(
        _ id: String, _ symbol: String, _ title: String, kind: QISButtonStyle.Kind = .normal, disabled: Bool = false,
        perform: @escaping () -> Void
    ) -> some View {
        Button(action: perform) {
            HStack(spacing: Theme.s2) {
                Image(systemName: symbol).font(.system(size: Theme.icon, weight: .regular))
                Text(title)
            }
        }
        .buttonStyle(QISButtonStyle(kind: kind, size: .l, fill: true, leading: true))
        .disabled(disabled)
        .opacity(disabled ? 0.4 : 1)
        .accessibilityIdentifier(id)
        .trackControlFrame(id)
    }
}
