import QISCore
import SwiftUI

struct GalleryWorkspaceView: View {
    @Bindable var app: AppModel

    private let gap: Double = 8

    var body: some View {
        GeometryReader { geo in
            let tiles = app.galleryTiles
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.s2) {
                    filterBar
                    if tiles.isEmpty {
                        emptyState
                    } else {
                        let contentW = Double(max(240, geo.size.width - 2 * Theme.s4))
                        let targetH = max(180, min(300, contentW / 5.0))
                        let rows = Justify.justifyRows(
                            tiles,
                            options: JustifyOptions(
                                containerWidth: contentW,
                                targetHeight: targetH,
                                gap: gap
                            )
                        )
                        LazyVStack(alignment: .leading, spacing: gap) {
                            ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                                HStack(spacing: gap) {
                                    ForEach(row.items) { tile in
                                        let tileW = max(48, floor(tile.aspect * row.height))
                                        let tileH = max(48, floor(row.height))
                                        tileView(tile, width: tileW, height: tileH)
                                    }
                                }
                            }
                        }
                    }
                }
                .padding(.top, Theme.s4)
                .padding(.horizontal, Theme.s4)
                .padding(.bottom, 190)
            }
        }
        .background(Theme.bg)
    }

    /// `All · N | Images · N | Clips · N` (the counts are finished pictures), and the order.
    private var filterBar: some View {
        let counts = app.galleryCounts
        return HStack(spacing: Theme.s2) {
            SegmentedPill(
                options: GalleryMediumFilter.allCases,
                label: { filter in
                    switch filter {
                    case .all: return "All · \(counts.all)"
                    case .images: return "Images · \(counts.images)"
                    case .clips: return "Clips · \(counts.clips)"
                    }
                },
                selection: $app.galleryFilter
            )
            .accessibilityIdentifier("gallery.filter")
            .trackControlFrame("gallery.filter")
            Text("Newest first")
                .font(Theme.fontXS())
                .foregroundStyle(Theme.faint)
        }
    }

    @ViewBuilder
    private func tileView(_ tile: GalleryTile, width: Double, height: Double) -> some View {
        switch tile {
        case .image(let item):
            GalleryImageTile(app: app, item: item, width: width, height: height)
        case .clip(let item):
            ClipTileView(app: app, item: item, width: width, height: height)
        case .pending(let slot) where slot.generation.medium == .video:
            if slot.live {
                RunningClipTile(app: app, generation: slot.generation, clipIndex: slot.index, width: width, height: height)
            } else {
                WaitingClipTile(generation: slot.generation, clipIndex: slot.index, width: width, height: height)
            }
        case .pending(let slot):
            if slot.live {
                RunningSlotView(
                    app: app,
                    generation: slot.generation,
                    imageIndex: slot.index,
                    imageCount: slot.generation.n,
                    width: width,
                    height: height
                )
            } else {
                WaitingSlotView(
                    imageIndex: slot.index,
                    imageCount: slot.generation.n,
                    width: width,
                    height: height
                )
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: Theme.s2) {
            Image(systemName: "photo.on.rectangle")
                .font(.system(size: 32))
                .foregroundStyle(Theme.faint)
            Text(app.galleryFilter == .all ? "Nothing generated in this project yet" : "No \(app.galleryFilter == .clips ? "clips" : "images") in this project yet")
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

private struct GalleryImageTile: View {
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

            // Persistent bottom-left tag for upscaled images ("×4 · Photo · 4096×4096")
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
                    .padding(.bottom, Theme.s2 - 1)
                }
                .allowsHitTesting(false)
            }

            // Hover gradient + top-right S actions + bottom-left seed / upscale tag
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
                        .accessibilityIdentifier("gallery.tileAction.useAsReference")
                        .trackControlFrame("gallery.tileAction.useAsReference")

                        if app.canRefine(item) {
                            OverlayIconButton(
                                symbol: "sparkles",
                                help: "Refine (image-to-image)"
                            ) {
                                app.refine(item: item)
                            }
                            .accessibilityIdentifier("gallery.tileAction.refine")
                            .trackControlFrame("gallery.tileAction.refine")
                        }

                        OverlayIconButton(
                            symbol: "film.fill.badge.plus",
                            help: "Turn to video · opens it in the composer"
                        ) {
                            app.turnToVideo(item: item)
                        }
                        .accessibilityIdentifier("gallery.tileAction.turnToVideo")
                        .trackControlFrame("gallery.tileAction.turnToVideo")

                        OverlayIconButton(
                            symbol: "arrow.clockwise",
                            help: "Vary (same settings, new seed)"
                        ) {
                            app.vary(from: app.sourceGeneration(for: item), rootPrompt: item.root.prompt)
                        }
                        .accessibilityIdentifier("gallery.tileAction.vary")
                        .trackControlFrame("gallery.tileAction.vary")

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
                        .accessibilityIdentifier("gallery.tileAction.upscale")
                        .trackControlFrame("gallery.tileAction.upscale")

                        OverlayIconButton(
                            symbol: "arrow.uturn.backward",
                            help: "Reuse settings"
                        ) {
                            app.reuseSettings(from: app.sourceGeneration(for: item))
                        }
                        .accessibilityIdentifier("gallery.tileAction.reuse")
                        .trackControlFrame("gallery.tileAction.reuse")

                        OverlayIconButton(
                            symbol: "folder",
                            help: "Show in Finder"
                        ) {
                            app.showInFinder(filename: item.storedImage.filename)
                        }
                        .accessibilityIdentifier("gallery.tileAction.finder")
                        .trackControlFrame("gallery.tileAction.finder")

                        OverlayIconButton(
                            symbol: "trash",
                            help: "Delete",
                            danger: true
                        ) {
                            app.confirmDeleteImage(item)
                        }
                        .accessibilityIdentifier("gallery.tileAction.delete")
                        .trackControlFrame("gallery.tileAction.delete")
                    }
                    .padding(.top, Theme.s1 + 2)
                    .padding(.trailing, Theme.s1 + 2)

                    Spacer()

                    HStack(spacing: Theme.s1) {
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
                            Text(verbatim: "seed \(item.storedImage.seed)")
                                .font(Theme.mono)
                                .foregroundStyle(Theme.muted)
                                .lineLimit(1)
                                .padding(.horizontal, 9)
                                .frame(height: Theme.tagH)
                                .background(Capsule().fill(Theme.bg.opacity(0.75)))
                                .fixedSize()
                        }
                        Spacer()
                    }
                    .padding(.leading, Theme.s2)
                    .padding(.bottom, Theme.s2 - 1)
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
