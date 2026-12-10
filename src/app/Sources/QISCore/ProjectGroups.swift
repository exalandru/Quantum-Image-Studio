import Foundation

/// One image flattened out of its lineage, carrying both its own generation (for model/size/steps/seed/time)
/// and the lineage root (for prompt and enhanced prompt).
///
/// Ported from QDS `src/dashboard/src/playground/groups.ts` so Prompts, Gallery, and Light Table
/// always agree by construction on which images and pending slots a project has.
public struct ProjectGroupImage: Equatable, Sendable, Identifiable {
    public var id: String { storedImage.filename }
    public var storedImage: StoredImage
    public var generation: Generation
    public var root: Generation

    public var width: Int { storedImage.width ?? generation.width }
    public var height: Int { storedImage.height ?? generation.height }
    public var aspect: Double {
        let w = Double(max(1, width))
        let h = Double(max(1, height))
        return w / h
    }

    public init(storedImage: StoredImage, generation: Generation, root: Generation) {
        self.storedImage = storedImage
        self.generation = generation
        self.root = root
    }
}

/// One clip flattened out of its lineage: the video counterpart of `ProjectGroupImage` (a clip is a `clips` row of a `medium: .video`
/// generation; its id is the MP4 filename, unique like an image filename).
public struct ProjectGroupClip: Equatable, Sendable, Identifiable {
    public var id: String { storedClip.filename }
    public var storedClip: StoredClip
    public var generation: Generation
    public var root: Generation

    public var width: Int { storedClip.width ?? generation.width }
    public var height: Int { storedClip.height ?? generation.height }
    public var aspect: Double {
        Double(max(1, width)) / Double(max(1, height))
    }
    /// Seconds: the stored duration, else frames / fps from the request.
    public var seconds: Double {
        if let d = storedClip.duration, d > 0 { return d }
        let fps = Double(max(1, storedClip.fps ?? generation.params.fps ?? 24))
        return Double(storedClip.frames ?? generation.params.frames ?? 0) / fps
    }

    public init(storedClip: StoredClip, generation: Generation, root: Generation) {
        self.storedClip = storedClip
        self.generation = generation
        self.root = root
    }
}

/// Which medium the Gallery shows: `All · N | Images · N | Clips · N`.
public enum GalleryMediumFilter: String, CaseIterable, Sendable, Hashable {
    case all, images, clips

    public var label: String {
        switch self {
        case .all: return "All"
        case .images: return "Images"
        case .clips: return "Clips"
        }
    }
}

/// A run with no picture yet (queued/running) or a run that ended without one (failed/cancelled).
public struct PendingSlot: Equatable, Sendable, Identifiable {
    public var id: String { "pending:\(generation.id):\(index)" }
    public var generation: Generation
    public var root: Generation
    /// 1-based image index owed by a queued/running generation, or 0 for a failed/cancelled marker.
    public var index: Int
    /// True for the single slot currently being denoised by the engine.
    public var live: Bool
    /// True for the one slot that speaks for this generation's status.
    public var carriesStatus: Bool

    public var aspect: Double {
        let w = Double(max(1, generation.width))
        let h = Double(max(1, generation.height))
        return w / h
    }

    public init(
        generation: Generation,
        root: Generation,
        index: Int,
        live: Bool,
        carriesStatus: Bool
    ) {
        self.generation = generation
        self.root = root
        self.index = index
        self.live = live
        self.carriesStatus = carriesStatus
    }
}

/// One lineage group with its flattened images and pending slots.
public struct ProjectGroup: Equatable, Sendable, Identifiable {
    public var id: String
    public var root: Generation
    public var members: [Generation]
    public var images: [ProjectGroupImage]
    public var requested: Int
    public var pending: [PendingSlot]
    /// The clips of the group's video generations (empty for an image group).
    public var clips: [ProjectGroupClip]

    public init(
        id: String,
        root: Generation,
        members: [Generation],
        images: [ProjectGroupImage],
        requested: Int,
        pending: [PendingSlot],
        clips: [ProjectGroupClip] = []
    ) {
        self.id = id
        self.root = root
        self.members = members
        self.images = images
        self.requested = requested
        self.pending = pending
        self.clips = clips
    }
}

/// One cell in the Gallery wall: either a finished image or a pending placeholder.
public enum GalleryTile: Equatable, Sendable, Identifiable, Justifiable {
    case image(ProjectGroupImage)
    case clip(ProjectGroupClip)
    case pending(PendingSlot)

    public var id: String {
        switch self {
        case .image(let img): return "img:\(img.id)"
        case .clip(let clip): return "clip:\(clip.id)"
        case .pending(let slot): return slot.id
        }
    }

    public var aspect: Double {
        switch self {
        case .image(let img): return img.aspect
        case .clip(let clip): return clip.aspect
        case .pending(let slot): return slot.aspect
        }
    }
}

/// One frame in the Light Table filmstrip and stage.
public enum LightTableFrame: Equatable, Sendable, Identifiable {
    case image(ProjectGroupImage)
    case clip(ProjectGroupClip)
    case pending(PendingSlot)

    public var id: String {
        switch self {
        case .image(let img): return img.id
        case .clip(let clip): return clip.id
        case .pending(let slot): return slot.id
        }
    }

    public var aspect: Double {
        switch self {
        case .image(let img): return img.aspect
        case .clip(let clip): return clip.aspect
        case .pending(let slot): return slot.aspect
        }
    }

    public var isInFlight: Bool {
        switch self {
        case .image, .clip:
            return false
        case .pending(let slot):
            return slot.generation.status == .queued || slot.generation.status == .running
        }
    }
}

/// Pure grouping and flattening helpers ported from QDS `groups.ts` and `GalleryView.tsx` / `LightTableView.tsx`.
public enum ProjectGroups {
    public static func pendingSlots(for entry: Generation, root: Generation) -> [PendingSlot] {
        switch entry.status {
        case .queued, .running:
            let done = entry.medium == .video ? entry.clips.count : entry.images.count
            let owed = max(0, entry.n - done)
            guard owed > 0 else { return [] }
            return (0..<owed).map { offset in
                PendingSlot(
                    generation: entry,
                    root: root,
                    index: done + offset + 1,
                    live: entry.status == .running && offset == 0,
                    carriesStatus: offset == 0
                )
            }
        case .failed, .cancelled:
            if entry.images.isEmpty && entry.clips.isEmpty {
                return [
                    PendingSlot(
                        generation: entry,
                        root: root,
                        index: 0,
                        live: false,
                        carriesStatus: true
                    ),
                ]
            }
            return []
        case .completed:
            return []
        }
    }

    /// Groups generations by `groupID` in order of first appearance (pure port of QDS `groupsOf`).
    public static func groups(from generations: [Generation]) -> [ProjectGroup] {
        var order: [String] = []
        var map: [String: ProjectGroup] = [:]

        for entry in generations {
            if var existing = map[entry.groupID] {
                existing.members.append(entry)
                existing.images.append(
                    contentsOf: entry.images.map {
                        ProjectGroupImage(storedImage: $0, generation: entry, root: existing.root)
                    }
                )
                existing.clips.append(
                    contentsOf: entry.clips.map {
                        ProjectGroupClip(storedClip: $0, generation: entry, root: existing.root)
                    }
                )
                existing.requested += entry.n
                map[entry.groupID] = existing
            } else {
                order.append(entry.groupID)
                let imgs = entry.images.map {
                    ProjectGroupImage(storedImage: $0, generation: entry, root: entry)
                }
                map[entry.groupID] = ProjectGroup(
                    id: entry.groupID,
                    root: entry,
                    members: [entry],
                    images: imgs,
                    requested: entry.n,
                    pending: [],
                    clips: entry.clips.map { ProjectGroupClip(storedClip: $0, generation: entry, root: entry) }
                )
            }
        }

        return order.compactMap { gid in
            guard var group = map[gid] else { return nil }
            group.pending = group.members.flatMap { pendingSlots(for: $0, root: group.root) }
            return group
        }
    }

    /// Convenience adapter from `Store.listGenerationGroups(projectID:)`.
    public static func groups(from storeGroups: [GenerationGroup]) -> [ProjectGroup] {
        groups(from: storeGroups.flatMap(\.generations))
    }

    /// Flattens groups into Gallery tiles.
    /// When `newestFirst` is true (default), newest lineages appear first at the top of the wall,
    /// with active queued/running placeholders preceding finished images within their lineage so
    /// in-flight work is immediately visible at the top.
    public static func galleryTiles(
        from groups: [ProjectGroup],
        newestFirst: Bool = true,
        filter: GalleryMediumFilter = .all
    ) -> [GalleryTile] {
        let ordered = newestFirst ? Array(groups.reversed()) : groups
        return ordered.flatMap { group -> [GalleryTile] in
            let imageTiles: [GalleryTile] = filter == .clips ? [] : (newestFirst ? Array(group.images.reversed()) : group.images)
                .map { GalleryTile.image($0) }
            let clipTiles: [GalleryTile] = filter == .images ? [] : (newestFirst ? Array(group.clips.reversed()) : group.clips)
                .map { GalleryTile.clip($0) }
            // Only active (queued/running) slots appear in the Gallery wall as progress placeholders;
            // failed/cancelled runs without pictures do not clutter the wall.
            let activePending = group.pending
                .filter { $0.generation.status.isActive }
                .filter { slot in
                    switch filter {
                    case .all: return true
                    case .images: return slot.generation.medium == .image
                    case .clips: return slot.generation.medium == .video
                    }
                }
                .map { GalleryTile.pending($0) }
            if newestFirst {
                return activePending + clipTiles + imageTiles
            } else {
                return imageTiles + clipTiles + activePending
            }
        }
    }

    /// The Gallery filter's counts: finished images, finished clips and their sum (`All · N`).
    public static func mediumCounts(from groups: [ProjectGroup]) -> (all: Int, images: Int, clips: Int) {
        let images = groups.reduce(0) { $0 + $1.images.count }
        let clips = groups.reduce(0) { $0 + $1.clips.count }
        return (images + clips, images, clips)
    }

    /// Flattens groups into Light Table frames (one frame per image + one `carriesStatus` frame
    /// per pending/failed/cancelled run, matching QDS `LightTableView.tsx`).
    public static func lightTableFrames(
        from groups: [ProjectGroup],
        newestFirst: Bool = true
    ) -> [LightTableFrame] {
        let ordered = newestFirst ? Array(groups.reversed()) : groups
        return ordered.flatMap { group -> [LightTableFrame] in
            let imageFrames = (newestFirst ? Array(group.images.reversed()) : group.images)
                .map { LightTableFrame.image($0) }
                + (newestFirst ? Array(group.clips.reversed()) : group.clips).map { LightTableFrame.clip($0) }
            let pendingFrames = group.pending
                .filter(\.carriesStatus)
                .map { LightTableFrame.pending($0) }
            if newestFirst {
                return pendingFrames + imageFrames
            } else {
                return imageFrames + pendingFrames
            }
        }
    }

    /// Resolves which frame index should be shown on the Light Table stage when `heldID` is absent
    /// or no longer present:
    /// 1. If `heldID` matches an existing frame, keep it.
    /// 2. Otherwise if there is an in-flight (queued/running) frame, prefer it so a running
    ///    generation is visible immediately.
    /// 3. Otherwise prefer the first actual image frame (never pinning the stage to an old failure
    ///    when finished images exist).
    /// 4. Otherwise fall back to the first frame (e.g., a project with only a failed run).
    public static func resolveLightTableIndex(
        frames: [LightTableFrame],
        heldID: String?
    ) -> Int? {
        guard !frames.isEmpty else { return nil }
        if let heldID, let idx = frames.firstIndex(where: { $0.id == heldID }) {
            return idx
        }
        if let inFlightIdx = frames.firstIndex(where: \.isInFlight) {
            return inFlightIdx
        }
        if let firstImageIdx = frames.firstIndex(where: {
            switch $0 {
            case .image, .clip: return true
            case .pending: return false
            }
        }) {
            return firstImageIdx
        }
        return 0
    }
}
