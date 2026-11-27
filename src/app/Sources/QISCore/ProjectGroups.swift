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

    public init(
        id: String,
        root: Generation,
        members: [Generation],
        images: [ProjectGroupImage],
        requested: Int,
        pending: [PendingSlot]
    ) {
        self.id = id
        self.root = root
        self.members = members
        self.images = images
        self.requested = requested
        self.pending = pending
    }
}

/// One cell in the Gallery wall: either a finished image or a pending placeholder.
public enum GalleryTile: Equatable, Sendable, Identifiable, Justifiable {
    case image(ProjectGroupImage)
    case pending(PendingSlot)

    public var id: String {
        switch self {
        case .image(let img): return "img:\(img.id)"
        case .pending(let slot): return slot.id
        }
    }

    public var aspect: Double {
        switch self {
        case .image(let img): return img.aspect
        case .pending(let slot): return slot.aspect
        }
    }
}

/// One frame in the Light Table filmstrip and stage.
public enum LightTableFrame: Equatable, Sendable, Identifiable {
    case image(ProjectGroupImage)
    case pending(PendingSlot)

    public var id: String {
        switch self {
        case .image(let img): return img.id
        case .pending(let slot): return slot.id
        }
    }

    public var aspect: Double {
        switch self {
        case .image(let img): return img.aspect
        case .pending(let slot): return slot.aspect
        }
    }

    public var isInFlight: Bool {
        switch self {
        case .image:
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
            let owed = max(0, entry.n - entry.images.count)
            guard owed > 0 else { return [] }
            return (0..<owed).map { offset in
                PendingSlot(
                    generation: entry,
                    root: root,
                    index: entry.images.count + offset + 1,
                    live: entry.status == .running && offset == 0 && entry.kind != "upscale",
                    carriesStatus: offset == 0
                )
            }
        case .failed, .cancelled:
            if entry.images.isEmpty {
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
                    pending: []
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
        newestFirst: Bool = true
    ) -> [GalleryTile] {
        let ordered = newestFirst ? Array(groups.reversed()) : groups
        return ordered.flatMap { group -> [GalleryTile] in
            let imageTiles = (newestFirst ? Array(group.images.reversed()) : group.images)
                .map { GalleryTile.image($0) }
            // Only active (queued/running) slots appear in the Gallery wall as progress placeholders;
            // failed/cancelled runs without images do not clutter the image wall.
            let activePending = group.pending
                .filter { $0.generation.status.isActive }
                .map { GalleryTile.pending($0) }
            if newestFirst {
                return activePending + imageTiles
            } else {
                return imageTiles + activePending
            }
        }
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
            if case .image = $0 { return true }
            return false
        }) {
            return firstImageIdx
        }
        return 0
    }
}
