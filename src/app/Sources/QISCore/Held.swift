import CoreGraphics
import CoreImage
import Foundation
import ImageIO

// ADR 0008: outputs the content filter hides. They live in `HeldOutputs` (memory) plus a file in `Paths.quarantineDir`; they have no
// database row, so no query can return them and nothing outside the registry knows their pixels. "Show anyway" moves the file into
// the library and inserts the row, exactly like a normal output.

public final class HeldOutputs: @unchecked Sendable {
    private let lock = NSLock()
    private var images: [String: [Int: StoredImage]] = [:]
    private var clips: [String: [Int: StoredClip]] = [:]

    public init() {}

    public var generationIDs: [String] { lock.withLock { Array(Set(images.keys).union(clips.keys)) } }
    public var isEmpty: Bool { lock.withLock { images.isEmpty && clips.isEmpty } }
    /// How many outputs are hidden right now (images and clips).
    public var count: Int { lock.withLock { images.values.reduce(0) { $0 + $1.count } + clips.values.reduce(0) { $0 + $1.count } } }

    public func hasImage(filename: String) -> Bool {
        lock.withLock { images.values.contains { $0.values.contains { $0.filename == filename } } }
    }

    func put(_ image: StoredImage) { lock.withLock { images[image.generationID, default: [:]][image.position] = image } }
    func put(_ clip: StoredClip) { lock.withLock { clips[clip.generationID, default: [:]][clip.position] = clip } }

    func image(generationID: String, position: Int) -> StoredImage? { lock.withLock { images[generationID]?[position] } }
    func clip(generationID: String, position: Int) -> StoredClip? { lock.withLock { clips[generationID]?[position] } }

    func images(generationID: String) -> [StoredImage] { lock.withLock { Array(images[generationID]?.values ?? [:].values) } }
    func clips(generationID: String) -> [StoredClip] { lock.withLock { Array(clips[generationID]?.values ?? [:].values) } }

    func take(imageGeneration g: String, position: Int) -> StoredImage? {
        lock.withLock {
            let v = images[g]?.removeValue(forKey: position)
            if images[g]?.isEmpty == true { images[g] = nil }
            return v
        }
    }

    func take(clipGeneration g: String, position: Int) -> StoredClip? {
        lock.withLock {
            let v = clips[g]?.removeValue(forKey: position)
            if clips[g]?.isEmpty == true { clips[g] = nil }
            return v
        }
    }

    /// Held images join the database's, in position order.
    func mergeImages(into grouped: [String: [StoredImage]], forGenerationIDs ids: [String]) -> [String: [StoredImage]] {
        lock.withLock {
            var out = grouped
            for id in ids {
                guard let extra = images[id], !extra.isEmpty else { continue }
                out[id] = ((out[id] ?? []) + extra.values).sorted { $0.position < $1.position }
            }
            return out
        }
    }

    func mergeClips(into grouped: [String: [StoredClip]], forGenerationIDs ids: [String]) -> [String: [StoredClip]] {
        lock.withLock {
            var out = grouped
            for id in ids {
                guard let extra = clips[id], !extra.isEmpty else { continue }
                out[id] = ((out[id] ?? []) + extra.values).sorted { $0.position < $1.position }
            }
            return out
        }
    }

    // MARK: Discarding (Delete, generation / project removal, launch)

    @discardableResult
    func discardImage(generationID: String, position: Int, paths: Paths) -> Bool {
        guard let img = take(imageGeneration: generationID, position: position) else { return false }
        try? FileManager.default.removeItem(at: paths.quarantineURL(img.filename))
        return true
    }

    @discardableResult
    func discardImage(filename: String, paths: Paths) -> Bool {
        let hit: StoredImage? = lock.withLock { images.values.lazy.flatMap { $0.values }.first { $0.filename == filename } }
        guard let hit else { return false }
        return discardImage(generationID: hit.generationID, position: hit.position, paths: paths)
    }

    @discardableResult
    func discardClip(generationID: String, position: Int, paths: Paths) -> Bool {
        guard let clip = take(clipGeneration: generationID, position: position) else { return false }
        let fm = FileManager.default
        try? fm.removeItem(at: paths.quarantineURL(clip.filename))
        if let p = clip.posterFilename { try? fm.removeItem(at: paths.quarantineURL(p)) }
        return true
    }

    func discardAll(generationID: String, paths: Paths) {
        let (imgs, cls): ([StoredImage], [StoredClip]) = lock.withLock {
            let i = Array((images.removeValue(forKey: generationID) ?? [:]).values)
            let c = Array((clips.removeValue(forKey: generationID) ?? [:]).values)
            return (i, c)
        }
        let fm = FileManager.default
        for i in imgs { try? fm.removeItem(at: paths.quarantineURL(i.filename)) }
        for c in cls {
            try? fm.removeItem(at: paths.quarantineURL(c.filename))
            if let p = c.posterFilename { try? fm.removeItem(at: paths.quarantineURL(p)) }
        }
    }
}

public enum HeldError: Error, LocalizedError, Equatable {
    case notHeld
    case fileMissing(String)

    public var errorDescription: String? {
        switch self {
        case .notHeld: return "This output is not hidden."
        case .fileMissing(let n): return "The hidden file \(n) is gone (it was only kept for this session)."
        }
    }
}

extension Store {
    /// Records a hidden image: no row, no thumbnail; its file must already be in quarantine under `filename`.
    @discardableResult
    public func holdImage(
        generationID: String, position: Int, filename: String, seed: Int64, width: Int?, height: Int?, reason: HoldReason
    ) -> StoredImage {
        let img = StoredImage(generationID: generationID, position: position, filename: filename, seed: seed, width: width, height: height, hold: reason)
        held.put(img)
        return img
    }

    @discardableResult
    public func holdClip(
        generationID: String, position: Int, filename: String, posterFilename: String?, seed: Int64, width: Int?, height: Int?,
        frames: Int?, fps: Int?, duration: Double?, hasAudio: Bool, reason: HoldReason
    ) -> StoredClip {
        let clip = StoredClip(
            generationID: generationID, position: position, filename: filename, posterFilename: posterFilename, seed: seed, width: width,
            height: height, frames: frames, fps: fps, duration: duration, hasAudio: hasAudio, hold: reason)
        held.put(clip)
        return clip
    }

    /// "Show anyway" on an image: the file moves into `images/`, gets its thumbnail and its row, and leaves the registry.
    /// Nothing changes if the move fails (the image stays hidden).
    @discardableResult
    public func revealImage(generationID: String, position: Int, now: Double = Date().timeIntervalSince1970) throws -> StoredImage {
        guard let img = held.image(generationID: generationID, position: position) else { throw HeldError.notHeld }
        let src = paths.quarantineURL(img.filename)
        guard FileManager.default.fileExists(atPath: src.path) else { throw HeldError.fileMissing(img.filename) }
        let dst = paths.imageURL(img.filename)
        try FileManager.default.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: dst)
        try FileManager.default.moveItem(at: src, to: dst)
        _ = try? ThumbnailGenerator.generate(from: dst, to: paths.thumbnailURL(img.filename))
        let stored: StoredImage
        do {
            stored = try addImage(generationID: generationID, position: position, filename: img.filename, seed: img.seed,
                                  width: img.width, height: img.height, now: now)
        } catch {
            // Keep it hidden: put the file back where the registry expects it.
            try? FileManager.default.moveItem(at: dst, to: src)
            try? FileManager.default.removeItem(at: paths.thumbnailURL(img.filename))
            throw error
        }
        _ = held.take(imageGeneration: generationID, position: position)
        return stored
    }

    /// A held output's reason changed (a re-check flagged it, or could not check it): same file, same registry slot.
    func updateHold(generationID: String, position: Int, to reason: HoldReason, clip: Bool) {
        if clip {
            guard var c = held.clip(generationID: generationID, position: position) else { return }
            c.hold = reason; held.put(c)
        } else {
            guard var i = held.image(generationID: generationID, position: position) else { return }
            i.hold = reason; held.put(i)
        }
    }

    /// Every hidden output the filter could not judge (not installed / no verdict): what a re-check looks at.
    public func uncheckedHeld() -> [(generationID: String, position: Int, isClip: Bool, filename: String, frames: Int?, fps: Int?)] {
        var out: [(generationID: String, position: Int, isClip: Bool, filename: String, frames: Int?, fps: Int?)] = []
        for g in held.generationIDs {
            for i in held.images(generationID: g) where i.hold == .filterNotInstalled || i.hold == .filterFailed {
                out.append((g, i.position, false, i.filename, nil, nil))
            }
            for c in held.clips(generationID: g) where c.hold == .filterNotInstalled || c.hold == .filterFailed {
                out.append((g, c.position, true, c.filename, c.frames, c.fps))
            }
        }
        return out.sorted { ($0.generationID, $0.position) < ($1.generationID, $1.position) }
    }

    /// Moves an output that PASSED from quarantine into the library (the engine wrote it to `from`, a quarantine path).
    public func publishImage(
        generationID: String, position: Int, from: URL, seed: Int64, width: Int?, height: Int?, now: Double = Date().timeIntervalSince1970
    ) throws -> StoredImage {
        let filename = from.lastPathComponent
        let dst = paths.imageURL(filename)
        try FileManager.default.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: dst)
        try FileManager.default.moveItem(at: from, to: dst)
        _ = try? ThumbnailGenerator.generate(from: dst, to: paths.thumbnailURL(filename))
        return try addImage(generationID: generationID, position: position, filename: filename, seed: seed, width: width, height: height, now: now)
    }

    /// "Show anyway" on a clip: MP4 and poster move into `clips/` and `posters/`, the row is inserted.
    @discardableResult
    public func revealClip(generationID: String, position: Int, now: Double = Date().timeIntervalSince1970) throws -> StoredClip {
        guard let clip = held.clip(generationID: generationID, position: position) else { throw HeldError.notHeld }
        let fm = FileManager.default
        let src = paths.quarantineURL(clip.filename)
        guard fm.fileExists(atPath: src.path) else { throw HeldError.fileMissing(clip.filename) }
        try fm.createDirectory(at: paths.clipsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: paths.postersDir, withIntermediateDirectories: true)
        let dst = paths.clipURL(clip.filename)
        try? fm.removeItem(at: dst)
        try fm.moveItem(at: src, to: dst)
        var posterName: String?
        if let p = clip.posterFilename, fm.fileExists(atPath: paths.quarantineURL(p).path) {
            let pd = paths.posterURL(p)
            try? fm.removeItem(at: pd)
            if (try? fm.moveItem(at: paths.quarantineURL(p), to: pd)) != nil { posterName = p }
        }
        do {
            let stored = try addClip(
                generationID: generationID, position: position, filename: clip.filename, posterFilename: posterName, seed: clip.seed,
                width: clip.width, height: clip.height, frames: clip.frames, fps: clip.fps, duration: clip.duration,
                hasAudio: clip.hasAudio, now: now)
            _ = held.take(clipGeneration: generationID, position: position)
            return stored
        } catch {
            try? fm.moveItem(at: dst, to: src)
            if let p = posterName { try? fm.moveItem(at: paths.posterURL(p), to: paths.quarantineURL(p)) }
            throw error
        }
    }

    /// Drops the held outputs of generations that no longer exist (project / generation deleted).
    func pruneHeldOrphans(among ids: [String]) {
        for id in ids {
            let exists = (try? getGeneration(id: id)) != nil
            if !exists { held.discardAll(generationID: id, paths: paths) }
        }
    }

    /// Launch (and quit): nothing held survives a session. Empties this data root's quarantine folder.
    public func purgeQuarantine() {
        try? FileManager.default.removeItem(at: paths.quarantineDir)
    }
}

// MARK: - The blurred stand-in the UI loads instead of the pixels

public enum HeldBlur {
    /// Longest edge of the stand-in. At 40 px no face, text or body part is recognisable; the views scale it up and blur it again.
    public static let edge = 40

    /// A tiny, blurred copy of an image or poster file, or nil if it cannot be read. The full-resolution pixels are never returned.
    public static func standIn(of url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: edge,
            kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let small = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let ci = CIImage(cgImage: small).clampedToExtent().applyingGaussianBlur(sigma: 1).cropped(to: CIImage(cgImage: small).extent)
        return CIContext(options: [.useSoftwareRenderer: true]).createCGImage(ci, from: ci.extent)
    }
}
