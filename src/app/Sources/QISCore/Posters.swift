import AVFoundation
import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Frames of clips: one frame of an MP4 as PNG bytes ("use last frame as first frame", "frame as reference") or as a JPEG
/// poster (no ffmpeg). Ported from QFM `Posters.swift`.
public enum Posters {
    public enum PosterError: Error, LocalizedError {
        case noVideo(String)
        case cannotWrite(String)
        public var errorDescription: String? {
            switch self {
            case .noVideo(let m), .cannotWrite(let m): return m
            }
        }
    }

    /// PNG bytes of the frame at `seconds` (clamped into the clip) at the clip's full size. `seconds: nil` = the last frame
    /// (`duration - 1 / fps`).
    public static func framePNG(from video: URL, at seconds: Double? = nil) async throws -> Data {
        let asset = AVURLAsset(url: video)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let track = tracks.first else { throw PosterError.noVideo("\(video.lastPathComponent) has no video track") }
        let duration = try await asset.load(.duration).seconds
        let fps = Double(try await track.load(.nominalFrameRate))
        let frameLength = fps > 0 ? 1 / fps : 1.0 / 24
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        let want = seconds ?? (duration - frameLength)
        let t = duration.isFinite && duration > 0 ? min(max(0, want), max(0, duration - frameLength / 2)) : 0
        let (image, _) = try await gen.image(at: CMTime(seconds: t, preferredTimescale: 6000))
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
            throw PosterError.cannotWrite("Cannot create a PNG")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw PosterError.cannotWrite("Cannot encode the frame as PNG") }
        return out as Data
    }

    /// Writes the frame at `seconds` (clamped into the clip; 0 = first frame) as a JPEG whose longest edge is at most `maxEdge`.
    public static func writeJPEG(
        from video: URL, to poster: URL, at seconds: Double = 0, maxEdge: Int = 640, quality: Double = 0.82
    ) async throws {
        let asset = AVURLAsset(url: video)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard !tracks.isEmpty else { throw PosterError.noVideo("\(video.lastPathComponent) has no video track") }
        let duration = try await asset.load(.duration).seconds
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: maxEdge, height: maxEdge)
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        let t = duration.isFinite && duration > 0 ? min(max(0, seconds), max(0, duration - 0.001)) : 0
        let (image, _) = try await gen.image(at: CMTime(seconds: t, preferredTimescale: 600))

        try FileManager.default.createDirectory(at: poster.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = poster.appendingPathExtension("part")
        guard let dest = CGImageDestinationCreateWithURL(tmp as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw PosterError.cannotWrite("Cannot create \(poster.lastPathComponent)")
        }
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { throw PosterError.cannotWrite("Cannot encode \(poster.lastPathComponent)") }
        _ = try? FileManager.default.removeItem(at: poster)
        try FileManager.default.moveItem(at: tmp, to: poster)
    }
}

/// The one store of images a request is conditioned on: `images/ref-<sha256>.png` (the library's context-image mechanism).
/// A video's first and last frame are filenames in it; the same bytes land under the same name, so attaching a picture twice
/// keeps one file.
public enum ContextInputs {
    public enum InputError: Error, LocalizedError {
        case unreadable(String)
        public var errorDescription: String? {
            switch self {
            case .unreadable(let name): return "\(name) is not an image the app can read"
            }
        }
    }

    /// Stores PNG bytes under their content hash and returns the filename in `images/`.
    @discardableResult
    public static func store(png: Data, in paths: Paths) throws -> String {
        let digest = SHA256.hash(data: png).map { String(format: "%02x", $0) }.joined()
        let filename = "ref-\(digest.prefix(32)).png"
        let dst = paths.imageURL(filename)
        if !FileManager.default.fileExists(atPath: dst.path) {
            try FileManager.default.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
            try png.write(to: dst, options: .atomic)
        }
        return filename
    }

    /// An image file (anything ImageIO reads) as a context image; PNG files keep their bytes, the others are re-encoded as PNG.
    public static func importImage(at url: URL, in paths: Paths) throws -> String {
        let data = try Data(contentsOf: url)
        if data.prefix(8) == Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) { return try store(png: data, in: paths) }
        guard let src = CGImageSourceCreateWithData(data as CFData, nil), let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw InputError.unreadable(url.lastPathComponent)
        }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
            throw InputError.unreadable(url.lastPathComponent)
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw InputError.unreadable(url.lastPathComponent) }
        return try store(png: out as Data, in: paths)
    }

    /// A frame of a library clip as a context image: the last frame (`seconds: nil`, "use last frame as first frame") or the
    /// frame at `seconds` ("use a frame as reference").
    public static func frame(of clip: StoredClip, at seconds: Double? = nil, in paths: Paths) async throws -> String {
        let png = try await Posters.framePNG(from: paths.clipURL(clip.filename), at: seconds)
        return try store(png: png, in: paths)
    }
}
