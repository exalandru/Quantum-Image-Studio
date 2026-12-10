import AVFoundation
import AppKit
import CoreGraphics
import ImageIO
import QISCore
import SwiftUI

// Video playback and picture helpers for the clip views. Ported from QFM `Media.swift` / `ViewerViews.swift` (read only there):
// the same AVPlayer controller, hover scrubber and scrubber track, under QIS's own names.

/// Poster, first-frame and input thumbnails, decoded at the size asked for and cached by path + modification time.
@MainActor
final class PosterCache {
    static let shared = PosterCache()
    private let cache = NSCache<NSString, NSImage>()
    init() { cache.countLimit = 400 }

    func image(at url: URL?, maxEdge: Int = 640) -> NSImage? {
        guard let url else { return nil }
        let rv = try? url.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
        guard rv != nil else { return nil }
        let key = "\(url.path)|\(rv?.contentModificationDate?.timeIntervalSince1970 ?? 0)|\(rv?.fileSize ?? 0)|\(maxEdge)" as NSString
        if let hit = cache.object(forKey: key) { return hit }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxEdge,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        cache.setObject(img, forKey: key)
        return img
    }
}

/// An image filled into its frame (aspect fill, clipped).
struct FillImage: View {
    let image: NSImage?
    var blur: CGFloat = 0
    var body: some View {
        GeometryReader { geo in
            if let image {
                Image(nsImage: image).resizable().scaledToFill()
                    .frame(width: geo.size.width, height: geo.size.height)
                    .blur(radius: blur)
                    .clipped()
            } else {
                Theme.sunken
            }
        }
    }
}

/// Formatting shared by the clip views (QFM `Fmt`, the pieces QIS shows).
enum VideoFmt {
    /// `0:05` as on a tile.
    static func clipDuration(_ seconds: Double) -> String { "0:\(String(format: "%02d", Int(seconds.rounded())))" }
    /// `00:02.13` (mm:ss.cc).
    static func timecode(_ t: Double) -> String {
        let cs = Int((max(0, t) * 100).rounded())
        return String(format: "%02d:%02d.%02d", cs / 6000, (cs / 100) % 60, cs % 100)
    }
    /// `5.04 s`.
    static func length(frames: Int, fps: Int) -> String { String(format: "%.2f s", Double(frames) / Double(max(1, fps))) }
    /// `~2 min`, `~45 s`, `~1.5 h`.
    static func estimate(_ seconds: Double) -> String {
        if seconds >= 5400 { return String(format: "~%.1f h", seconds / 3600) }
        if seconds >= 90 { return "~\(Int((seconds / 60).rounded())) min" }
        return "~\(Int(seconds.rounded())) s"
    }
    /// `~1 min 10 left`.
    static func left(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        if s >= 60 { return "~\(s / 60) min \(s % 60) left" }
        return "~\(s) s left"
    }

    /// The running clip's stage line (QFM `Fmt.stageLine`).
    static func stageLine(_ p: QueueProgress) -> String? {
        guard let stage = p.stage else { return p.loadingComponent == nil ? nil : "Loading the model" }
        switch stage {
        case .encode: return "Encoding the prompt"
        case .denoise: return p.steps > 0 ? "Stage 1 · step \(min(p.step, 8)) / 8" : "Stage 1"
        case .upscale: return "Upscaling"
        case .refine: return p.steps > 0 ? "Stage 2 · step \(max(1, p.step - 8)) / 3" : "Stage 2"
        case .decode: return "Decoding"
        case .audio: return "Making sound"
        case .write: return "Writing the file"
        }
    }

    /// Fraction of the whole run (overall steps 1…11: 8 denoise, 3 refine; the stages around them count 0 / 1).
    static func overallFraction(_ p: QueueProgress) -> Double {
        guard let stage = p.stage else { return 0 }
        switch stage {
        case .encode: return 0
        case .denoise: return min(1, Double(min(p.step, 8)) / 11)
        case .upscale: return 8.0 / 11
        case .refine: return min(1, Double(p.step) / 11)
        case .audio, .decode, .write: return 1
        }
    }
}

// MARK: - Viewer playback

/// One clip playing in the Light Table: AVPlayer + the transport state. The stage draws `still` underneath the player layer so a
/// paused frame (and an off-screen capture) always shows the exact frame.
@MainActor
@Observable
public final class PlayerController {
    public private(set) var player: AVPlayer?
    public private(set) var clipID: String?
    public private(set) var url: URL?
    public var currentTime: Double = 0
    public private(set) var duration: Double = 0
    public private(set) var fps: Double = 24
    public private(set) var isPlaying = false
    public private(set) var hasAudio = false
    public var loop = true
    public var muted = false { didSet { player?.isMuted = muted } }
    public private(set) var still: CGImage?

    @ObservationIgnored private var timeObserver: Any?
    @ObservationIgnored private var endObserver: NSObjectProtocol?
    @ObservationIgnored private var generator: AVAssetImageGenerator?
    @ObservationIgnored private var stillTask: Task<Void, Never>?

    public init() {}

    public var frameCount: Int { max(1, Int((duration * fps).rounded())) }

    /// Loads `url` (nothing happens when it already is the loaded clip). `duration` and `fps` come from the library; the file is
    /// the truth for the rest.
    public func load(clipID: String, url: URL, duration: Double, fps: Double, hasAudio: Bool, startAt: Double = 0) {
        if self.clipID == clipID, self.url == url { return }
        unload()
        self.clipID = clipID
        self.url = url
        self.duration = duration
        self.fps = max(1, fps)
        self.hasAudio = hasAudio
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let item = AVPlayerItem(url: url)
        let p = AVPlayer(playerItem: item)
        p.isMuted = muted
        p.actionAtItemEnd = .pause
        player = p
        timeObserver = p.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 30), queue: .main) { [weak self] t in
            MainActor.assumeIsolated {
                guard let self, self.isPlaying else { return }
                self.currentTime = min(self.duration, max(0, t.seconds))
            }
        }
        endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.reachedEnd() }
        }
        let g = AVAssetImageGenerator(asset: item.asset)
        g.appliesPreferredTrackTransform = true
        g.maximumSize = CGSize(width: 1920, height: 1920)
        g.requestedTimeToleranceBefore = .zero
        g.requestedTimeToleranceAfter = .zero
        generator = g
        seek(to: startAt)
        Task { [weak self] in
            if let d = try? await item.asset.load(.duration).seconds, d.isFinite, d > 0 { self?.duration = d }
        }
    }

    public func unload() {
        pause()
        if let t = timeObserver { player?.removeTimeObserver(t) }
        if let e = endObserver { NotificationCenter.default.removeObserver(e) }
        timeObserver = nil
        endObserver = nil
        stillTask?.cancel()
        stillTask = nil
        player = nil
        generator = nil
        still = nil
        clipID = nil
        url = nil
        currentTime = 0
    }

    private func reachedEnd() {
        if loop {
            seek(to: 0)
            play()
        } else {
            isPlaying = false
            currentTime = duration
            refreshStill()
        }
    }

    public func play() {
        guard let player else { return }
        if currentTime >= duration - 0.02 { seek(to: 0) }
        player.play()
        isPlaying = true
    }

    public func pause() {
        player?.pause()
        if isPlaying, let t = player?.currentTime().seconds, t.isFinite { currentTime = min(duration, max(0, t)) }
        isPlaying = false
        refreshStill()
    }

    public func toggle() { isPlaying ? pause() : play() }

    public func seek(to seconds: Double) {
        let t = min(max(0, seconds), duration > 0 ? duration : seconds)
        currentTime = t
        player?.seek(to: CMTime(seconds: t, preferredTimescale: 6000), toleranceBefore: .zero, toleranceAfter: .zero)
        if !isPlaying { refreshStill() }
    }

    /// One frame back / forward (pauses).
    public func step(by frames: Int) {
        if isPlaying { pause() }
        let frame = 1 / fps
        seek(to: min(max(0, currentTime + Double(frames) * frame), max(0, duration - frame / 2)))
    }

    private func refreshStill() {
        guard let generator else { return }
        let t = currentTime
        stillTask?.cancel()
        stillTask = Task { [weak self] in
            let time = CMTime(seconds: min(t, max(0, (self?.duration ?? t) - 0.001)), preferredTimescale: 6000)
            guard let (img, _) = try? await generator.image(at: time), !Task.isCancelled else { return }
            self?.still = img
        }
    }
}

struct PlayerLayerView: NSViewRepresentable {
    let player: AVPlayer?
    func makeNSView(context: Context) -> LayerHost { LayerHost() }
    func updateNSView(_ v: LayerHost, context: Context) { v.playerLayer.player = player }

    final class LayerHost: NSView {
        let playerLayer = AVPlayerLayer()
        override init(frame: NSRect) {
            super.init(frame: frame)
            wantsLayer = true
            playerLayer.videoGravity = .resizeAspect
            playerLayer.backgroundColor = NSColor.clear.cgColor
            layer?.addSublayer(playerLayer)
        }
        required init?(coder: NSCoder) { nil }
        override func layout() {
            super.layout()
            playerLayer.frame = bounds
        }
    }
}

// MARK: - Hover scrub on tiles

/// One tile at a time: the pointer's x fraction is the playhead; a multi-frame clip swaps its poster for the frame under the pointer
/// (frames come from `AVAssetImageGenerator`, generated once per clip, 12 per clip).
@MainActor
@Observable
public final class HoverScrubber {
    public private(set) var activeClipID: String?
    public private(set) var progress: Double = 0
    public private(set) var frame: CGImage?
    @ObservationIgnored private var frames: [String: [CGImage]] = [:]
    @ObservationIgnored private var order: [String] = []
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var requested = Set<String>()
    public static let frameCount = 12

    public init() {}

    public func begin(clipID: String, url: URL, duration: Double) {
        if activeClipID != clipID {
            frame = nil
            progress = 0
        }
        activeClipID = clipID
        guard frames[clipID] == nil, !requested.contains(clipID) else { return }
        requested.insert(clipID)
        task?.cancel()
        task = Task { [weak self] in
            let asset = AVURLAsset(url: url)
            let g = AVAssetImageGenerator(asset: asset)
            g.appliesPreferredTrackTransform = true
            g.maximumSize = CGSize(width: 640, height: 640)
            g.requestedTimeToleranceBefore = CMTime(seconds: 0.2, preferredTimescale: 600)
            g.requestedTimeToleranceAfter = CMTime(seconds: 0.2, preferredTimescale: 600)
            var out: [CGImage] = []
            let n = HoverScrubber.frameCount
            for i in 0..<n {
                if Task.isCancelled { break }
                let t = max(0, duration * (Double(i) + 0.5) / Double(n))
                if let (img, _) = try? await g.image(at: CMTime(seconds: t, preferredTimescale: 600)) { out.append(img) }
            }
            guard !Task.isCancelled, let self else {
                self?.requested.remove(clipID)
                return
            }
            self.frames[clipID] = out
            self.order.removeAll { $0 == clipID }
            self.order.append(clipID)
            while self.order.count > 8 { self.frames[self.order.removeFirst()] = nil }
            self.requested.remove(clipID)
            if self.activeClipID == clipID { self.apply(progress: self.progress, clipID: clipID) }
        }
    }

    public func move(clipID: String, fraction: Double) {
        guard activeClipID == clipID else { return }
        progress = min(1, max(0, fraction))
        apply(progress: progress, clipID: clipID)
    }

    public func end(clipID: String) {
        guard activeClipID == clipID else { return }
        activeClipID = nil
        frame = nil
        progress = 0
        if requested.contains(clipID) {
            task?.cancel()
            requested.remove(clipID)
        }
    }

    private func apply(progress p: Double, clipID: String) {
        guard let list = frames[clipID], !list.isEmpty else { return }
        frame = list[min(list.count - 1, Int(p * Double(list.count)))]
    }
}

// MARK: - Transport scrubber

/// Track 32 high with second marks and frame ticks, the filled part and the playhead.
struct Scrubber: View {
    @Binding var time: Double
    let duration: Double
    let fps: Double

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width - 2
            let p = duration > 0 ? CGFloat(min(1, max(0, time / duration))) : 0
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken)
                Canvas { ctx, size in
                    let frameW = size.width / CGFloat(max(1, duration * fps))
                    if frameW >= 2.5 {
                        var x: CGFloat = 0
                        while x < size.width {
                            ctx.fill(Path(CGRect(x: x, y: size.height - 8, width: 1, height: 8)), with: .color(Theme.line))
                            x += frameW
                        }
                    }
                    let secW = size.width / CGFloat(max(0.1, duration))
                    var x: CGFloat = 0
                    while x < size.width {
                        ctx.fill(Path(CGRect(x: x, y: size.height - 14, width: 1, height: 14)), with: .color(Theme.faint))
                        x += secW
                    }
                }
                Rectangle().fill(Theme.accentTint).frame(width: w * p)
                Rectangle().fill(Theme.accent).frame(width: 2).offset(x: max(0, w * p - 1))
            }
            .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0).onChanged { v in
                    time = Double(min(1, max(0, v.location.x / max(1, geo.size.width)))) * duration
                }
            )
            .pointerCursor()
        }
        .frame(height: Theme.controlH)
        .trackControlFrame("lt.scrubber")
    }
}

/// A tag that sits on a picture (clip duration, sound): the dark capsule QIS uses on tiles.
struct PictureTag: View {
    let text: String
    var symbol: String?
    var body: some View {
        HStack(spacing: 4) {
            if let symbol {
                Image(systemName: symbol).font(.system(size: 10, weight: .regular))
            }
            if !text.isEmpty {
                Text(verbatim: text).font(Theme.mono)
            }
        }
        .foregroundStyle(Theme.text)
        .padding(.horizontal, 8)
        .frame(height: Theme.tagH)
        .background(Capsule().fill(Theme.bg.opacity(0.78)))
        .fixedSize()
    }
}
