import Foundation

// Video in QIS: the LTX-2.5 family spec (ported from QFM `Catalogue.swift` for LTX only), the `ltx25` wire request
// (`src/engine/PROTOCOL.md`) and the time estimate (QFM `ModelInstall.swift` `LTXEstimate`).

// MARK: - Aspects and the frame grid

public enum VideoAspect: String, CaseIterable, Codable, Sendable {
    case wide = "16:9"
    case tall = "9:16"
    case square = "1:1"
    case ultrawide = "21:9"

    var ratio: (Int, Int) {
        switch self {
        case .wide: return (16, 9)
        case .tall: return (9, 16)
        case .square: return (1, 1)
        case .ultrawide: return (21, 9)
        }
    }

    /// The aspect closest to `width:height` (by log ratio), for "Turn to video" from an image.
    public static func nearest(width: Int, height: Int) -> VideoAspect {
        guard width > 0, height > 0 else { return .wide }
        let target = log(Double(width) / Double(height))
        return allCases.min { a, b in
            abs(log(Double(a.ratio.0) / Double(a.ratio.1)) - target) < abs(log(Double(b.ratio.0) / Double(b.ratio.1)) - target)
        } ?? .wide
    }
}

/// `step * k + offset` frames: LTX `8k+1`.
public struct FrameGrid: Equatable, Sendable {
    public var step: Int
    public var offset: Int

    public init(step: Int, offset: Int) {
        self.step = step
        self.offset = offset
    }

    public func isValid(_ frames: Int) -> Bool {
        frames >= step + offset && (frames - offset) % step == 0
    }

    /// Frames for a duration: the grid value nearest to `seconds * fps`, never below one step (`5 s @ 24 fps` → 121).
    public func frames(seconds: Double, fps: Int) -> Int {
        let k = max(1, Int((seconds * Double(fps) / Double(step)).rounded(.toNearestOrAwayFromZero)))
        return step * k + offset
    }

    /// The nearest valid frame count.
    public func snap(_ frames: Int) -> Int {
        let k = max(1, Int((Double(frames - offset) / Double(step)).rounded(.toNearestOrAwayFromZero)))
        return step * k + offset
    }
}

public struct VideoSizePreset: Equatable, Sendable {
    public var id: String
    /// Short edge in pixels.
    public var shortEdge: Int
    public var label: String
    public var note: String
}

// MARK: - Problems

public struct VideoProblem: Equatable, Sendable {
    public enum Code: String, Sendable {
        case missingPrompt, lastWithoutFirst, badSize, badFrames, badFPS, badClipCount, notAvailable, missingFirstFrame, lastFrameUnsupported, enhanceUnsupported
        case missingReferences, tooManyReferences, firstFrameUnsupported
    }
    public var code: Code
    public var message: String
}

// MARK: - The LTX-2.5 family

/// What the app knows about the one video family with an engine today: LTX-2.5 distilled (8 half-resolution steps +
/// 3 full-resolution steps, no guidance, no negative prompt, sound in the same pass; first and last frame optional).
public struct VideoFamilySpec: Sendable {
    public var label: String
    public var summary: String
    /// Canvas edges are multiples of this (two-stage path runs stage 1 at half size: `assert_resolution` divisor 64).
    public var multiple: Int
    public var grid: FrameGrid
    public var fps: Int
    /// Duration choices in seconds; the first is the default.
    public var durations: [Int]
    public var sizes: [VideoSizePreset]
    /// The distilled schedule is fixed: 8 denoise steps at half size, then 3 refine steps at full size.
    public var denoiseSteps: Int
    public var refineSteps: Int
    public var maxClips: Int
    /// The engine family the request goes to (`generate.family`).
    public var engineFamily: ModelFamily = .ltx25
    /// LTX makes sound in the same pass; Wan 2.2 does not.
    public var supportsSound = true
    public var supportsLastFrame = true
    /// I2V-A14B starts from an image: a request without a first frame is refused before it is queued.
    public var requiresFirstFrame = false
    /// The 4-step Lightning schedule of the A14B models (`lightning: true` on the wire, no steps, no guidance).
    public var lightning = false
    /// Wan 2.2 TI2V-5B: the denoise step count is the model's default, sent on the wire (LTX and Lightning schedules are fixed by the engine).
    public var sendsSteps = false
    /// SkyReels V3 R2V: 1...`maxReferences` reference images (the subject to keep, not a first frame; `references` on the wire). 0 = the model takes
    /// first / last frames instead.
    public var maxReferences = 0
    /// R2V cannot run without a reference image.
    public var requiresReferences = false
    /// The model starts clips from a first frame (everything but the reference-image model).
    public var takesFrames: Bool { maxReferences == 0 }
    /// The local rewriter has a target for every video family (`ltx25`, `wan22`; Stylus `ltx`, `wan`).
    public var supportsEnhance = true
    /// Context-row hints of the accepted mockup for models that take a first frame only (empty = the LTX first-and-last wording).
    public var hintWithoutFrame = ""
    public var hintWithFrame = ""

    public var totalSteps: Int { denoiseSteps + refineSteps }
    /// What the settings popover shows where image models show a step count.
    public var stepsNote: String {
        if refineSteps > 0 { return "Fixed: \(denoiseSteps) + \(refineSteps) steps" }
        return lightning ? "Fixed: \(denoiseSteps) steps (Lightning), no guidance" : "\(denoiseSteps) steps"
    }

    public func frames(seconds: Double) -> Int { grid.frames(seconds: seconds, fps: fps) }

    /// Clip length in seconds for a frame count.
    public func seconds(frames: Int) -> Double { Double(frames) / Double(fps) }

    /// (width, height) for an aspect and a size class, snapped to `multiple`.
    public func canvas(aspect: VideoAspect, size: VideoSizePreset) -> (width: Int, height: Int) {
        let (aw, ah) = aspect.ratio
        let short = Double(size.shortEdge)
        let long = short * Double(max(aw, ah)) / Double(min(aw, ah))
        func snap(_ v: Double) -> Int { max(multiple, Int((v / Double(multiple)).rounded()) * multiple) }
        return aw >= ah ? (snap(long), snap(short)) : (snap(short), snap(long))
    }

    /// Everything wrong with a request, in the order the composer should flash the areas. Empty = ready.
    public func validate(
        prompt: String, width: Int, height: Int, frames: Int, fps requestedFPS: Int, firstFrame: String?, lastFrame: String?, clips: Int = 1,
        references: Int = 0
    ) -> [VideoProblem] {
        var p: [VideoProblem] = []
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            p.append(VideoProblem(code: .missingPrompt, message: "Describe the scene first"))
        }
        if maxReferences > 0 {
            if firstFrame != nil || lastFrame != nil {
                p.append(VideoProblem(code: .firstFrameUnsupported, message: "\(label) takes reference images, not a first or last frame: remove the frame"))
            }
            if requiresReferences && references == 0 {
                p.append(VideoProblem(code: .missingReferences, message: "\(label) needs 1 to \(maxReferences) reference images: add the subject to keep"))
            }
            if references > maxReferences {
                p.append(VideoProblem(code: .tooManyReferences, message: "\(label) takes at most \(maxReferences) reference images (got \(references))"))
            }
        }
        if lastFrame != nil && !supportsLastFrame {
            p.append(VideoProblem(code: .lastFrameUnsupported, message: "\(label) takes a first frame only: remove the last frame"))
        } else if lastFrame != nil && firstFrame == nil {
            p.append(VideoProblem(code: .lastWithoutFirst, message: "A last frame needs a first frame: add the first frame too"))
        }
        if requiresFirstFrame && firstFrame == nil {
            p.append(VideoProblem(code: .missingFirstFrame, message: "\(label) animates an image: add the first frame"))
        }
        if width <= 0 || height <= 0 || width % multiple != 0 || height % multiple != 0 {
            p.append(VideoProblem(code: .badSize, message: "\(label) needs a size in multiples of \(multiple) (got \(width)×\(height))"))
        }
        if requestedFPS != fps { p.append(VideoProblem(code: .badFPS, message: "\(label) renders at \(fps) fps (got \(requestedFPS))")) }
        if !grid.isValid(frames) {
            p.append(VideoProblem(
                code: .badFrames,
                message: "\(label) needs \(grid.step)k+\(grid.offset) frames (\(frames) is off the grid, nearest is \(grid.snap(frames)))"
            ))
        }
        if clips < 1 || clips > maxClips {
            p.append(VideoProblem(code: .badClipCount, message: "A request makes 1 to \(maxClips) clips (got \(clips))"))
        }
        return p
    }
}

public enum VideoCatalogue {
    /// The store model of the only video family with an engine (`quantum-requirements.json`).
    public static let ltx25StoreModelID = "ltx-2.5-distilled"
    public static let defaultModelID = ltx25StoreModelID

    /// The two video decoders' files in the model (`PROTOCOL.md` `videoDecoder`): DiffVAE (`diffusion`) and conv.
    public static let ltx25DiffusionDecoderFile = "video_vae/ltx-2.5-video-vae-bf16.safetensors"
    public static let ltx25ConvDecoderFile = "video_vae/ltx-2.5-video-vae-conv-bf16.safetensors"

    /// The `videoDecoder` field of an LTX job, or nil when the preference cannot be honoured with the model's files
    /// (the field is then omitted and the engine picks its default; the composer's Decoder row says so).
    public static func videoDecoderField(_ preference: LTXVideoDecoderPreference, weightFiles: Set<String>) -> String? {
        let file = preference == .quality ? ltx25DiffusionDecoderFile : ltx25ConvDecoderFile
        return weightFiles.contains(file) ? preference.wireValue : nil
    }

    /// Wan 2.2 store models (`quantum-requirements.json`). T2V-A14B has an engine (`qis-bench wan`, family `wan22`) but no row in the accepted video
    /// mockup, so it is not offered here until the owner decides its row.
    public static let wanTI2VStoreModelID = "wan-2.2-ti2v-5b"
    public static let wanI2VStoreModelID = "wan-2.2-i2v-a14b"
    /// SkyReels V3 R2V (Skywork; the Wan 2.1 14B denoiser with 1 to 4 reference images): store model `skyreels-v3-r2v`, engine family `wan22`.
    public static let skyreelsR2VStoreModelID = "skyreels-v3-r2v"

    /// SkyReels V3 R2V: 1...4 reference images + text, no sound, 24 fps, the official 8 steps without guidance. The images are the subject to keep: they
    /// are not first frames. 480p is the practical size on this Mac (5 s at 720p takes over an hour).
    public static let skyreelsR2VSpec = VideoFamilySpec(
        label: "SkyReels V3 · R2V",
        summary: "1 to 4 reference images + text · no sound · 8 steps",
        multiple: 16,
        grid: FrameGrid(step: 4, offset: 1),
        fps: 24,
        durations: [2, 3, 5],
        sizes: [
            VideoSizePreset(id: "480", shortEdge: 480, label: "480p", note: ""),
            VideoSizePreset(id: "720", shortEdge: 720, label: "720p", note: "slow"),
        ],
        denoiseSteps: 8,
        refineSteps: 0,
        maxClips: 8,
        engineFamily: .wan22,
        supportsSound: false,
        supportsLastFrame: false,
        requiresFirstFrame: false,
        lightning: false,
        sendsSteps: false,
        maxReferences: 4,
        requiresReferences: true,
        supportsEnhance: true,      // the Wan rewrite target plus the reference-subject note (PROTOCOL.md `referenceSubject`)
        hintWithoutFrame: referenceHint,
        hintWithFrame: referenceHint
    )

    /// The context row's hint for the reference-image model.
    public static let referenceHint = "Reference images: the subject to keep — not a first frame"

    /// Wan 2.2 TI2V-5B (mockup row `ti2v`): text or a first image, no sound, 704p at 24 fps, 30 steps (the mockup's free step count, official default 50).
    public static let wanTI2VSpec = VideoFamilySpec(
        label: "Wan 2.2 · TI2V-5B",
        summary: "Text or a first image · no sound · 30 steps",
        multiple: 32,
        grid: FrameGrid(step: 4, offset: 1),
        fps: 24,
        durations: [3, 2, 5],
        sizes: [VideoSizePreset(id: "704", shortEdge: 704, label: "704p", note: "")],
        denoiseSteps: 30,
        refineSteps: 0,
        maxClips: 8,
        engineFamily: .wan22,
        supportsSound: false,
        supportsLastFrame: false,
        requiresFirstFrame: false,
        lightning: false,
        sendsSteps: true,
        hintWithoutFrame: "TI2V-5B can also animate a first image",
        hintWithFrame: "TI2V-5B animates this image"
    )

    /// Wan 2.2 I2V-A14B with the Lightning LoRAs (mockup row `a14b`): needs a first image, no sound, 720p at 16 fps, 4 fixed steps.
    public static let wanI2VLightningSpec = VideoFamilySpec(
        label: "Wan 2.2 · I2V-A14B Lightning",
        summary: "Needs a first image · no sound · 4 steps",
        multiple: 16,
        grid: FrameGrid(step: 4, offset: 1),
        fps: 16,
        durations: [3, 5],
        sizes: [VideoSizePreset(id: "720", shortEdge: 720, label: "720p", note: "")],
        denoiseSteps: 4,
        refineSteps: 0,
        maxClips: 8,
        engineFamily: .wan22,
        supportsSound: false,
        supportsLastFrame: false,
        requiresFirstFrame: true,
        lightning: true,
        sendsSteps: false,
        hintWithoutFrame: "Needs a first image; the clip starts from it",
        hintWithFrame: "The clip starts from this image"
    )

    public static let ltx25Spec = VideoFamilySpec(
        label: "LTX-2.5",
        summary: "Video and sound in one pass · prompt, first and last frame",
        multiple: 64,
        grid: FrameGrid(step: 8, offset: 1),
        fps: 24,
        durations: [5, 3, 8, 10],
        sizes: [
            VideoSizePreset(id: "768", shortEdge: 768, label: "768p", note: ""),
            VideoSizePreset(id: "512", shortEdge: 512, label: "512p", note: ""),
            VideoSizePreset(id: "256", shortEdge: 256, label: "256p", note: "wiring test"),
        ],
        denoiseSteps: 8,
        refineSteps: 3,
        maxClips: 8
    )

    /// The catalogue entry of the video model. Kept out of `Catalogue.models` (the image picker iterates that list).
    public static let models: [ModelEntry] = [
        ModelEntry(
            id: ltx25StoreModelID,
            label: "LTX-2.5",
            subtitle: "Lightricks · text, first and last frame to video · with sound",
            family: .ltx25,
            status: .available,
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                stepsMin: ltx25Spec.totalSteps,
                stepsMax: ltx25Spec.totalSteps,
                defaultSteps: ltx25Spec.totalSteps,
                sizeRules: SizeRules(minDimension: 64, maxDimension: nil, multiple: 64, defaultWidth: 768, defaultHeight: 512)
            ),
            qdsModelIDs: []
        ),
        wanEntry(id: wanTI2VStoreModelID, spec: wanTI2VSpec, subtitle: "Alibaba · text or first image to video · no sound"),
        wanEntry(id: wanI2VStoreModelID, spec: wanI2VLightningSpec, subtitle: "Alibaba · first image to video · 4-step Lightning · no sound"),
        wanEntry(id: skyreelsR2VStoreModelID, spec: skyreelsR2VSpec, subtitle: "Skywork · 1 to 4 reference images to video · keeps the subject · no sound"),
    ]

    private static func wanEntry(id: String, spec: VideoFamilySpec, subtitle: String) -> ModelEntry {
        ModelEntry(
            id: id,
            label: spec.label,
            subtitle: subtitle,
            family: .wan22,
            status: .available,
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                stepsMin: spec.totalSteps,
                stepsMax: spec.totalSteps,
                defaultSteps: spec.totalSteps,
                sizeRules: SizeRules(minDimension: spec.multiple, maxDimension: nil, multiple: spec.multiple, defaultWidth: spec.canvas(aspect: .wide, size: spec.sizes[0]).width,
                                     defaultHeight: spec.canvas(aspect: .wide, size: spec.sizes[0]).height)
            ),
            qdsModelIDs: []
        )
    }

    public static func model(id: String) -> ModelEntry? {
        models.first { $0.id == id }
    }

    /// The video model "Turn to video" and the Video composer start with.
    public static var defaultModel: ModelEntry { models[0] }

    public static func spec(for model: ModelEntry) -> VideoFamilySpec? {
        switch (model.family, model.id) {
        case (.ltx25, _): return ltx25Spec
        case (.wan22, wanTI2VStoreModelID): return wanTI2VSpec
        case (.wan22, wanI2VStoreModelID): return wanI2VLightningSpec
        case (.wan22, skyreelsR2VStoreModelID): return skyreelsR2VSpec
        default: return nil
        }
    }

    /// Builds the `wan22` `generate` request (`PROTOCOL.md`): no sound, no last frame, no preview; steps only for the models whose schedule is
    /// not fixed (TI2V-5B), `lightning` for the A14B Lightning rows. Refuses what the engine refuses.
    public static func buildWanRequest(
        id: String,
        spec: VideoFamilySpec,
        prompt: String,
        width: Int,
        height: Int,
        frames: Int,
        fps: Int,
        steps: Int?,
        firstFrame: String?,
        references: [String] = [],
        clips: [EngineClipTarget],
        weights: EngineWeights
    ) throws -> EngineVideoRequest {
        guard !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw CatalogueRequestError.emptyRequestID }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw CatalogueRequestError.emptyPrompt }
        guard width >= spec.multiple, height >= spec.multiple, width % spec.multiple == 0, height % spec.multiple == 0 else {
            throw CatalogueRequestError.invalidDimension("width/height (\(width)×\(height)) must be multiples of \(spec.multiple)")
        }
        guard spec.grid.isValid(frames) else {
            throw CatalogueRequestError.invalidDimension("frames (\(frames)) must be \(spec.grid.step)k+\(spec.grid.offset) and at least \(spec.grid.step + spec.grid.offset)")
        }
        guard (1...120).contains(fps) else { throw CatalogueRequestError.invalidDimension("fps (\(fps)) must be in 1...120") }
        if spec.requiresFirstFrame && firstFrame == nil { throw CatalogueRequestError.invalidDimension("\(spec.label) needs a first frame") }
        if let path = firstFrame { guard path.hasPrefix("/") else { throw CatalogueRequestError.invalidReferenceImagePath(path) } }
        if spec.maxReferences > 0 {
            guard firstFrame == nil else { throw CatalogueRequestError.invalidDimension("\(spec.label) takes reference images, not a first frame") }
            guard (1...spec.maxReferences).contains(references.count) else {
                throw CatalogueRequestError.invalidDimension("\(spec.label) needs 1 to \(spec.maxReferences) reference images (got \(references.count))")
            }
            for path in references { guard path.hasPrefix("/") else { throw CatalogueRequestError.invalidReferenceImagePath(path) } }
        } else if !references.isEmpty {
            throw CatalogueRequestError.invalidDimension("\(spec.label) takes no reference images")
        }
        guard (1...spec.maxClips).contains(clips.count) else { throw CatalogueRequestError.invalidImageCount(clips.count) }
        var seen = Set<String>()
        for c in clips {
            guard c.out.hasPrefix("/"), c.out.hasSuffix(".mp4"), !c.out.hasSuffix("/.mp4") else { throw CatalogueRequestError.invalidOutputPath(c.out) }
            guard seen.insert(URL(fileURLWithPath: c.out).standardizedFileURL.path).inserted else { throw CatalogueRequestError.duplicateOutputPath(c.out) }
            if let poster = c.poster {
                guard poster.hasPrefix("/"), poster.hasSuffix(".jpg"), !poster.hasSuffix("/.jpg") else { throw CatalogueRequestError.invalidOutputPath(poster) }
                guard seen.insert(URL(fileURLWithPath: poster).standardizedFileURL.path).inserted else { throw CatalogueRequestError.duplicateOutputPath(poster) }
            }
        }
        return EngineVideoRequest(
            id: id, family: .wan22, weights: weights, prompt: prompt, width: width, height: height, frames: frames, fps: fps, audio: nil,
            firstFrame: firstFrame, clips: clips, preview: false, steps: spec.sendsSteps ? (steps ?? spec.denoiseSteps) : nil,
            lightning: spec.lightning ? true : nil, references: references.isEmpty ? nil : references
        )
    }

    /// Builds the `ltx25` `generate` request, refusing exactly what `PROTOCOL.md` refuses (the engine would answer `invalid`).
    public static func buildRequest(
        id: String,
        prompt: String,
        width: Int,
        height: Int,
        frames: Int,
        fps: Int,
        audio: Bool,
        firstFrame: String?,
        lastFrame: String?,
        clips: [EngineClipTarget],
        weights: EngineWeights,
        preview: Bool? = true,
        videoDecoder: String? = nil
    ) throws -> EngineVideoRequest {
        let spec = ltx25Spec
        guard !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw CatalogueRequestError.emptyRequestID }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw CatalogueRequestError.emptyPrompt }
        guard width >= spec.multiple, height >= spec.multiple, width % spec.multiple == 0, height % spec.multiple == 0 else {
            throw CatalogueRequestError.invalidDimension("width/height (\(width)×\(height)) must be multiples of \(spec.multiple)")
        }
        guard spec.grid.isValid(frames) else {
            throw CatalogueRequestError.invalidDimension("frames (\(frames)) must be \(spec.grid.step)k+\(spec.grid.offset) and at least 9")
        }
        guard (1...120).contains(fps) else {
            throw CatalogueRequestError.invalidDimension("fps (\(fps)) must be in 1...120")
        }
        if lastFrame != nil && firstFrame == nil {
            throw CatalogueRequestError.invalidDimension("lastFrame needs a firstFrame")
        }
        for path in [firstFrame, lastFrame].compactMap({ $0 }) {
            guard path.hasPrefix("/") else { throw CatalogueRequestError.invalidReferenceImagePath(path) }
        }
        guard (1...spec.maxClips).contains(clips.count) else {
            throw CatalogueRequestError.invalidImageCount(clips.count)
        }
        var seen = Set<String>()
        for c in clips {
            guard c.out.hasPrefix("/"), c.out.hasSuffix(".mp4"), !c.out.hasSuffix("/.mp4") else {
                throw CatalogueRequestError.invalidOutputPath(c.out)
            }
            guard seen.insert(URL(fileURLWithPath: c.out).standardizedFileURL.path).inserted else {
                throw CatalogueRequestError.duplicateOutputPath(c.out)
            }
            if let poster = c.poster {
                guard poster.hasPrefix("/"), poster.hasSuffix(".jpg"), !poster.hasSuffix("/.jpg") else {
                    throw CatalogueRequestError.invalidOutputPath(poster)
                }
                guard seen.insert(URL(fileURLWithPath: poster).standardizedFileURL.path).inserted else {
                    throw CatalogueRequestError.duplicateOutputPath(poster)
                }
            }
        }
        return EngineVideoRequest(
            id: id, weights: weights, prompt: prompt, width: width, height: height, frames: frames, fps: fps, audio: audio,
            firstFrame: firstFrame, lastFrame: lastFrame, clips: clips, preview: preview, videoDecoder: videoDecoder
        )
    }
}

/// The LTX decoder a video job asks for, chosen per job in the composer (default Fast). `fast` = the conv decoder,
/// `quality` = the diffusion (DiffVAE) decoder: sharper and steadier, slower.
public enum LTXVideoDecoderPreference: String, Codable, CaseIterable, Equatable, Sendable {
    case fast
    case quality

    /// The composer's segment label.
    public var label: String { self == .quality ? "Quality" : "Fast" }

    /// The `videoDecoder` value on the wire (`PROTOCOL.md`): Quality = `diffusion`, Fast = `conv`.
    public var wireValue: String { self == .quality ? "diffusion" : "conv" }
}

// MARK: - Wire request

public struct EngineClipTarget: Codable, Equatable, Sendable {
    public var seed: UInt64
    public var out: String
    public var poster: String?

    public init(seed: UInt64, out: String, poster: String? = nil) {
        self.seed = seed
        self.out = out
        self.poster = poster
    }
}

/// Wire payload of `PROTOCOL.md` `generate` for `family: "ltx25"` or `"wan22"`. Optional fields are omitted when nil.
public struct EngineVideoRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var family: String
    public var weights: EngineWeights
    public var prompt: String
    public var width: Int
    public var height: Int
    public var frames: Int
    public var fps: Int
    /// `ltx25` only (Wan 2.2 makes no sound and the engine refuses the field): nil = omitted.
    public var audio: Bool?
    public var firstFrame: String?
    public var lastFrame: String?
    public var clips: [EngineClipTarget]
    public var preview: Bool?
    /// `diffusion` | `conv` (`PROTOCOL.md`); nil = omitted, the engine's default decoder.
    public var videoDecoder: String?
    /// `wan22` only: the denoise step count (TI2V-5B), the Lightning switch (A14B); nil = omitted.
    public var steps: Int?
    public var lightning: Bool?
    /// `wan22` SkyReels R2V only: 1 to 4 absolute image paths, the subject to keep (not first frames); nil = omitted.
    public var references: [String]?
    /// ADR 0008: ask the engine for a content filter verdict on each clip (sampled frames); nil = none requested.
    public var contentFilter: EngineContentFilterRequest?

    public init(
        id: String, family: ModelFamily = .ltx25, weights: EngineWeights, prompt: String, width: Int, height: Int, frames: Int, fps: Int, audio: Bool?,
        firstFrame: String? = nil, lastFrame: String? = nil, clips: [EngineClipTarget], preview: Bool? = nil,
        videoDecoder: String? = nil, steps: Int? = nil, lightning: Bool? = nil, references: [String]? = nil
    ) {
        self.references = references
        self.cmd = "generate"
        self.id = id
        self.family = family.rawValue
        self.steps = steps
        self.lightning = lightning
        self.weights = weights
        self.prompt = prompt
        self.width = width
        self.height = height
        self.frames = frames
        self.fps = fps
        self.audio = audio
        self.firstFrame = firstFrame
        self.lastFrame = lastFrame
        self.clips = clips
        self.preview = preview
        self.videoDecoder = videoDecoder
    }

    public func toJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}

// MARK: - Time estimate

/// Time estimate for one LTX-2.5 clip from the measured stage seconds of `src/engine/FOOTPRINTS.md` ("Warm engine and faster
/// decode": q8, 121 frames, with sound, single runs, M3 Ultra 96 GB, components resident). Two sizes were measured; each stage is
/// a power law of the full-size token count through both points, so the stage figures are exact at 768x512 and 1344x768 and
/// interpolated elsewhere. For a warm engine (the first request after an idle unload is ~10 s longer). Always shown with `~`.
public enum LTXEstimate {
    struct Stage { var small: Double; var large: Double }
    // 768x512 (6144 tokens at stage 2) and 1344x768 (16128 tokens).
    static let smallTokens = 6144.0
    static let largeTokens = 16128.0
    /// Prompt encoding with the text encoder resident.
    static let loadSeconds = 2.4
    static let stage1 = Stage(small: 24.6, large: 62.5)
    static let upscale = Stage(small: 0.3, large: 0.8)
    static let stage2 = Stage(small: 36.8, large: 118.8)
    static let audio = Stage(small: 0.8, large: 0.8)
    static let decode = Stage(small: 7.2, large: 25.6)

    /// Latent tokens of the full-size stage: (w/32) x (h/32) x ((frames - 1)/8 + 1).
    public static func tokens(width: Int, height: Int, frames: Int) -> Double {
        Double(width / 32) * Double(height / 32) * Double((frames - 1) / 8 + 1)
    }

    private static func scaled(_ s: Stage, _ tokens: Double) -> Double {
        guard s.large > s.small else { return s.small }
        let exponent = log(s.large / s.small) / log(largeTokens / smallTokens)
        return s.small * pow(tokens / smallTokens, exponent)
    }

    /// Seconds for one clip (prompt encoding included, models resident), or `nil` for a request that is not a valid LTX canvas.
    public static func seconds(width: Int, height: Int, frames: Int, audio withAudio: Bool = true) -> Double? {
        guard width >= 64, height >= 64, frames >= 9 else { return nil }
        let t = tokens(width: width, height: height, frames: frames)
        var total = loadSeconds + scaled(stage1, t) + scaled(upscale, t) + scaled(stage2, t) + scaled(decode, t)
        if withAudio { total += scaled(audio, t) }
        return total
    }
}
