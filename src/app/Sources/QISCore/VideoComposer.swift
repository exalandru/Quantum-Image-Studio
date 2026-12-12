import Foundation

/// The Video composer's state as the core sees it: everything a clip request is made of, before it is queued. The UI binds to it;
/// "Turn to video" and "Reuse settings" build it from library items; `makeGeneration` turns it into the queued row.
public struct VideoComposerState: Equatable, Sendable {
    public var modelID: String
    public var prompt: String
    public var aspect: VideoAspect
    /// Index into `spec.sizes` (0 = the largest).
    public var sizeIndex: Int
    public var durationSeconds: Int
    public var sound: Bool
    /// Clips per prompt (one per seed), 1...8.
    public var clipCount: Int
    /// First and last frame: filenames in `images/` (`ContextInputs`, or any library image).
    public var firstFrame: String?
    public var lastFrame: String?
    /// SkyReels R2V: the reference images (filenames in `images/`), 1...4: the subject to keep. Empty for every other model.
    public var references: [String]
    /// The seed of the first clip (the others follow); nil = the queue draws one.
    public var seed: Int64?
    /// The LTX decoder the next clip request asks for (per job; captured into the job at Generate). Default Fast.
    public var decoder: LTXVideoDecoderPreference
    /// Enhance (✨): the job rewrites the prompt with the local rewriter before generating.
    public var enhance: Bool

    public init(
        modelID: String = VideoCatalogue.defaultModelID,
        prompt: String = "",
        aspect: VideoAspect = .wide,
        sizeIndex: Int = 0,
        durationSeconds: Int? = nil,
        sound: Bool = true,
        clipCount: Int = 1,
        firstFrame: String? = nil,
        lastFrame: String? = nil,
        references: [String] = [],
        seed: Int64? = nil,
        decoder: LTXVideoDecoderPreference = .fast,
        enhance: Bool = false
    ) {
        self.modelID = modelID
        self.prompt = prompt
        self.aspect = aspect
        self.sizeIndex = sizeIndex
        self.durationSeconds = durationSeconds ?? VideoCatalogue.ltx25Spec.durations[0]
        self.sound = sound
        self.clipCount = clipCount
        self.firstFrame = firstFrame
        self.lastFrame = lastFrame
        self.references = references
        self.seed = seed
        self.decoder = decoder
        self.enhance = enhance
    }

    // MARK: Derived

    public var model: ModelEntry { VideoCatalogue.model(id: modelID) ?? VideoCatalogue.defaultModel }
    public var spec: VideoFamilySpec { VideoCatalogue.spec(for: model) ?? VideoCatalogue.ltx25Spec }

    /// Switches to another video model and brings everything its family does not accept back inside it: the size and duration choices of the new
    /// spec, no sound where the model makes none, no last frame where it takes none.
    public mutating func select(model id: String) {
        guard let m = VideoCatalogue.model(id: id), let sp = VideoCatalogue.spec(for: m) else { return }
        modelID = m.id
        sizeIndex = min(max(0, sizeIndex), sp.sizes.count - 1)
        if !sp.durations.contains(durationSeconds) { durationSeconds = sp.durations[0] }
        if !sp.supportsSound { sound = false }
        if !sp.supportsLastFrame { lastFrame = nil }
        if sp.maxReferences > 0 {
            // reference-image model: no first / last frame; a lone first frame (Turn to video) becomes the first reference
            if let f = firstFrame, references.isEmpty { references = [f] }
            firstFrame = nil
            lastFrame = nil
            references = Array(references.prefix(sp.maxReferences))
        } else {
            references = []
        }
        clipCount = min(clipCount, sp.maxClips)
    }
    public var sizePreset: VideoSizePreset { spec.sizes[min(max(0, sizeIndex), spec.sizes.count - 1)] }
    public var canvas: (width: Int, height: Int) { spec.canvas(aspect: aspect, size: sizePreset) }
    public var frames: Int { spec.frames(seconds: Double(durationSeconds)) }
    public var fps: Int { spec.fps }
    public var seconds: Double { spec.seconds(frames: frames) }

    /// What the request starts from: text, one frame, or a first and a last frame.
    public enum InputMode: String, Sendable { case text, image, firstLast, references }

    public var inputMode: InputMode {
        if !references.isEmpty { return .references }
        if lastFrame != nil { return .firstLast }
        return firstFrame != nil ? .image : .text
    }

    /// The generation `kind` stored for this request.
    public var kind: String {
        switch inputMode {
        case .text: return "txt2vid"
        case .image: return "img2vid"
        case .firstLast: return "flf2vid"
        case .references: return "ref2vid"
        }
    }

    /// `16:9 · 1344×768 · 5 s · sound`
    public var summary: String {
        let c = canvas
        return "\(aspect.rawValue) · \(c.width)×\(c.height) · \(durationSeconds) s · \(sound ? "sound" : "no sound")"
    }

    /// Estimate for one clip, to be shown with `~`.
    public var estimateSeconds: Double? {
        guard spec.engineFamily == .ltx25 else { return nil }     // no measured Wan estimate yet: nothing is promised
        let c = canvas
        return LTXEstimate.seconds(width: c.width, height: c.height, frames: frames, audio: sound)
    }

    /// Everything wrong or missing; empty = ready to queue.
    public var problems: [VideoProblem] {
        let c = canvas
        var p = spec.validate(
            prompt: prompt, width: c.width, height: c.height, frames: frames, fps: fps,
            firstFrame: firstFrame, lastFrame: lastFrame, clips: clipCount, references: references.count
        )
        if enhance && !spec.supportsEnhance {
            p.append(VideoProblem(code: .enhanceUnsupported, message: "Enhance has no prompts for \(spec.label) yet: switch it off"))
        }
        return p
    }

    /// The problem that keeps Generate disabled, with its note shown inline (never as the button's label). A missing prompt is not one:
    /// the empty prompt field is outlined when Generate is pressed, as in the image composer.
    public var blocker: VideoProblem? { problems.first { $0.code != .missingPrompt } }

    // MARK: From the library

    /// "Turn to video": the image becomes the first frame, its prompt (the one the user typed) the starting prompt, the canvas
    /// follows the image's aspect, the model is the default video model. Nothing is queued.
    public static func turnToVideo(from generation: Generation, image: StoredImage) -> VideoComposerState {
        VideoComposerState(
            prompt: generation.prompt,
            aspect: VideoAspect.nearest(width: image.width ?? generation.width, height: image.height ?? generation.height),
            firstFrame: image.filename
        )
    }

    /// "Reuse settings" of a video generation: prompt, canvas, duration, sound, decoder, frames and the first seed. `nil` for an image.
    public static func reusing(settingsOf generation: Generation) -> VideoComposerState? {
        guard generation.medium == .video else { return nil }
        let spec = VideoCatalogue.model(id: generation.modelID).flatMap { VideoCatalogue.spec(for: $0) } ?? VideoCatalogue.ltx25Spec
        let aspect = generation.params.aspect.flatMap(VideoAspect.init(rawValue:))
            ?? VideoAspect.nearest(width: generation.width, height: generation.height)
        let short = min(generation.width, generation.height)
        let sizeIndex = spec.sizes.indices.min { abs(spec.sizes[$0].shortEdge - short) < abs(spec.sizes[$1].shortEdge - short) } ?? 0
        let fps = generation.params.fps ?? spec.fps
        let seconds = Double(generation.params.frames ?? spec.frames(seconds: 5)) / Double(max(1, fps))
        let duration = spec.durations.min { abs(Double($0) - seconds) < abs(Double($1) - seconds) } ?? spec.durations[0]
        return VideoComposerState(
            modelID: VideoCatalogue.model(id: generation.modelID)?.id ?? VideoCatalogue.defaultModelID,
            prompt: generation.prompt,
            aspect: aspect,
            sizeIndex: sizeIndex,
            durationSeconds: duration,
            sound: generation.params.audio ?? true,
            clipCount: min(max(1, generation.n), spec.maxClips),
            firstFrame: generation.params.firstFrame ?? generation.contextImage,
            lastFrame: generation.params.lastFrame,
            references: spec.maxReferences > 0 ? (generation.params.referenceImages ?? []) : [],
            seed: generation.seeds.first,
            decoder: generation.params.effectiveVideoDecoder,
            enhance: generation.params.enhance ?? false
        )
    }

    /// "Reuse prompt": only the prompt the user typed (never the rewritten one) comes back.
    public mutating func reusePrompt(of generation: Generation) {
        prompt = generation.prompt
    }

    // MARK: To the queue

    public enum ComposeError: Error, LocalizedError, Equatable {
        case notReady(String)
        public var errorDescription: String? {
            switch self {
            case .notReady(let m): return m
            }
        }
    }

    /// The `queued` row for this request (not yet in the store): `medium: .video`, canvas, frames, fps, sound and frames in `params`,
    /// the first frame also as `contextImage` (so deleting clips keeps the input while something refers to it).
    public func makeGeneration(
        projectID: String, id: String = UUID().uuidString.lowercased(), groupID: String? = nil, createdAt: Double = Date().timeIntervalSince1970
    ) throws -> Generation {
        if let first = problems.first { throw ComposeError.notReady(first.message) }
        let c = canvas
        let seeds: [Int64] = seed.map { s in (0..<clipCount).map { s &+ Int64($0) } } ?? []
        return Generation(
            id: id,
            projectID: projectID,
            groupID: groupID ?? id,
            prompt: prompt,
            modelID: modelID,
            kind: kind,
            n: clipCount,
            width: c.width,
            height: c.height,
            steps: spec.totalSteps,
            params: GenerationParams(
                aspect: aspect.rawValue, referenceImages: references.isEmpty ? nil : references, enhance: enhance ? true : nil, frames: frames, fps: fps, audio: sound,
                firstFrame: firstFrame, lastFrame: lastFrame, videoDecoder: spec.engineFamily == .ltx25 ? decoder : nil
            ),
            seeds: seeds,
            contextImage: firstFrame,
            createdAt: createdAt,
            medium: .video
        )
    }
}
