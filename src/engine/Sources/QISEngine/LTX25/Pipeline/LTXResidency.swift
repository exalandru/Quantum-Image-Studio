import Foundation
import MLX

/// Models kept in memory between requests (brief P4, part A).
///
/// Only a store model at 8, 6 or 4 bits is resident: Gemma + connectors + DiT + VAEs + upsampler + vocoder together
/// are ~44 GB (q8) and fit with margin on a 96 GB machine. The bf16 official snapshot keeps the old rule (load,
/// encode, free): bf16 Gemma + DiT do not fit together with margin.
/// The pipeline fills the slots; the owner (the server's runner) calls `release()` on `unload`, on memory pressure,
/// and the pipeline itself calls `activate(for:)`, which drops everything when the model files change.
public final class LTXResidency {
    /// Identity of what is resident (`ltx25-q8`), nil when nothing is.
    public private(set) var model: String?
    var fingerprint: String?

    var gemma: GemmaEncoder?
    var conditioner: TextConditioner?
    var dit: LTXDiT?
    var upsampler: LatentUpsampler?
    var videoDecoder: VideoDecoder?
    var diffusionDecoder: DiffusionVideoDecoder?
    var videoEncoder: VideoEncoder?
    var audioDecoder: AudioVAEDecoder?
    var vocoder: Vocoder?

    public init() {}

    /// Only store models published at 8, 6 or 4 bits are kept (see above); the official bf16 snapshot is not.
    public static func isEligible(_ source: LTXSource) -> Bool {
        !source.official && (source.bits == 8 || source.bits == 6 || source.bits == 4)
    }

    /// `model` is the name announced in the `resident` event (`ltx25-q8`); the fingerprint changes with the job's files.
    public static func identity(_ source: LTXSource) -> (model: String, fingerprint: String)? {
        guard isEligible(source) else { return nil }
        return ("ltx25-q\(source.bits)", "\(source.files.signature)|\(source.videoVAESignature)|\(source.bits)|\(source.groupSize)")
    }

    /// Makes `source` the resident model: when another set of files / precision was resident everything is released first.
    func activate(for source: LTXSource) {
        guard let id = Self.identity(source) else { return }
        if fingerprint != id.fingerprint { release() }
        fingerprint = id.fingerprint
        model = id.model
    }

    /// True when the DiT (the part that dominates the load time) is resident for `source`.
    public func isResident(for source: LTXSource) -> Bool {
        guard let id = Self.identity(source) else { return false }
        return fingerprint == id.fingerprint && dit != nil
    }

    /// True when any component is held.
    public var hasComponents: Bool {
        gemma != nil || conditioner != nil || dit != nil || upsampler != nil || videoDecoder != nil || diffusionDecoder != nil || videoEncoder != nil
            || audioDecoder != nil || vocoder != nil
    }

    /// Drops every component and returns the buffers to the system.
    public func release() {
        gemma = nil; conditioner = nil; dit = nil; upsampler = nil; videoDecoder = nil; diffusionDecoder = nil; videoEncoder = nil
        audioDecoder = nil; vocoder = nil
        model = nil; fingerprint = nil
        Memory.clearCache()
    }

    /// The decoder of `kind` is about to be used: the other one is dropped (one video decoder resident at a time).
    func prepareVideoDecoder(_ kind: LTXVideoDecoderKind) {
        switch kind {
        case .diffusion: if videoDecoder != nil { videoDecoder = nil; Memory.clearCache() }
        case .conv: if diffusionDecoder != nil { diffusionDecoder = nil; Memory.clearCache() }
        }
    }

    /// Active MLX memory (bytes) while components are resident.
    public var activeBytes: Int { Memory.activeMemory }
}

/// One resident LTX model: the pipeline together with the component slots it fills. The engine's `FamilyResidency` holds it and
/// releases the components through `ResidentReleasable` when the family is replaced, unloaded or under memory pressure.
public final class LTXResidentModel: ResidentReleasable {
    public let source: LTXSource
    public let residency: LTXResidency
    public let pipeline: LTXDistilledPipeline

    public init(source: LTXSource) {
        self.source = source
        residency = LTXResidency()
        pipeline = LTXDistilledPipeline(source: source, residency: LTXResidency.isEligible(source) ? residency : nil)
    }

    public func releaseResidentComponents() { residency.release() }
}
