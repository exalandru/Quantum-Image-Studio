import Foundation
import QISEngine

/// Protocol error codes defined in `PROTOCOL.md`.
enum ProtocolErrorCode: String {
    case busy = "busy"
    case invalid = "invalid"
    case weights = "weights"
    case `internal` = "internal"
}

/// Supported model families.
enum EngineFamily: String, CaseIterable {
    case krea2 = "krea2"
    case ideogram46 = "ideogram46"
    case h3image = "h3image"
    case qwen21 = "qwen21"
    case flux3 = "flux3"
    case anima = "anima"
    case fibo2 = "fibo2"
    case moss = "moss"
    /// Video family (LTX-2.5): `generate` writes `clips` (MP4), not `images`.
    case ltx25 = "ltx25"
    /// Video family (Wan 2.2: TI2V-5B, T2V-A14B, I2V-A14B; the variant is read from the model's files): `generate` writes `clips` (MP4).
    case wan22 = "wan22"

    static let allNames: [String] = allCases.map(\.rawValue)
}

/// One `(seed, out)` entry in a `generate` request's `images` array.
struct ImageTarget {
    let seed: UInt64
    let outPath: String
}

/// One `(seed, out, poster?)` entry in an `ltx25` `generate` request's `clips` array.
struct ClipTarget {
    let seed: UInt64
    let outPath: String
    /// Absolute `.jpg` path for the poster (frame 0, long edge <= 640 px); nil = no poster written.
    let posterPath: String?
}

/// The video part of an `ltx25` `generate` request.
struct VideoJob {
    let frames: Int
    let fps: Int
    let audio: Bool
    let firstFrame: URL?
    let lastFrame: URL?
    let clips: [ClipTarget]
    /// Job field `videoDecoder`; nil = the model's default (`LTXSource.resolveVideoDecoder`).
    var videoDecoder: LTXVideoDecoderKind? = nil
    /// `wan22` only: the 4-step Lightning schedule of the A14B models.
    var lightning: Bool = false
}

/// Weights specification for `generate`: the store job (`weights.models[]`, production) or an original snapshot (parity tests).
enum WeightsSpec: Equatable {
    case models(JobWeights)
    case original(root: String, textEncoder: String?, companion: String?)
}

/// Validated `generate` request parameters.
struct GenerateRequest {
    let id: String
    let family: EngineFamily
    let weights: WeightsSpec
    let prompt: String
    let negativePrompt: String?
    let width: Int
    let height: Int
    let images: [ImageTarget]
    let steps: Int
    let sampler: Krea2SchedulerKind
    let preset: String
    let variant: AnimaVariant?
    let fibo2Variant: Fibo2Variant?
    let minArea: Int
    let guidance: Float
    let initImage: QISInitImage?
    let references: [URL]
    let preview: Bool
    /// Krea 2 only: LoRAs applied at run time (`loras` of the job).
    let loras: [JobLoRA]
    /// `ltx25` only (`images` is empty then).
    let video: VideoJob?
    /// ADR 0008: when set, every output is scored after it is written and its `image` / `clip` event carries the verdict.
    var contentFilter: ContentFilterSpec? = nil
}

/// Validated `convert` request parameters.
///
/// On-device conversion (ADR 0006) reads the upstream files as a file map (logical path = path in the upstream repo) and writes
/// the converted components plus the converter's `qis-model.json` record into `out`.
struct ConvertRequest {
    let id: String
    let family: EngineFamily
    let files: ModelFiles
    let modelId: String?
    let sourceRepo: String?
    let sourceRevision: String?
    let bits: Int
    let outPath: String
}

/// Validated `rewrite` request parameters.
struct RewriteRequest {
    let id: String
    /// The single store model of the job: `stylus-4b` (the store) or `custom-rewriter`
    /// (a developer folder). The prompt format comes from the job's `model/stylus.json` marker, not from the id.
    let model: JobModel
    let target: RewriteTarget
    let prompt: String
    /// The clip length of a video target (`ltx25`); Stylus puts it in the `Target:` line (`ltx, 5 s`).
    let durationSeconds: Double?
    /// `wan22` only: the subject comes from reference images the rewriter cannot see (SkyReels R2V); the user turn carries
    /// `StylusPrompts.referenceSubjectInstruction`.
    let referenceSubject: Bool
}

/// Validated `check` request: score files that already exist (the app re-checks outputs it held), no generation.
struct CheckRequest {
    struct Item { let path: String; let frames: Int?; let fps: Int? }
    let id: String
    let spec: ContentFilterSpec
    let items: [Item]
}

/// Validation failure mapped to a protocol `error` event.
struct RequestValidationError: Error {
    let id: String?
    let code: ProtocolErrorCode
    let message: String
}

/// Thread-safe JSON-line event writer to stdout (serialized by one lock, flushed per line).
final class EventWriter {
    private let lock = NSLock()

    func emit(_ object: [String: Any]) {
        lock.lock()
        defer { lock.unlock() }
        guard var data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            logError("failed to serialize protocol event: \(object)")
            return
        }
        data.append(0x0A)
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < data.count {
                let n = Darwin.write(STDOUT_FILENO, base.advanced(by: written), data.count - written)
                if n <= 0 {
                    if errno == EINTR { continue }
                    break
                }
                written += n
            }
        }
    }

    func emitReady() {
        emit([
            "event": "ready",
            "protocol": 1,
            "pid": Int(getpid()),
            "families": EngineFamily.allNames,
        ])
    }

    func emitError(id: String?, code: ProtocolErrorCode, message: String, completed: [Int] = []) {
        var payload: [String: Any] = [
            "event": "error",
            "code": code.rawValue,
            "message": message,
        ]
        if let id {
            payload["id"] = id
        }
        if !completed.isEmpty {
            payload["completed"] = completed
        }
        emit(payload)
    }

    func emitCancelled(id: String, completed: [Int]? = nil) {
        var payload: [String: Any] = [
            "event": "cancelled",
            "id": id,
        ]
        if let completed {
            payload["completed"] = completed
        }
        emit(payload)
    }

    func emitConvertProgress(
        id: String,
        component: String,
        tensor: Int,
        tensors: Int,
        bytesWritten: Int64
    ) {
        emit([
            "event": "convert_progress",
            "id": id,
            "component": component,
            "tensor": tensor,
            "tensors": tensors,
            "bytesWritten": NSNumber(value: bytesWritten),
        ])
    }

    func emitConverted(
        id: String,
        out: String,
        bytes: Int64,
        seconds: Double,
        peakMemoryGB: Double
    ) {
        emit([
            "event": "converted",
            "id": id,
            "out": out,
            "bytes": NSNumber(value: bytes),
            "seconds": seconds,
            "peakMemoryGB": peakMemoryGB,
        ])
    }

    func emitChecked(id: String, results: [(path: String, verdict: ContentFilterVerdict)]) {
        emit([
            "event": "checked",
            "id": id,
            "results": results.map { ["path": $0.path, "contentFilter": $0.verdict.json] as [String: Any] },
        ])
    }

    func emitUnloaded() {
        emit(["event": "unloaded"])
    }

    func emitPipelineEvent(id: String, event: QISPipelineEvent) {
        switch event {
        case .loading(let component):
            emit([
                "event": "loading",
                "id": id,
                "component": component.rawValue,
            ])
        case .loaded(let component, let seconds):
            emit([
                "event": "loaded",
                "id": id,
                "component": component.rawValue,
                "seconds": seconds,
            ])
        case .stage(let stage):
            emit([
                "event": "stage",
                "id": id,
                "stage": stage.rawValue,
            ])
        case .step(let image, let step, let steps, let seconds):
            emit([
                "event": "step",
                "id": id,
                "image": image,
                "step": step,
                "steps": steps,
                "seconds": seconds,
            ])
        }
    }

    func emitPreview(
        id: String,
        image: Int,
        step: Int,
        steps: Int,
        path: String
    ) {
        emit([
            "event": "preview",
            "id": id,
            "image": image,
            "step": step,
            "steps": steps,
            "path": path,
        ])
    }

    func emitImage(
        id: String,
        image: Int,
        seed: UInt64,
        out: String,
        seconds: Double,
        contentFilter: ContentFilterVerdict? = nil
    ) {
        var o: [String: Any] = [
            "event": "image",
            "id": id,
            "image": image,
            "seed": NSNumber(value: seed),
            "out": out,
            "seconds": seconds,
        ]
        if let contentFilter { o["contentFilter"] = contentFilter.json }
        emit(o)
    }

    func emitDone(
        id: String,
        width: Int,
        height: Int,
        seconds: Double,
        peakMemoryGB: Double
    ) {
        emit([
            "event": "done",
            "id": id,
            "width": width,
            "height": height,
            "seconds": seconds,
            "peakMemoryGB": peakMemoryGB,
        ])
    }

    func emitComponentLoading(id: String, component: String) {
        emit([
            "event": "loading",
            "id": id,
            "component": component,
        ])
    }

    func emitComponentLoaded(id: String, component: String, seconds: Double) {
        emit([
            "event": "loaded",
            "id": id,
            "component": component,
            "seconds": seconds,
        ])
    }

    func emitRewriteDone(
        id: String,
        target: RewriteTarget,
        output: String,
        seconds: Double,
        peakMemoryGB: Double,
        promptTokens: Int,
        generationTokens: Int,
        retried: Bool
    ) {
        var payload: [String: Any] = [
            "event": "done",
            "id": id,
            "seconds": seconds,
            "peakMemoryGB": peakMemoryGB,
            "promptTokens": promptTokens,
            "generationTokens": generationTokens,
            "retried": retried,
        ]
        if target == .ideogram46 {
            payload["caption"] = output
        } else {
            payload["prompt"] = output
        }
        emit(payload)
    }
}

func logError(_ message: String) {
    fputs("qis-engine: \(message)\n", stderr)
}

// MARK: - Strict JSON number helpers

func parseStrictInt(_ value: Any?) -> Int? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    let d = num.doubleValue
    guard d.isFinite, d.rounded(.towardZero) == d, d >= Double(Int.min), d <= Double(Int.max) else {
        return nil
    }
    return num.intValue
}

func parseStrictUInt64(_ value: Any?) -> UInt64? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    // Reject negative numbers and non-integers.
    let d = num.doubleValue
    if d < 0 || !d.isFinite || d.rounded(.towardZero) != d {
        return nil
    }
    return num.uint64Value
}

func parseStrictDouble(_ value: Any?) -> Double? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    let d = num.doubleValue
    guard d.isFinite else { return nil }
    return d
}

// MARK: - Request parsing & validation

enum RequestValidator {
    static func parseAndValidateGenerate(_ obj: [String: Any]) throws -> GenerateRequest {
        // The filter object is checked first: a malformed one is refused before any weight path is looked at.
        var filter: ContentFilterSpec?
        if let id = obj["id"] as? String, !id.isEmpty { filter = try parseContentFilter(obj, id: id) }
        var req = try parseAndValidateGenerateFamily(obj)
        req.contentFilter = filter
        return req
    }

    /// `check`: `{"cmd":"check","id":…,"contentFilter":{weights,threshold?},"files":[{"path":abs,"frames":n?,"fps":n?}]}`.
    /// A file with `frames` is a clip (sampled frames), otherwise an image.
    static func parseAndValidateCheck(_ obj: [String: Any]) throws -> CheckRequest {
        guard let id = obj["id"] as? String, !id.isEmpty else {
            throw RequestValidationError(id: nil, code: .invalid, message: "check requires a non-empty string field 'id'")
        }
        guard let spec = try parseContentFilter(obj, id: id) else {
            throw RequestValidationError(id: id, code: .invalid, message: "check requires a 'contentFilter' object")
        }
        guard let raw = obj["files"] as? [[String: Any]], !raw.isEmpty else {
            throw RequestValidationError(id: id, code: .invalid, message: "check requires a non-empty 'files' array")
        }
        let items: [CheckRequest.Item] = try raw.map { f in
            guard let p = f["path"] as? String, p.hasPrefix("/") else {
                throw RequestValidationError(id: id, code: .invalid, message: "check files[].path must be an absolute path")
            }
            return CheckRequest.Item(path: p, frames: (f["frames"] as? NSNumber)?.intValue, fps: (f["fps"] as? NSNumber)?.intValue)
        }
        return CheckRequest(id: id, spec: spec, items: items)
    }

    /// `contentFilter`: `{"weights": "<abs path>", "threshold": 0.5?}` (optional; absent = the app did not ask for a verdict).
    static func parseContentFilter(_ obj: [String: Any], id: String) throws -> ContentFilterSpec? {
        guard let raw = obj["contentFilter"] else { return nil }
        guard let o = raw as? [String: Any], let w = o["weights"] as? String, w.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "contentFilter must be an object with an absolute string 'weights'")
        }
        var threshold = ContentFilterSpec.defaultThreshold
        if let t = o["threshold"] {
            guard let d = parseStrictDouble(t), d > 0, d <= 1 else {
                throw RequestValidationError(id: id, code: .invalid, message: "contentFilter.threshold must be a number in (0, 1]")
            }
            threshold = Float(d)
        }
        return ContentFilterSpec(weights: w, threshold: threshold)
    }

    private static func parseAndValidateGenerateFamily(_ obj: [String: Any]) throws -> GenerateRequest {
        guard let id = obj["id"] as? String, !id.isEmpty else {
            throw RequestValidationError(
                id: nil,
                code: .invalid,
                message: "generate requires a non-empty string field 'id'"
            )
        }

        if obj["seed"] != nil || obj["out"] != nil {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "legacy 'seed'/'out' fields are not supported; use 'images'"
            )
        }

        guard let familyRaw = obj["family"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'family'")
        }
        guard let family = EngineFamily(rawValue: familyRaw) else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "unknown family '\(familyRaw)' (expected one of: \(EngineFamily.allNames.joined(separator: ", ")))"
            )
        }

        guard let weights = obj["weights"] as? [String: Any] else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required object field 'weights'")
        }
        let weightsSpec: WeightsSpec
        if weights["models"] != nil || weights["converted"] != nil {
            do {
                weightsSpec = .models(try JobWeights.parse(weights))
            } catch let error as JobWeightsError {
                throw RequestValidationError(id: id, code: .invalid, message: error.message)
            }
        } else if let root = weights["root"] as? String, !root.isEmpty {
            guard root.hasPrefix("/") else {
                throw RequestValidationError(id: id, code: .invalid, message: "weights.root must be an absolute path")
            }
            var textEncoderPath: String?
            if let rawTE = weights["textEncoder"] {
                guard let te = rawTE as? String, !te.isEmpty, te.hasPrefix("/") else {
                    throw RequestValidationError(id: id, code: .invalid, message: "weights.textEncoder must be an absolute path string")
                }
                textEncoderPath = te
            }
            var companionPath: String?
            if let rawComp = weights["companion"] {
                guard let comp = rawComp as? String, !comp.isEmpty, comp.hasPrefix("/") else {
                    throw RequestValidationError(id: id, code: .invalid, message: "weights.companion must be an absolute path string")
                }
                companionPath = comp
            }
            if let rawTok = weights["tokenizer"] {
                // LTX-2.5 parity form only: the licensed tokenizer files next to the official snapshot.
                guard family == .ltx25, let tok = rawTok as? String, !tok.isEmpty, tok.hasPrefix("/") else {
                    throw RequestValidationError(id: id, code: .invalid, message: "weights.tokenizer is an absolute path string, only for family 'ltx25'")
                }
                companionPath = tok
            }
            weightsSpec = .original(root: root, textEncoder: textEncoderPath, companion: companionPath)
        } else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "weights requires 'models': [{modelId, variant, bits, groupSize, files}] (or 'root' for the parity form)"
            )
        }

        guard let prompt = obj["prompt"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'prompt'")
        }

        if family == .ltx25 {
            return try parseAndValidateLTX25(obj, id: id, weights: weightsSpec, prompt: prompt)
        }
        if family == .wan22 {
            return try parseAndValidateWan22(obj, id: id, weights: weightsSpec, prompt: prompt)
        }

        guard let width = parseStrictInt(obj["width"]),
              let height = parseStrictInt(obj["height"])
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing or invalid integer fields 'width'/'height'")
        }

        guard let rawImages = obj["images"] as? [Any] else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing or invalid array field 'images'")
        }
        guard !rawImages.isEmpty, rawImages.count <= 16 else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "images must contain between 1 and 16 entries, got \(rawImages.count)"
            )
        }

        var images: [ImageTarget] = []
        images.reserveCapacity(rawImages.count)
        var seenOutPaths = Set<String>()
        for (idx, rawEntry) in rawImages.enumerated() {
            guard let entry = rawEntry as? [String: Any] else {
                throw RequestValidationError(id: id, code: .invalid, message: "images[\(idx)] must be an object")
            }
            guard let seed = parseStrictUInt64(entry["seed"]) else {
                throw RequestValidationError(id: id, code: .invalid, message: "images[\(idx)].seed must be a uint64")
            }
            guard let outPath = entry["out"] as? String,
                  outPath.hasPrefix("/"),
                  outPath.hasSuffix(".png"),
                  !outPath.hasSuffix("/.png")
            else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "images[\(idx)].out must be an absolute '.png' path"
                )
            }
            let normalized = URL(fileURLWithPath: outPath).standardizedFileURL.path
            guard seenOutPaths.insert(normalized).inserted else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "duplicate output path in images: \(outPath)"
                )
            }
            images.append(ImageTarget(seed: seed, outPath: outPath))
        }

        // Family-specific parameter & dimension validation (derived from each pipeline/latent creator).
        var steps: Int = switch family {
        case .qwen21: Qwen21Constants.defaultSteps
        case .flux3: Flux3Constants.defaultSteps
        case .anima: AnimaVariant.aesthetic.defaultSteps
        case .fibo2: Fibo2Variant.dev.defaultSteps
        case .moss: MossConstants.defaultSteps
        default: 8
        }
        var sampler: Krea2SchedulerKind = .erSDE
        var preset = "V4_DEFAULT_20"
        var variant: AnimaVariant? = nil
        var fibo2Variant: Fibo2Variant? = nil
        var minArea = H3ImageConstants.defaultMinGenerationArea
        var negativePrompt: String? = nil
        var guidance: Float = Qwen21Constants.defaultGuidance

        if family != .qwen21 && family != .anima && family != .fibo2 && family != .moss {
            if obj["negativePrompt"] != nil {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'negativePrompt' is only supported for families 'qwen21', 'anima', 'fibo2', and 'moss'"
                )
            }
            if obj["guidance"] != nil {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'guidance' is only supported for families 'qwen21', 'anima', 'fibo2', and 'moss'"
                )
            }
        }
        if family != .anima && family != .fibo2 && obj["variant"] != nil {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "'variant' is only supported for families 'anima' and 'fibo2'"
            )
        }

        switch family {
        case .ltx25:
            // Handled before this point (`parseAndValidateLTX25`).
            throw RequestValidationError(id: id, code: .internal, message: "ltx25 is validated as a video job")

        case .wan22:
            throw RequestValidationError(id: id, code: .internal, message: "wan22 is validated as a video job")

        case .krea2:
            if width < 8 || height < 8 || width % 8 != 0 || height % 8 != 0 {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "krea2 width and height must be >= 8 and multiples of 8, got \(width)x\(height)"
                )
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps), parsedSteps >= 1 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "krea2 steps must be an integer >= 1")
                }
                steps = parsedSteps
            }
            if let rawSampler = obj["sampler"] {
                guard let s = rawSampler as? String, let parsedSampler = Krea2SchedulerKind(rawValue: s) else {
                    throw RequestValidationError(id: id, code: .invalid, message: "krea2 sampler must be 'er_sde' or 'euler'")
                }
                sampler = parsedSampler
            }

        case .ideogram46:
            // Sizes (each side 256...8192, <= 4096 x 4096 pixels, ratio <= 6:1, multiples of 16) and the reference token budget are
            // checked once the references are known, below. No `negativePrompt` / `guidance` (rejected above), no `init`, no `steps`
            // (the preset sets 12).
            if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw RequestValidationError(id: id, code: .invalid, message: "ideogram46 prompt must not be empty")
            }
            do {
                try Ideogram46Caption.validate(prompt)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            preset = Ideogram46SamplerPreset.defaultName
            if let rawPreset = obj["preset"] {
                guard let p = rawPreset as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "ideogram46 preset must be a string")
                }
                do {
                    preset = try Ideogram46SamplerPreset.named(p).name
                } catch {
                    throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
                }
            }
            if obj["steps"] != nil {
                throw RequestValidationError(id: id, code: .invalid, message: "'steps' is not supported for 'ideogram46' (the preset sets the 12 steps)")
            }

        case .h3image:
            if width <= 0 || height <= 0 {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "h3image width and height must be > 0, got \(width)x\(height)"
                )
            }
            if let rawMinArea = obj["minArea"] {
                guard let parsedMinArea = parseStrictInt(rawMinArea), parsedMinArea >= 1024 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "h3image minArea must be an integer >= 1024")
                }
                minArea = parsedMinArea
            }

        case .qwen21:
            do {
                try Qwen21LatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps), parsedSteps >= 1 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "qwen21 steps must be an integer >= 1")
                }
                steps = parsedSteps
            }
            if let rawNeg = obj["negativePrompt"] {
                guard let neg = rawNeg as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "qwen21 negativePrompt must be a string")
                }
                negativePrompt = neg
            }
            if let rawGuidance = obj["guidance"] {
                guard let parsedGuidance = parseStrictDouble(rawGuidance), parsedGuidance >= 0.0 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "qwen21 guidance must be a finite number >= 0")
                }
                guidance = Float(parsedGuidance)
            }

        case .flux3:
            do {
                try Flux3LatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps), parsedSteps >= 1 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "flux3 steps must be an integer >= 1")
                }
                steps = parsedSteps
            }

        case .anima:
            guard let rawVariant = obj["variant"] as? String,
                  let parsedVariant = AnimaVariant(rawValue: rawVariant)
            else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "anima requires 'variant' ('aesthetic' or 'turbo')"
                )
            }
            variant = parsedVariant
            steps = parsedVariant.defaultSteps
            guidance = parsedVariant.defaultGuidance
            do {
                try AnimaLatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps), parsedSteps >= 1 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "anima steps must be an integer >= 1")
                }
                steps = parsedSteps
            }
            if let rawNeg = obj["negativePrompt"] {
                guard let neg = rawNeg as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "anima negativePrompt must be a string")
                }
                negativePrompt = neg
            }
            if let rawGuidance = obj["guidance"] {
                guard let parsedGuidance = parseStrictDouble(rawGuidance), parsedGuidance >= 0.0 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "anima guidance must be a finite number >= 0")
                }
                guidance = Float(parsedGuidance)
            }

        case .fibo2:
            guard let rawVariant = obj["variant"] as? String,
                  let parsedVariant = Fibo2Variant(rawValue: rawVariant)
            else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "fibo2 requires 'variant' ('dev' or 'turbo')"
                )
            }
            fibo2Variant = parsedVariant
            steps = parsedVariant.defaultSteps
            guidance = parsedVariant.defaultGuidance
            do {
                try Fibo2LatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps), parsedSteps >= 1 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "fibo2 steps must be an integer >= 1")
                }
                steps = parsedSteps
            }
            if let rawNeg = obj["negativePrompt"] {
                guard let neg = rawNeg as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "fibo2 negativePrompt must be a string")
                }
                negativePrompt = neg
            }
            if let rawGuidance = obj["guidance"] {
                guard let parsedGuidance = parseStrictDouble(rawGuidance), parsedGuidance >= 0.0 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "fibo2 guidance must be a finite number >= 0")
                }
                guidance = Float(parsedGuidance)
            }

        case .moss:
            steps = MossConstants.defaultSteps
            guidance = MossConstants.defaultGuidance
            do {
                try MossLatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if let rawSteps = obj["steps"] {
                guard let parsedSteps = parseStrictInt(rawSteps),
                      parsedSteps >= MossConstants.minSteps,
                      parsedSteps <= MossConstants.maxSteps
                else {
                    throw RequestValidationError(
                        id: id,
                        code: .invalid,
                        message: "moss steps must be an integer in \(MossConstants.minSteps)...\(MossConstants.maxSteps)"
                    )
                }
                steps = parsedSteps
            }
            if let rawNeg = obj["negativePrompt"] {
                guard let neg = rawNeg as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "moss negativePrompt must be a string")
                }
                negativePrompt = neg
            }
            if let rawGuidance = obj["guidance"] {
                guard let parsedGuidance = parseStrictDouble(rawGuidance), parsedGuidance >= 0.0 else {
                    throw RequestValidationError(id: id, code: .invalid, message: "moss guidance must be a finite number >= 0")
                }
                guidance = Float(parsedGuidance)
            }
        }

        var initImage: QISInitImage? = nil
        if let rawInit = obj["init"] {
            guard family == .krea2 || family == .anima else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'init' (image-to-image) is only supported for families 'krea2' and 'anima', not '\(family.rawValue)'"
                )
            }
            guard let initObj = rawInit as? [String: Any] else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'init' must be an object with 'image' and 'strength'"
                )
            }
            guard let imagePath = initObj["image"] as? String, !imagePath.isEmpty, imagePath.hasPrefix("/") else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "init.image must be an absolute path string"
                )
            }
            guard FileManager.default.fileExists(atPath: imagePath) else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "init.image file not found: \(imagePath)"
                )
            }
            guard let strength = parseStrictDouble(initObj["strength"]), strength >= 0.0, strength <= 1.0 else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "init.strength must be a finite number in [0, 1]"
                )
            }
            initImage = QISInitImage(imageURL: URL(fileURLWithPath: imagePath), strength: strength)
        }

        var references: [URL] = []
        if let rawRefs = obj["references"] {
            guard initImage == nil else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'references' cannot be combined with 'init'"
                )
            }
            let maxRefs: Int
            switch family {
            case .qwen21:
                maxRefs = Qwen21Constants.maxReferenceImages
            case .flux3:
                maxRefs = Flux3Constants.maxReferenceImages
            case .fibo2:
                maxRefs = Fibo2Constants.maxReferenceImages
            case .ideogram46:
                // No count limit: the model's limit is a token budget (20 480, checked below). The array bound is the number of
                // smallest references (256 x 256 = 8 x 8 tokens) that fit in it.
                maxRefs = Ideogram46Limits.default.maxReferenceTokens / 64
            case .krea2, .h3image, .anima, .moss, .ltx25, .wan22:
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'references' (reference-image editing) is only supported for families 'qwen21', 'flux3', 'fibo2', and 'ideogram46', not '\(family.rawValue)'"
                )
            }
            guard let refArray = rawRefs as? [Any] else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'references' must be an array of absolute PNG file paths"
                )
            }
            guard !refArray.isEmpty, refArray.count <= maxRefs else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'references' for '\(family.rawValue)' must contain between 1 and \(maxRefs) paths, got \(refArray.count)"
                )
            }
            references.reserveCapacity(refArray.count)
            for (idx, rawPath) in refArray.enumerated() {
                guard let path = rawPath as? String, !path.isEmpty, path.hasPrefix("/") else {
                    throw RequestValidationError(
                        id: id,
                        code: .invalid,
                        message: "references[\(idx)] must be an absolute path string"
                    )
                }
                guard FileManager.default.fileExists(atPath: path) else {
                    throw RequestValidationError(
                        id: id,
                        code: .invalid,
                        message: "references[\(idx)] file not found: \(path)"
                    )
                }
                references.append(URL(fileURLWithPath: path))
            }
        }

        if family == .ideogram46 {
            // Output size rules and the reference token budget, before anything is loaded.
            do {
                let sizes = try references.map { try Ideogram46ReferenceImages.pixelSize(of: $0) }
                try Ideogram46Sizes.checkSizes(references: sizes, width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
        }

        var preview = false
        if let rawPreview = obj["preview"] {
            guard let num = rawPreview as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
                throw RequestValidationError(id: id, code: .invalid, message: "'preview' must be a boolean")
            }
            preview = num.boolValue
        }

        var loras: [JobLoRA] = []
        if let rawLoras = obj["loras"] {
            guard family == .krea2 else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'loras' is only supported for family 'krea2', not '\(family.rawValue)'"
                )
            }
            var reserved = Set<String>()
            if case .models(let jobWeights) = weightsSpec { reserved = Set(jobWeights.models.map(\.modelId)) }
            do {
                loras = try JobLoRA.parse(rawLoras, reservedModelIds: reserved)
            } catch let error as JobWeightsError {
                throw RequestValidationError(id: id, code: .invalid, message: error.message)
            }
            for lora in loras {
                do {
                    _ = try lora.files.url(Krea2LoRASpec.weightsLogicalPath)
                } catch {
                    throw RequestValidationError(id: id, code: .weights, message: "lora \(lora.modelId): \(error)")
                }
            }
        }

        // Validate weights directory and required files before loading anything.
        switch weightsSpec {
        case .models(let jobWeights):
            try validateModelWeights(id: id, family: family, weights: jobWeights, animaVariant: variant)
        case .original(let root, let textEncoderPath, let companionPath):
            try validateWeights(id: id, family: family, root: root, textEncoderPath: textEncoderPath, companionPath: companionPath)
        }

        return GenerateRequest(
            id: id,
            family: family,
            weights: weightsSpec,
            prompt: prompt,
            negativePrompt: negativePrompt,
            width: width,
            height: height,
            images: images,
            steps: steps,
            sampler: sampler,
            preset: preset,
            variant: variant,
            fibo2Variant: fibo2Variant,
            minArea: minArea,
            guidance: guidance,
            initImage: initImage,
            references: references,
            preview: preview,
            loras: loras,
            video: nil
        )
    }

    static func parseAndValidateConvert(_ obj: [String: Any]) throws -> ConvertRequest {
        guard let id = obj["id"] as? String, !id.isEmpty else {
            throw RequestValidationError(
                id: nil,
                code: .invalid,
                message: "convert requires a non-empty string field 'id'"
            )
        }

        guard let familyRaw = obj["family"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'family'")
        }
        guard let family = EngineFamily(rawValue: familyRaw) else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "unknown family '\(familyRaw)' (expected one of: \(EngineFamily.allNames.joined(separator: ", ")))"
            )
        }

        guard let qisFamily = QISModelFamily(rawValue: family.rawValue) else {
            throw RequestValidationError(id: id, code: .invalid, message: "unknown family '\(family.rawValue)'")
        }
        guard QISModelConverter.fileMapRequirements(for: qisFamily) != nil else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "convert only supports the on-device families 'h3image' and 'anima'; '\(family.rawValue)' is published ready-made"
            )
        }
        if obj["variant"] != nil {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "convert takes no 'variant' (anima converts both transformers in one run, h3image has one)"
            )
        }

        guard let weights = obj["weights"] as? [String: Any],
              let rawFiles = weights["files"] as? [String: Any], !rawFiles.isEmpty
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "convert requires 'weights.files': {upstreamPath: absolutePath}")
        }
        guard weights.count == 1 else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "convert takes only 'weights.files' (the directory forms 'root'/'textEncoder'/'companion' are gone)"
            )
        }
        var fileMap: [String: URL] = [:]
        for (k, v) in rawFiles {
            guard !k.isEmpty, !k.hasPrefix("/"), !k.split(separator: "/").contains(where: { $0 == ".." || $0 == "." }) else {
                throw RequestValidationError(id: id, code: .invalid, message: "weights.files key \(k) is not an upstream path")
            }
            guard let path = v as? String, path.hasPrefix("/") else {
                throw RequestValidationError(id: id, code: .invalid, message: "weights.files[\(k)] must be an absolute path")
            }
            fileMap[k] = URL(fileURLWithPath: path)
        }
        let files = ModelFiles(fileMap)

        func optionalString(_ key: String) throws -> String? {
            guard let raw = obj[key] else { return nil }
            guard let str = raw as? String, !str.isEmpty else {
                throw RequestValidationError(id: id, code: .invalid, message: "convert '\(key)' must be a non-empty string")
            }
            return str
        }
        let modelId = try optionalString("modelId")
        let sourceRepo = try optionalString("sourceRepo")
        let sourceRevision = try optionalString("sourceRevision")

        let allowedBits = QISQuantizationPredicate.supportedBits(for: qisFamily)
        guard let bits = parseStrictInt(obj["bits"]),
              allowedBits.contains(bits)
        else {
            let list = allowedBits.sorted(by: >).map(String.init).joined(separator: ", ")
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "convert 'bits' for family '\(family.rawValue)' must be one of: \(list)"
            )
        }

        guard let outPath = obj["out"] as? String, !outPath.isEmpty, outPath.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "convert 'out' must be an absolute directory path")
        }

        do {
            try QISModelConverter.validateFileMap(family: qisFamily, files: files)
        } catch {
            throw RequestValidationError(id: id, code: .weights, message: "\(error)")
        }

        return ConvertRequest(
            id: id,
            family: family,
            files: files,
            modelId: modelId,
            sourceRepo: sourceRepo,
            sourceRevision: sourceRevision,
            bits: bits,
            outPath: outPath
        )
    }

    static func parseAndValidateRewrite(_ obj: [String: Any]) throws -> RewriteRequest {
        guard let id = obj["id"] as? String, !id.isEmpty else {
            throw RequestValidationError(
                id: nil,
                code: .invalid,
                message: "rewrite requires a non-empty string field 'id'"
            )
        }

        let jobWeights = try parseStoreWeights(id: id, obj["weights"], what: "rewrite")
        guard jobWeights.models.count == 1 else {
            throw RequestValidationError(id: id, code: .invalid, message: "rewrite takes exactly one weights.models entry")
        }
        let rewriteModel = jobWeights.models[0]
        guard PromptRewriterSession.acceptedModelIds.contains(rewriteModel.modelId) else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "rewrite model '\(rewriteModel.modelId)' is not a rewriter (expected one of: \(PromptRewriterSession.acceptedModelIds.joined(separator: ", ")))"
            )
        }

        guard let targetRaw = obj["target"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'target'")
        }
        guard let target = RewriteTarget(rawValue: targetRaw) else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "unknown rewrite target '\(targetRaw)' (expected one of: \(RewriteTarget.allNames.joined(separator: ", ")))"
            )
        }

        guard let prompt = obj["prompt"] as? String,
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "rewrite requires a non-empty string field 'prompt'")
        }

        var durationSeconds: Double?
        if let raw = obj["durationSeconds"], !(raw is NSNull) {
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite, n.doubleValue > 0 else {
                throw RequestValidationError(id: id, code: .invalid, message: "'durationSeconds' must be a positive number")
            }
            durationSeconds = n.doubleValue
        }

        var referenceSubject = false
        if let raw = obj["referenceSubject"], !(raw is NSNull) {
            guard let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else {
                throw RequestValidationError(id: id, code: .invalid, message: "'referenceSubject' must be a boolean")
            }
            referenceSubject = n.boolValue
            if referenceSubject && target != .wan22 {
                throw RequestValidationError(id: id, code: .invalid, message: "'referenceSubject' applies to the 'wan22' target only")
            }
        }

        do {
            try PromptRewriterSession.validate(jobWeights.models[0].files)
        } catch {
            throw RequestValidationError(id: id, code: .weights, message: "\(error)")
        }

        return RewriteRequest(
            id: id,
            model: rewriteModel,
            target: target,
            prompt: prompt,
            durationSeconds: durationSeconds,
            referenceSubject: referenceSubject
        )
    }

    /// `weights` of a request that takes the store shape only (`rewrite`): `{models: [...]}`.
    private static func parseStoreWeights(id: String, _ raw: Any?, what: String) throws -> JobWeights {
        guard let weights = raw as? [String: Any] else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "\(what) 'weights' must be an object {models: [{modelId, variant, bits, groupSize, files}]}"
            )
        }
        do {
            return try JobWeights.parse(weights)
        } catch let error as JobWeightsError {
            throw RequestValidationError(id: id, code: .invalid, message: error.message)
        }
    }

    /// The job's models merged into one lookup (D10) and checked for what the family loads, before any weight is read.
    private static func validateModelWeights(
        id: String,
        family: EngineFamily,
        weights: JobWeights,
        animaVariant: AnimaVariant?
    ) throws {
        guard let qisFamily = QISModelFamily(rawValue: family.rawValue) else {
            throw RequestValidationError(id: id, code: .invalid, message: "unknown family '\(family.rawValue)'")
        }
        do {
            try QISStoreModel(family: qisFamily, weights: weights).validate(animaVariant: animaVariant)
        } catch {
            throw RequestValidationError(id: id, code: .weights, message: "\(error)")
        }
    }

    private static func isDirectory(_ path: String) -> Bool {
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
    }

    private static func fileExists(_ path: String) -> Bool {
        FileManager.default.fileExists(atPath: path)
    }

    private static func validateWeights(
        id: String,
        family: EngineFamily,
        root: String,
        textEncoderPath: String?,
        companionPath: String?
    ) throws {
        guard isDirectory(root) else {
            throw RequestValidationError(id: id, code: .weights, message: "weights root directory not found: \(root)")
        }
        let rootURL = URL(fileURLWithPath: root, isDirectory: true)

        switch family {
        case .krea2:
            let paths = Krea2ModelPaths(snapshotRoot: rootURL)
            let required: [(String, String)] = [
                ("transformer", paths.transformerURL.path),
                ("text_encoder", paths.textEncoderURL.path),
                ("tokenizer", paths.tokenizerDirectory.appendingPathComponent("tokenizer.json").path),
                ("vae", paths.vaeURL.path),
            ]
            for (label, path) in required where !fileExists(path) {
                throw RequestValidationError(id: id, code: .weights, message: "missing krea2 \(label) weights: \(path)")
            }

        case .ideogram46:
            // The upstream checkpoint is diffusers-split (`to_q/to_k/to_v`); the engine reads the converted layout only.
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "ideogram46 has no 'root' form: pass the converted model as weights.models (upstream files are converted first)"
            )

        case .h3image:
            if let te = textEncoderPath, !isDirectory(te) {
                throw RequestValidationError(id: id, code: .weights, message: "h3image textEncoder directory not found: \(te)")
            }
            let teURL = textEncoderPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
            let paths = H3ImageModelPaths(snapshotRoot: rootURL, textEncoderDirectory: teURL)

            guard isDirectory(paths.transformerDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image transformer directory: \(paths.transformerDirectory.path)")
            }
            let trIndex = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
            let trSingle = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors").path
            if let missing = missingShards(indexPath: trIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image transformer shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(trIndex) || fileExists(trSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image transformer weights in: \(paths.transformerDirectory.path)")
            }
            guard fileExists(paths.vaeURL.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image vae weights: \(paths.vaeURL.path)")
            }
            guard isDirectory(paths.tokenizerDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image tokenizer directory: \(paths.tokenizerDirectory.path)")
            }
            guard isDirectory(paths.textEncoderDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image text_encoder directory: \(paths.textEncoderDirectory.path)")
            }
            let teIndex = paths.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path
            let teSingle = paths.textEncoderDirectory.appendingPathComponent("model.safetensors").path
            let teShard1 = paths.textEncoderDirectory.appendingPathComponent("model-00001-of-00014.safetensors").path
            // A snapshot can carry the index (and configs) without the shards: check every shard it names.
            // Only shards that hold layers 0..<51 (the part H3 loads) must exist; the rest may be absent.
            if let needed = Qwen3TextEncoder.neededShardNames(indexURL: URL(fileURLWithPath: teIndex), config: .h3Image) {
                let missing = needed.filter { !fileExists((paths.textEncoderDirectory.path as NSString).appendingPathComponent($0)) }
                if !missing.isEmpty {
                    throw RequestValidationError(id: id, code: .weights, message: "missing h3image text_encoder shards in \(paths.textEncoderDirectory.path): \(missing.joined(separator: ", "))")
                }
            }
            guard fileExists(teIndex) || fileExists(teSingle) || fileExists(teShard1) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image text_encoder weights in: \(paths.textEncoderDirectory.path)")
            }

        case .qwen21:
            let paths = Qwen21ModelPaths(snapshotRoot: rootURL)
            guard isDirectory(paths.transformerDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 transformer directory: \(paths.transformerDirectory.path)")
            }
            let trIndex = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
            let trSingle = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors").path
            if let missing = missingShards(indexPath: trIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 transformer shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(trIndex) || fileExists(trSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 transformer weights in: \(paths.transformerDirectory.path)")
            }
            guard isDirectory(paths.textEncoderDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 text_encoder directory: \(paths.textEncoderDirectory.path)")
            }
            let teIndex = paths.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path
            let teSingle = paths.textEncoderDirectory.appendingPathComponent("model.safetensors").path
            if let missing = missingShards(indexPath: teIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 text_encoder shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(teIndex) || fileExists(teSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 text_encoder weights in: \(paths.textEncoderDirectory.path)")
            }
            guard fileExists(paths.processorDirectory.appendingPathComponent("tokenizer.json").path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 processor tokenizer.json in: \(paths.processorDirectory.path)")
            }
            guard fileExists(paths.vaeURL.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing qwen21 vae weights: \(paths.vaeURL.path)")
            }

        case .flux3:
            let paths = Flux3ModelPaths(snapshotRoot: rootURL)
            guard isDirectory(paths.transformerDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 transformer directory: \(paths.transformerDirectory.path)")
            }
            let trIndex = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
            let trSingle = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors").path
            if let missing = missingShards(indexPath: trIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 transformer shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(trIndex) || fileExists(trSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 transformer weights in: \(paths.transformerDirectory.path)")
            }
            guard isDirectory(paths.textEncoderDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 text_encoder directory: \(paths.textEncoderDirectory.path)")
            }
            let teIndex = paths.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path
            let teSingle = paths.textEncoderDirectory.appendingPathComponent("model.safetensors").path
            if let missing = missingShards(indexPath: teIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 text_encoder shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(teIndex) || fileExists(teSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 text_encoder weights in: \(paths.textEncoderDirectory.path)")
            }
            guard fileExists(paths.textEncoderDirectory.appendingPathComponent("tokenizer.json").path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 tokenizer.json in: \(paths.textEncoderDirectory.path)")
            }
            guard fileExists(paths.vaeURL.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing flux3 vae weights: \(paths.vaeURL.path)")
            }

        case .anima:
            if let comp = companionPath, !isDirectory(comp) {
                throw RequestValidationError(id: id, code: .weights, message: "anima companion directory not found: \(comp)")
            }
            let compURL = companionPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
            let paths = AnimaModelPaths(snapshotRoot: rootURL, companionRoot: compURL)
            let required: [(String, String)] = [
                ("aesthetic_transformer", paths.aestheticTransformerURL.path),
                ("turbo_transformer", paths.turboTransformerURL.path),
                ("text_encoder", paths.textEncoderURL.path),
                ("tokenizer", paths.qwenTokenizerDirectory.appendingPathComponent("tokenizer.json").path),
                ("t5_tokenizer", paths.t5TokenizerDirectory.appendingPathComponent("tokenizer.json").path),
                ("vae", paths.vaeURL.path),
            ]
            for (label, path) in required where !fileExists(path) {
                throw RequestValidationError(id: id, code: .weights, message: "missing anima \(label) weights: \(path)")
            }

        case .fibo2:
            if let comp = companionPath, !isDirectory(comp) {
                throw RequestValidationError(id: id, code: .weights, message: "fibo2 companion directory not found: \(comp)")
            }
            let compURL = companionPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
            let paths = Fibo2ModelPaths(devRoot: rootURL, turboRoot: compURL)
            guard isDirectory(paths.devTransformerDir.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 transformer directory: \(paths.devTransformerDir.path)")
            }
            let trIndex = paths.devTransformerDir.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
            let trSingle = paths.devTransformerDir.appendingPathComponent("diffusion_pytorch_model.safetensors").path
            if let missing = missingShards(indexPath: trIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 transformer shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(trIndex) || fileExists(trSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 transformer weights in: \(paths.devTransformerDir.path)")
            }
            if let turboDir = paths.turboTransformerDir {
                guard isDirectory(turboDir.path) else {
                    throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 turbo transformer directory: \(turboDir.path)")
                }
                let turboIndex = turboDir.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
                let turboSingle = turboDir.appendingPathComponent("diffusion_pytorch_model.safetensors").path
                if let missing = missingShards(indexPath: turboIndex) {
                    throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 turbo transformer shards: \(missing.joined(separator: ", "))")
                }
                guard fileExists(turboIndex) || fileExists(turboSingle) else {
                    throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 turbo transformer weights in: \(turboDir.path)")
                }
            }
            guard isDirectory(paths.textEncoderDir.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 text_encoder directory: \(paths.textEncoderDir.path)")
            }
            guard fileExists(paths.textEncoderDir.appendingPathComponent("model.safetensors").path)
                    || fileExists(paths.textEncoderDir.appendingPathComponent("model.safetensors.index.json").path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 text_encoder weights in: \(paths.textEncoderDir.path)")
            }
            guard fileExists(paths.processorDir.appendingPathComponent("tokenizer.json").path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 tokenizer.json in: \(paths.processorDir.path)")
            }
            guard fileExists(paths.vaeFile.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing fibo2 vae weights: \(paths.vaeFile.path)")
            }

        case .ltx25:
            // The official bf16 snapshot (parity form): the five files and the licensed tokenizer files.
            let tokDir = companionPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
                ?? rootURL.deletingLastPathComponent().appendingPathComponent("LTX-2.5-Diffusers/tokenizer", isDirectory: true)
            let p = LTXModelPaths(root: rootURL, tokenizerDir: tokDir)
            for (label, url) in [("transformer", p.transformer), ("text_encoder", p.textEncoder), ("video_vae", p.videoVAE), ("audio_vae", p.audioVAE),
                                 ("upscaler", p.spatialUpscaler), ("tokenizer.json", tokDir.appendingPathComponent("tokenizer.json")),
                                 ("tokenizer_config.json", tokDir.appendingPathComponent("tokenizer_config.json"))]
                where !fileExists(url.path) {
                throw RequestValidationError(id: id, code: .weights, message: "missing ltx25 \(label) weights: \(url.path)")
            }

        case .wan22:
            throw RequestValidationError(id: id, code: .invalid, message: "wan22 has no 'root' form: pass the converted model as weights.models")

        case .moss:
            let paths = MossModelPaths(root: rootURL)
            guard isDirectory(paths.transformerDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss transformer directory: \(paths.transformerDirectory.path)")
            }
            let trIndex = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json").path
            let trSingle = paths.transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors").path
            if let missing = missingShards(indexPath: trIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss transformer shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(trIndex) || fileExists(trSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss transformer weights in: \(paths.transformerDirectory.path)")
            }
            guard isDirectory(paths.textEncoderDirectory.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss text_encoder directory: \(paths.textEncoderDirectory.path)")
            }
            let teIndex = paths.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json").path
            let teSingle = paths.textEncoderDirectory.appendingPathComponent("model.safetensors").path
            if let missing = missingShards(indexPath: teIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss text_encoder shards: \(missing.joined(separator: ", "))")
            }
            guard fileExists(teIndex) || fileExists(teSingle) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss text_encoder weights in: \(paths.textEncoderDirectory.path)")
            }
            guard fileExists(paths.tokenizerDirectory.appendingPathComponent("tokenizer.json").path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss tokenizer.json in: \(paths.tokenizerDirectory.path)")
            }
            guard fileExists(paths.vaeFile.path) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing moss vae weights: \(paths.vaeFile.path)")
            }
        }
    }

    /// Shard files named by a `*.safetensors.index.json` that are not on disk; nil when the index is absent,
    /// unreadable, or complete.
    private static func missingShards(indexPath: String) -> [String]? {
        guard let data = FileManager.default.contents(atPath: indexPath),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let map = obj["weight_map"] as? [String: String] else { return nil }
        let dir = (indexPath as NSString).deletingLastPathComponent
        let missing = Set(map.values).sorted().filter { !fileExists((dir as NSString).appendingPathComponent($0)) }
        return missing.isEmpty ? nil : missing
    }
}

// MARK: - ltx25 (video)

extension RequestValidator {
    /// Fields of an image `generate` that do not exist for the distilled video model (fixed schedule, no CFG, no reference slots).
    private static let ltx25RejectedKeys = [
        "negativePrompt", "steps", "guidance", "references", "init", "loras", "sampler", "preset", "variant", "minArea", "images",
    ]

    /// `generate` for family `ltx25`: `{width, height, frames, fps, audio?, videoDecoder?, firstFrame?, lastFrame?, clips: [{seed, out, poster?}], preview?}`.
    static func parseAndValidateLTX25(_ obj: [String: Any], id: String, weights: WeightsSpec, prompt: String) throws -> GenerateRequest {
        func bad(_ m: String) -> RequestValidationError { RequestValidationError(id: id, code: .invalid, message: m) }
        for k in ltx25RejectedKeys where obj[k] != nil {
            throw bad("'\(k)' is not supported by family ltx25 (distilled, fixed schedule, no CFG, no reference slots; results are 'clips')")
        }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw bad("missing or empty string field 'prompt'") }
        guard let width = parseStrictInt(obj["width"]), let height = parseStrictInt(obj["height"]),
              let frames = parseStrictInt(obj["frames"]), let fps = parseStrictInt(obj["fps"])
        else { throw bad("missing or invalid integer fields 'width'/'height'/'frames'/'fps'") }
        var probe = LTXGenerationRequest(prompt: prompt)
        probe.width = width; probe.height = height; probe.frames = frames; probe.fps = Double(fps)
        do { try LTXDistilledPipeline.validate(probe) } catch { throw bad("\(error)") }
        guard fps <= 120 else { throw bad("fps must be 1...120") }

        func existingImage(_ key: String) throws -> URL? {
            guard let raw = obj[key] else { return nil }
            guard let p = raw as? String, p.hasPrefix("/"), p.count > 1 else { throw bad("\(key) must be an absolute path string") }
            guard FileManager.default.fileExists(atPath: p) else { throw bad("\(key) file not found: \(p)") }
            return URL(fileURLWithPath: p)
        }
        let first = try existingImage("firstFrame"), last = try existingImage("lastFrame")
        if last != nil && first == nil { throw bad("lastFrame requires firstFrame") }

        func strictBool(_ key: String, default d: Bool) throws -> Bool {
            guard let raw = obj[key] else { return d }
            guard let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else { throw bad("\(key) must be a boolean") }
            return n.boolValue
        }
        let audio = try strictBool("audio", default: true)
        var videoDecoder: LTXVideoDecoderKind?
        if let raw = obj["videoDecoder"] {
            guard let name = raw as? String, let kind = LTXVideoDecoderKind(rawValue: name) else {
                throw bad("videoDecoder must be \"diffusion\" or \"conv\"")
            }
            videoDecoder = kind
        }
        let preview = try strictBool("preview", default: false)

        guard let raw = obj["clips"] as? [Any], (1 ... 8).contains(raw.count) else { throw bad("clips must be an array of 1...8 entries") }
        var clips: [ClipTarget] = []
        var seen = Set<String>()
        for (i, e) in raw.enumerated() {
            guard let d = e as? [String: Any], let seed = parseStrictUInt64(d["seed"]) else { throw bad("clips[\(i)].seed must be a uint64") }
            guard let out = d["out"] as? String, out.hasPrefix("/"), out.hasSuffix(".mp4"), !out.hasSuffix("/.mp4") else {
                throw bad("clips[\(i)].out must be an absolute '.mp4' path")
            }
            var poster: String?
            if let rawPoster = d["poster"] {
                guard let p = rawPoster as? String, p.hasPrefix("/"), p.hasSuffix(".jpg"), !p.hasSuffix("/.jpg") else {
                    throw bad("clips[\(i)].poster must be an absolute '.jpg' path")
                }
                poster = p
            }
            for path in [out] + (poster.map { [$0] } ?? []) {
                guard seen.insert(URL(fileURLWithPath: path).standardizedFileURL.path).inserted else { throw bad("duplicate output path in clips: \(path)") }
            }
            clips.append(ClipTarget(seed: seed, outPath: out, posterPath: poster))
        }

        switch weights {
        case .models(let jobWeights):
            try validateModelWeights(id: id, family: .ltx25, weights: jobWeights, animaVariant: nil)
        case .original(let root, _, let companion):
            try validateWeights(id: id, family: .ltx25, root: root, textEncoderPath: nil, companionPath: companion)
        }

        return GenerateRequest(
            id: id, family: .ltx25, weights: weights, prompt: prompt, negativePrompt: nil, width: width, height: height, images: [],
            steps: 0, sampler: .erSDE, preset: "", variant: nil, fibo2Variant: nil, minArea: H3ImageConstants.defaultMinGenerationArea,
            guidance: 0, initImage: nil, references: [], preview: preview, loras: [],
            video: VideoJob(frames: frames, fps: fps, audio: audio, firstFrame: first, lastFrame: last, clips: clips, videoDecoder: videoDecoder))
    }
}

// MARK: - wan22 (video)

extension RequestValidator {
    private static let wan22RejectedKeys = ["init", "loras", "sampler", "preset", "variant", "minArea", "images", "audio", "lastFrame", "videoDecoder"]

    /// `generate` for family `wan22`: `{width, height, frames, fps, negativePrompt?, steps?, guidance?, lightning?, firstFrame?, references?, clips: [{seed, out, poster?}], preview?}`.
    /// The variant comes from the model files (`WanSource`): TI2V-5B (first frame optional), T2V-A14B (no first frame), I2V-A14B (first frame required),
    /// SkyReels V3 R2V (`references`: 1 to 4 absolute image paths, required; no first frame).
    static func parseAndValidateWan22(_ obj: [String: Any], id: String, weights: WeightsSpec, prompt: String) throws -> GenerateRequest {
        func bad(_ m: String) -> RequestValidationError { RequestValidationError(id: id, code: .invalid, message: m) }
        for k in wan22RejectedKeys where obj[k] != nil {
            throw bad("'\(k)' is not supported by family wan22 (no sound, no last frame; results are 'clips')")
        }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw bad("missing or empty string field 'prompt'") }
        guard let width = parseStrictInt(obj["width"]), let height = parseStrictInt(obj["height"]),
              let frames = parseStrictInt(obj["frames"]), let fps = parseStrictInt(obj["fps"])
        else { throw bad("missing or invalid integer fields 'width'/'height'/'frames'/'fps'") }
        guard (1 ... 120).contains(fps) else { throw bad("fps must be 1...120") }
        var negative: String?
        if let raw = obj["negativePrompt"] {
            guard let n = raw as? String else { throw bad("negativePrompt must be a string") }
            negative = n
        }
        var steps = 0
        if let raw = obj["steps"] {
            guard let n = parseStrictInt(raw), (1 ... 100).contains(n) else { throw bad("steps must be an integer in 1...100") }
            steps = n
        }
        var guidance: Float = 0
        if let raw = obj["guidance"] {
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.floatValue >= 1, n.floatValue <= 20 else { throw bad("guidance must be a number in 1...20") }
            guidance = n.floatValue
        }
        func strictBool(_ key: String, default d: Bool) throws -> Bool {
            guard let raw = obj[key] else { return d }
            guard let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else { throw bad("\(key) must be a boolean") }
            return n.boolValue
        }
        let lightning = try strictBool("lightning", default: false)
        if lightning && (steps != 0 || guidance != 0) { throw bad("Lightning has a fixed 4-step schedule without guidance: 'steps' and 'guidance' are not allowed with lightning") }
        let preview = try strictBool("preview", default: false)
        var first: URL?
        if let raw = obj["firstFrame"] {
            guard let p = raw as? String, p.hasPrefix("/"), p.count > 1 else { throw bad("firstFrame must be an absolute path string") }
            guard FileManager.default.fileExists(atPath: p) else { throw bad("firstFrame file not found: \(p)") }
            first = URL(fileURLWithPath: p)
        }

        var refs: [URL] = []
        if let raw = obj["references"] {
            guard let arr = raw as? [Any], (1 ... WanVariant.maxReferences).contains(arr.count) else {
                throw bad("references must be an array of 1...\(WanVariant.maxReferences) absolute image paths")
            }
            for (i, e) in arr.enumerated() {
                guard let p = e as? String, p.hasPrefix("/"), p.count > 1 else { throw bad("references[\(i)] must be an absolute path string") }
                guard FileManager.default.fileExists(atPath: p) else { throw bad("references[\(i)] file not found: \(p)") }
                refs.append(URL(fileURLWithPath: p))
            }
        }

        guard let raw = obj["clips"] as? [Any], (1 ... 8).contains(raw.count) else { throw bad("clips must be an array of 1...8 entries") }
        var clips: [ClipTarget] = []
        var seen = Set<String>()
        for (i, e) in raw.enumerated() {
            guard let d = e as? [String: Any], let seed = parseStrictUInt64(d["seed"]) else { throw bad("clips[\(i)].seed must be a uint64") }
            guard let out = d["out"] as? String, out.hasPrefix("/"), out.hasSuffix(".mp4"), !out.hasSuffix("/.mp4") else {
                throw bad("clips[\(i)].out must be an absolute '.mp4' path")
            }
            var poster: String?
            if let rawPoster = d["poster"] {
                guard let p = rawPoster as? String, p.hasPrefix("/"), p.hasSuffix(".jpg"), !p.hasSuffix("/.jpg") else {
                    throw bad("clips[\(i)].poster must be an absolute '.jpg' path")
                }
                poster = p
            }
            for path in [out] + (poster.map { [$0] } ?? []) {
                guard seen.insert(URL(fileURLWithPath: path).standardizedFileURL.path).inserted else { throw bad("duplicate output path in clips: \(path)") }
            }
            clips.append(ClipTarget(seed: seed, outPath: out, posterPath: poster))
        }

        guard case .models(let jobWeights) = weights else { throw bad("wan22 takes weights.models only") }
        try validateModelWeights(id: id, family: .wan22, weights: jobWeights, animaVariant: nil)
        let variant: WanVariant
        do {
            let source = try WanSource(job: jobWeights)
            variant = source.variant
            if lightning && (source.loraHighNoise == nil || source.loraLowNoise == nil) { throw bad("lightning: the model has no lora_high_noise/ + lora_low_noise/ files") }
        } catch let e as RequestValidationError { throw e } catch { throw RequestValidationError(id: id, code: .weights, message: "\(error)") }
        do {
            try WanPipeline.validate(width: width, height: height, frames: frames, hasImage: first != nil, lightning: lightning, variant: variant, references: refs.count)
        } catch { throw bad("\(error)") }

        return GenerateRequest(
            id: id, family: .wan22, weights: weights, prompt: prompt, negativePrompt: negative, width: width, height: height, images: [],
            steps: steps, sampler: .erSDE, preset: "", variant: nil, fibo2Variant: nil, minArea: H3ImageConstants.defaultMinGenerationArea,
            guidance: guidance, initImage: nil, references: refs, preview: preview, loras: [],
            video: VideoJob(frames: frames, fps: fps, audio: false, firstFrame: first, lastFrame: nil, clips: clips, videoDecoder: nil, lightning: lightning))
    }
}

// MARK: - Events of the video family and of residency

extension EventWriter {
    /// A generation family became resident / was released. `model` is e.g. "ltx25-q8" (nil = nothing resident); `reason`:
    /// `load` | `unload` | `model_change` | `memory_pressure`. No `id` (it belongs to the engine, not to a request).
    func emitResident(model: String?, activeGB: Double, reason: String) {
        emit(["event": "resident", "model": model as Any? ?? NSNull(), "activeGB": activeGB, "reason": reason])
    }

    func emitVideoStage(id: String, clip: Int, stage: String) {
        emit(["event": "stage", "id": id, "clip": clip, "stage": stage])
    }

    func emitVideoStep(id: String, clip: Int, stage: String, step: Int, steps: Int, seconds: Double) {
        emit(["event": "step", "id": id, "clip": clip, "stage": stage, "step": step, "steps": steps, "seconds": seconds])
    }

    /// `step` / `steps` count the 8 + 3 denoising steps of both stages as 1...11.
    func emitVideoPreview(id: String, clip: Int, step: Int, steps: Int, path: String) {
        emit(["event": "preview", "id": id, "clip": clip, "step": step, "steps": steps, "path": path])
    }

    func emitClip(id: String, clip: Int, seed: UInt64, out: String, poster: String?, seconds: Double, frames: Int, hasAudio: Bool,
                  contentFilter: ContentFilterVerdict? = nil) {
        var o: [String: Any] = ["event": "clip", "id": id, "clip": clip, "seed": NSNumber(value: seed), "out": out, "seconds": seconds,
                                "frames": frames, "hasAudio": hasAudio]
        if let poster { o["poster"] = poster }
        if let contentFilter { o["contentFilter"] = contentFilter.json }
        emit(o)
    }

    /// `clips` is the list of finished clips (the `clip` events again), the video counterpart of the `image` events.
    func emitVideoDone(id: String, width: Int, height: Int, frames: Int, fps: Int, seconds: Double, peakMemoryGB: Double, clips: [[String: Any]]) {
        emit(["event": "done", "id": id, "width": width, "height": height, "frames": frames, "fps": fps, "seconds": seconds,
              "peakMemoryGB": peakMemoryGB, "clips": clips])
    }
}
