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
    case ideogram4 = "ideogram4"
    case h3image = "h3image"
    case qwen21 = "qwen21"
    case flux3 = "flux3"
    case anima = "anima"
    case fibo2 = "fibo2"
    case moss = "moss"

    static let allNames: [String] = allCases.map(\.rawValue)
}

/// One `(seed, out)` entry in a `generate` request's `images` array.
struct ImageTarget {
    let seed: UInt64
    let outPath: String
}

/// Weights specification for `generate`: production converted directory or original snapshot (parity tests).
enum WeightsSpec: Equatable {
    case converted(String)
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
}

/// Validated `convert` request parameters.
struct ConvertRequest {
    let id: String
    let family: EngineFamily
    let variant: AnimaVariant?
    let fibo2Variant: Fibo2Variant?
    let weightsRoot: String
    let textEncoderPath: String?
    let companionPath: String?
    let bits: Int
    let outPath: String
}

/// Validated `upscale` request parameters.
struct UpscaleRequest {
    let id: String
    let model: UpscalerModel
    let weightsDir: String
    let inputPath: String
    let scale: Int
    let outPath: String
}

/// Validated `rewrite` request parameters.
struct RewriteRequest {
    let id: String
    let weightsDir: String
    let target: RewriteTarget
    let prompt: String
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
        seconds: Double
    ) {
        emit([
            "event": "image",
            "id": id,
            "image": image,
            "seed": NSNumber(value: seed),
            "out": out,
            "seconds": seconds,
        ])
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

    func emitUpscaleProgress(
        id: String,
        tile: Int,
        tiles: Int
    ) {
        emit([
            "event": "progress",
            "id": id,
            "tile": tile,
            "tiles": tiles,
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
        if target == .ideogram4 {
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

private func parseStrictInt(_ value: Any?) -> Int? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    let d = num.doubleValue
    guard d.isFinite, d.rounded(.towardZero) == d, d >= Double(Int.min), d <= Double(Int.max) else {
        return nil
    }
    return num.intValue
}

private func parseStrictUInt64(_ value: Any?) -> UInt64? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    // Reject negative numbers and non-integers.
    let d = num.doubleValue
    if d < 0 || !d.isFinite || d.rounded(.towardZero) != d {
        return nil
    }
    return num.uint64Value
}

private func parseStrictDouble(_ value: Any?) -> Double? {
    guard let num = value as? NSNumber else { return nil }
    if CFGetTypeID(num) == CFBooleanGetTypeID() { return nil }
    let d = num.doubleValue
    guard d.isFinite else { return nil }
    return d
}

// MARK: - Request parsing & validation

enum RequestValidator {
    static func parseAndValidateGenerate(_ obj: [String: Any]) throws -> GenerateRequest {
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
        if let rawConverted = weights["converted"] {
            if weights["root"] != nil || weights["textEncoder"] != nil || weights["companion"] != nil {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "weights cannot specify both 'converted' and 'root'/'textEncoder'/'companion'"
                )
            }
            guard let convertedPath = rawConverted as? String, !convertedPath.isEmpty, convertedPath.hasPrefix("/") else {
                throw RequestValidationError(id: id, code: .invalid, message: "weights.converted must be an absolute path string")
            }
            weightsSpec = .converted(convertedPath)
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
            weightsSpec = .original(root: root, textEncoder: textEncoderPath, companion: companionPath)
        } else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "weights requires either 'converted' or 'root' absolute path"
            )
        }

        guard let prompt = obj["prompt"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'prompt'")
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

        case .ideogram4:
            do {
                try Ideogram4LatentCreator.validateDimensions(width: width, height: height)
            } catch {
                throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
            }
            if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw RequestValidationError(id: id, code: .invalid, message: "ideogram4 prompt must not be empty")
            }
            if let rawPreset = obj["preset"] {
                guard let p = rawPreset as? String else {
                    throw RequestValidationError(id: id, code: .invalid, message: "ideogram4 preset must be a string")
                }
                do {
                    let resolved = try Ideogram4SamplerPreset.named(p)
                    preset = resolved.name
                } catch {
                    throw RequestValidationError(id: id, code: .invalid, message: "\(error)")
                }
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
            case .krea2, .ideogram4, .h3image, .anima, .moss:
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "'references' (reference-image editing) is only supported for families 'qwen21', 'flux3', and 'fibo2', not '\(family.rawValue)'"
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

        var preview = false
        if let rawPreview = obj["preview"] {
            guard let num = rawPreview as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
                throw RequestValidationError(id: id, code: .invalid, message: "'preview' must be a boolean")
            }
            preview = num.boolValue
        }

        // Validate weights directory and required files before loading anything.
        switch weightsSpec {
        case .converted(let convertedDir):
            try validateConvertedWeights(id: id, family: family, directory: convertedDir)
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
            preview: preview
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

        var variant: AnimaVariant? = nil
        var fibo2Variant: Fibo2Variant? = nil
        if family == .anima {
            guard let rawVariant = obj["variant"] as? String,
                  let parsedVariant = AnimaVariant(rawValue: rawVariant)
            else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "convert for 'anima' requires 'variant' ('aesthetic' or 'turbo')"
                )
            }
            variant = parsedVariant
        } else if family == .fibo2 {
            guard let rawVariant = obj["variant"] as? String,
                  let parsedVariant = Fibo2Variant(rawValue: rawVariant)
            else {
                throw RequestValidationError(
                    id: id,
                    code: .invalid,
                    message: "convert for 'fibo2' requires 'variant' ('dev' or 'turbo')"
                )
            }
            fibo2Variant = parsedVariant
        } else if obj["variant"] != nil {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "'variant' is only supported for families 'anima' and 'fibo2'"
            )
        }

        guard let weights = obj["weights"] as? [String: Any],
              let root = weights["root"] as? String,
              !root.isEmpty
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "convert requires 'weights.root'")
        }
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

        guard let qisFamily = QISModelFamily(rawValue: family.rawValue) else {
            throw RequestValidationError(id: id, code: .invalid, message: "unknown family '\(family.rawValue)'")
        }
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

        try validateWeights(id: id, family: family, root: root, textEncoderPath: textEncoderPath, companionPath: companionPath)

        return ConvertRequest(
            id: id,
            family: family,
            variant: variant,
            fibo2Variant: fibo2Variant,
            weightsRoot: root,
            textEncoderPath: textEncoderPath,
            companionPath: companionPath,
            bits: bits,
            outPath: outPath
        )
    }

    static func parseAndValidateUpscale(_ obj: [String: Any]) throws -> UpscaleRequest {
        guard let id = obj["id"] as? String, !id.isEmpty else {
            throw RequestValidationError(
                id: nil,
                code: .invalid,
                message: "upscale requires a non-empty string field 'id'"
            )
        }

        guard let modelRaw = obj["model"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'model'")
        }
        guard let model = UpscalerModel(rawValue: modelRaw) else {
            throw RequestValidationError(
                id: id,
                code: .invalid,
                message: "unknown upscaler model '\(modelRaw)' (expected 'photo' or 'illustration')"
            )
        }

        guard let weightsDir = obj["weights"] as? String, !weightsDir.isEmpty, weightsDir.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "upscale 'weights' must be an absolute directory path")
        }

        guard let inputPath = obj["input"] as? String, !inputPath.isEmpty, inputPath.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "upscale 'input' must be an absolute file path")
        }

        guard let scale = parseStrictInt(obj["scale"]), UpscalerSpec.supportedScales.contains(scale) else {
            throw RequestValidationError(id: id, code: .invalid, message: "upscale 'scale' must be 2 or 4")
        }

        guard let outPath = obj["out"] as? String,
              outPath.hasPrefix("/"),
              outPath.hasSuffix(".png"),
              !outPath.hasSuffix("/.png")
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "upscale 'out' must be an absolute '.png' path")
        }

        guard isDirectory(weightsDir) else {
            throw RequestValidationError(id: id, code: .weights, message: "upscaler weights directory not found: \(weightsDir)")
        }
        let weightsFile = model.spec.weightsFileURL(in: URL(fileURLWithPath: weightsDir, isDirectory: true))
        guard fileExists(weightsFile.path) else {
            throw RequestValidationError(id: id, code: .weights, message: "missing upscaler weights file: \(weightsFile.path)")
        }
        guard fileExists(inputPath) else {
            throw RequestValidationError(id: id, code: .invalid, message: "upscale input file not found: \(inputPath)")
        }

        return UpscaleRequest(
            id: id,
            model: model,
            weightsDir: weightsDir,
            inputPath: inputPath,
            scale: scale,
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

        guard let weightsDir = obj["weights"] as? String, !weightsDir.isEmpty, weightsDir.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "rewrite 'weights' must be an absolute directory path")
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

        guard isDirectory(weightsDir) else {
            throw RequestValidationError(id: id, code: .weights, message: "rewriter weights directory not found: \(weightsDir)")
        }
        let configPath = (weightsDir as NSString).appendingPathComponent("config.json")
        guard fileExists(configPath) else {
            throw RequestValidationError(id: id, code: .weights, message: "missing rewriter config.json in: \(weightsDir)")
        }
        let tokenizerPath = (weightsDir as NSString).appendingPathComponent("tokenizer.json")
        guard fileExists(tokenizerPath) else {
            throw RequestValidationError(id: id, code: .weights, message: "missing rewriter tokenizer.json in: \(weightsDir)")
        }
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: weightsDir)) ?? []
        guard entries.contains(where: { $0.hasSuffix(".safetensors") }) else {
            throw RequestValidationError(id: id, code: .weights, message: "missing rewriter .safetensors weights in: \(weightsDir)")
        }

        return RewriteRequest(
            id: id,
            weightsDir: weightsDir,
            target: target,
            prompt: prompt
        )
    }

    private static func validateConvertedWeights(
        id: String,
        family: EngineFamily,
        directory: String
    ) throws {
        guard isDirectory(directory) else {
            throw RequestValidationError(id: id, code: .weights, message: "converted weights directory not found: \(directory)")
        }
        guard let qisFamily = QISModelFamily(rawValue: family.rawValue) else {
            throw RequestValidationError(id: id, code: .invalid, message: "unknown family '\(family.rawValue)'")
        }
        do {
            let model = try QISConvertedModel(
                directory: URL(fileURLWithPath: directory, isDirectory: true),
                expectedFamily: qisFamily
            )
            try model.validateFilesExist()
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

        case .ideogram4:
            let paths = Ideogram4ModelPaths(snapshotRoot: rootURL)
            let required: [(String, String)] = [
                ("conditional_transformer", paths.conditionalTransformerURL.path),
                ("unconditional_transformer", paths.unconditionalTransformerURL.path),
                ("text_encoder", paths.textEncoderURL.path),
                ("tokenizer", paths.tokenizerDirectory.appendingPathComponent("tokenizer.json").path),
                ("vae", paths.vaeURL.path),
            ]
            for (label, path) in required where !fileExists(path) {
                throw RequestValidationError(id: id, code: .weights, message: "missing ideogram4 \(label) weights: \(path)")
            }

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
