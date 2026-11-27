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

    static let allNames: [String] = allCases.map(\.rawValue)
}

/// Validated `generate` request parameters.
struct GenerateRequest {
    let id: String
    let family: EngineFamily
    let weightsRoot: String
    let textEncoderPath: String?
    let prompt: String
    let width: Int
    let height: Int
    let seed: UInt64
    let steps: Int
    let sampler: Krea2SchedulerKind
    let preset: String
    let minArea: Int
    let outPath: String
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

    func emitError(id: String?, code: ProtocolErrorCode, message: String) {
        var payload: [String: Any] = [
            "event": "error",
            "code": code.rawValue,
            "message": message,
        ]
        if let id {
            payload["id"] = id
        }
        emit(payload)
    }

    func emitCancelled(id: String) {
        emit([
            "event": "cancelled",
            "id": id,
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
        case .step(let step, let steps, let seconds):
            emit([
                "event": "step",
                "id": id,
                "step": step,
                "steps": steps,
                "seconds": seconds,
            ])
        }
    }

    func emitDone(
        id: String,
        out: String,
        width: Int,
        height: Int,
        seed: UInt64,
        seconds: Double,
        peakMemoryGB: Double
    ) {
        emit([
            "event": "done",
            "id": id,
            "out": out,
            "width": width,
            "height": height,
            "seed": NSNumber(value: seed),
            "seconds": seconds,
            "peakMemoryGB": peakMemoryGB,
        ])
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

        guard let weights = obj["weights"] as? [String: Any],
              let root = weights["root"] as? String,
              !root.isEmpty
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required object field 'weights.root'")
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

        guard let prompt = obj["prompt"] as? String else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing required string field 'prompt'")
        }

        guard let width = parseStrictInt(obj["width"]),
              let height = parseStrictInt(obj["height"])
        else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing or invalid integer fields 'width'/'height'")
        }

        guard let seed = parseStrictUInt64(obj["seed"]) else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing or invalid uint64 field 'seed'")
        }

        guard let outPath = obj["out"] as? String, !outPath.isEmpty, outPath.hasPrefix("/") else {
            throw RequestValidationError(id: id, code: .invalid, message: "missing or non-absolute string field 'out'")
        }

        // Family-specific parameter & dimension validation (derived from each pipeline/latent creator).
        var steps = 8
        var sampler: Krea2SchedulerKind = .erSDE
        var preset = "V4_DEFAULT_20"
        var minArea = H3ImageConstants.defaultMinGenerationArea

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
        }

        // Validate weights directory and required files before loading anything.
        try validateWeights(id: id, family: family, root: root, textEncoderPath: textEncoderPath)

        return GenerateRequest(
            id: id,
            family: family,
            weightsRoot: root,
            textEncoderPath: textEncoderPath,
            prompt: prompt,
            width: width,
            height: height,
            seed: seed,
            steps: steps,
            sampler: sampler,
            preset: preset,
            minArea: minArea,
            outPath: outPath
        )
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
        textEncoderPath: String?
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
            if let missing = missingShards(indexPath: teIndex) {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image text_encoder shards in \(paths.textEncoderDirectory.path): \(missing.joined(separator: ", "))")
            }
            guard fileExists(teIndex) || fileExists(teSingle) || fileExists(teShard1) else {
                throw RequestValidationError(id: id, code: .weights, message: "missing h3image text_encoder weights in: \(paths.textEncoderDirectory.path)")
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
