import Foundation
import Tokenizers

// MARK: - Errors

/// A problem with the weights a job names (missing file, unreadable file, facts that do not match the tensors). The server reports it as
/// error code `weights`.
public struct QISWeightsError: Error, CustomStringConvertible, Equatable, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

// MARK: - ModelFiles

/// The files of one model (or of several, merged) as the job names them: manifest LOGICAL path -> absolute path of the file that
/// holds it.
///
/// The engine never learns how the store lays its bytes out. A blob may have no extension and no sibling files: code asks for
/// `"transformer/diffusion_pytorch_model-00001-of-00002.safetensors"` and gets the path the job gave for exactly that logical path
/// (invariant I3). Listing is by logical prefix and suffix, sorted by logical path, never by directory.
public struct ModelFiles: Equatable, Sendable {
    public let map: [String: URL]

    public init(_ map: [String: URL]) { self.map = map }

    /// Every file below `directory`, keyed `prefix + relative path`. Test helpers and the raw parity forms use it; a store job never does.
    public init(directory: URL, prefix: String = "") throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else { throw QISWeightsError("weights directory missing: \(directory.path)") }
        var out: [String: URL] = [:]
        func walk(_ dir: URL, _ rel: String) throws {
            for name in try fm.contentsOfDirectory(atPath: dir.path).sorted() where !name.hasPrefix(".") {
                let u = dir.appendingPathComponent(name)
                var isDir: ObjCBool = false
                fm.fileExists(atPath: u.path, isDirectory: &isDir)
                if isDir.boolValue { try walk(u, rel + name + "/") } else { out[prefix + rel + name] = u }
            }
        }
        try walk(directory, "")
        map = out
    }

    public var isEmpty: Bool { map.isEmpty }
    public var logicalPaths: [String] { map.keys.sorted() }

    public func has(_ logical: String) -> Bool { map[logical] != nil }

    /// The file for `logical`. A path the job did not give, or one that is not on disk, is a `weights` error naming the LOGICAL path.
    public func url(_ logical: String) throws -> URL {
        guard let u = map[logical] else { throw QISWeightsError("weights file missing from the job: \(logical)") }
        guard FileManager.default.fileExists(atPath: u.path) else {
            throw QISWeightsError("weights file not on disk: \(logical) -> \(u.path)")
        }
        return u
    }

    /// `(logical path, file)` of every entry whose logical path starts with `prefix` and ends with `suffix`, sorted by logical path.
    public func files(under prefix: String, suffix: String = "") -> [(logical: String, url: URL)] {
        map.filter { $0.key.hasPrefix(prefix) && $0.key.hasSuffix(suffix) }
            .sorted { $0.key < $1.key }
            .map { (logical: $0.key, url: $0.value) }
    }

    /// The files under `prefix` (sorted by logical path); at least one, each on disk, or a `weights` error naming the prefix.
    public func requiredURLs(under prefix: String, suffix: String = "") throws -> [URL] {
        let l = files(under: prefix, suffix: suffix)
        guard !l.isEmpty else { throw QISWeightsError("weights files missing from the job: nothing under \(prefix)*\(suffix)") }
        return try l.map { try url($0.logical) }
    }

    /// Merges `other` into `self` (D10). The same logical path with two different absolute paths is a `weights` error.
    public func merging(_ other: ModelFiles) throws -> ModelFiles {
        var out = map
        for (k, v) in other.map {
            if let have = out[k], have.standardizedFileURL.path != v.standardizedFileURL.path {
                throw QISWeightsError("weights models disagree about \(k): \(have.path) and \(v.path)")
            }
            out[k] = v
        }
        return ModelFiles(out)
    }

    /// A stable text for "is this the same set of files" comparisons.
    public var signature: String { map.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value.path)" }.joined(separator: ",") }
}

// MARK: - The job's `weights`

/// One store model of a job: `{modelId, variant, bits, groupSize, files}` (PROTOCOL.md, "weights").
public struct JobModel: Equatable, Sendable {
    public let modelId: String
    public let variant: String
    /// The store manifest's `quantization.bits` (0 = not quantized).
    public let bits: Int
    public let groupSize: Int
    public let files: ModelFiles

    public init(modelId: String, variant: String, bits: Int, groupSize: Int, files: ModelFiles) {
        self.modelId = modelId
        self.variant = variant
        self.bits = bits
        self.groupSize = groupSize
        self.files = files
    }
}

public struct JobWeights: Equatable, Sendable {
    public let models: [JobModel]

    public init(models: [JobModel]) { self.models = models }

    public static let validBits: Set<Int> = [0, 4, 6, 8]
    public static let validGroupSizes: Set<Int> = [32, 64, 128]

    /// The entry for `modelId`, or a `weights` error naming it.
    public func model(_ modelId: String) throws -> JobModel {
        guard let m = models.first(where: { $0.modelId == modelId }) else {
            throw QISWeightsError("weights.models has no entry for \(modelId) (it has: \(models.map(\.modelId).joined(separator: ", ")))")
        }
        return m
    }

    /// Parses `weights.models`. Every problem is an `invalid` message (the string of the thrown `JobWeightsError`).
    /// `weights` is the whole `weights` object of the job; any other key next to `models` is refused, so the pre-store forms
    /// (`converted`, `root`, ...) never get through by accident.
    public static func parse(_ weights: [String: Any]) throws -> JobWeights {
        func bad(_ m: String) -> JobWeightsError { JobWeightsError(m) }
        if weights["models"] == nil {
            if weights["converted"] != nil {
                throw bad("weights.converted is no longer accepted: send weights {models: [{modelId, variant, bits, groupSize, files}]} (src/engine/PROTOCOL.md)")
            }
            throw bad("weights requires 'models': [{modelId, variant, bits, groupSize, files}]")
        }
        guard weights.count == 1 else { throw bad("weights.models cannot be combined with other weights keys") }
        guard let list = weights["models"] as? [[String: Any]], !list.isEmpty else {
            throw bad("weights.models must be a non-empty array of objects")
        }
        var models: [JobModel] = []
        for (i, e) in list.enumerated() {
            let at = "weights.models[\(i)]"
            guard let id = e["modelId"] as? String, !id.isEmpty else { throw bad("\(at).modelId must be a non-empty string") }
            guard !models.contains(where: { $0.modelId == id }) else { throw bad("\(at): modelId \(id) is listed twice") }
            guard let variant = e["variant"] as? String, !variant.isEmpty else { throw bad("\(at).variant must be a non-empty string") }
            func int(_ k: String) throws -> Int {
                guard let n = e[k] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue == n.doubleValue.rounded() else {
                    throw bad("\(at).\(k) must be an integer")
                }
                return n.intValue
            }
            let bits = try int("bits"), group = try int("groupSize")
            guard validBits.contains(bits) else { throw bad("\(at).bits must be one of \(validBits.sorted())") }
            if bits == 0 {
                guard group == 0 || validGroupSizes.contains(group) else {
                    throw bad("\(at).groupSize must be 0 or one of \(validGroupSizes.sorted())")
                }
            } else {
                guard validGroupSizes.contains(group) else { throw bad("\(at).groupSize must be one of \(validGroupSizes.sorted())") }
            }
            guard let files = e["files"] as? [String: Any], !files.isEmpty else { throw bad("\(at).files must be a non-empty object") }
            var map: [String: URL] = [:]
            for (k, v) in files {
                guard !k.isEmpty, !k.hasPrefix("/"), !k.split(separator: "/").contains(where: { $0 == ".." || $0 == "." }) else {
                    throw bad("\(at).files key \(k) is not a logical path")
                }
                guard let p = v as? String, p.hasPrefix("/") else { throw bad("\(at).files[\(k)] must be an absolute path") }
                map[k] = URL(fileURLWithPath: p)
            }
            models.append(JobModel(modelId: id, variant: variant, bits: bits, groupSize: group, files: ModelFiles(map)))
        }
        return JobWeights(models: models)
    }
}

// MARK: - The job's `loras`

/// One entry of a `generate` job's `loras`: `{modelId, weight, files}`. `files` is a logical-path -> absolute-path map like the one of a
/// store model (the LoRA store model's `lora/model.safetensors`); the engine reads no sidecar.
public struct JobLoRA: Equatable, Sendable {
    public let modelId: String
    public let weight: Float
    public let files: ModelFiles

    public init(modelId: String, weight: Float, files: ModelFiles) {
        self.modelId = modelId
        self.weight = weight
        self.files = files
    }

    public static let weightRange: ClosedRange<Double> = 0 ... 2

    /// Parses the `loras` value of a job. Every problem is an `invalid` message (the string of the thrown `JobWeightsError`).
    /// An empty array means no LoRA. `reservedModelIds` are the ids of `weights.models` (a LoRA cannot reuse one).
    public static func parse(_ raw: Any, reservedModelIds: Set<String> = []) throws -> [JobLoRA] {
        func bad(_ m: String) -> JobWeightsError { JobWeightsError(m) }
        guard let list = raw as? [[String: Any]] else { throw bad("loras must be an array of objects {modelId, weight, files}") }
        var out: [JobLoRA] = []
        for (i, e) in list.enumerated() {
            let at = "loras[\(i)]"
            let unknown = Set(e.keys).subtracting(["modelId", "weight", "files"])
            guard unknown.isEmpty else { throw bad("\(at) has unknown keys: \(unknown.sorted().joined(separator: ", "))") }
            guard let id = e["modelId"] as? String, !id.isEmpty else { throw bad("\(at).modelId must be a non-empty string") }
            guard !out.contains(where: { $0.modelId == id }) else { throw bad("\(at): modelId \(id) is listed twice") }
            guard !reservedModelIds.contains(id) else { throw bad("\(at): modelId \(id) is also a weights model") }
            guard let n = e["weight"] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite else {
                throw bad("\(at).weight must be a number")
            }
            guard weightRange.contains(n.doubleValue) else { throw bad("\(at).weight must be in 0...2, got \(n.doubleValue)") }
            guard let files = e["files"] as? [String: Any], !files.isEmpty else { throw bad("\(at).files must be a non-empty object") }
            var map: [String: URL] = [:]
            for (k, v) in files {
                guard !k.isEmpty, !k.hasPrefix("/"), !k.split(separator: "/").contains(where: { $0 == ".." || $0 == "." }) else {
                    throw bad("\(at).files key \(k) is not a logical path")
                }
                guard let p = v as? String, p.hasPrefix("/") else { throw bad("\(at).files[\(k)] must be an absolute path") }
                map[k] = URL(fileURLWithPath: p)
            }
            out.append(JobLoRA(modelId: id, weight: Float(n.doubleValue), files: ModelFiles(map)))
        }
        return out
    }
}

/// A `weights` object of a job that is not the store shape (reported as error code `invalid`).
public struct JobWeightsError: Error, CustomStringConvertible, Equatable, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

// MARK: - QISStoreModel

/// Quantization facts of one loaded component.
public struct QISQuantFacts: Equatable, Sendable {
    public let bits: Int
    public let groupSize: Int
}

/// The job's models of one family, merged into one logical-path lookup (D10). Replaces the former converted-directory handle:
/// there is no directory and no `qis-model.json`; components are found by logical path (`text_encoder/`, `transformer/`, ...) and
/// every quantized load gets the `bits` / `groupSize` of the model that file belongs to.
public struct QISStoreModel: Sendable {
    public let family: QISModelFamily
    public let files: ModelFiles
    /// logical path -> (modelId, bits, groupSize) of the model it came from.
    private let origin: [String: (modelId: String, bits: Int, groupSize: Int)]

    public init(family: QISModelFamily, weights: JobWeights) throws {
        var merged = ModelFiles([:])
        var origin: [String: (modelId: String, bits: Int, groupSize: Int)] = [:]
        for m in weights.models {
            merged = try merged.merging(m.files)
            for k in m.files.map.keys { origin[k] = (m.modelId, m.bits, m.groupSize) }
        }
        self.family = family
        self.files = merged
        self.origin = origin
    }

    /// One model (tests, benches).
    public init(family: QISModelFamily, files: ModelFiles, bits: Int, groupSize: Int, modelId: String = "model") {
        self.family = family
        self.files = files
        self.origin = Dictionary(uniqueKeysWithValues: files.map.keys.map { ($0, (modelId, bits, groupSize)) })
    }

    /// The `.safetensors` files of a component, sorted by logical path, each on disk.
    public func safetensorsURLs(for component: QISComponentName) throws -> [URL] {
        try files.requiredURLs(under: component.rawValue + "/", suffix: ".safetensors")
    }

    /// The quantization facts of the model that holds `component`'s weights. Files of one component must come from one model.
    public func quantization(for component: QISComponentName) throws -> QISQuantFacts {
        let prefix = component.rawValue + "/"
        let facts = Set(origin.filter { $0.key.hasPrefix(prefix) && $0.key.hasSuffix(".safetensors") }.map { "\($0.value.modelId)|\($0.value.bits)|\($0.value.groupSize)" })
        guard facts.count == 1, let any = origin.first(where: { $0.key.hasPrefix(prefix) && $0.key.hasSuffix(".safetensors") })?.value else {
            throw QISWeightsError(facts.isEmpty ? "weights files missing from the job: nothing under \(prefix)*.safetensors" : "weights of \(prefix) come from more than one model")
        }
        return QISQuantFacts(bits: any.bits, groupSize: any.groupSize)
    }

    public func bits(for component: QISComponentName) throws -> Int { try quantization(for: component).bits }
    public func groupSize(for component: QISComponentName) throws -> Int { try quantization(for: component).groupSize }

    /// A tokenizer built from the job's `<component>/tokenizer.json` + `tokenizer_config.json` (no folder involved).
    public func tokenizer(_ component: QISComponentName = .tokenizer) throws -> any Tokenizer {
        try TokenizerLoading.tokenizer(files, prefix: component.rawValue + "/")
    }
}

extension QISStoreModel {
    /// The weight components a family loads from a store job (D11: one `transformer/` for Fibo 2; D12: Anima carries both DiTs and the
    /// job's variant picks one).
    public static func requiredComponents(family: QISModelFamily, animaVariant: AnimaVariant? = nil) -> [QISComponentName] {
        switch family {
        case .krea2, .qwen21, .flux3, .h3image, .fibo2, .moss, .ideogram46:
            return [.textEncoder, .transformer, .vae]
        case .ltx25:
            return [.textEncoder, .transformer, .videoVae, .audioVae, .upscaler]
        case .anima:
            return [.textEncoder, .textConditioner, (animaVariant ?? .aesthetic).convertedComponent, .vae]
        case .wan22:
            // the denoiser components depend on the variant (`transformer/` for TI2V-5B; the two experts for the A14B pair): `WanSource` checks them
            return [.textEncoder, .vae]
        }
    }

    /// Refuses a job whose files lack something the family loads (before any weight is read): every component has at least one
    /// `.safetensors` file on disk, the tokenizer files are there, and the quantization facts of each component are unambiguous.
    public func validate(animaVariant: AnimaVariant? = nil) throws {
        for component in Self.requiredComponents(family: family, animaVariant: animaVariant) {
            _ = try safetensorsURLs(for: component)
            if ![.vae, .textConditioner, .videoVae, .audioVae, .upscaler].contains(component) { _ = try quantization(for: component) }
        }
        var tokenizers: [QISComponentName] = [.tokenizer]
        if family == .anima { tokenizers.append(.t5Tokenizer) }
        for t in tokenizers {
            for name in ["tokenizer.json", "tokenizer_config.json"] { _ = try files.url(t.rawValue + "/" + name) }
        }
    }
}

// MARK: - View directories (folder-only third-party APIs, D9)

/// A directory of symlinks named as a third-party loader expects, for the one API that only takes a folder (mlx-swift-lm's
/// `loadContainer(from:)` for the Stylus rewriter). It lives under `<engine temp dir>/views/<key>/`, is created before the load, and
/// removed by `remove()` (unload) or `removeAll()` (engine exit). The engine's own weight loading never goes through it.
public final class ViewDirectory: @unchecked Sendable {
    public let url: URL
    private var removed = false
    private let lock = NSLock()

    /// `links`: name relative to the view -> file it points to.
    public init(key: String, links: [String: URL], root: URL = ViewDirectory.defaultRoot) throws {
        let safe = key.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == "." ? String($0) : "_" }.joined()
        url = root.appendingPathComponent("views", isDirectory: true).appendingPathComponent(safe, isDirectory: true)
        let fm = FileManager.default
        try? fm.removeItem(at: url)
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        for (name, target) in links.sorted(by: { $0.key < $1.key }) {
            guard !name.isEmpty, !name.hasPrefix("/"), !name.split(separator: "/").contains("..") else {
                throw QISWeightsError("bad view entry \(name)")
            }
            let link = url.appendingPathComponent(name)
            try fm.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(at: link, withDestinationURL: target)
        }
    }

    public static var defaultRoot: URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("qis-engine-\(getpid())", isDirectory: true)
    }

    public func remove() {
        lock.lock(); defer { lock.unlock() }
        guard !removed else { return }
        removed = true
        try? FileManager.default.removeItem(at: url)
    }

    deinit { remove() }

    /// Removes every view directory this process created (engine exit).
    public static func removeAll(root: URL = ViewDirectory.defaultRoot) {
        try? FileManager.default.removeItem(at: root)
    }
}
