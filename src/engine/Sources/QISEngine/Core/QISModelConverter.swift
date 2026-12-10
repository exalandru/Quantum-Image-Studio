import Foundation
import MLX

/// A file the converter reads and copies verbatim (config, tokenizer): where it is and the name it gets in the output.
/// The name matters because a job names files by logical path and the file itself may be called anything.
public struct QISConvertFile: Sendable, Equatable {
    public let url: URL
    public let name: String

    public init(url: URL, name: String) {
        self.url = url
        self.name = name
    }

    /// A file that keeps its own name.
    public init(_ url: URL) {
        self.url = url
        self.name = url.lastPathComponent
    }
}

/// Source for converting an official (unquantized/FP8) HuggingFace snapshot: either snapshot directories (`qis-bench convert`,
/// parity tests) or, for the on-device conversion, a file map keyed by upstream repo path (`files`; `h3image`, `anima`).
public struct QISConvertSource: Sendable {
    public let root: URL
    public let textEncoder: URL?
    public let companion: URL?
    public let files: ModelFiles?
    public let modelId: String?
    public let sourceRepo: String?
    public let sourceRevision: String?

    public init(
        root: URL,
        textEncoder: URL? = nil,
        companion: URL? = nil,
        modelId: String? = nil,
        sourceRepo: String? = nil,
        sourceRevision: String? = nil
    ) {
        self.root = root
        self.textEncoder = textEncoder
        self.companion = companion
        self.files = nil
        self.modelId = modelId
        self.sourceRepo = sourceRepo
        self.sourceRevision = sourceRevision
    }

    /// The upstream files as a file map: logical path = path in the upstream repo (`transformer_diffusers/…`, `split_files/…`,
    /// `vae/…`, `tokenizer/…`, `t5_tokenizer/…`); no directory is listed.
    public init(
        files: ModelFiles,
        modelId: String? = nil,
        sourceRepo: String? = nil,
        sourceRevision: String? = nil
    ) {
        self.root = URL(fileURLWithPath: "/", isDirectory: true)
        self.textEncoder = nil
        self.companion = nil
        self.files = files
        self.modelId = modelId
        self.sourceRepo = sourceRepo
        self.sourceRevision = sourceRevision
    }
}

/// Streaming progress update emitted during model conversion.
public struct QISConvertProgress: Sendable {
    public let component: String
    public let tensor: Int
    public let tensors: Int
    public let bytesWritten: Int64

    public init(component: String, tensor: Int, tensors: Int, bytesWritten: Int64) {
        self.component = component
        self.tensor = tensor
        self.tensors = tensors
        self.bytesWritten = bytesWritten
    }
}

/// Terminal summary returned by `QISModelConverter.convert`.
public struct QISConvertResult: Sendable {
    public let out: URL
    public let bytes: Int64
    public let seconds: Double
    public let peakMemoryGB: Double
    public let manifest: QISModelManifest
}

public enum QISConvertError: Error, CustomStringConvertible {
    case invalidBits(Int)
    case invalidBitsForFamily(family: QISModelFamily, bits: Int, allowed: [Int])
    case invalidGroupSize(Int)
    case missingSource(String)
    case missingWeightScale(String)
    case renameFailed(from: URL, to: URL, errno: Int32)

    public var description: String {
        switch self {
        case .invalidBits(let b):
            return "unsupported quantization bits \(b) (expected 8, 6, or 4)"
        case .invalidBitsForFamily(let family, let b, let allowed):
            let list = allowed.map(String.init).joined(separator: ", ")
            return "unsupported quantization bits \(b) for family '\(family.rawValue)' (allowed: \(list))"
        case .invalidGroupSize(let g):
            return "unsupported quantization groupSize \(g) (expected 64)"
        case .missingSource(let msg):
            return "missing source weights: \(msg)"
        case .missingWeightScale(let key):
            return "missing FP8 weight_scale tensor for '\(key)'"
        case .renameFailed(let from, let to, let err):
            return "failed to rename \(from.path) -> \(to.path): \(String(cString: strerror(err)))"
        }
    }
}

/// Concatenates source tensors along axis 0 into one output tensor at conversion time (Ideogram 4.6: diffusers-split attention
/// `to_q` / `to_k` / `to_v` become the fused `attention.qkv` with rows [q; k; v], as the reference does in memory).
public struct QISFuseRule: Sendable {
    /// Maps an output key to `(fused output key, part index)`, or nil when the tensor is not part of a fused group.
    public let group: @Sendable (String) -> (outputKey: String, part: Int)?
    public let parts: Int

    public init(parts: Int, group: @escaping @Sendable (String) -> (outputKey: String, part: Int)?) {
        self.parts = parts
        self.group = group
    }
}

/// Streaming tensor-by-tensor on-device model converter.
///
/// Reads one tensor at a time (exact byte range from input safetensors), quantizes or converts it
/// on Metal, appends the raw bytes directly to the output shard while computing SHA-256, and frees
/// the tensor immediately. Writes to `<out>.partial/` and atomically renames on success; removes
/// `<out>.partial/` on cancel or error.
public enum QISModelConverter {
    /// Maximum shard size (5 GB).
    public static let defaultMaxShardBytes: Int64 = 5_000_000_000

    /// Converts an official snapshot for `family` into a prequantized QIS model directory at `out`.
    public static func convert(
        family: QISModelFamily,
        source: QISConvertSource,
        bits: Int,
        groupSize: Int = QISQuantizationPredicate.defaultGroupSize,
        out: URL,
        maxShardBytes: Int64 = defaultMaxShardBytes,
        shouldCancel: (() -> Bool)? = nil,
        onProgress: ((QISConvertProgress) -> Void)? = nil
    ) throws -> QISConvertResult {
        guard QISQuantizationPredicate.supportedBits.contains(bits) else {
            throw QISConvertError.invalidBits(bits)
        }
        let familyBits = QISQuantizationPredicate.supportedBits(for: family)
        guard familyBits.contains(bits) else {
            throw QISConvertError.invalidBitsForFamily(
                family: family,
                bits: bits,
                allowed: familyBits.sorted(by: >)
            )
        }
        guard groupSize == QISQuantizationPredicate.defaultGroupSize else {
            throw QISConvertError.invalidGroupSize(groupSize)
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        Memory.peakMemory = 0

        let partialURL = URL(
            fileURLWithPath: out.path + ".partial",
            isDirectory: true
        )
        let fm = FileManager.default
        if fm.fileExists(atPath: partialURL.path) {
            try fm.removeItem(at: partialURL)
        }
        try fm.createDirectory(at: partialURL, withIntermediateDirectories: true)

        var totalBytesWritten: Int64 = 0

        do {
            if shouldCancel?() == true { throw QISCancelled() }

            var componentManifests: [String: QISComponentManifest] = [:]
            let (inferredRepo, inferredRev) = source.files == nil ? inferSourceMetadata(from: source.root) : (family.rawValue, "local")
            let sourceRepo = source.sourceRepo ?? inferredRepo
            let sourceRevision = source.sourceRevision ?? inferredRev
            let modelId = source.modelId ?? sourceRepo

            // 1. Resolve per-family component sources.
            let plan = try resolveFamilySourcePlan(family: family, source: source)

            // 2. Convert text_encoder (quantized, filtered to needed Qwen3 / Qwen3.5 keys). A file-map H3 run converts none:
            //    its text encoder is the published `qwen3-vl-32b-text-encoder` component (D13).
            if !plan.textEncoderShards.isEmpty {
                let teConfig = textEncoderConfig(for: family)
                let tePrefix = try detectTextEncoderPrefix(shardURLs: plan.textEncoderShards)
                let teIsKeyNeeded: (String) -> Bool = { key in
                    if family == .moss {
                        return !key.hasPrefix("visual.") && !key.hasPrefix("model.visual.") && !key.hasPrefix("lm_head.")
                    }
                    return Qwen3TextEncoder.isNeededKey(key, prefix: tePrefix, config: teConfig)
                }
                let teManifest = try convertSafetensorsComponent(
                    componentName: QISComponentName.textEncoder.rawValue,
                    inputShardURLs: plan.textEncoderShards,
                    outputDirectory: partialURL.appendingPathComponent("text_encoder", isDirectory: true),
                    relativeDirectoryPrefix: "text_encoder",
                    baseFilename: "model",
                    bits: bits,
                    groupSize: groupSize,
                    maxShardBytes: maxShardBytes,
                    isFP8Source: family == .ideogram4,
                    isKeyNeeded: teIsKeyNeeded,
                    shouldQuantize: { key, shape in
                        QISQuantizationPredicate.shouldQuantize(
                            family: family,
                            component: .textEncoder,
                            key: key,
                            shape: shape,
                            groupSize: groupSize
                        )
                    },
                    denseTargetDType: { key, orig in
                        QISQuantizationPredicate.denseTargetDType(
                            family: family,
                            component: .textEncoder,
                            key: key,
                            originalDType: orig
                        )
                    },
                    storedBits: { key, _ in
                        QISQuantizationPredicate.storedBits(family: family, component: .textEncoder, key: key, requested: bits)
                    },
                    configFilesToCopy: plan.textEncoderConfigFiles,
                    bytesWrittenSoFar: &totalBytesWritten,
                    shouldCancel: shouldCancel,
                    onProgress: onProgress
                )
                componentManifests[QISComponentName.textEncoder.rawValue] = teManifest
            }

            // 3. Convert transformer(s).
            if family == .anima {
                // Anima: shared text_conditioner (llm_adapter, bf16 unquantized) + both DiTs
                // (`transformer_aesthetic` and `transformer_turbo`), so switching variants never reconverts.
                let adapterSource = plan.transformerShards
                let tcManifest = try convertSafetensorsComponent(
                    componentName: QISComponentName.textConditioner.rawValue,
                    inputShardURLs: adapterSource,
                    outputDirectory: partialURL.appendingPathComponent("text_conditioner", isDirectory: true),
                    relativeDirectoryPrefix: "text_conditioner",
                    baseFilename: "diffusion_pytorch_model",
                    bits: bits,
                    groupSize: groupSize,
                    maxShardBytes: maxShardBytes,
                    isFP8Source: false,
                    isKeyNeeded: nil,
                    keyTransform: AnimaTextAdapter.conditionerKey,
                    quantizeComponent: false,
                    shouldQuantize: { _, _ in false },
                    denseTargetDType: { _, _ in .bf16 },
                    configFilesToCopy: [],
                    bytesWrittenSoFar: &totalBytesWritten,
                    shouldCancel: shouldCancel,
                    onProgress: onProgress
                )
                componentManifests[QISComponentName.textConditioner.rawValue] = tcManifest

                let aesManifest = try convertSafetensorsComponent(
                    componentName: QISComponentName.transformerAesthetic.rawValue,
                    inputShardURLs: plan.transformerShards,
                    outputDirectory: partialURL.appendingPathComponent("transformer_aesthetic", isDirectory: true),
                    relativeDirectoryPrefix: "transformer_aesthetic",
                    baseFilename: "diffusion_pytorch_model",
                    bits: bits,
                    groupSize: groupSize,
                    maxShardBytes: maxShardBytes,
                    isFP8Source: false,
                    isKeyNeeded: nil,
                    keyTransform: AnimaTransformer.translateComfyUIKey,
                    shouldQuantize: { key, shape in
                        QISQuantizationPredicate.shouldQuantize(
                            family: .anima,
                            component: .transformerAesthetic,
                            key: key,
                            shape: shape,
                            groupSize: groupSize
                        )
                    },
                    denseTargetDType: { key, orig in
                        QISQuantizationPredicate.denseTargetDType(
                            family: .anima,
                            component: .transformerAesthetic,
                            key: key,
                            originalDType: orig
                        )
                    },
                    storedBits: { key, _ in
                        QISQuantizationPredicate.storedBits(family: .anima, component: .transformerAesthetic, key: key, requested: bits)
                    },
                    configFilesToCopy: [],
                    bytesWrittenSoFar: &totalBytesWritten,
                    shouldCancel: shouldCancel,
                    onProgress: onProgress
                )
                componentManifests[QISComponentName.transformerAesthetic.rawValue] = aesManifest

                if let turboShards = plan.unconditionalTransformerShards {
                    let turboManifest = try convertSafetensorsComponent(
                        componentName: QISComponentName.transformerTurbo.rawValue,
                        inputShardURLs: turboShards,
                        outputDirectory: partialURL.appendingPathComponent("transformer_turbo", isDirectory: true),
                        relativeDirectoryPrefix: "transformer_turbo",
                        baseFilename: "diffusion_pytorch_model",
                        bits: bits,
                        groupSize: groupSize,
                        maxShardBytes: maxShardBytes,
                        isFP8Source: false,
                        isKeyNeeded: nil,
                        keyTransform: AnimaTransformer.translateComfyUIKey,
                        shouldQuantize: { key, shape in
                            QISQuantizationPredicate.shouldQuantize(
                                family: .anima,
                                component: .transformerTurbo,
                                key: key,
                                shape: shape,
                                groupSize: groupSize
                            )
                        },
                        denseTargetDType: { key, orig in
                            QISQuantizationPredicate.denseTargetDType(
                                family: .anima,
                                component: .transformerTurbo,
                                key: key,
                                originalDType: orig
                            )
                        },
                        storedBits: { key, _ in
                            QISQuantizationPredicate.storedBits(family: .anima, component: .transformerTurbo, key: key, requested: bits)
                        },
                        configFilesToCopy: [],
                        bytesWrittenSoFar: &totalBytesWritten,
                        shouldCancel: shouldCancel,
                        onProgress: onProgress
                    )
                    componentManifests[QISComponentName.transformerTurbo.rawValue] = turboManifest
                }
            } else if family == .fibo2 {
                let devManifest = try convertSafetensorsComponent(
                    componentName: QISComponentName.transformerDev.rawValue,
                    inputShardURLs: plan.transformerShards,
                    outputDirectory: partialURL.appendingPathComponent("transformer_dev", isDirectory: true),
                    relativeDirectoryPrefix: "transformer_dev",
                    baseFilename: "diffusion_pytorch_model",
                    bits: bits,
                    groupSize: groupSize,
                    maxShardBytes: maxShardBytes,
                    isFP8Source: false,
                    isKeyNeeded: nil,
                    shouldQuantize: { key, shape in
                        QISQuantizationPredicate.shouldQuantize(
                            family: .fibo2,
                            component: .transformerDev,
                            key: key,
                            shape: shape,
                            groupSize: groupSize
                        )
                    },
                    denseTargetDType: { key, orig in
                        QISQuantizationPredicate.denseTargetDType(
                            family: .fibo2,
                            component: .transformerDev,
                            key: key,
                            originalDType: orig
                        )
                    },
                    configFilesToCopy: plan.transformerConfigFiles,
                    bytesWrittenSoFar: &totalBytesWritten,
                    shouldCancel: shouldCancel,
                    onProgress: onProgress
                )
                componentManifests[QISComponentName.transformerDev.rawValue] = devManifest

                if let turboShards = plan.unconditionalTransformerShards {
                    let turboManifest = try convertSafetensorsComponent(
                        componentName: QISComponentName.transformerTurbo.rawValue,
                        inputShardURLs: turboShards,
                        outputDirectory: partialURL.appendingPathComponent("transformer_turbo", isDirectory: true),
                        relativeDirectoryPrefix: "transformer_turbo",
                        baseFilename: "diffusion_pytorch_model",
                        bits: bits,
                        groupSize: groupSize,
                        maxShardBytes: maxShardBytes,
                        isFP8Source: false,
                        isKeyNeeded: nil,
                        shouldQuantize: { key, shape in
                            QISQuantizationPredicate.shouldQuantize(
                                family: .fibo2,
                                component: .transformerTurbo,
                                key: key,
                                shape: shape,
                                groupSize: groupSize
                            )
                        },
                        denseTargetDType: { key, orig in
                            QISQuantizationPredicate.denseTargetDType(
                                family: .fibo2,
                                component: .transformerTurbo,
                                key: key,
                                originalDType: orig
                            )
                        },
                        configFilesToCopy: plan.unconditionalTransformerConfigFiles,
                        bytesWrittenSoFar: &totalBytesWritten,
                        shouldCancel: shouldCancel,
                        onProgress: onProgress
                    )
                    componentManifests[QISComponentName.transformerTurbo.rawValue] = turboManifest
                }
            } else {
                var trKeyTransform: ((String) -> String?)? = nil
                var trFuse: QISFuseRule? = nil
                if family == .ideogram46 {
                    trKeyTransform = { Ideogram46Weights.keyTransform($0) }
                    trFuse = Ideogram46Weights.fuseRule
                }
                let trManifest = try convertSafetensorsComponent(
                    componentName: QISComponentName.transformer.rawValue,
                    inputShardURLs: plan.transformerShards,
                    outputDirectory: partialURL.appendingPathComponent("transformer", isDirectory: true),
                    relativeDirectoryPrefix: "transformer",
                    baseFilename: "diffusion_pytorch_model",
                    bits: bits,
                    groupSize: groupSize,
                    maxShardBytes: maxShardBytes,
                    isFP8Source: family == .ideogram4,
                    isKeyNeeded: family == .moss ? { key in key != "rope.bands" } : nil,
                    keyTransform: trKeyTransform,
                    fuse: trFuse,
                    shouldQuantize: { key, shape in
                        QISQuantizationPredicate.shouldQuantize(
                            family: family,
                            component: .transformer,
                            key: key,
                            shape: shape,
                            groupSize: groupSize
                        )
                    },
                    denseTargetDType: { key, orig in
                        QISQuantizationPredicate.denseTargetDType(
                            family: family,
                            component: .transformer,
                            key: key,
                            originalDType: orig
                        )
                    },
                    configFilesToCopy: plan.transformerConfigFiles,
                    bytesWrittenSoFar: &totalBytesWritten,
                    shouldCancel: shouldCancel,
                    onProgress: onProgress
                )
                componentManifests[QISComponentName.transformer.rawValue] = trManifest

                // 4. Convert unconditional_transformer (Ideogram 4 only).
                if let uncondShards = plan.unconditionalTransformerShards {
                    let uncondManifest = try convertSafetensorsComponent(
                        componentName: QISComponentName.unconditionalTransformer.rawValue,
                        inputShardURLs: uncondShards,
                        outputDirectory: partialURL.appendingPathComponent("unconditional_transformer", isDirectory: true),
                        relativeDirectoryPrefix: "unconditional_transformer",
                        baseFilename: "diffusion_pytorch_model",
                        bits: bits,
                        groupSize: groupSize,
                        maxShardBytes: maxShardBytes,
                        isFP8Source: true,
                        isKeyNeeded: nil,
                        shouldQuantize: { key, shape in
                            QISQuantizationPredicate.shouldQuantize(
                                family: family,
                                component: .unconditionalTransformer,
                                key: key,
                                shape: shape,
                                groupSize: groupSize
                            )
                        },
                        denseTargetDType: { key, orig in
                            QISQuantizationPredicate.denseTargetDType(
                                family: family,
                                component: .unconditionalTransformer,
                                key: key,
                                originalDType: orig
                            )
                        },
                        configFilesToCopy: plan.unconditionalTransformerConfigFiles,
                        bytesWrittenSoFar: &totalBytesWritten,
                        shouldCancel: shouldCancel,
                        onProgress: onProgress
                    )
                    componentManifests[QISComponentName.unconditionalTransformer.rawValue] = uncondManifest
                }
            }

            // 5. Copy VAE untouched (original dtype) + SHA-256.
            if shouldCancel?() == true { throw QISCancelled() }
            let vaeOutDir = partialURL.appendingPathComponent("vae", isDirectory: true)
            var vaeFiles: [QISManifestFile] = []
            var vaeTotalBytes: Int64 = 0
            let vaeDst = vaeOutDir.appendingPathComponent("diffusion_pytorch_model.safetensors")
            let (vaeBytes, vaeSHA) = try copyFileWithSHA256(from: plan.vaeURL, to: vaeDst, shouldCancel: shouldCancel)
            vaeFiles.append(QISManifestFile(path: "vae/diffusion_pytorch_model.safetensors", bytes: vaeBytes, sha256: vaeSHA))
            vaeTotalBytes += vaeBytes
            totalBytesWritten += vaeBytes
            for cfg in plan.vaeConfigFiles {
                if shouldCancel?() == true { throw QISCancelled() }
                let dst = vaeOutDir.appendingPathComponent(cfg.name)
                let (b, sha) = try copyFileWithSHA256(from: cfg.url, to: dst, shouldCancel: shouldCancel)
                vaeFiles.append(QISManifestFile(path: "vae/\(cfg.name)", bytes: b, sha256: sha))
                vaeTotalBytes += b
                totalBytesWritten += b
            }
            onProgress?(QISConvertProgress(component: "vae", tensor: 1, tensors: 1, bytesWritten: totalBytesWritten))
            componentManifests[QISComponentName.vae.rawValue] = QISComponentManifest(
                quantized: false,
                files: vaeFiles,
                totalBytes: vaeTotalBytes
            )

            // 6. Copy tokenizer files into `tokenizer/` + SHA-256.
            if shouldCancel?() == true { throw QISCancelled() }
            let tokOutDir = partialURL.appendingPathComponent("tokenizer", isDirectory: true)
            var tokFiles: [QISManifestFile] = []
            var tokTotalBytes: Int64 = 0
            let tokCount = max(1, plan.tokenizerFiles.count)
            for (idx, srcFile) in plan.tokenizerFiles.enumerated() {
                if shouldCancel?() == true { throw QISCancelled() }
                let dst = tokOutDir.appendingPathComponent(srcFile.name)
                let (b, sha) = try copyFileWithSHA256(from: srcFile.url, to: dst, shouldCancel: shouldCancel)
                tokFiles.append(QISManifestFile(path: "tokenizer/\(srcFile.name)", bytes: b, sha256: sha))
                tokTotalBytes += b
                totalBytesWritten += b
                onProgress?(QISConvertProgress(component: "tokenizer", tensor: idx + 1, tensors: tokCount, bytesWritten: totalBytesWritten))
            }
            componentManifests[QISComponentName.tokenizer.rawValue] = QISComponentManifest(
                quantized: false,
                files: tokFiles,
                totalBytes: tokTotalBytes
            )

            // 6b. Copy T5 tokenizer files into `t5_tokenizer/` (Anima only) + SHA-256.
            if let t5TokFiles = plan.t5TokenizerFiles {
                if shouldCancel?() == true { throw QISCancelled() }
                let t5OutDir = partialURL.appendingPathComponent("t5_tokenizer", isDirectory: true)
                var t5ManifestFiles: [QISManifestFile] = []
                var t5TotalBytes: Int64 = 0
                let t5Count = max(1, t5TokFiles.count)
                for (idx, srcFile) in t5TokFiles.enumerated() {
                    if shouldCancel?() == true { throw QISCancelled() }
                    let dst = t5OutDir.appendingPathComponent(srcFile.name)
                    let (b, sha) = try copyFileWithSHA256(from: srcFile.url, to: dst, shouldCancel: shouldCancel)
                    t5ManifestFiles.append(QISManifestFile(path: "t5_tokenizer/\(srcFile.name)", bytes: b, sha256: sha))
                    t5TotalBytes += b
                    totalBytesWritten += b
                    onProgress?(QISConvertProgress(component: "t5_tokenizer", tensor: idx + 1, tensors: t5Count, bytesWritten: totalBytesWritten))
                }
                componentManifests[QISComponentName.t5Tokenizer.rawValue] = QISComponentManifest(
                    quantized: false,
                    files: t5ManifestFiles,
                    totalBytes: t5TotalBytes
                )
            }

            // 7. Write `qis-model.json` manifest.
            let manifest = QISModelManifest(
                family: family,
                modelId: modelId,
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision,
                bits: bits,
                groupSize: groupSize,
                predicateVersion: QISQuantizationPredicate.predicateVersion,
                components: componentManifests
            )
            try manifest.write(to: partialURL)

            if shouldCancel?() == true { throw QISCancelled() }

            // 8. Atomic rename `<out>.partial/` -> `<out>`.
            let outParent = out.deletingLastPathComponent()
            try fm.createDirectory(at: outParent, withIntermediateDirectories: true)
            if fm.fileExists(atPath: out.path) {
                try fm.removeItem(at: out)
            }
            if Darwin.rename(partialURL.path, out.path) != 0 {
                throw QISConvertError.renameFailed(from: partialURL, to: out, errno: errno)
            }

            let elapsed = CFAbsoluteTimeGetCurrent() - startTime
            let peakGB = Double(Memory.peakMemory) / 1e9
            return QISConvertResult(
                out: out,
                bytes: manifest.totalBytes,
                seconds: elapsed,
                peakMemoryGB: peakGB,
                manifest: manifest
            )
        } catch {
            try? fm.removeItem(at: partialURL)
            throw error
        }
    }

    // MARK: - Generic Streaming Component Converter (also used directly by unit tests)

    /// Streams one component's safetensors shard(s) tensor by tensor, quantizing tensors selected
    /// by `shouldQuantize` and passing through the rest, writing sharded `.safetensors` files
    /// (≤ `maxShardBytes`) and optional `*.safetensors.index.json`.
    public static func convertSafetensorsComponent(
        componentName: String,
        inputShardURLs: [URL],
        outputDirectory: URL,
        relativeDirectoryPrefix: String,
        baseFilename: String,
        bits: Int,
        groupSize: Int = QISQuantizationPredicate.defaultGroupSize,
        maxShardBytes: Int64 = defaultMaxShardBytes,
        isFP8Source: Bool = false,
        isKeyNeeded: ((String) -> Bool)? = nil,
        keyTransform: ((String) -> String?)? = nil,
        fuse: QISFuseRule? = nil,
        quantizeComponent: Bool = true,
        shouldQuantize: (String, [Int]) -> Bool,
        denseTargetDType: (String, SafetensorsDType) -> SafetensorsDType = { _, orig in orig.isFP8 ? .bf16 : orig },
        storedBits: ((String, [Int]) -> Int)? = nil,
        configFilesToCopy: [QISConvertFile] = [],
        bytesWrittenSoFar: inout Int64,
        shouldCancel: (() -> Bool)? = nil,
        onProgress: ((QISConvertProgress) -> Void)? = nil
    ) throws -> QISComponentManifest {
        guard QISQuantizationPredicate.supportedBits.contains(bits) else {
            throw QISConvertError.invalidBits(bits)
        }

        // Open readers (headers only — zero tensor data in RAM).
        let readers = try inputShardURLs.map { try SafetensorsReader(url: $0) }
        var keyToReader: [String: Int] = [:]
        var orderedKeys: [(sourceKey: String, outputKey: String)] = []
        for (rIdx, reader) in readers.enumerated() {
            for name in reader.orderedTensorNames {
                if let isKeyNeeded, !isKeyNeeded(name) { continue }
                let outName: String
                if let keyTransform {
                    guard let mapped = keyTransform(name) else { continue }
                    outName = mapped
                } else {
                    outName = name
                }
                keyToReader[name] = rIdx
                orderedKeys.append((sourceKey: name, outputKey: outName))
            }
        }

        // Plan logical items: for FP8 sources, `.weight_scale` is paired with its `.weight` and not emitted.
        struct PlannedLogicalItem {
            let sourceKey: String
            /// More than one source tensor: rows concatenated in this order into one output tensor (`fuse`).
            let fuseSources: [String]
            let fp8ScaleKey: String?
            let quantize: Bool
            let targetDenseDType: SafetensorsDType
            /// Width this tensor is stored at: the component's `bits` unless `storedBits` says otherwise (mixed precision).
            let bits: Int
            let outputTensors: [PlannedOutputTensor]
        }

        var logicalItems: [PlannedLogicalItem] = []
        logicalItems.reserveCapacity(orderedKeys.count)

        var fusedParts: [String: [Int: String]] = [:]
        var fusedPlaced: Set<String> = []
        for entry in orderedKeys {
            let key = entry.sourceKey
            let outKey = entry.outputKey
            if let fuse, let g = fuse.group(outKey) {
                fusedParts[g.outputKey, default: [:]][g.part] = key
            }
        }
        for entry in orderedKeys {
            let key = entry.sourceKey
            let outKey = entry.outputKey
            if isFP8Source && key.hasSuffix(".weight_scale") {
                // Consumed alongside its paired `.weight`.
                continue
            }
            let reader = readers[keyToReader[key]!]
            let info = reader.tensors[key]!

            var fuseSources: [String] = []
            var plannedKey = outKey
            var plannedShape = info.shape
            if let fuse, let g = fuse.group(outKey) {
                // The group is emitted at the position of its first part; later parts are consumed there.
                if fusedPlaced.contains(g.outputKey) { continue }
                let parts = fusedParts[g.outputKey] ?? [:]
                guard (0 ..< fuse.parts).allSatisfy({ parts[$0] != nil }) else {
                    throw QISConvertError.missingSource("\(g.outputKey): fused parts \((0 ..< fuse.parts).filter { parts[$0] == nil }) are missing")
                }
                fuseSources = (0 ..< fuse.parts).map { parts[$0]! }
                let infos = fuseSources.map { readers[keyToReader[$0]!].tensors[$0]! }
                guard infos.allSatisfy({ $0.shape.count == 2 && $0.shape[1] == infos[0].shape[1] && $0.dtype == infos[0].dtype }) else {
                    throw QISConvertError.missingSource("\(g.outputKey): fused parts differ in column count or dtype")
                }
                plannedKey = g.outputKey
                plannedShape = [infos.reduce(0) { $0 + $1.shape[0] }, infos[0].shape[1]]
                fusedPlaced.insert(g.outputKey)
            }

            var scaleKey: String? = nil
            if isFP8Source && key.hasSuffix(".weight") && fuseSources.isEmpty {
                let candidate = String(key.dropLast(".weight".count)) + ".weight_scale"
                if keyToReader[candidate] != nil {
                    scaleKey = candidate
                } else if info.dtype.isFP8 {
                    throw QISConvertError.missingWeightScale(key)
                }
            }

            let quant = quantizeComponent && shouldQuantize(plannedKey, plannedShape)
            if quant {
                let prefix = String(plannedKey.dropLast(".weight".count))
                let itemBits = storedBits?(plannedKey, plannedShape) ?? bits
                guard QISQuantizationPredicate.supportedBits.contains(itemBits) else {
                    throw QISConvertError.invalidBits(itemBits)
                }
                let shapes = QISQuantizationPredicate.quantizedShapes(
                    originalShape: plannedShape,
                    bits: itemBits,
                    groupSize: groupSize
                )
                logicalItems.append(
                    PlannedLogicalItem(
                        sourceKey: key,
                        fuseSources: fuseSources,
                        fp8ScaleKey: scaleKey,
                        quantize: true,
                        targetDenseDType: .bf16,
                        bits: itemBits,
                        outputTensors: [
                            PlannedOutputTensor(name: "\(prefix).weight", dtype: .u32, shape: shapes.weight),
                            PlannedOutputTensor(name: "\(prefix).scales", dtype: .bf16, shape: shapes.scales),
                            PlannedOutputTensor(name: "\(prefix).biases", dtype: .bf16, shape: shapes.biases),
                        ]
                    )
                )
            } else {
                let targetDT = denseTargetDType(plannedKey, info.dtype)
                logicalItems.append(
                    PlannedLogicalItem(
                        sourceKey: key,
                        fuseSources: fuseSources,
                        fp8ScaleKey: scaleKey,
                        quantize: false,
                        targetDenseDType: targetDT,
                        bits: bits,
                        outputTensors: [
                            PlannedOutputTensor(name: plannedKey, dtype: targetDT, shape: plannedShape),
                        ]
                    )
                )
            }
        }

        // Partition logical items into output shards <= maxShardBytes.
        let shardPlannedTensors = partitionIntoShards(
            groups: logicalItems.map(\.outputTensors),
            maxShardBytes: maxShardBytes
        )
        let numShards = shardPlannedTensors.count

        // Map each output tensor name back to its logical item (preserving order).
        var itemIndex = 0
        var shardItemSlices: [ArraySlice<PlannedLogicalItem>] = []
        shardItemSlices.reserveCapacity(numShards)
        for shardTensors in shardPlannedTensors {
            let startItem = itemIndex
            var count = 0
            while count < shardTensors.count {
                count += logicalItems[itemIndex].outputTensors.count
                itemIndex += 1
            }
            shardItemSlices.append(logicalItems[startItem ..< itemIndex])
        }

        let totalLogicalTensors = logicalItems.count
        var processedTensors = 0
        var manifestFiles: [QISManifestFile] = []
        var componentBytes: Int64 = 0
        var weightMap: [String: String] = [:]

        let safetensorsMeta: [String: String] = [
            "qis_format_version": "\(QISModelManifest.currentFormatVersion)",
            "qis_quantized": "true",
            "qis_bits": "\(bits)",
            "qis_group_size": "\(groupSize)",
            "qis_predicate_version": "\(QISQuantizationPredicate.predicateVersion)",
        ]

        for (shardIdx, plannedTensors) in shardPlannedTensors.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }

            let shardFilename: String
            if numShards == 1 {
                shardFilename = "\(baseFilename).safetensors"
            } else {
                shardFilename = String(format: "%@-%05d-of-%05d.safetensors", baseFilename, shardIdx + 1, numShards)
            }
            let shardURL = outputDirectory.appendingPathComponent(shardFilename)
            let writer = try SafetensorsSingleShardWriter(
                url: shardURL,
                plannedTensors: plannedTensors,
                metadata: safetensorsMeta
            )

            for item in shardItemSlices[shardIdx] {
                if shouldCancel?() == true { throw QISCancelled() }

                try autoreleasepool {
                    var tensor: MLXArray
                    if item.fuseSources.isEmpty {
                        let srcReader = readers[keyToReader[item.sourceKey]!]
                        tensor = try srcReader.readTensor(item.sourceKey)
                    } else {
                        let pieces = try item.fuseSources.map { try readers[keyToReader[$0]!].readTensor($0) }
                        tensor = concatenated(pieces, axis: 0)
                    }

                    if let scaleKey = item.fp8ScaleKey {
                        let scaleReader = readers[keyToReader[scaleKey]!]
                        let scale = try scaleReader.readTensor(scaleKey)
                        tensor = QISQuantizationPredicate.dequantizeFP8(weight: tensor, weightScale: scale)
                    }

                    if item.quantize {
                        let (wq, scales, biases) = QISQuantizationPredicate.quantizeWeight(
                            tensor,
                            bits: item.bits,
                            groupSize: groupSize
                        )
                        eval(wq, scales, biases)
                        try writer.append(name: item.outputTensors[0].name, array: wq)
                        try writer.append(name: item.outputTensors[1].name, array: scales)
                        try writer.append(name: item.outputTensors[2].name, array: biases)
                    } else {
                        let targetMLX = item.targetDenseDType.mlxDType
                        let outTensor = tensor.dtype == targetMLX ? tensor : tensor.asType(targetMLX)
                        eval(outTensor)
                        try writer.append(name: item.outputTensors[0].name, array: outTensor)
                    }
                }
                Memory.clearCache()

                processedTensors += 1
                let currentBytes = bytesWrittenSoFar + writer.bytesWritten
                onProgress?(
                    QISConvertProgress(
                        component: componentName,
                        tensor: processedTensors,
                        tensors: totalLogicalTensors,
                        bytesWritten: currentBytes
                    )
                )
            }

            let info = try writer.finalize()
            bytesWrittenSoFar += info.bytes
            componentBytes += info.bytes
            manifestFiles.append(
                QISManifestFile(
                    path: "\(relativeDirectoryPrefix)/\(info.filename)",
                    bytes: info.bytes,
                    sha256: info.sha256
                )
            )
            for name in info.tensorNames {
                weightMap[name] = info.filename
            }
        }

        // Write HF-compatible shard index when > 1 shard.
        if numShards > 1 {
            let indexFilename = "\(baseFilename).safetensors.index.json"
            let indexURL = outputDirectory.appendingPathComponent(indexFilename)
            let indexObj: [String: Any] = [
                "metadata": ["total_size": componentBytes],
                "weight_map": weightMap,
            ]
            let indexData = try JSONSerialization.data(withJSONObject: indexObj, options: [.prettyPrinted, .sortedKeys])
            try indexData.write(to: indexURL, options: .atomic)
            let (idxBytes, idxSHA) = try sha256OfFile(at: indexURL)
            bytesWrittenSoFar += idxBytes
            componentBytes += idxBytes
            manifestFiles.append(
                QISManifestFile(
                    path: "\(relativeDirectoryPrefix)/\(indexFilename)",
                    bytes: idxBytes,
                    sha256: idxSHA
                )
            )
        }

        // Copy component config files if any.
        for cfg in configFilesToCopy {
            if shouldCancel?() == true { throw QISCancelled() }
            let dst = outputDirectory.appendingPathComponent(cfg.name)
            let (b, sha) = try copyFileWithSHA256(from: cfg.url, to: dst, shouldCancel: shouldCancel)
            bytesWrittenSoFar += b
            componentBytes += b
            manifestFiles.append(
                QISManifestFile(
                    path: "\(relativeDirectoryPrefix)/\(cfg.name)",
                    bytes: b,
                    sha256: sha
                )
            )
        }

        return QISComponentManifest(
            quantized: quantizeComponent,
            bits: quantizeComponent ? bits : nil,
            groupSize: quantizeComponent ? groupSize : nil,
            files: manifestFiles,
            totalBytes: componentBytes
        )
    }

    // MARK: - Family Source Resolution

    private struct FamilySourcePlan {
        /// Empty when the family converts no text encoder in this run (H3 from a file map: the published Qwen3-VL component is used).
        let textEncoderShards: [URL]
        let textEncoderConfigFiles: [QISConvertFile]
        let transformerShards: [URL]
        let transformerConfigFiles: [QISConvertFile]
        let unconditionalTransformerShards: [URL]?
        let unconditionalTransformerConfigFiles: [QISConvertFile]
        let vaeURL: URL
        let vaeConfigFiles: [QISConvertFile]
        let tokenizerFiles: [QISConvertFile]
        let t5TokenizerFiles: [QISConvertFile]?
    }

    private static func textEncoderConfig(for family: QISModelFamily) -> Qwen3TextConfig {
        switch family {
        case .krea2: return .krea2
        case .ideogram4: return .ideogram4
        case .ideogram46: return .ideogram46
        case .h3image: return .h3Image
        case .qwen21: return .qwen21
        case .flux3: return .flux3
        case .anima: return .anima
        case .fibo2: return .fibo2
        case .moss: return .krea2  // unused for .moss (uses Qwen35TextEncoder key filter)
        case .ltx25: return .krea2  // unused for .ltx25 (own converter, `LTXConverter`)
        }
    }

    private static func detectTextEncoderPrefix(shardURLs: [URL]) throws -> String {
        let candidates = ["model.language_model.", "language_model.", "model."]
        for url in shardURLs {
            let reader = try SafetensorsReader(url: url)
            for candidate in candidates {
                if reader.tensors["\(candidate)embed_tokens.weight"] != nil {
                    return candidate
                }
            }
            if reader.tensors["embed_tokens.weight"] != nil {
                return ""
            }
        }
        return ""
    }

    private static func resolveFamilySourcePlan(
        family: QISModelFamily,
        source: QISConvertSource
    ) throws -> FamilySourcePlan {
        let fm = FileManager.default
        if let files = source.files {
            return try resolveFileMapPlan(family: family, files: files)
        }
        let root = source.root

        func existingConfigJSONs(in dir: URL) -> [QISConvertFile] {
            let candidate = dir.appendingPathComponent("config.json")
            return fm.fileExists(atPath: candidate.path) ? [QISConvertFile(candidate)] : []
        }

        func tokenizerFiles(in dir: URL) throws -> [QISConvertFile] {
            guard fm.fileExists(atPath: dir.path) else {
                throw QISConvertError.missingSource("tokenizer directory not found: \(dir.path)")
            }
            let allowedNames: Set<String> = [
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "added_tokens.json",
                "special_tokens_map.json",
                "chat_template.json",
                "chat_template.jinja",
                "preprocessor_config.json",
            ]
            let entries = try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
                .filter { allowedNames.contains($0.lastPathComponent) }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            guard entries.contains(where: { $0.lastPathComponent == "tokenizer.json" }) else {
                throw QISConvertError.missingSource("tokenizer.json not found in \(dir.path)")
            }
            return entries.map { QISConvertFile($0) }
        }

        switch family {
        case .krea2:
            let paths = Krea2ModelPaths(snapshotRoot: root)
            guard fm.fileExists(atPath: paths.transformerURL.path) else {
                throw QISConvertError.missingSource("krea2 transformer: \(paths.transformerURL.path)")
            }
            guard fm.fileExists(atPath: paths.textEncoderURL.path) else {
                throw QISConvertError.missingSource("krea2 text_encoder: \(paths.textEncoderURL.path)")
            }
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("krea2 vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: [paths.textEncoderURL],
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderURL.deletingLastPathComponent()),
                transformerShards: [paths.transformerURL],
                transformerConfigFiles: existingConfigJSONs(in: root.appendingPathComponent("transformer", isDirectory: true)),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.tokenizerDirectory),
                t5TokenizerFiles: nil
            )

        case .ideogram4:
            let paths = Ideogram4ModelPaths(snapshotRoot: root)
            guard fm.fileExists(atPath: paths.conditionalTransformerURL.path) else {
                throw QISConvertError.missingSource("ideogram4 transformer: \(paths.conditionalTransformerURL.path)")
            }
            guard fm.fileExists(atPath: paths.unconditionalTransformerURL.path) else {
                throw QISConvertError.missingSource("ideogram4 unconditional_transformer: \(paths.unconditionalTransformerURL.path)")
            }
            guard fm.fileExists(atPath: paths.textEncoderURL.path) else {
                throw QISConvertError.missingSource("ideogram4 text_encoder: \(paths.textEncoderURL.path)")
            }
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("ideogram4 vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: [paths.textEncoderURL],
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderURL.deletingLastPathComponent()),
                transformerShards: [paths.conditionalTransformerURL],
                transformerConfigFiles: existingConfigJSONs(in: paths.conditionalTransformerURL.deletingLastPathComponent()),
                unconditionalTransformerShards: [paths.unconditionalTransformerURL],
                unconditionalTransformerConfigFiles: existingConfigJSONs(in: paths.unconditionalTransformerURL.deletingLastPathComponent()),
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.tokenizerDirectory),
                t5TokenizerFiles: nil
            )

        case .ideogram46:
            // Upstream `Ideogram-4.6-dev` snapshot: transformer/ (diffusers-split attention, 2 shards + index), text_encoder/
            // (Qwen3-VL, `language_model.*` + `visual.*`, no lm_head), vae/ (AutoencoderKLFlux2), tokenizer/.
            let paths = Ideogram46ModelPaths(snapshotRoot: root)
            let trShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.transformerDirectory)
            let teShards = try QuantizedWeightStore.resolveShardURLs(
                directory: paths.textEncoderDirectory,
                indexFilename: "model.safetensors.index.json",
                singleFilename: "model.safetensors"
            )
            for shard in trShards + teShards where !fm.fileExists(atPath: shard.path) {
                throw QISConvertError.missingSource("ideogram46 weights: \(shard.path)")
            }
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("ideogram46 vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDirectory),
                transformerShards: trShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.transformerDirectory),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.tokenizerDirectory),
                t5TokenizerFiles: nil
            )

        case .h3image:
            let paths = H3ImageModelPaths(snapshotRoot: root, textEncoderDirectory: source.textEncoder)
            let trShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.transformerDirectory)
            // H3 keeps layers 0..<51 only: shards that hold nothing the conditioner loads (the tail layers,
            // `lm_head`, vision tower) are neither required nor read, so installs need not download them.
            let teIndexURL = paths.textEncoderDirectory.appendingPathComponent("model.safetensors.index.json")
            let teShards: [URL]
            if let needed = Qwen3TextEncoder.neededShardNames(indexURL: teIndexURL, config: .h3Image) {
                teShards = needed.map { paths.textEncoderDirectory.appendingPathComponent($0) }
            } else {
                teShards = try QuantizedWeightStore.resolveShardURLs(
                    directory: paths.textEncoderDirectory,
                    indexFilename: "model.safetensors.index.json",
                    singleFilename: "model.safetensors"
                )
            }
            for shard in teShards where !fm.fileExists(atPath: shard.path) {
                throw QISConvertError.missingSource("h3image text_encoder shard: \(shard.path)")
            }
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("h3image vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDirectory),
                transformerShards: trShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.transformerDirectory),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.tokenizerDirectory),
                t5TokenizerFiles: nil
            )

        case .qwen21:
            let paths = Qwen21ModelPaths(snapshotRoot: root)
            let trShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.transformerDirectory)
            let teShards = try QuantizedWeightStore.resolveShardURLs(
                directory: paths.textEncoderDirectory,
                indexFilename: "model.safetensors.index.json",
                singleFilename: "model.safetensors"
            )
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("qwen21 vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDirectory),
                transformerShards: trShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.transformerDirectory),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.processorDirectory),
                t5TokenizerFiles: nil
            )

        case .flux3:
            let paths = Flux3ModelPaths(snapshotRoot: root)
            let trShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.transformerDirectory)
            let teShards = try QuantizedWeightStore.resolveShardURLs(
                directory: paths.textEncoderDirectory,
                indexFilename: "model.safetensors.index.json",
                singleFilename: "model.safetensors"
            )
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("flux3 vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDirectory),
                transformerShards: trShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.transformerDirectory),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.textEncoderDirectory),
                t5TokenizerFiles: nil
            )

        case .anima:
            let paths = AnimaModelPaths(snapshotRoot: root, companionRoot: source.companion)
            guard fm.fileExists(atPath: paths.aestheticTransformerURL.path) else {
                throw QISConvertError.missingSource("anima aesthetic transformer: \(paths.aestheticTransformerURL.path)")
            }
            guard fm.fileExists(atPath: paths.turboTransformerURL.path) else {
                throw QISConvertError.missingSource("anima turbo transformer: \(paths.turboTransformerURL.path)")
            }
            guard fm.fileExists(atPath: paths.textEncoderURL.path) else {
                throw QISConvertError.missingSource("anima text_encoder: \(paths.textEncoderURL.path)")
            }
            guard fm.fileExists(atPath: paths.vaeURL.path) else {
                throw QISConvertError.missingSource("anima vae: \(paths.vaeURL.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: [paths.textEncoderURL],
                textEncoderConfigFiles: [],
                transformerShards: [paths.aestheticTransformerURL],
                transformerConfigFiles: [],
                unconditionalTransformerShards: [paths.turboTransformerURL],
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeURL,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeURL.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.qwenTokenizerDirectory),
                t5TokenizerFiles: try tokenizerFiles(in: paths.t5TokenizerDirectory)
            )

        case .fibo2:
            let paths = Fibo2ModelPaths(devRoot: root, turboRoot: source.companion)
            let devTrShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.devTransformerDir)
            let teShards = try QuantizedWeightStore.resolveShardURLs(
                directory: paths.textEncoderDir,
                indexFilename: "model.safetensors.index.json",
                singleFilename: "model.safetensors"
            )
            guard fm.fileExists(atPath: paths.vaeFile.path) else {
                throw QISConvertError.missingSource("fibo2 vae: \(paths.vaeFile.path)")
            }
            var turboShards: [URL]? = nil
            var turboConfigs: [QISConvertFile] = []
            if let turboDir = paths.turboTransformerDir {
                turboShards = try QuantizedWeightStore.resolveShardURLs(directory: turboDir)
                turboConfigs = existingConfigJSONs(in: turboDir)
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDir),
                transformerShards: devTrShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.devTransformerDir),
                unconditionalTransformerShards: turboShards,
                unconditionalTransformerConfigFiles: turboConfigs,
                vaeURL: paths.vaeFile,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeFile.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.processorDir),
                t5TokenizerFiles: nil
            )

        case .ltx25:
            throw QISConvertError.missingSource("ltx25 is converted by LTXConverter (qis-bench convert ltx25), not by the generic converter")

        case .moss:
            let paths = MossModelPaths(root: root)
            let trShards = try QuantizedWeightStore.resolveShardURLs(directory: paths.transformerDirectory)
            let teShards = try QuantizedWeightStore.resolveShardURLs(
                directory: paths.textEncoderDirectory,
                indexFilename: "model.safetensors.index.json",
                singleFilename: "model.safetensors"
            )
            guard fm.fileExists(atPath: paths.vaeFile.path) else {
                throw QISConvertError.missingSource("moss vae: \(paths.vaeFile.path)")
            }
            return FamilySourcePlan(
                textEncoderShards: teShards,
                textEncoderConfigFiles: existingConfigJSONs(in: paths.textEncoderDirectory),
                transformerShards: trShards,
                transformerConfigFiles: existingConfigJSONs(in: paths.transformerDirectory),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: paths.vaeFile,
                vaeConfigFiles: existingConfigJSONs(in: paths.vaeFile.deletingLastPathComponent()),
                tokenizerFiles: try tokenizerFiles(in: paths.tokenizerDirectory),
                t5TokenizerFiles: nil
            )
        }
    }

    // MARK: - File-map sources (on-device conversion, H3 and Anima)

    /// The upstream logical paths a file-map conversion needs, per family. Only `h3image` and `anima` convert on the device;
    /// every other family is published ready-made.
    public static func fileMapRequirements(for family: QISModelFamily) -> (required: [String], prefixes: [String])? {
        switch family {
        case .h3image:
            return (
                ["vae_diffusers/diffusion_pytorch_model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"],
                ["transformer_diffusers/"]
            )
        case .anima:
            return (
                [
                    "split_files/diffusion_models/\(AnimaVariant.aesthetic.weightFilename)",
                    "split_files/diffusion_models/\(AnimaVariant.turbo.weightFilename)",
                    "split_files/text_encoders/qwen_3_06b_base.safetensors",
                    "vae/diffusion_pytorch_model.safetensors",
                    "tokenizer/tokenizer.json",
                    "t5_tokenizer/tokenizer.json",
                ],
                []
            )
        case .krea2, .ideogram4, .ideogram46, .qwen21, .flux3, .fibo2, .moss, .ltx25:
            return nil
        }
    }

    /// Checks a file-map source before anything is read: every required logical path is in the map and on disk.
    public static func validateFileMap(family: QISModelFamily, files: ModelFiles) throws {
        guard let req = fileMapRequirements(for: family) else {
            throw QISConvertError.missingSource("family '\(family.rawValue)' is not converted on the device (it is published ready-made)")
        }
        do {
            for path in req.required { _ = try files.url(path) }
            for prefix in req.prefixes { _ = try files.requiredURLs(under: prefix, suffix: ".safetensors") }
        } catch let error as QISWeightsError {
            throw QISConvertError.missingSource(error.message)
        }
    }

    private static func resolveFileMapPlan(family: QISModelFamily, files: ModelFiles) throws -> FamilySourcePlan {
        try validateFileMap(family: family, files: files)
        let tokenizerNames: Set<String> = [
            "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
            "special_tokens_map.json", "chat_template.json", "chat_template.jinja", "preprocessor_config.json",
        ]
        /// The tokenizer files of one logical folder, keyed by their name inside it.
        func tokenizerFiles(_ prefix: String) throws -> [QISConvertFile] {
            try files.files(under: prefix)
                .filter { !$0.logical.dropFirst(prefix.count).contains("/") && tokenizerNames.contains(String($0.logical.dropFirst(prefix.count))) }
                .map { QISConvertFile(url: try files.url($0.logical), name: String($0.logical.dropFirst(prefix.count))) }
        }
        func config(_ logical: String) -> [QISConvertFile] {
            guard files.has(logical), let u = try? files.url(logical) else { return [] }
            return [QISConvertFile(url: u, name: "config.json")]
        }

        switch family {
        case .h3image:
            return FamilySourcePlan(
                textEncoderShards: [],
                textEncoderConfigFiles: [],
                transformerShards: try files.requiredURLs(under: "transformer_diffusers/", suffix: ".safetensors"),
                transformerConfigFiles: config("transformer_diffusers/config.json"),
                unconditionalTransformerShards: nil,
                unconditionalTransformerConfigFiles: [],
                vaeURL: try files.url("vae_diffusers/diffusion_pytorch_model.safetensors"),
                vaeConfigFiles: config("vae_diffusers/config.json"),
                tokenizerFiles: try tokenizerFiles("tokenizer/"),
                t5TokenizerFiles: nil
            )
        case .anima:
            return FamilySourcePlan(
                textEncoderShards: [try files.url("split_files/text_encoders/qwen_3_06b_base.safetensors")],
                textEncoderConfigFiles: [],
                transformerShards: [try files.url("split_files/diffusion_models/\(AnimaVariant.aesthetic.weightFilename)")],
                transformerConfigFiles: [],
                unconditionalTransformerShards: [try files.url("split_files/diffusion_models/\(AnimaVariant.turbo.weightFilename)")],
                unconditionalTransformerConfigFiles: [],
                vaeURL: try files.url("vae/diffusion_pytorch_model.safetensors"),
                vaeConfigFiles: config("vae/config.json"),
                tokenizerFiles: try tokenizerFiles("tokenizer/"),
                t5TokenizerFiles: try tokenizerFiles("t5_tokenizer/")
            )
        case .krea2, .ideogram4, .ideogram46, .qwen21, .flux3, .fibo2, .moss, .ltx25:
            throw QISConvertError.missingSource("family '\(family.rawValue)' is not converted on the device (it is published ready-made)")
        }
    }

    private static func inferSourceMetadata(from root: URL) -> (repo: String, revision: String) {
        // Detect standard HF cache layout: .../models--<org>--<name>/snapshots/<rev>
        let components = root.standardizedFileURL.pathComponents
        if let snapIdx = components.lastIndex(of: "snapshots"),
           snapIdx >= 1,
           snapIdx + 1 < components.count
        {
            let rev = components[snapIdx + 1]
            let repoDir = components[snapIdx - 1]
            if repoDir.hasPrefix("models--") {
                let parts = repoDir.dropFirst("models--".count).split(separator: "--", maxSplits: 1)
                if parts.count == 2 {
                    return ("\(parts[0])/\(parts[1])", rev)
                }
            }
            return (repoDir, rev)
        }
        return (root.lastPathComponent, "local")
    }
}
