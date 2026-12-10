import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

public struct RawGenerationResult: Sendable {
    public let text: String
    public let promptTokens: Int
    public let generationTokens: Int
    public let promptTps: Double
    public let generationTps: Double
    public let latencySeconds: Double
    public let peakMemoryGB: Double
    public let stopReason: String
    public let thinkingContextAccepted: Bool
}

public struct RewriteResult: Sendable {
    public let output: String
    public let promptTokens: Int
    public let generationTokens: Int
    public let latencySeconds: Double
    public let peakMemoryGB: Double
    public let retried: Bool
    public let thinkingContextAccepted: Bool
}

public enum PromptRewriterError: Error, LocalizedError, Equatable {
    case guaranteesFailed(reasons: [String])

    public var errorDescription: String? {
        switch self {
        case .guaranteesFailed(let reasons):
            return reasons.joined(separator: "; ")
        }
    }
}

/// Resident MLX-Swift-LM prompt rewriter session shared by `qis-engine` and `qis-rewrite`.
public final class PromptRewriterSession: @unchecked Sendable {
    public let modelDirectory: URL
    public let container: ModelContainer
    public let loadSeconds: Double
    public let loadPeakMemoryGB: Double
    /// The prompt format this session serves, detected from the model's `stylus.json` marker at load time.
    public let promptFormat: PromptFormat
    private let view: ViewDirectory?

    private init(
        modelDirectory: URL,
        container: ModelContainer,
        loadSeconds: Double,
        loadPeakMemoryGB: Double,
        promptFormat: PromptFormat,
        view: ViewDirectory? = nil
    ) {
        self.view = view
        self.modelDirectory = modelDirectory
        self.container = container
        self.loadSeconds = loadSeconds
        self.loadPeakMemoryGB = loadPeakMemoryGB
        self.promptFormat = promptFormat
    }

    /// Removes the view directory of a store job (unload / engine exit). The model stays usable until released.
    public func close() { view?.remove() }

    /// The logical paths of the store model the rewriter needs (`gemma-4-e4b-it`: `model/…` config + weights, `tokenizer/…`).
    public static let storeModelId = "gemma-4-e4b-it"

    /// The model ids the rewriter slot of a `rewrite` job accepts: the store Gemma, and the developer's custom folder
    /// (the app's Settings toggle builds a job with `custom-rewriter`; a published Stylus would carry `stylus-4b`).
    public static let acceptedModelIds: [String] = [storeModelId, "custom-rewriter", "stylus-4b"]

    /// The format a set of rewriter files serves: the `stylus.json` marker (a job's `model/stylus.json`, a folder's
    /// `stylus.json`) with the supported `promptFormat` selects the Stylus format; no marker is the Gemma path.
    public static func promptFormat(markerURL: URL?) throws -> PromptFormat {
        guard let marker = try StylusMarker.load(from: markerURL) else { return .gemma }
        guard marker.promptFormat == StylusMarker.supportedPromptFormat else {
            throw StylusMarkerError.unknownPromptFormat(marker.promptFormat)
        }
        return .stylus
    }

    /// What the files of a store job must hold.
    public static func validate(_ files: ModelFiles) throws {
        for f in ["model/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] { _ = try files.url(f) }
        _ = try files.requiredURLs(under: "model/", suffix: ".safetensors")
    }

    /// What the view directory holds: `model/*` and `tokenizer/*` flattened into one folder, each name linked to the job's file.
    public static func viewLinks(_ files: ModelFiles) throws -> [String: URL] {
        var links: [String: URL] = [:]
        for prefix in ["model/", "tokenizer/"] {
            for (logical, url) in files.files(under: prefix) {
                let name = String(logical.dropFirst(prefix.count))
                guard links[name] == nil else {
                    throw QISWeightsError("\(logical) collides with another file of the rewriter view (\(name))")
                }
                links[name] = url
            }
        }
        return links
    }

    /// The checkpoint prefix of an MTP draft head (oMLX oQ `-mtp` builds: `language_model.mtp.*` in `model-mtp.safetensors`).
    static let draftHeadPrefix = "language_model.mtp."

    /// The rewriter decodes without speculation, and mlx-swift-lm's Gemma 4 refuses `mtp` keys, so draft-head shards are
    /// dropped. The safetensors index then names a missing file, so it goes too: the loader falls back to the `model*` shards.
    /// A shard mixing draft-head and backbone tensors is refused rather than half-loaded.
    static func withoutDraftHead(_ links: [String: URL]) throws -> [String: URL] {
        var kept = links
        var dropped = false
        for (name, url) in links where name.hasSuffix(".safetensors") {
            let names = try SafetensorsReader(url: url).tensors.keys
            let head = names.filter { $0.hasPrefix(draftHeadPrefix) }.count
            if head == 0 { continue }
            guard head == names.count else {
                throw QISWeightsError("rewriter: \(name) mixes MTP draft-head and backbone tensors")
            }
            kept[name] = nil
            dropped = true
        }
        if dropped { kept["model.safetensors.index.json"] = nil }
        return kept
    }

    /// One `.scales` tensor and its `.weight` sibling, read from the safetensors headers only (no tensor is loaded).
    public static func verifyQuantizationHeaders(_ files: [URL], bits: Int, groupSize: Int) throws {
        guard bits > 0 else { return }
        for f in files {
            let tensors = try SafetensorsReader(url: f).tensors
            // a projection of a transformer layer (the embedding table may be quantized differently)
            let candidates = tensors.keys
                .filter { $0.hasSuffix(".scales") && $0.contains(".layers.") && tensors[String($0.dropLast(7)) + ".weight"] != nil }
                .sorted()
            guard let sc = candidates.first else { continue }
            let scales = tensors[sc]!, packed = tensors[String(sc.dropLast(7)) + ".weight"]!
            guard let sl = scales.shape.last, let pl = packed.shape.last, (pl * 32) % bits == 0, sl * groupSize == pl * 32 / bits else {
                throw QISWeightsError(
                    "rewriter: the job says \(bits)-bit, group \(groupSize), but \(sc.dropLast(7)) has packed \(packed.shape) and scales \(scales.shape)"
                )
            }
            return
        }
        throw QISWeightsError("rewriter: the job says \(bits)-bit, group \(groupSize), but the weights hold no quantized Linear")
    }

    /// Store form. mlx-swift-lm's `loadContainer(from:)` only takes a folder and reads config, tokenizer and every `*.safetensors` from
    /// it, so the job's `model/*` and `tokenizer/*` files are linked, flattened, into one view directory (D9) that lives until `close()`.
    /// The job's `bits` / `groupSize` are checked against the shard headers before anything loads.
    public static func load(
        files: ModelFiles,
        bits: Int,
        groupSize: Int,
        viewName: String,
        viewRoot: URL = ViewDirectory.defaultRoot
    ) async throws -> PromptRewriterSession {
        try validate(files)
        let format = try promptFormat(markerURL: files.map["model/" + StylusMarker.fileName])
        let weights = try files.requiredURLs(under: "model/", suffix: ".safetensors")
        try verifyQuantizationHeaders(weights, bits: bits, groupSize: groupSize)
        let view = try ViewDirectory(key: viewName, links: try withoutDraftHead(try viewLinks(files)), root: viewRoot)
        do {
            let t0 = CFAbsoluteTimeGetCurrent()
            let container = try await LLMModelFactory.shared.loadContainer(from: view.url, using: #huggingFaceTokenizerLoader())
            let elapsed = CFAbsoluteTimeGetCurrent() - t0
            return PromptRewriterSession(
                modelDirectory: view.url,
                container: container,
                loadSeconds: elapsed,
                loadPeakMemoryGB: Double(Memory.peakMemory) / 1e9,
                promptFormat: format,
                view: view
            )
        } catch {
            view.remove()
            throw error
        }
    }

    /// Parity / CLI form: loads a local MLX-Swift-LM text-only model directory (e.g. `gemma-4-e4b-it-4bit`). A directory with an
    /// MTP draft head (oMLX `-mtp` build) is loaded through a view without it, like the store form.
    public static func load(from modelDirectory: URL, viewRoot: URL = ViewDirectory.defaultRoot) async throws -> PromptRewriterSession {
        let format = try promptFormat(markerURL: modelDirectory.appendingPathComponent(StylusMarker.fileName))
        let entries = try FileManager.default.contentsOfDirectory(at: modelDirectory, includingPropertiesForKeys: nil)
        let all = Dictionary(uniqueKeysWithValues: entries.map { ($0.lastPathComponent, $0) })
        let links = try withoutDraftHead(all)
        let view = links.count == all.count ? nil : try ViewDirectory(key: "rewriter-local", links: links, root: viewRoot)
        do {
            let t0 = CFAbsoluteTimeGetCurrent()
            let container = try await LLMModelFactory.shared.loadContainer(
                from: view?.url ?? modelDirectory,
                using: #huggingFaceTokenizerLoader()
            )
            let elapsed = CFAbsoluteTimeGetCurrent() - t0
            return PromptRewriterSession(
                modelDirectory: modelDirectory,
                container: container,
                loadSeconds: elapsed,
                loadPeakMemoryGB: Double(Memory.peakMemory) / 1e9,
                promptFormat: format,
                view: view
            )
        } catch {
            view?.remove()
            throw error
        }
    }

    /// Low-level chat generation with thinking disabled by default and cooperative per-token cancellation.
    public func generateRaw(
        messages: [Chat.Message],
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        seed: UInt64,
        enableThinking: Bool = false,
        repetitionPenalty: Float? = nil,
        repetitionContextSize: Int = 20,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> RawGenerationResult {
        if shouldCancel?() == true {
            throw QISCancelled()
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        MLXRandom.seed(seed)

        let params = GenerateParameters(
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            repetitionPenalty: repetitionPenalty,
            repetitionContextSize: repetitionContextSize
        )
        let additionalContext: [String: any Sendable] = [
            "enable_thinking": enableThinking,
        ]

        let result = try await container.perform { context in
            if shouldCancel?() == true {
                throw QISCancelled()
            }
            var thinkingAccepted = true
            let lmInput: LMInput
            do {
                let userInput = UserInput(chat: messages, additionalContext: additionalContext)
                lmInput = try await context.processor.prepare(input: userInput)
            } catch {
                thinkingAccepted = false
                let userInput = UserInput(chat: messages)
                lmInput = try await context.processor.prepare(input: userInput)
            }

            if shouldCancel?() == true {
                throw QISCancelled()
            }

            let stream = try MLXLMCommon.generate(
                input: lmInput,
                parameters: params,
                context: context
            )

            var collected = ""
            var reasoning = ""
            var info: GenerateCompletionInfo?
            for await item in stream {
                if shouldCancel?() == true {
                    throw QISCancelled()
                }
                switch item {
                case .chunk(let chunk):
                    collected += chunk
                case .reasoning(let r):
                    reasoning += r
                case .info(let completion):
                    info = completion
                default:
                    break
                }
            }
            if !reasoning.isEmpty {
                collected = "<think>" + reasoning + "</think>" + collected
            }

            let genTokens = info?.generationTokenCount ?? 0
            let promptTokens = info?.promptTokenCount ?? 0
            let promptTps = info?.promptTokensPerSecond ?? 0
            let genTps = info?.tokensPerSecond ?? 0
            let stopReason = genTokens >= maxTokens ? "length" : "stop"
            return (collected, promptTokens, genTokens, promptTps, genTps, stopReason, thinkingAccepted)
        }

        let latency = CFAbsoluteTimeGetCurrent() - t0
        let peakGB = Double(Memory.peakMemory) / 1e9
        return RawGenerationResult(
            text: result.0,
            promptTokens: result.1,
            generationTokens: result.2,
            promptTps: result.3,
            generationTps: result.4,
            latencySeconds: latency,
            peakMemoryGB: peakGB,
            stopReason: result.5,
            thinkingContextAccepted: result.6
        )
    }

    /// Full rewrite pipeline: builds the messages for the session's format (Stylus: verbatim system prompt + `Target:`
    /// turn; Gemma: the per-target system prompt with the QDS register rule), runs deterministic generation with
    /// thinking off, verifies guarantees, and retries once carrying any error to the model.
    public func rewrite(
        target: RewriteTarget,
        prompt: String,
        durationSeconds: Double? = nil,
        promptsDirectory: URL? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> RewriteResult {
        if shouldCancel?() == true {
            throw QISCancelled()
        }
        let t0 = CFAbsoluteTimeGetCurrent()

        // Messages and sampling parameters follow the session's format (detected from the model's files at load).
        let messages: [Chat.Message]
        let maxTokens: Int
        let temperature: Float
        let repetition: (penalty: Float, contextSize: Int)?
        switch promptFormat {
        case .gemma:
            let systemPrompt = try RewritePrompts.buildSystemPrompt(
                target: target,
                userPrompt: prompt,
                promptsDirectory: promptsDirectory
            )
            // The official LTX helper wraps the idea as `user prompt: <idea>`; the image targets send it bare.
            messages = [
                .system(systemPrompt),
                .user(target == .ltx25 ? "user prompt: \(prompt)" : prompt),
            ]
            maxTokens = target.maxTokens
            temperature = target.temperature
            repetition = nil
        case .stylus:
            messages = StylusPrompts.messages(target: target, prompt: prompt, durationSeconds: durationSeconds)
            maxTokens = StylusPrompts.maxTokens(for: target)
            // Greedy decoding is what the Stylus evaluation uses (HF-USAGE).
            temperature = 0
            repetition = StylusPrompts.repetitionPenalty(for: target)
        }

        let first = try await generateRaw(
            messages: messages,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: target.topP,
            seed: target.seed,
            enableThinking: false,
            repetitionPenalty: repetition?.penalty,
            repetitionContextSize: repetition?.contextSize ?? 20,
            shouldCancel: shouldCancel
        )

        var totalPromptTokens = first.promptTokens
        var totalGenTokens = first.generationTokens

        switch RewriteGuarantees.verify(target: target, userPrompt: prompt, rawOutput: first.text) {
        case .valid(let verified):
            return RewriteResult(
                output: verified,
                promptTokens: totalPromptTokens,
                generationTokens: totalGenTokens,
                latencySeconds: CFAbsoluteTimeGetCurrent() - t0,
                peakMemoryGB: Double(Memory.peakMemory) / 1e9,
                retried: false,
                thinkingContextAccepted: first.thinkingContextAccepted
            )

        case .invalid(let firstReasons):
            if shouldCancel?() == true {
                throw QISCancelled()
            }
            let retryMessage = RewriteGuarantees.buildRetryMessage(target: target, reasons: firstReasons)
            let retryMessages: [Chat.Message] = messages + [
                .assistant(first.text),
                .user(retryMessage),
            ]
            let second = try await generateRaw(
                messages: retryMessages,
                maxTokens: maxTokens,
                temperature: target.retryTemperature,
                topP: target.topP,
                seed: target.retrySeed,
                enableThinking: false,
                repetitionPenalty: repetition?.penalty,
                repetitionContextSize: repetition?.contextSize ?? 20,
                shouldCancel: shouldCancel
            )
            totalPromptTokens += second.promptTokens
            totalGenTokens += second.generationTokens

            switch RewriteGuarantees.verify(target: target, userPrompt: prompt, rawOutput: second.text) {
            case .valid(let verified):
                return RewriteResult(
                    output: verified,
                    promptTokens: totalPromptTokens,
                    generationTokens: totalGenTokens,
                    latencySeconds: CFAbsoluteTimeGetCurrent() - t0,
                    peakMemoryGB: Double(Memory.peakMemory) / 1e9,
                    retried: true,
                    thinkingContextAccepted: second.thinkingContextAccepted
                )
            case .invalid(let secondReasons):
                throw PromptRewriterError.guaranteesFailed(reasons: secondReasons)
            }
        }
    }
}
