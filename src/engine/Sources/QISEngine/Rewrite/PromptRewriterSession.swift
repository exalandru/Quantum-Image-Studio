import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import QuantumRewriting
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
    /// Stylus answered with its refusal line (`StylusFormat.refusalPrefix`): the request is not rewritten and not retried.
    case refusedByStylus

    public var errorDescription: String? {
        switch self {
        case .guaranteesFailed(let reasons):
            return reasons.joined(separator: "; ")
        case .refusedByStylus:
            return StylusFormat.refusalNote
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

    /// The store model of the rewriter (`stylus-4b`: `model/…` config, weights and `stylus.json`, `tokenizer/…`).
    public static let storeModelId = RewriterModelIds.stylus

    /// The model ids the rewriter slot of a `rewrite` job accepts: Stylus and the developer's custom folder
    /// (the app's Settings toggle builds a job with `custom-rewriter`).
    public static let acceptedModelIds: [String] = RewriterModelIds.accepted

    /// Maps a shared-logic refusal to the engine's `weights` error.
    private static func asWeightsError<T>(_ body: () throws -> T) throws -> T {
        do { return try body() } catch let error as RewriterError { throw QISWeightsError(error.message) }
    }

    /// The tensor names of a shard, from its header only.
    private static func tensorNames(_ shard: URL) throws -> [String] { Array(try SafetensorsReader(url: shard).tensors.keys) }

    /// What the files of a store job must hold.
    public static func validate(_ files: ModelFiles) throws {
        try asWeightsError { try RewriterFiles.validate(files.map) }
    }

    /// What the view directory holds: `model/*` and `tokenizer/*` flattened into one folder, each name linked to the job's file.
    public static func viewLinks(_ files: ModelFiles) throws -> [String: URL] {
        try asWeightsError { try RewriterFiles.viewLinks(files.map) }
    }

    /// Draft-head shards (and the index that names them) are dropped; see `RewriterFiles.withoutDraftHead`.
    static func withoutDraftHead(_ links: [String: URL]) throws -> [String: URL] {
        try asWeightsError { try RewriterFiles.withoutDraftHead(links, tensorNames: tensorNames) }
    }

    /// One `.scales` tensor and its `.weight` sibling, read from the safetensors headers only (no tensor is loaded).
    public static func verifyQuantizationHeaders(_ files: [URL], bits: Int, groupSize: Int) throws {
        try asWeightsError {
            try RewriterFiles.verifyQuantization(files, bits: bits, groupSize: groupSize) { try SafetensorsReader(url: $0).tensors.mapValues(\.shape) }
        }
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
        let format = try PromptFormat.detect(markerURL: files.map[StylusMarker.logicalPath])
        let weights = try asWeightsError { try RewriterFiles.weightFiles(files.map) }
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

    /// Parity / CLI form: loads a local MLX-Swift-LM text-only model directory (e.g. a Stylus quant). A directory with an
    /// MTP draft head (oMLX `-mtp` build) is loaded through a view without it, like the store form.
    public static func load(from modelDirectory: URL, viewRoot: URL = ViewDirectory.defaultRoot) async throws -> PromptRewriterSession {
        let format = try PromptFormat.detect(markerURL: modelDirectory.appendingPathComponent(StylusMarker.fileName))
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

    /// Whether `reply` is Stylus's refusal line: only a Stylus session reads it that way (a custom folder's reply is its own text).
    static func isStylusRefusal(_ reply: String, format: PromptFormat) -> Bool {
        format == .stylus && StylusFormat.isRefusal(reply)
    }

    /// Full rewrite pipeline: builds the messages for the session's format (Stylus: verbatim system prompt + `Target:`
    /// turn; generic: the per-target system prompt with the QDS register rule), runs deterministic generation with
    /// thinking off, verifies guarantees, and retries once carrying any error to the model.
    public func rewrite(
        target: RewriteTarget,
        prompt: String,
        durationSeconds: Double? = nil,
        referenceSubject: Bool = false,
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
        case .generic:
            let systemPrompt = try RewritePrompts.buildSystemPrompt(
                target: target,
                userPrompt: prompt,
                promptsDirectory: promptsDirectory
            )
            // The official LTX helper wraps the idea as `user prompt: <idea>`; the image targets send it bare.
            let idea = StylusPrompts.idea(prompt, referenceSubject: referenceSubject)
            messages = [
                .system(systemPrompt),
                .user(target == .ltx25 ? "user prompt: \(idea)" : idea),
            ]
            maxTokens = target.maxTokens
            temperature = target.temperature
            repetition = nil
        case .stylus:
            messages = StylusPrompts.messages(target: target, prompt: prompt, durationSeconds: durationSeconds, referenceSubject: referenceSubject)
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

        // Layer 2 of the minors-safety policy: Stylus's own refusal is the answer, not a prompt to verify or retry.
        if Self.isStylusRefusal(first.text, format: promptFormat) { throw PromptRewriterError.refusedByStylus }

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
