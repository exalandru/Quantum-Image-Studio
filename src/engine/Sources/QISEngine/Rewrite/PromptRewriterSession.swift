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

    private init(
        modelDirectory: URL,
        container: ModelContainer,
        loadSeconds: Double,
        loadPeakMemoryGB: Double
    ) {
        self.modelDirectory = modelDirectory
        self.container = container
        self.loadSeconds = loadSeconds
        self.loadPeakMemoryGB = loadPeakMemoryGB
    }

    /// Loads a local MLX-Swift-LM text-only model directory (e.g. `gemma-4-e4b-it-4bit`).
    public static func load(from modelDirectory: URL) async throws -> PromptRewriterSession {
        let t0 = CFAbsoluteTimeGetCurrent()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: modelDirectory,
            using: #huggingFaceTokenizerLoader()
        )
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let peakGB = Double(Memory.peakMemory) / 1e9
        return PromptRewriterSession(
            modelDirectory: modelDirectory,
            container: container,
            loadSeconds: elapsed,
            loadPeakMemoryGB: peakGB
        )
    }

    /// Low-level chat generation with thinking disabled by default and cooperative per-token cancellation.
    public func generateRaw(
        messages: [Chat.Message],
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        seed: UInt64,
        enableThinking: Bool = false,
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
            topP: topP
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

    /// Full rewrite pipeline: builds target system prompt (with QDS register rule), runs deterministic
    /// generation with thinking off, verifies guarantees, and retries once carrying any error to the model.
    public func rewrite(
        target: RewriteTarget,
        prompt: String,
        promptsDirectory: URL? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> RewriteResult {
        if shouldCancel?() == true {
            throw QISCancelled()
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        let systemPrompt = try RewritePrompts.buildSystemPrompt(
            target: target,
            userPrompt: prompt,
            promptsDirectory: promptsDirectory
        )
        let messages: [Chat.Message] = [
            .system(systemPrompt),
            .user(prompt),
        ]

        let first = try await generateRaw(
            messages: messages,
            maxTokens: target.maxTokens,
            temperature: target.temperature,
            topP: target.topP,
            seed: target.seed,
            enableThinking: false,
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
            let retryMessages: [Chat.Message] = [
                .system(systemPrompt),
                .user(prompt),
                .assistant(first.text),
                .user(retryMessage),
            ]
            let second = try await generateRaw(
                messages: retryMessages,
                maxTokens: target.maxTokens,
                temperature: target.retryTemperature,
                topP: target.topP,
                seed: target.retrySeed,
                enableThinking: false,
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
