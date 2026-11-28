import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import QISEngine
import Tokenizers

// MARK: - Protocol types

struct MessageInput: Codable {
    let role: String
    let content: String
}

struct RewriteRequest: Codable {
    let id: String?
    let op: String?
    let system: String?
    let prompt: String?
    let messages: [MessageInput]?
    let max_tokens: Int?
    let temperature: Float?
    let top_p: Float?
    let seed: UInt64?
    let enable_thinking: Bool?
    let validate_ideogram: Bool?
    let text: String?
}

struct RewriteResponse: Codable {
    let id: String?
    let ok: Bool
    let text: String?
    let prompt_tokens: Int?
    let generation_tokens: Int?
    let prompt_tps: Double?
    let generation_tps: Double?
    let latency_s: Double?
    let peak_memory_gb: Double?
    let stop_reason: String?
    let thinking_context_accepted: Bool?
    let ideogram_valid: Bool?
    let ideogram_errors: [String]?
    let ideogram_normalized: String?
    let error: String?
}

struct ReadyBanner: Codable {
    let ready: Bool
    let model: String
    let load_seconds: Double
    let peak_memory_gb: Double
}

struct GateResult: Codable {
    let ok: Bool
    let model: String
    let load_seconds: Double?
    let prompt_tokens: Int?
    let generation_tokens: Int?
    let prompt_tps: Double?
    let generation_tps: Double?
    let latency_s: Double?
    let peak_memory_gb: Double?
    let thinking_context_accepted: Bool?
    let output: String?
    let error: String?
}

// MARK: - Helpers

func writeJSONLine<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    if let data = try? encoder.encode(value), let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

func makeChatMessages(from req: RewriteRequest) -> [Chat.Message] {
    if let msgs = req.messages, !msgs.isEmpty {
        return msgs.map { m in
            switch m.role.lowercased() {
            case "system": return Chat.Message.system(m.content)
            case "assistant": return Chat.Message.assistant(m.content)
            default: return Chat.Message.user(m.content)
            }
        }
    }
    var out: [Chat.Message] = []
    if let sys = req.system, !sys.isEmpty {
        out.append(.system(sys))
    }
    if let p = req.prompt {
        out.append(.user(p))
    }
    return out
}

func runGeneration(
    container: ModelContainer,
    messages: [Chat.Message],
    maxTokens: Int,
    temperature: Float,
    topP: Float,
    seed: UInt64,
    enableThinking: Bool
) async throws -> (
    text: String,
    promptTokens: Int,
    generationTokens: Int,
    promptTps: Double,
    generationTps: Double,
    latencyS: Double,
    peakGB: Double,
    stopReason: String,
    thinkingAccepted: Bool
) {
    let t0 = CFAbsoluteTimeGetCurrent()
    MLXRandom.seed(seed)

    let params = GenerateParameters(
        maxTokens: maxTokens,
        temperature: temperature,
        topP: topP
    )

    let additionalContext: [String: any Sendable] = [
        "enable_thinking": enableThinking
    ]

    let result = try await container.perform { context in
        var thinkingAccepted = true
        let lmInput: LMInput
        do {
            let userInput = UserInput(chat: messages, additionalContext: additionalContext)
            lmInput = try await context.processor.prepare(input: userInput)
        } catch {
            // Some chat templates reject unknown context keys; fall back cleanly.
            thinkingAccepted = false
            let userInput = UserInput(chat: messages)
            lmInput = try await context.processor.prepare(input: userInput)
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
    return (
        text: result.0,
        promptTokens: result.1,
        generationTokens: result.2,
        promptTps: result.3,
        generationTps: result.4,
        latencyS: latency,
        peakGB: peakGB,
        stopReason: result.5,
        thinkingAccepted: result.6
    )
}

func verifyIdeogramCaption(_ rawText: String) -> (valid: Bool, errors: [String], normalized: String?) {
    let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
    let verifier = Ideogram4CaptionVerifier()
    let errors = verifier.verifyRaw(trimmed)
    if errors.isEmpty {
        let prepared = Ideogram4Caption.prepare(trimmed)
        return (true, [], prepared.prompt)
    }
    return (false, errors, nil)
}

// MARK: - CLI Entrypoint

@main
struct QISRewriteMain {
    static func main() async {
        let args = CommandLine.arguments
        var modelPath: String?
        var mode: String?

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--model":
                if i + 1 < args.count {
                    modelPath = args[i + 1]
                    i += 2
                } else {
                    fputs("Missing value for --model\n", stderr)
                    exit(2)
                }
            case "--gate":
                mode = "gate"
                i += 1
            case "--serve":
                mode = "serve"
                i += 1
            case "--verify-ideogram":
                mode = "verify-ideogram"
                i += 1
            default:
                fputs("Unknown argument: \(args[i])\n", stderr)
                exit(2)
            }
        }

        if mode == "verify-ideogram" {
            let inputData = FileHandle.standardInput.readDataToEndOfFile()
            let raw = String(data: inputData, encoding: .utf8) ?? ""
            let (valid, errors, normalized) = verifyIdeogramCaption(raw)
            writeJSONLine(RewriteResponse(
                id: nil,
                ok: valid,
                text: nil,
                prompt_tokens: nil,
                generation_tokens: nil,
                prompt_tps: nil,
                generation_tps: nil,
                latency_s: nil,
                peak_memory_gb: nil,
                stop_reason: nil,
                thinking_context_accepted: nil,
                ideogram_valid: valid,
                ideogram_errors: errors,
                ideogram_normalized: normalized,
                error: nil
            ))
            exit(valid ? 0 : 1)
        }

        guard let modelDir = modelPath, let runMode = mode else {
            fputs("Usage: qis-rewrite --model <dir> (--gate | --serve)\n", stderr)
            exit(2)
        }

        let modelURL = URL(fileURLWithPath: modelDir)
        Memory.peakMemory = 0
        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let container: ModelContainer
        do {
            container = try await LLMModelFactory.shared.loadContainer(
                from: modelURL,
                using: #huggingFaceTokenizerLoader()
            )
        } catch {
            let errMsg = String(describing: error)
            if runMode == "gate" {
                writeJSONLine(GateResult(
                    ok: false,
                    model: modelDir,
                    load_seconds: CFAbsoluteTimeGetCurrent() - tLoad0,
                    prompt_tokens: nil,
                    generation_tokens: nil,
                    prompt_tps: nil,
                    generation_tps: nil,
                    latency_s: nil,
                    peak_memory_gb: Double(Memory.peakMemory) / 1e9,
                    thinking_context_accepted: nil,
                    output: nil,
                    error: "Load failed: \(errMsg)"
                ))
            } else {
                fputs("Load failed: \(errMsg)\n", stderr)
            }
            exit(1)
        }
        let loadSeconds = CFAbsoluteTimeGetCurrent() - tLoad0
        let loadPeakGB = Double(Memory.peakMemory) / 1e9

        if runMode == "gate" {
            let messages: [Chat.Message] = [
                .system("You expand short image prompts into rich, detailed prompts in English."),
                .user("a red ceramic mug on a wooden table")
            ]
            do {
                let res = try await runGeneration(
                    container: container,
                    messages: messages,
                    maxTokens: 64,
                    temperature: 0.6,
                    topP: 0.9,
                    seed: 42,
                    enableThinking: false
                )
                writeJSONLine(GateResult(
                    ok: true,
                    model: modelDir,
                    load_seconds: loadSeconds,
                    prompt_tokens: res.promptTokens,
                    generation_tokens: res.generationTokens,
                    prompt_tps: res.promptTps,
                    generation_tps: res.generationTps,
                    latency_s: res.latencyS,
                    peak_memory_gb: res.peakGB,
                    thinking_context_accepted: res.thinkingAccepted,
                    output: res.text,
                    error: nil
                ))
                exit(0)
            } catch {
                writeJSONLine(GateResult(
                    ok: false,
                    model: modelDir,
                    load_seconds: loadSeconds,
                    prompt_tokens: nil,
                    generation_tokens: nil,
                    prompt_tps: nil,
                    generation_tps: nil,
                    latency_s: nil,
                    peak_memory_gb: Double(Memory.peakMemory) / 1e9,
                    thinking_context_accepted: nil,
                    output: nil,
                    error: "Generate failed: \(error)"
                ))
                exit(1)
            }
        }

        // --serve mode: JSON lines loop
        writeJSONLine(ReadyBanner(
            ready: true,
            model: modelDir,
            load_seconds: loadSeconds,
            peak_memory_gb: loadPeakGB
        ))

        let decoder = JSONDecoder()
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let data = trimmed.data(using: .utf8) else { continue }
            let req: RewriteRequest
            do {
                req = try decoder.decode(RewriteRequest.self, from: data)
            } catch {
                writeJSONLine(RewriteResponse(
                    id: nil,
                    ok: false,
                    text: nil,
                    prompt_tokens: nil,
                    generation_tokens: nil,
                    prompt_tps: nil,
                    generation_tps: nil,
                    latency_s: nil,
                    peak_memory_gb: Double(Memory.peakMemory) / 1e9,
                    stop_reason: nil,
                    thinking_context_accepted: nil,
                    ideogram_valid: nil,
                    ideogram_errors: nil,
                    ideogram_normalized: nil,
                    error: "Invalid JSON request: \(error)"
                ))
                continue
            }

            if req.op == "shutdown" {
                break
            }

            if req.op == "verify_ideogram" {
                let (valid, errors, normalized) = verifyIdeogramCaption(req.text ?? "")
                writeJSONLine(RewriteResponse(
                    id: req.id,
                    ok: true,
                    text: nil,
                    prompt_tokens: nil,
                    generation_tokens: nil,
                    prompt_tps: nil,
                    generation_tps: nil,
                    latency_s: nil,
                    peak_memory_gb: Double(Memory.peakMemory) / 1e9,
                    stop_reason: nil,
                    thinking_context_accepted: nil,
                    ideogram_valid: valid,
                    ideogram_errors: errors,
                    ideogram_normalized: normalized,
                    error: nil
                ))
                continue
            }

            let messages = makeChatMessages(from: req)
            let maxTokens = req.max_tokens ?? 512
            let temperature = req.temperature ?? 0.6
            let topP = req.top_p ?? 0.9
            let seed = req.seed ?? 42
            let enableThinking = req.enable_thinking ?? false
            let validateIdeogram = req.validate_ideogram ?? false

            do {
                let res = try await runGeneration(
                    container: container,
                    messages: messages,
                    maxTokens: maxTokens,
                    temperature: temperature,
                    topP: topP,
                    seed: seed,
                    enableThinking: enableThinking
                )
                var idValid: Bool?
                var idErrors: [String]?
                var idNorm: String?
                if validateIdeogram {
                    let v = verifyIdeogramCaption(res.text)
                    idValid = v.valid
                    idErrors = v.errors
                    idNorm = v.normalized
                }
                writeJSONLine(RewriteResponse(
                    id: req.id,
                    ok: true,
                    text: res.text,
                    prompt_tokens: res.promptTokens,
                    generation_tokens: res.generationTokens,
                    prompt_tps: res.promptTps,
                    generation_tps: res.generationTps,
                    latency_s: res.latencyS,
                    peak_memory_gb: res.peakGB,
                    stop_reason: res.stopReason,
                    thinking_context_accepted: res.thinkingAccepted,
                    ideogram_valid: idValid,
                    ideogram_errors: idErrors,
                    ideogram_normalized: idNorm,
                    error: nil
                ))
            } catch {
                writeJSONLine(RewriteResponse(
                    id: req.id,
                    ok: false,
                    text: nil,
                    prompt_tokens: nil,
                    generation_tokens: nil,
                    prompt_tps: nil,
                    generation_tps: nil,
                    latency_s: nil,
                    peak_memory_gb: Double(Memory.peakMemory) / 1e9,
                    stop_reason: nil,
                    thinking_context_accepted: nil,
                    ideogram_valid: nil,
                    ideogram_errors: nil,
                    ideogram_normalized: nil,
                    error: "Generate failed: \(error)"
                ))
            }
        }
    }
}
