import Foundation
import MLXLMCommon
import QuantumRewriting
import XCTest
@testable import QISEngine

/// Pins the exact request text the QIS rewriter builds (Gemma system prompts, Stylus messages, sampling budgets, retry
/// messages, output verification, accepted ids, format detection) against `Fixtures/rewrite-requests-before.json`.
/// `REWRITE_FIXTURE_WRITE=1` rewrites the fixture instead of comparing.
final class RewriteRequestFixtureTests: XCTestCase {
    static let fixtureURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("Fixtures/rewrite-requests-before.json")

    static let ideas = [
        "a red fox in the snow",
        "a poster that says \"Sweet Saturday\" and « BONJOUR »",
        "une cabane au bord du lac, oil painting style, shot on a camera lens",
        "",
    ]

    static let rawOutputs: [String] = [
        "A red fox stands in the snow beneath the pale light of the morning, with soft shadow on the ground and a wooden fence in the background.",
        "```\nA red fox stands in the snow with the light of the morning on its fur and the shadow of a tree on the ground.\n```",
        "Here is the prompt: a fox",
        "<think>hmm</think>A red fox is in the snow with the light on its back and a tree in the background.",
        "Un renard roux dans la neige, avec la lumière du matin sur le pelage et une ombre sous les arbres de la forêt.",
        "{\"rewritten_prompt\": \"A red fox in the snow with the soft light of the morning on its fur and the trees in the background.\", \"wh_ratio\": \"1:1\"}",
        "{\"a\": 1}",
        "",
    ]

    private func messageList(_ m: [Chat.Message]) -> [[String]] { m.map { ["\($0.role)", $0.content] } }

    func snapshot() throws -> [String: Any] {
        var out: [String: Any] = [:]
        let marker = FileManager.default.temporaryDirectory.appendingPathComponent("qis-fixture-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: marker, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: marker) }

        for target in RewriteTarget.allCases {
            var t: [String: Any] = [:]
            t["stylusName"] = target.stylusName
            t["gemmaMaxTokens"] = target.maxTokens
            t["gemmaTemperature"] = Double(target.temperature)
            t["retryTemperature"] = Double(target.retryTemperature)
            t["topP"] = Double(target.topP)
            t["seed"] = Int(target.seed)
            t["retrySeed"] = Int(target.retrySeed)
            t["stylusMaxTokens"] = StylusPrompts.maxTokens(for: target)
            if let r = StylusPrompts.repetitionPenalty(for: target) { t["stylusRepetition"] = [Double(r.penalty), Double(r.contextSize)] }
            t["retryMessage"] = RewriteGuarantees.buildRetryMessage(target: target, reasons: ["first reason", "second reason"])
            var perIdea: [String: Any] = [:]
            for (i, idea) in Self.ideas.enumerated() {
                var e: [String: Any] = [:]
                e["gemmaSystem"] = try RewritePrompts.buildSystemPrompt(target: target, userPrompt: idea)
                e["gemmaUser"] = target == .ltx25 ? "user prompt: \(idea)" : idea
                var stylus: [String: Any] = [:]
                for d in [Optional<Double>.none, 5, 4.6, 0.2, .infinity] {
                    let key = d.map { "\($0)" } ?? "nil"
                    stylus[key] = messageList(StylusPrompts.messages(target: target, prompt: idea, durationSeconds: d))
                }
                e["stylusMessages"] = stylus
                var verdicts: [String] = []
                for raw in Self.rawOutputs {
                    switch RewriteGuarantees.verify(target: target, userPrompt: idea, rawOutput: raw) {
                    case .valid(let o): verdicts.append("valid:" + o)
                    case .invalid(let r): verdicts.append("invalid:" + r.joined(separator: "|"))
                    }
                }
                e["verdicts"] = verdicts
                perIdea["\(i)"] = e
            }
            t["ideas"] = perIdea
            out["target/" + target.rawValue] = t
        }
        out["stylusSystemPrompt"] = StylusFormat.systemPrompt
        out["acceptedModelIds"] = PromptRewriterSession.acceptedModelIds
        out["storeModelId"] = PromptRewriterSession.storeModelId

        // format detection: no marker (generic model), a Stylus marker, a marker of an unknown format, a broken marker
        func detect(_ json: String?) -> String {
            let url = marker.appendingPathComponent("stylus.json")
            try? FileManager.default.removeItem(at: url)
            if let json { try? Data(json.utf8).write(to: url) }
            do {
                return "\(try PromptFormat.detect(markerURL: url))"
            } catch { return "error:" + error.localizedDescription }
        }
        out["format"] = [
            "noFile": detect(nil),
            "stylus": detect("{\"model\":\"stylus-4b\",\"version\":\"1\",\"promptFormat\":1}"),
            "unknownFormat": detect("{\"model\":\"stylus-4b\",\"promptFormat\":2}"),
            "broken": detect("{\"model\":\"\"}"),
            "noURL": "\(try PromptFormat.detect(markerURL: nil))",
        ]
        return out
    }

    func testRequestTextsMatchTheBeforeFixture() throws {
        let data = try JSONSerialization.data(withJSONObject: try snapshot(), options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
        if ProcessInfo.processInfo.environment["REWRITE_FIXTURE_WRITE"] == "1" {
            try FileManager.default.createDirectory(at: Self.fixtureURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: Self.fixtureURL)
            return
        }
        let expected = try Data(contentsOf: Self.fixtureURL)
        XCTAssertEqual(String(decoding: data, as: UTF8.self), String(decoding: expected, as: UTF8.self))
    }
}
