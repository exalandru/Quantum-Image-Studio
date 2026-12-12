import Foundation
import MLXLMCommon
import QuantumRewriting
import XCTest
@testable import QISEngine

/// Unit tests of the Stylus prompt format: the target table, the message builder, the token budgets,
/// the anima repetition penalty and the `stylus.json` marker rule (the single source of truth of the format).
final class StylusFormatTests: XCTestCase {
    private func roleContents(_ messages: [Chat.Message]) -> [(role: String, content: String)] {
        messages.map { ("\($0.role)", $0.content) }
    }

    func testStylusNameTableCoversEveryTarget() {
        let expected: [RewriteTarget: String] = [
            .krea2: "krea-2",
            .qwen21: "qwen-image-2.1",
            .flux3: "flux-3-klein",
            .h3image: "minimax-h3-image",
            .anima: "anima",
            .ideogram46: "ideogram-4.6",
            .fibo2: "fibo-2",
            .moss: "moss-image",
            .ltx25: "ltx",
            .wan22: "wan",
        ]
        XCTAssertEqual(Set(expected.keys), Set(RewriteTarget.allCases), "the table must cover every target")
        for target in RewriteTarget.allCases {
            XCTAssertEqual(target.stylusName, expected[target], "stylusName of \(target.rawValue)")
        }
    }

    func testStylusMessagesAreTheSystemPromptAndTheTargetTurn() {
        let messages = roleContents(StylusPrompts.messages(target: .flux3, prompt: "idea"))
        XCTAssertEqual(messages.count, 2)
        XCTAssertEqual(messages[0].role, "system")
        XCTAssertEqual(messages[0].content, StylusFormat.systemPrompt)
        XCTAssertEqual(messages[1].role, "user")
        XCTAssertEqual(messages[1].content, "Target: flux-3-klein\n\nidea")
    }

    func testStylusTokenBudgetsFollowHFUsage() {
        for target in [RewriteTarget.qwen21, .ideogram46, .fibo2] {
            XCTAssertEqual(StylusPrompts.maxTokens(for: target), 1800, "JSON budget of \(target.rawValue)")
        }
        for target in [RewriteTarget.krea2, .flux3, .h3image, .anima, .moss] {
            XCTAssertEqual(StylusPrompts.maxTokens(for: target), 700, "prose budget of \(target.rawValue)")
        }
    }

    func testLTXTurnCarriesTheRoundedClipLengthAndTheVideoBudget() {
        XCTAssertEqual(StylusPrompts.userTurn(target: .ltx25, prompt: "a fox", durationSeconds: 5), "Target: ltx, 5 s\n\na fox")
        XCTAssertEqual(StylusPrompts.userTurn(target: .ltx25, prompt: "a fox", durationSeconds: 4.6), "Target: ltx, 5 s\n\na fox")
        XCTAssertEqual(StylusPrompts.userTurn(target: .ltx25, prompt: "a fox", durationSeconds: 0.2), "Target: ltx, 1 s\n\na fox")
        XCTAssertEqual(StylusPrompts.userTurn(target: .ltx25, prompt: "a fox"), "Target: ltx\n\na fox")
        // image targets never carry a length
        XCTAssertEqual(StylusPrompts.userTurn(target: .krea2, prompt: "idea", durationSeconds: 5), "Target: krea-2\n\nidea")
        let messages = roleContents(StylusPrompts.messages(target: .ltx25, prompt: "a fox", durationSeconds: 5))
        XCTAssertEqual(messages[0].content, StylusFormat.systemPrompt)
        XCTAssertEqual(messages[1].content, "Target: ltx, 5 s\n\na fox")
        XCTAssertEqual(StylusPrompts.maxTokens(for: .ltx25), 1100)
    }

    func testWanModelNotesAreInTheSystemPromptOnceInAFixedOrderAndNeverElsewhere() throws {
        let silent = StylusPrompts.silentModelNote
        let ref = StylusPrompts.referenceSubjectInstruction
        XCTAssertFalse(silent.contains("\""))
        XCTAssertFalse(ref.contains("\""), "no double quotes: the quoted-text guarantee would demand them in the output")
        func count(_ s: String, _ n: String) -> Int { s.components(separatedBy: n).count - 1 }

        // wan22, no flag: the silent note only; the frozen system prompt stays a verbatim prefix; one blank line before the note
        let plain = roleContents(StylusPrompts.messages(target: .wan22, prompt: "he waves", durationSeconds: 5))
        XCTAssertEqual(plain[0].content, StylusFormat.systemPrompt + "\n\n" + silent)
        XCTAssertEqual(count(plain[0].content, silent), 1)
        XCTAssertEqual(count(plain[0].content, ref), 0)
        // wan22 + referenceSubject: silent note, then the reference note, each once, one blank line apart
        let both = roleContents(StylusPrompts.messages(target: .wan22, prompt: "he waves", durationSeconds: 5, referenceSubject: true))
        XCTAssertEqual(both[0].content, StylusFormat.systemPrompt + "\n\n" + silent + "\n\n" + ref)
        XCTAssertEqual(count(both[0].content, silent), 1)
        XCTAssertEqual(count(both[0].content, ref), 1)
        // the user turn never carries a note: the target line and the idea only
        XCTAssertEqual(plain[1].content, "Target: wan, 5 s\n\nhe waves")
        XCTAssertEqual(both[1].content, plain[1].content)
        XCTAssertEqual(StylusPrompts.userTurn(target: .wan22, prompt: "he waves", durationSeconds: 5), plain[1].content)
        // every other target: the verbatim system prompt, no note (the flag is rejected for them at the protocol, and ignored here)
        for target in RewriteTarget.allCases where target != .wan22 {
            let m = roleContents(StylusPrompts.messages(target: target, prompt: "x", durationSeconds: 5, referenceSubject: true))
            XCTAssertEqual(m[0].content, StylusFormat.systemPrompt, "\(target)")
            XCTAssertEqual(StylusPrompts.systemNotes(target: target, referenceSubject: true), [])
        }
        // the generic format: notes appended the same way to the canonical system prompt
        XCTAssertEqual(StylusPrompts.withNotes("BASE", target: .wan22, referenceSubject: false), "BASE\n\n" + silent)
        XCTAssertEqual(StylusPrompts.withNotes("BASE", target: .wan22, referenceSubject: true), "BASE\n\n" + silent + "\n\n" + ref)
        XCTAssertEqual(StylusPrompts.withNotes("BASE", target: .ltx25, referenceSubject: false), "BASE")
    }

    func testWanTurnCarriesTheClipLengthAndTheVideoBudget() throws {
        XCTAssertEqual(StylusPrompts.userTurn(target: .wan22, prompt: "a fox", durationSeconds: 5), "Target: wan, 5 s\n\na fox")
        XCTAssertEqual(StylusPrompts.userTurn(target: .wan22, prompt: "a fox"), "Target: wan\n\na fox")
        XCTAssertEqual(StylusPrompts.maxTokens(for: .wan22), 1100)
        XCTAssertEqual(RewriteTarget(rawValue: "wan22"), .wan22)
        XCTAssertEqual(RewriteTarget.wan22.templateName, "wan22")
        let text = try RewritePrompts.buildSystemPrompt(target: .wan22, userPrompt: "a red fox, photographic")
        XCTAssertTrue(text.contains("Wan 2.2"))
        XCTAssertFalse(text.contains("The user named the medium themselves"), "no register rule on video")
    }

    func testLTXGenericTemplateIsTheOfficialSystemPrompt() throws {
        XCTAssertEqual(RewriteTarget.ltx25.templateName, "ltx25")
        let text = try RewritePrompts.buildSystemPrompt(target: .ltx25, userPrompt: "a red fox, photographic")
        XCTAssertTrue(text.hasPrefix("You are given a user's short text-to-video request."))
        XCTAssertFalse(text.contains("The user named the medium themselves"), "no register rule on video")
        XCTAssertEqual(RewriteTarget.ltx25.maxTokens, 600)
        XCTAssertEqual(RewriteTarget.ltx25.temperature, 0)
        let verdict = RewriteGuarantees.verify(target: .ltx25, userPrompt: "a fox", rawOutput: "A fox runs across the snow in the morning light, with soft steps.")
        guard case .valid = verdict else { return XCTFail("a prose clip caption is valid: \(verdict)") }
    }

    /// Layer 2 of the minors-safety policy: Stylus answers a request it refuses with one fixed line. A Stylus session never uses it as a
    /// prompt (the rewrite fails with the refusal note, no retry); a custom folder's reply is its own text.
    func testStylusOwnRefusalLineIsNeverARewrite() {
        let refusal = "Refused: Stylus does not write nude or sexual depictions of minors."
        XCTAssertTrue(PromptRewriterSession.isStylusRefusal(refusal, format: .stylus))
        XCTAssertFalse(PromptRewriterSession.isStylusRefusal(refusal, format: .generic))
        XCTAssertFalse(PromptRewriterSession.isStylusRefusal("A red fox in the snow.", format: .stylus))
        XCTAssertEqual(PromptRewriterError.refusedByStylus.localizedDescription, StylusFormat.refusalNote)
    }

    func testRepetitionPenaltyIsAnimaOnly() {
        XCTAssertEqual(StylusPrompts.repetitionPenalty(for: .anima)?.penalty, 1.1)
        XCTAssertEqual(StylusPrompts.repetitionPenalty(for: .anima)?.contextSize, 64)
        for target in RewriteTarget.allCases where target != .anima {
            XCTAssertNil(StylusPrompts.repetitionPenalty(for: target), "no penalty for \(target.rawValue)")
        }
    }

    func testPromptFormatIsDetectedFromTheMarker() throws {
        // No marker: the generic path (a custom folder).
        XCTAssertEqual(try PromptFormat.detect(markerURL: nil), .generic)

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("stylus-format-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let marker = dir.appendingPathComponent("stylus.json")

        try #"{"model":"stylus-4b","version":"1.5","promptFormat":1}"#.write(to: marker, atomically: true, encoding: .utf8)
        XCTAssertEqual(try PromptFormat.detect(markerURL: marker), .stylus)

        try #"{"model":"stylus-4b","version":"1.5","promptFormat":2}"#.write(to: marker, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try PromptFormat.detect(markerURL: marker)) { error in
            XCTAssertEqual(error as? StylusMarkerError, .unknownPromptFormat(2))
        }

        try #"{"model":"stylus-4b"}"#.write(to: marker, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try PromptFormat.detect(markerURL: marker)) { error in
            XCTAssertEqual(error as? StylusMarkerError, .invalid)
        }
    }

    func testRewriterSlotAcceptsStylusAndTheCustomFolderIds() {
        XCTAssertEqual(PromptRewriterSession.acceptedModelIds, ["stylus-4b", "custom-rewriter"])
    }
}