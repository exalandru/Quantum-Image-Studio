import Foundation
import QISEngine
import XCTest

final class RewriteGuaranteesTests: XCTestCase {
    // MARK: - Quoted Strings (Three Styles)

    func testExtractQuotedStringsThreeStylesTable() {
        let cases: [(prompt: String, expected: [String])] = [
            ("a poster reading \"ZURICH EXPRESS\" in red letters", ["ZURICH EXPRESS"]),
            ("a book cover titled \u{201C}SILENT ORBIT\u{201D} on a desk", ["SILENT ORBIT"]),
            ("une enseigne indiquant « BOULANGERIE DU COIN » sous la pluie", ["BOULANGERIE DU COIN"]),
            ("une enseigne «CAFÉ» avec \"OPEN\" et \u{201C}24/7\u{201D}", ["CAFÉ", "OPEN", "24/7"]),
            ("no quotes here at all", []),
            ("duplicate \"HELLO\" and \"HELLO\" again", ["HELLO"]),
            ("empty quotes \"\" ignored", []),
        ]
        for (idx, tc) in cases.enumerated() {
            XCTAssertEqual(
                RewriteGuarantees.extractQuotedStrings(from: tc.prompt),
                tc.expected,
                "case \(idx) failed"
            )
        }
    }

    func testQuotedStringsPreservedCheck() {
        let prompt = "a sign saying \"ZURICH EXPRESS\" and « CAFÉ » and \u{201C}OPEN\u{201D}"
        let goodOutput = "A weathered metal sign reading \"ZURICH EXPRESS\" beside a window marked CAFÉ and OPEN in warm light."
        XCTAssertEqual(RewriteGuarantees.missingQuotedStrings(userPrompt: prompt, output: goodOutput), [])

        let wrongCase = "A weathered metal sign reading \"zurich express\" beside CAFÉ and OPEN."
        XCTAssertEqual(RewriteGuarantees.missingQuotedStrings(userPrompt: prompt, output: wrongCase), ["ZURICH EXPRESS"])

        let missingOne = "A sign reading \"ZURICH EXPRESS\" and OPEN."
        XCTAssertEqual(RewriteGuarantees.missingQuotedStrings(userPrompt: prompt, output: missingOne), ["CAFÉ"])
    }

    // MARK: - English Language Detection

    func testEnglishLanguageCheckTable() {
        let cases: [(text: String, expectedEnglish: Bool)] = [
            ("A weathered red ceramic mug resting on a dark wooden table in soft warm morning light.", true),
            ("Une tasse en céramique rouge sur une table en bois dans la lumière douce du matin sous la pluie.", false),
            ("Un phare isolé sur une falaise bretonne dans la brume, la mer sombre sous un ciel gris.", false),
            ("masterpiece, best quality, safe, 1girl, solo, standing on a stone bridge in the warm afternoon light.", true),
            ("A Parisian bakery window with the sign \"BOULANGERIE\" glowing in the soft morning light on a wet stone street.", true),
            ("Le chat noir est sur le toit dans la nuit sombre avec la lune et les ombres.", false),
        ]
        for (idx, tc) in cases.enumerated() {
            let check = RewriteGuarantees.isEnglishOutput(tc.text)
            XCTAssertEqual(
                check.isEnglish,
                tc.expectedEnglish,
                "case \(idx) failed (en=\(check.enHits), fr=\(check.frHits)): \(tc.text)"
            )
        }
    }

    // MARK: - Preamble & Fence Detection

    func testDetectFenceOrPreambleTable() {
        XCTAssertNotNil(RewriteGuarantees.detectFenceOrPreamble("<think>reasoning</think>A red mug."))
        XCTAssertNotNil(RewriteGuarantees.detectFenceOrPreamble("Here is the expanded prompt: A red mug."))
        XCTAssertNotNil(RewriteGuarantees.detectFenceOrPreamble("Sure, here is your prompt: A red mug."))
        XCTAssertNotNil(RewriteGuarantees.detectFenceOrPreamble("Some text ```extra fence``` here"))
        XCTAssertNil(RewriteGuarantees.detectFenceOrPreamble("A red ceramic mug on a wooden table in warm light."))
    }

    // MARK: - End-to-End Verify (Fenced JSON, Ideogram, Qwen21, French, Quotes)

    func testVerifyIdeogramFencedValidJSON() {
        let fenced = """
        ```json
        {
          "high_level_description": "A photograph of a red ceramic mug on a wooden table in warm morning light with a sign reading OPEN.",
          "style_description": {
            "aesthetics": "natural editorial still life",
            "lighting": "soft warm daylight from a window on the left",
            "photo": "shallow depth of field 50mm lens",
            "medium": "digital photograph",
            "color_palette": ["#A32C24", "#5C3A21", "#E6D5B8"]
          },
          "compositional_deconstruction": {
            "background": "A softly blurred plaster wall in warm cream tones.",
            "elements": [
              {
                "type": "obj",
                "bbox": [300, 350, 750, 680],
                "desc": "A glossy red ceramic mug resting on a weathered oak table."
              },
              {
                "type": "text",
                "bbox": [120, 200, 220, 480],
                "text": "OPEN",
                "desc": "Hand-painted white serif capitals on a wooden plaque."
              }
            ]
          }
        }
        ```
        """

        let result = RewriteGuarantees.verify(
            target: .ideogram46,
            userPrompt: "a red mug and a sign saying \"OPEN\"",
            rawOutput: fenced
        )
        switch result {
        case .valid(let normalized):
            XCTAssertTrue(normalized.hasPrefix("{"))
            XCTAssertFalse(normalized.contains("```"))
            XCTAssertTrue(normalized.contains("OPEN"))
            XCTAssertEqual(Ideogram46CaptionVerifier().verifyRaw(normalized), [])
        case .invalid(let reasons):
            XCTFail("Expected valid Ideogram JSON after fence strip, got: \(reasons)")
        }
    }

    func testVerifyIdeogramRejectsFrenchAndSchemaErrors() {
        let frenchIdeogram = """
        {
          "high_level_description": "Une tasse rouge sur une table en bois dans la lumière du matin.",
          "style_description": {
            "aesthetics": "naturel",
            "lighting": "lumière douce du matin",
            "photo": "objectif 50mm",
            "medium": "photographie"
          },
          "compositional_deconstruction": {
            "background": "Un mur en pierre dans le fond avec la pluie sur la vitre.",
            "elements": [
              {"type": "obj", "desc": "Une tasse en céramique sur le bois."}
            ]
          }
        }
        """
        if case .valid = RewriteGuarantees.verify(target: .ideogram46, userPrompt: "une tasse rouge", rawOutput: frenchIdeogram) {
            XCTFail("Expected French Ideogram caption to be rejected")
        }

        let brokenSchema = "{\"high_level_description\":\"A mug on a table.\",\"style_description\":{\"aesthetics\":\"clean\",\"lighting\":\"warm\",\"photo\":\"50mm\",\"art_style\":\"oil\",\"medium\":\"photo\"},\"compositional_deconstruction\":{\"background\":\"A room.\",\"elements\":[]}}"
        if case .invalid(let reasons) = RewriteGuarantees.verify(target: .ideogram46, userPrompt: "a mug", rawOutput: brokenSchema) {
            XCTAssertTrue(reasons.contains(where: { $0.contains("photo") || $0.contains("art_style") }))
        } else {
            XCTFail("Expected invalid Ideogram schema to be rejected")
        }
    }

    func testVerifyQwen21UnwrapsJSONAndChecksQuotes() {
        let raw = "```json\n{\"rewritten_prompt\": \"The image is a wide photograph of a neon sign reading \\\"QUANTUM STUDIO\\\" in the rainy night street with soft reflections on the wet stone surface.\", \"wh_ratio\": \"16:9\"}\n```"
        let res = RewriteGuarantees.verify(
            target: .qwen21,
            userPrompt: "neon sign reading \"QUANTUM STUDIO\"",
            rawOutput: raw
        )
        switch res {
        case .valid(let text):
            XCTAssertTrue(text.contains("QUANTUM STUDIO"))
            XCTAssertFalse(text.contains("rewritten_prompt"))
        case .invalid(let reasons):
            XCTFail("Expected valid qwen21 unwrap, got \(reasons)")
        }

        let broken = "{\"rewritten_prompt\": \\\"escaped quote bug\\\"}"
        if case .valid = RewriteGuarantees.verify(target: .qwen21, userPrompt: "a mug", rawOutput: broken) {
            XCTFail("Expected broken qwen21 JSON to fail")
        }
    }

    // MARK: - QDS Register Rule

    func testRegisterRuleDetectionAndOptics() {
        XCTAssertNil(RewritePrompts.declaredRegister(in: "a red ceramic mug on a wooden table"))
        XCTAssertEqual(
            RewritePrompts.declaredRegister(in: "oil painting of a coastal lighthouse, stormy sky"),
            "oil painting of a coastal lighthouse"
        )

        let photoSys = RewritePrompts.applyRegisterRule(
            basePrompt: "BASE",
            target: .krea2,
            userPrompt: "cinematic photograph of a rainy alley"
        )
        XCTAssertTrue(photoSys.contains(RewritePrompts.opticsPhotographic))
        XCTAssertFalse(photoSys.contains(RewritePrompts.opticsOther))

        let paintSys = RewritePrompts.applyRegisterRule(
            basePrompt: "BASE",
            target: .flux3,
            userPrompt: "watercolor illustration of a red fox"
        )
        XCTAssertTrue(paintSys.contains(RewritePrompts.opticsOther))

        let ideoSys = RewritePrompts.applyRegisterRule(
            basePrompt: "BASE",
            target: .ideogram46,
            userPrompt: "oil painting of a fox"
        )
        XCTAssertEqual(ideoSys, "BASE")
    }

    func testWanDropsSoundOnlySentencesAndNothingElse() {
        let drop = RewriteGuarantees.dropSoundSentences
        let body = "A fox runs through snow. The camera tracks it."
        XCTAssertEqual(drop(body + "\n\nNo dialogue.\n\nStyle and mood: calm."), body + "\n\nStyle and mood: calm.")
        XCTAssertEqual(drop(body + " No dialogue. Sound of crunching snow, wind. No background music."), body)
        XCTAssertEqual(drop(body + "\n\nSound: snow crunching.\nAudio: wind.\nMusic: none.\nDialogue: none."), body)
        XCTAssertEqual(drop(body + "\n\nSound design: a thud. No dialogue."), body)
        XCTAssertEqual(drop(body + "\n\nNo dialogue. No music. No sound effects. "), body)
        XCTAssertEqual(drop(body + "\n\nSounds of rain fill the air.\n\nNegative prompt list: No subtitles."), body + "\n\nNegative prompt list: No subtitles.")
        // other sentences are never touched, even when they mention a sound word
        let keep = "A man speaks to the camera in a quiet room. The sound stage is dark. Music stands line the wall. She hums a tune while the dialogue scene is shot. No subtitles."
        XCTAssertEqual(drop(keep), keep)
        let plain = "A fox runs.\n\nStyle and mood: calm.\n\nNegative prompt list: No subtitles. No text overlays."
        XCTAssertEqual(drop(plain), plain, "unchanged text is returned byte for byte")
        // a sentence with a quote is the user's text: kept
        XCTAssertEqual(drop(body + " Sound: \"hello\"."), body + " Sound: \"hello\".")
        // nothing else would remain: keep the output
        XCTAssertEqual(drop("No dialogue."), "No dialogue.")
        // verify applies it to wan22 only
        let raw = "A fox runs through the snow in the morning light, with soft steps.\n\nNo dialogue.\n\nSound of crunching snow."
        guard case .valid(let wan) = RewriteGuarantees.verify(target: .wan22, userPrompt: "a fox", rawOutput: raw) else { return XCTFail("valid") }
        XCTAssertEqual(wan, "A fox runs through the snow in the morning light, with soft steps.")
        guard case .valid(let ltx) = RewriteGuarantees.verify(target: .ltx25, userPrompt: "a fox", rawOutput: raw) else { return XCTFail("valid") }
        XCTAssertEqual(ltx, raw)
    }
}
