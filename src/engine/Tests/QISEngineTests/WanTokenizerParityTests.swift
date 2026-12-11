import XCTest
@testable import QISEngine

/// `WanTextCleaner` and `WanTokenizer` against the official `HuggingfaceTokenizer(clean="whitespace")` (ftfy 6 + HF `AutoTokenizer`, `tokens/cases.json`).
final class WanTokenizerParityTests: WanTestCase {
    private struct Row: Decodable { let input: String; let basic: String; let cleaned: String; let ids: [Int]; let n: Int }
    private func rows() throws -> [Row] {
        let u = WanGoldens.url("tokens", "cases.json")
        try WanTestPaths.require(u, "tokens golden")
        return try JSONDecoder().decode([Row].self, from: Data(contentsOf: u))
    }

    func testCleaningMatchesFtfyAndHTML() throws {
        for (i, r) in try rows().enumerated() { XCTAssertEqual(WanTextCleaner.clean(r.input), r.cleaned, "case \(i): \(r.input.prefix(40))") }
    }

    func testIdsMatchOfficialTokenizer() throws {
        let dir = try WanTestPaths.require(WanTestPaths.weights.appendingPathComponent("t2v/google/umt5-xxl"), "umt5 tokenizer files")
        let tok = try WanTokenizer(files: try ModelFiles(directory: dir), prefix: "")
        for (i, r) in try rows().enumerated() {
            XCTAssertEqual(tok.encode(r.input).map(Int.init), r.ids, "case \(i)")
        }
    }
}
