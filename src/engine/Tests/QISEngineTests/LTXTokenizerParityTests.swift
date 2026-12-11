import MLX
import XCTest
import QISTestSupport
@testable import QISEngine

/// Token ids of the Swift tokenizer (licensed Diffusers `tokenizer/` dir) against the official Python tokenizer.
final class LTXTokenizerParityTests: XCTestCase {
    /// `QIS_TEST_DEVICE=cpu` keeps the weight-free tests of this class off the GPU.
    override func invokeTest() { TestSupport.runOnConfiguredDevice { super.invokeTest() } }

    func testIdsMatchPython() throws {
        let dir = LTXTestPaths.tokenizerDir
        try RealWeights.require("ltx25", "tokenizer", dir.appendingPathComponent("tokenizer.json"), variable: "QIS_LTX25_TOKENIZER")
        let tk = try LTXTokenizer(files: ModelFiles(directory: dir, prefix: "tokenizer/"))
        let prompts = [
            "fox": "A close-up of a red fox walking through fresh snow at dawn, soft golden light, breath visible in the cold air, gentle footsteps crunching and distant birdsong.",
            "short": "A cat.",
            "unicode": "Café au lait — “quoted” text, naïve façade, 日本語 and emoji 🎬.",
        ]
        for (k, p) in prompts {
            let want = try LTXTestSupport.golden("tokens/\(k)_ids").asType(.int32).asArray(Int32.self)
            let wantMask = try LTXTestSupport.golden("tokens/\(k)_mask").asType(.int32).asArray(Int32.self)
            let got = tk.encode(p)
            XCTAssertEqual(got.ids, want, "\(k): ids")
            XCTAssertEqual(got.mask, wantMask, "\(k): mask")
            print("[parity] tokenizer \(k): \(got.mask.reduce(0, +)) tokens, ids equal: \(got.ids == want)")
        }
    }
}
