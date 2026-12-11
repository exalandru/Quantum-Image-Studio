import Foundation
import XCTest
import QISTestSupport

/// The strict-mode switch of the real-weight helper and the text of its skip (no weights, no GPU).
final class RealWeightsTests: XCTestCase {
    func testStrictModeSelection() {
        XCTAssertFalse(RealWeights.isStrict("ltx25", environment: [:]))
        XCTAssertFalse(RealWeights.isStrict("ltx25", environment: ["QIS_REQUIRE_WEIGHTS": "0"]))
        XCTAssertTrue(RealWeights.isStrict("ltx25", environment: ["QIS_REQUIRE_WEIGHTS": "1"]))
        XCTAssertTrue(RealWeights.isStrict("krea2", environment: ["QIS_REQUIRE_WEIGHTS": "all"]))
        XCTAssertTrue(RealWeights.isStrict("ltx25", environment: ["QIS_REQUIRE_WEIGHTS": "krea2, LTX25"]))
        XCTAssertFalse(RealWeights.isStrict("moss", environment: ["QIS_REQUIRE_WEIGHTS": "krea2,ltx25"]))
    }

    func testMessageNamesFamilyPathAndVariable() {
        let m = RealWeights.message(family: "ltx25", what: "transformer", path: "/x/y.safetensors", variable: "QIS_LTX25_REF")
        XCTAssertTrue(m.contains("ltx25") && m.contains("/x/y.safetensors") && m.contains("QIS_LTX25_REF"), m)
    }

    func testRequireThrowsSkipOutsideStrictModeForAMissingPath() throws {
        let strict = RealWeights.isStrict("realweights-selftest")
        let missing = URL(fileURLWithPath: "/nonexistent/qis-real-weights-selftest")
        do {
            try RealWeights.require("realweights-selftest", "file", missing, variable: "QIS_SELFTEST")
            XCTFail("a missing path must throw")
        } catch is XCTSkip {
            XCTAssertFalse(strict)
        } catch is RealWeightsMissing {
            XCTAssertTrue(strict)
        }
    }
}
