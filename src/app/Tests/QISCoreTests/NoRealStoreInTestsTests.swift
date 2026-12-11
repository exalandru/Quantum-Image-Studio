import Foundation
import XCTest

/// The tests never open the owner's per-user model store (`~/Library/Application Support/com.exalandru.common`). Every store
/// they use is a temp root injected through `ModelSource(store:…)` / the fixtures. The one way to reach the real store by
/// accident is a constructor that falls back to its default (`ModelSource.standard()` reads `QP_STORE_ROOT`, else the per-user
/// root): this scan fails when any test file builds one without naming its source, or names the per-user root itself.
final class NoRealStoreInTestsTests: XCTestCase {
    /// (constructor, argument that must appear in its call so no default is used)
    private let calls: [(String, [String])] = [
        ("AppModel(", ["modelSource:"]),
        ("ModelSource.standard(", ["env:", "home:"]),
    ]
    /// Files that may name the real store because they refuse to use it (opt-in, scratch-root guard).
    private let exempt: Set<String> = []

    func testNoTestFallsBackToThePerUserStore() throws {
        let tests = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let e = try XCTUnwrap(FileManager.default.enumerator(at: tests, includingPropertiesForKeys: nil))
        var hits: [String] = []
        var scanned = 0
        for case let u as URL in e where u.pathExtension == "swift" && u.lastPathComponent != #filePath.split(separator: "/").last.map(String.init) {
            let name = u.lastPathComponent
            guard !exempt.contains(name) else { continue }
            let text = try String(contentsOf: u, encoding: .utf8)
            scanned += 1
            if text.contains("exalandru.common") { hits.append("\(name): names the per-user store root") }
            if text.contains("StoreLocation.resolve()") { hits.append("\(name): StoreLocation.resolve() with the process environment") }
            for (ctor, required) in calls {
                var from = text.startIndex
                while let r = text.range(of: ctor, range: from..<text.endIndex) {
                    from = r.upperBound
                    let args = Self.arguments(in: text, after: r.upperBound)
                    for need in required where !args.contains(need) { hits.append("\(name): \(ctor)…) without \(need)") }
                }
            }
        }
        XCTAssertGreaterThan(scanned, 5, "the scan found the test sources")
        XCTAssertEqual(hits, [])
    }

    /// The text of a call's argument list, up to its matching parenthesis.
    private static func arguments(in text: String, after start: String.Index) -> String {
        var depth = 1, i = start
        while i < text.endIndex, depth > 0 {
            if text[i] == "(" { depth += 1 } else if text[i] == ")" { depth -= 1 }
            i = text.index(after: i)
        }
        return String(text[start..<i])
    }
}
