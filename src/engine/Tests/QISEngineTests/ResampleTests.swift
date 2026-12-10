import Foundation
import XCTest
@testable import QISEngine

/// CPU-only: the resamplers against Pillow's `Image.resize` (BICUBIC and LANCZOS) on the fixtures of
/// `tools/goldens/resample_fixtures.py`. Every output value must be identical.
final class ResampleTests: XCTestCase {
    private struct Case: Decodable {
        let name: String
        let filter: String
        let channels: Int
        let srcWidth: Int, srcHeight: Int, dstWidth: Int, dstHeight: Int
    }

    private struct Manifest: Decodable { let cases: [Case] }

    private static let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/resample")

    private func cases() throws -> [Case] {
        try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: Self.dir.appendingPathComponent("manifest.json"))).cases
    }

    private func resize(_ c: Case, _ input: [UInt8]) -> [UInt8] {
        let kernel: ResampleKernel = c.filter == "lanczos" ? .lanczos3 : .bicubic
        let viaGeneric = resampleInterleaved(
            input, channels: c.channels, srcWidth: c.srcWidth, srcHeight: c.srcHeight, dstWidth: c.dstWidth, dstHeight: c.dstHeight, kernel: kernel)
        // The two public entry points are thin wrappers of the same function.
        if c.filter == "lanczos" && c.channels == 3 {
            let direct = lanczosResizeRGB(input, srcWidth: c.srcWidth, srcHeight: c.srcHeight, dstWidth: c.dstWidth, dstHeight: c.dstHeight)
            XCTAssertEqual(direct, viaGeneric, c.name)
        }
        if c.filter == "bicubic" && c.channels == 1 {
            let direct = bicubicResizePlane(input, srcWidth: c.srcWidth, srcHeight: c.srcHeight, dstWidth: c.dstWidth, dstHeight: c.dstHeight)
            XCTAssertEqual(direct, viaGeneric, c.name)
        }
        return viaGeneric
    }

    func testResamplersMatchPillowPixelForPixel() throws {
        var checked = 0
        for c in try cases() {
            let input = [UInt8](try Data(contentsOf: Self.dir.appendingPathComponent("\(c.name).in.bin")))
            let expected = [UInt8](try Data(contentsOf: Self.dir.appendingPathComponent("\(c.name).out.bin")))
            XCTAssertEqual(input.count, c.srcWidth * c.srcHeight * c.channels, c.name)
            XCTAssertEqual(expected.count, c.dstWidth * c.dstHeight * c.channels, c.name)
            let actual = resize(c, input)
            XCTAssertEqual(actual.count, expected.count, c.name)
            let differing = zip(actual, expected).filter { $0 != $1 }.count
            print("resample \(c.name): \(differing) of \(expected.count) values differ")
            XCTAssertEqual(differing, 0, "\(c.name): values differing from Pillow")
            checked += 1
        }
        XCTAssertEqual(checked, 36)
        XCTAssertEqual(checked, try cases().count)
    }

    func testPassOrderFollowsPillow() {
        XCTAssertFalse(resampleHorizontalFirst(srcWidth: 40, srcHeight: 96, dstWidth: 36, dstHeight: 20), "strong vertical shrink: vertical first")
        XCTAssertTrue(resampleHorizontalFirst(srcWidth: 96, srcHeight: 40, dstWidth: 20, dstHeight: 36))
        XCTAssertTrue(resampleHorizontalFirst(srcWidth: 64, srcHeight: 64, dstWidth: 30, dstHeight: 28))
        XCTAssertTrue(resampleHorizontalFirst(srcWidth: 20, srcHeight: 16, dstWidth: 50, dstHeight: 40))
        XCTAssertTrue(resampleHorizontalFirst(srcWidth: 24, srcHeight: 24, dstWidth: 24, dstHeight: 24))
    }
}
