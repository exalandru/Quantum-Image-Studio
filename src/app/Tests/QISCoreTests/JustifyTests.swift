import XCTest
@testable import QISCore

final class JustifyTests: XCTestCase {
    private struct Tile: Justifiable, Equatable {
        let aspect: Double
        let id: Int

        init(aspect: Double, id: Int = 0) {
            self.aspect = aspect
            self.id = id
        }
    }

    private let landscape = 1.8
    private let wide = 1.778
    private let square = 1.0
    private let portrait = 0.744

    private let opts = JustifyOptions(containerWidth: 1200, targetHeight: 240, gap: 10)

    private func spanOf(_ row: JustifiedRow<Tile>, gap: Double) -> Double {
        let pictures = row.items.reduce(0.0) { sum, item in
            let a = (item.aspect.isFinite && item.aspect > 0) ? item.aspect : 1.0
            return sum + a * row.height
        }
        return pictures + gap * Double(row.items.count - 1)
    }

    func testMakesEveryJustifiedRowSpanContainerExactly() {
        let items = [
            landscape, portrait, square, wide,
            landscape, portrait, square, wide,
            landscape, portrait, square, wide,
        ].map { Tile(aspect: $0) }

        let rows = Justify.justifyRows(items, options: opts)
        let justified = rows.filter(\.justified)
        XCTAssertGreaterThan(justified.count, 1)
        for row in justified {
            XCTAssertEqual(spanOf(row, gap: opts.gap), opts.containerWidth, accuracy: 1e-6)
        }
    }

    func testKeepsEveryItemOnceInOrderGiven() {
        let cycle = [landscape, portrait, square, wide]
        let items = (0..<23).map { i in Tile(aspect: cycle[i % 4], id: i) }

        let flat = Justify.justifyRows(items, options: opts).flatMap(\.items)
        XCTAssertEqual(flat.map(\.id), items.map(\.id))
    }

    func testDrawsPortraitAndLandscapeAtSameHeightInOneRow() {
        let rows = Justify.justifyRows(
            [Tile(aspect: portrait), Tile(aspect: landscape), Tile(aspect: square), Tile(aspect: wide)],
            options: JustifyOptions(containerWidth: opts.containerWidth, targetHeight: 200, gap: opts.gap)
        )
        let first = rows[0]
        XCTAssertGreaterThan(first.items.count, 1)
        let widths = first.items.map { Int(($0.aspect * first.height).rounded()) }
        XCTAssertGreaterThan(Set(widths).count, 1)
        XCTAssertGreaterThan(first.height, 0)
    }

    func testDoesNotStretchTrailingRowAcrossWindow() {
        let rows = Justify.justifyRows(
            [Tile(aspect: landscape), Tile(aspect: landscape), Tile(aspect: landscape), Tile(aspect: square)],
            options: JustifyOptions(containerWidth: 2560, targetHeight: 240, gap: 10)
        )
        let last = rows[rows.count - 1]
        XCTAssertFalse(last.justified)
        XCTAssertLessThanOrEqual(last.height, 240 * 1.5)
    }

    func testClampsRowThatWouldTowerOverNeighbours() {
        let rows = Justify.justifyRows(
            [Tile(aspect: 0.4)],
            options: JustifyOptions(containerWidth: 1200, targetHeight: 200, gap: 10, maxHeightRatio: 1.5)
        )
        XCTAssertLessThanOrEqual(rows[0].height, 300)
    }

    func testSurvivesUnreliableShapes() {
        let rows = Justify.justifyRows(
            [Tile(aspect: .nan), Tile(aspect: 0), Tile(aspect: -3), Tile(aspect: landscape)],
            options: opts
        )
        let flat = rows.flatMap(\.items)
        XCTAssertEqual(flat.count, 4)
        for row in rows {
            XCTAssertTrue(row.height.isFinite)
            XCTAssertGreaterThan(row.height, 0)
        }
    }

    func testReturnsNothingForEmptyOrZeroWidth() {
        XCTAssertEqual(Justify.justifyRows([Tile](), options: opts), [])
        XCTAssertEqual(
            Justify.justifyRows(
                [Tile(aspect: landscape)],
                options: JustifyOptions(containerWidth: 0, targetHeight: opts.targetHeight, gap: opts.gap)
            ),
            []
        )
    }

    func testAspectRatioOf() {
        XCTAssertEqual(Justify.aspectRatioOf("1440x800") ?? -1, 1.8, accuracy: 1e-6)
        XCTAssertEqual(Justify.aspectRatioOf("1072x1440") ?? -1, 0.744, accuracy: 1e-3)
        XCTAssertEqual(Justify.aspectRatioOf("512x512"), 1.0)
        XCTAssertNil(Justify.aspectRatioOf(""))
        XCTAssertNil(Justify.aspectRatioOf("1440"))
        XCTAssertNil(Justify.aspectRatioOf("0x800"))
        XCTAssertNil(Justify.aspectRatioOf("1440xabc"))
    }
}
