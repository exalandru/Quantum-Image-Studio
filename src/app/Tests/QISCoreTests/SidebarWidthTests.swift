import Foundation
import XCTest
@testable import QISCore
@testable import QISUI

final class SidebarWidthTests: XCTestCase {
    private var tempRoot: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-sidebar-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempRoot {
            try? FileManager.default.removeItem(at: tempRoot)
        }
        try super.tearDownWithError()
    }

    func testClampKeepsWidthInRange() {
        XCTAssertEqual(Settings.clampedSidebarWidth(100), Settings.sidebarWidthRange.lowerBound)
        XCTAssertEqual(Settings.clampedSidebarWidth(5000), Settings.sidebarWidthRange.upperBound)
        XCTAssertEqual(Settings.clampedSidebarWidth(312), 312)
        XCTAssertEqual(Settings.clampedSidebarWidth(.nan), Settings.defaultSidebarWidth)
        XCTAssertEqual(Settings.clampedSidebarWidth(.infinity), Settings.defaultSidebarWidth)
        XCTAssertTrue(Settings.sidebarWidthRange.contains(Settings.defaultSidebarWidth))
    }

    func testSidebarWidthRoundTripsAndIsAbsentByDefault() throws {
        let url = tempRoot.appendingPathComponent("settings.json")
        try Settings().save(to: url)
        let raw = try String(contentsOf: url, encoding: .utf8)
        XCTAssertFalse(raw.contains("sidebarWidth"))
        XCTAssertNil(try Settings.load(from: url).sidebarWidth)

        var settings = Settings()
        settings.sidebarWidth = 333
        try settings.save(to: url)
        let reloaded = try Settings.load(from: url)
        XCTAssertEqual(reloaded.sidebarWidth, 333)
        XCTAssertNil(reloaded.unknownFields["sidebarWidth"])
    }

    @MainActor
    func testAppModelRestoresClampsAndPersistsWidth() throws {
        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let models = tempRoot.appendingPathComponent("models", isDirectory: true).path
        try Settings(modelsDirectory: models, sidebarWidth: 9999).save(to: paths.settingsURL)

        let app = AppModel(paths: paths)
        XCTAssertEqual(Double(app.sidebarWidth), Settings.sidebarWidthRange.upperBound, "out-of-range file value is clamped")

        app.resizeSidebar(to: 10)
        XCTAssertEqual(Double(app.sidebarWidth), Settings.sidebarWidthRange.lowerBound)
        app.resizeSidebar(to: 300)
        XCTAssertNotEqual(try Settings.load(from: paths.settingsURL).sidebarWidth, 300, "live resize does not write")
        app.commitSidebarWidth()
        XCTAssertEqual(try Settings.load(from: paths.settingsURL).sidebarWidth, 300)

        app.resetSidebarWidth()
        XCTAssertEqual(Double(app.sidebarWidth), Settings.defaultSidebarWidth)
        XCTAssertEqual(try Settings.load(from: paths.settingsURL).sidebarWidth, Settings.defaultSidebarWidth)
    }
}
