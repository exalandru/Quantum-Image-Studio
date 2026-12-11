import Foundation
import XCTest
@testable import QISCore
@testable import QISUI

/// A library that cannot be opened at launch is a recoverable state: the app gets an empty temporary library and a message.
@MainActor
final class LaunchStoreFallbackTests: XCTestCase {
    func testUnopenableLibraryGivesFallbackStoreAndMessage() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-fb-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        // The database path is a directory: SQLite cannot open it.
        let dbDir = tmp.appendingPathComponent("qis.db", isDirectory: true)
        try FileManager.default.createDirectory(at: dbDir, withIntermediateDirectories: true)
        let paths = Paths(root: tmp)

        let opened = AppModel.openStoreOrFallback(paths: paths)
        let message = try XCTUnwrap(opened.error)
        XCTAssertTrue(message.contains("qis.db"), message)
        XCTAssertEqual(try opened.store.listProjects().count, 0)
        XCTAssertNotEqual(opened.store.paths.root, paths.root)
        try? FileManager.default.removeItem(at: opened.store.paths.root)
    }

    func testOpenableLibraryHasNoMessage() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-fb-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let opened = AppModel.openStoreOrFallback(paths: Paths(root: tmp))
        XCTAssertNil(opened.error)
    }
}
