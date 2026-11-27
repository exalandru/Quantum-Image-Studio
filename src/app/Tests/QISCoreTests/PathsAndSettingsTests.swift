import XCTest
@testable import QISCore

final class PathsAndSettingsTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testStandardPathsUseQISNamespaceNeverQDS() {
        let fakeHome = URL(fileURLWithPath: "/tmp/fake-home", isDirectory: true)
        let paths = Paths.standard(homeDirectory: fakeHome, environment: [:])
        XCTAssertTrue(paths.root.path.hasSuffix("Library/Application Support/com.exalandru.qis"))
        XCTAssertFalse(paths.root.path.contains("com.exalandru.qds"))
        XCTAssertEqual(paths.databaseURL.lastPathComponent, "qis.db")
        XCTAssertEqual(paths.imagesDir.lastPathComponent, "images")
        XCTAssertEqual(paths.thumbnailsDir.lastPathComponent, "thumbnails")
        XCTAssertEqual(paths.logsDir.lastPathComponent, "logs")
        XCTAssertEqual(paths.settingsURL.lastPathComponent, "settings.json")
    }

    func testStandardPathsHonorsQISDataRootOverride() {
        let fakeHome = URL(fileURLWithPath: "/tmp/fake-home", isDirectory: true)
        let paths = Paths.standard(
            homeDirectory: fakeHome,
            environment: ["QIS_DATA_ROOT": "/tmp/qis-dev-root"]
        )
        XCTAssertEqual(paths.root.path, "/tmp/qis-dev-root")
        XCTAssertEqual(paths.databaseURL.path, "/tmp/qis-dev-root/qis.db")
    }

    func testPathsEnsureDirectoriesCreatesTree() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("app-data", isDirectory: true))
        try paths.ensureDirectories()

        let fm = FileManager.default
        var isDir: ObjCBool = false
        for dir in [paths.root, paths.imagesDir, paths.thumbnailsDir, paths.logsDir] {
            XCTAssertTrue(fm.fileExists(atPath: dir.path, isDirectory: &isDir) && isDir.boolValue)
        }
        XCTAssertEqual(paths.imageURL("abc.png").lastPathComponent, "abc.png")
        XCTAssertEqual(paths.thumbnailURL("abc.png").lastPathComponent, "abc.png.jpg")
        XCTAssertEqual(paths.legacyWebPThumbnailURL("abc.png").lastPathComponent, "abc.png.webp")
        XCTAssertEqual(paths.engineLogURL.lastPathComponent, "engine.log")
    }

    func testSettingsDefaultsWhenFileAbsent() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let url = root.appendingPathComponent("settings.json")
        let loaded = try Settings.load(from: url)
        XCTAssertEqual(loaded.modelsDirectory, Settings.defaultModelsDirectory)
        XCTAssertTrue(loaded.modelsDirectory.hasSuffix("Library/Application Support/com.exalandru.qis/models"))
        XCTAssertNil(loaded.sourceCacheDirectory)
        XCTAssertEqual(
            loaded.h3TextEncoderDirectory,
            "$QUANTUM_DEV_DATA/Projects/QuantumFilmMaker/.models/h3/release/FL2VA/text_encoder"
        )
        XCTAssertEqual(loaded.engineIdleSeconds, 300)
        XCTAssertFalse(loaded.queuePaused)
        XCTAssertTrue(loaded.unknownFields.isEmpty)
    }

    func testSettingsRoundTripPreservesUnknownKeysAndWritesAtomically() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let url = root.appendingPathComponent("settings.json")
        let initialJSON = """
        {
          "engineIdleSeconds": 120,
          "futureFlag": true,
          "futureNested": {
            "count": 42,
            "tags": ["a", "b"],
            "note": null
          },
          "futureNote": "keep-me"
        }
        """
        try Data(initialJSON.utf8).write(to: url)

        var settings = try Settings.load(from: url)
        XCTAssertEqual(settings.engineIdleSeconds, 120)
        // Missing known keys fall back to defaults
        XCTAssertEqual(settings.modelsDirectory, Settings.defaultModelsDirectory)
        XCTAssertEqual(settings.h3TextEncoderDirectory, Settings.defaultH3TextEncoderDirectory)
        XCTAssertEqual(settings.unknownFields["futureFlag"], .bool(true))
        XCTAssertEqual(settings.unknownFields["futureNote"], .string("keep-me"))

        // Modify known fields and rewrite
        settings.engineIdleSeconds = 600
        settings.modelsDirectory = "/tmp/custom-models"
        settings.sourceCacheDirectory = "/tmp/hf-cache"
        settings.queuePaused = true
        settings.projectWorkspaces["proj-1"] = "Gallery"
        settings.projectWorkspaces["proj-2"] = "Light Table"
        try settings.save(to: url)

        // Ensure atomic write left no stray temp files
        let dirContents = try FileManager.default.contentsOfDirectory(atPath: root.path)
        XCTAssertEqual(dirContents, ["settings.json"])

        // Reload and verify both updated known fields and preserved unknown fields
        let reloaded = try Settings.load(from: url)
        XCTAssertEqual(reloaded.engineIdleSeconds, 600)
        XCTAssertEqual(reloaded.modelsDirectory, "/tmp/custom-models")
        XCTAssertEqual(reloaded.sourceCacheDirectory, "/tmp/hf-cache")
        XCTAssertTrue(reloaded.queuePaused)
        XCTAssertEqual(reloaded.projectWorkspaces, ["proj-1": "Gallery", "proj-2": "Light Table"])
        XCTAssertEqual(reloaded.unknownFields["futureFlag"], .bool(true))
        XCTAssertEqual(reloaded.unknownFields["futureNote"], .string("keep-me"))
        XCTAssertEqual(
            reloaded.unknownFields["futureNested"],
            .object([
                "count": .int(42),
                "tags": .array([.string("a"), .string("b")]),
                "note": .null,
            ])
        )
    }
}
