import Foundation
import SQLite3
import XCTest
@testable import QISCore

final class ImporterTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-imp-test") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func snapshotFileMtimes(in root: URL) throws -> [String: Date] {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.contentModificationDateKey, .isRegularFileKey],
            options: []
        ) else {
            return [:]
        }
        var out: [String: Date] = [:]
        let basePath = root.standardizedFileURL.path
        for case let url as URL in enumerator {
            let values = try url.resourceValues(forKeys: [.contentModificationDateKey, .isRegularFileKey])
            if values.isRegularFile == true, let mtime = values.contentModificationDate {
                let rel = url.standardizedFileURL.path.replacingOccurrences(of: basePath + "/", with: "")
                out[rel] = mtime
            }
        }
        return out
    }

    func testSyntheticImportHandlesWALInterruptedMissingUnreferencedAndIdempotency() throws {
        let srcDir = try makeTempDir("qds-synth-src")
        let dstDir = try makeTempDir("qis-synth-dst")
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: dstDir)
        }
        let fm = FileManager.default
        let srcImages = srcDir.appendingPathComponent("images", isDirectory: true)
        let srcThumbs = srcDir.appendingPathComponent("thumbnails", isDirectory: true)
        try fm.createDirectory(at: srcImages, withIntermediateDirectories: true)
        try fm.createDirectory(at: srcThumbs, withIntermediateDirectories: true)

        // Create a synthetic QDS DB in WAL mode and keep un-checkpointed WAL pages.
        let dbPath = srcDir.appendingPathComponent("playground.db").path
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbPath, &db), SQLITE_OK)
        let setupSQL = """
        PRAGMA journal_mode = WAL;
        PRAGMA wal_autocheckpoint = 0;
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, title TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, password TEXT
        );
        CREATE TABLE generations (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, group_id TEXT, prompt TEXT NOT NULL,
            negative_prompt TEXT, rewritten_prompt TEXT, rewrite_error TEXT, rewrite_pending INTEGER NOT NULL DEFAULT 0,
            model TEXT NOT NULL, kind TEXT NOT NULL, n INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
            steps INTEGER NOT NULL, steps_from_preset INTEGER NOT NULL, seeds TEXT NOT NULL,
            image_strength REAL, context_image TEXT, status TEXT NOT NULL, error TEXT,
            created_at REAL NOT NULL, started_at REAL, finished_at REAL
        );
        CREATE TABLE generation_images (
            generation_id TEXT NOT NULL, position INTEGER NOT NULL, filename TEXT NOT NULL, seed INTEGER NOT NULL,
            PRIMARY KEY (generation_id, position)
        );
        INSERT INTO sessions VALUES ('s1', 'Locked Session', 100.0, 200.0, '{"hash":"secret"}');
        INSERT INTO generations VALUES (
            'g1', 's1', 'g1', 'running prompt', NULL, NULL, NULL, 0,
            'krea-2-turbo', 'txt2img', 1, 1024, 1024, 8, 0, '[123]', NULL, 'ctx.png', 'running', NULL, 101.0, 102.0, NULL
        );
        INSERT INTO generations VALUES (
            'g2', 's1', 'g1', 'completed prompt', NULL, NULL, NULL, 0,
            'sd35-large', 'txt2img', 1, 1024, 1024, 28, 1, '[456]', 0.75, NULL, 'completed', NULL, 110.0, 111.0, 120.0
        );
        INSERT INTO generation_images VALUES ('g2', 0, 'ok.png', 456);
        INSERT INTO generation_images VALUES ('g2', 1, 'missing.png', 457);
        """
        XCTAssertEqual(sqlite3_exec(db, setupSQL, nil, nil, nil), SQLITE_OK)
        // Keep connection open so WAL stays un-checkpointed while Importer copies db + -wal + -shm!
        defer { sqlite3_close(db) }

        try Data([1, 2, 3]).write(to: srcImages.appendingPathComponent("ok.png"))
        try Data([4, 5, 6]).write(to: srcImages.appendingPathComponent("ctx.png"))
        try Data([7, 8, 9]).write(to: srcImages.appendingPathComponent("orphan.png"))
        try Data([9, 9]).write(to: srcThumbs.appendingPathComponent("ok.png.webp"))

        let store = try Store(paths: Paths(root: dstDir))
        let report1 = try Importer.importFromQDS(sourceDirectory: srcDir, into: store, now: 999.0)

        XCTAssertEqual(report1.projectsImported, 1)
        XCTAssertEqual(report1.generationsImported, 2)
        XCTAssertEqual(report1.imagesImported, 2)
        XCTAssertEqual(report1.interruptedCount, 1)
        XCTAssertEqual(report1.passwordsDropped, 1)
        XCTAssertEqual(report1.filesCopied, 2)
        XCTAssertEqual(report1.thumbnailsCopied, 1)
        XCTAssertEqual(report1.missingFiles, ["missing.png"])
        XCTAssertEqual(report1.unreferencedFiles, ["orphan.png"])
        XCTAssertFalse(report1.isNoOp)

        let g1 = try XCTUnwrap(store.getGeneration(id: "g1"))
        XCTAssertEqual(g1.status, .failed)
        XCTAssertEqual(g1.error, "Interrupted (imported from QDS)")
        XCTAssertEqual(g1.finishedAt, 999.0)

        let g2 = try XCTUnwrap(store.getGeneration(id: "g2"))
        XCTAssertEqual(g2.modelID, "sd35-large")
        XCTAssertEqual(g2.params.stepsFromPreset, true)
        XCTAssertEqual(g2.params.imageStrength, 0.75)

        // Second run is a complete no-op
        let report2 = try Importer.importFromQDS(sourceDirectory: srcDir, into: store, now: 1000.0)
        XCTAssertTrue(report2.isNoOp)
        XCTAssertEqual(report2.projectsImported, 0)
        XCTAssertEqual(report2.projectsSkipped, 1)
        XCTAssertEqual(report2.generationsImported, 0)
        XCTAssertEqual(report2.generationsSkipped, 2)
        XCTAssertEqual(report2.imagesImported, 0)
        XCTAssertEqual(report2.imagesSkipped, 2)
        XCTAssertEqual(report2.filesCopied, 0)
        XCTAssertEqual(report2.filesSkipped, 2)
    }

    func testRealQDSDataImportThroughCopyLeavesOriginalUntouched() throws {
        let originalDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/com.exalandru.qds/playground", isDirectory: true)
        guard FileManager.default.fileExists(atPath: originalDir.appendingPathComponent("playground.db").path) else {
            throw XCTSkip("Real QDS playground data not present at \(originalDir.path)")
        }

        // Snapshot original directory's file list and mtimes BEFORE anything touches it.
        let beforeSnapshot = try snapshotFileMtimes(in: originalDir)

        // Copy the entire real playground directory into a temp dir first.
        let tempCopy = try makeTempDir("qds-real-copy")
        let tempStoreRoot = try makeTempDir("qis-real-import")
        defer {
            try? FileManager.default.removeItem(at: tempCopy)
            try? FileManager.default.removeItem(at: tempStoreRoot)
        }
        let copiedPlayground = tempCopy.appendingPathComponent("playground", isDirectory: true)
        try FileManager.default.copyItem(at: originalDir, to: copiedPlayground)

        // Query the copied source DB directly for expected (model, kind, status, count) breakdown.
        let expectedBreakdown = try querySourceBreakdown(dbURL: copiedPlayground.appendingPathComponent("playground.db"))

        let store = try Store(paths: Paths(root: tempStoreRoot))
        let report1 = try Importer.importFromQDS(sourceDirectory: copiedPlayground, into: store)

        XCTAssertEqual(report1.projectsImported, 27)
        XCTAssertEqual(report1.generationsImported, 93)
        XCTAssertEqual(report1.imagesImported, 109)
        XCTAssertEqual(report1.filesCopied, 122)
        XCTAssertEqual(report1.missingFiles, [])
        XCTAssertEqual(report1.unreferencedFiles, [])
        XCTAssertEqual(report1.passwordsDropped, 1)
        XCTAssertEqual(report1.interruptedCount, 0)
        XCTAssertFalse(report1.isNoOp)

        // Verify exact status preservation by (model, kind, status)
        let importedBreakdown = try store.statusBreakdownByModelAndKind()
        XCTAssertEqual(importedBreakdown, expectedBreakdown)

        // Verify projects list works on imported data
        let projects = try store.listProjects()
        XCTAssertEqual(projects.count, 27)

        // Verify second run imports 0
        let report2 = try Importer.importFromQDS(sourceDirectory: copiedPlayground, into: store)
        XCTAssertTrue(report2.isNoOp)
        XCTAssertEqual(report2.projectsImported, 0)
        XCTAssertEqual(report2.projectsSkipped, 27)
        XCTAssertEqual(report2.generationsImported, 0)
        XCTAssertEqual(report2.generationsSkipped, 93)
        XCTAssertEqual(report2.imagesImported, 0)
        XCTAssertEqual(report2.imagesSkipped, 109)
        XCTAssertEqual(report2.filesCopied, 0)
        XCTAssertEqual(report2.filesSkipped, 122)

        // Assert the original QDS directory's file list and mtimes are completely unchanged!
        let afterSnapshot = try snapshotFileMtimes(in: originalDir)
        XCTAssertEqual(beforeSnapshot, afterSnapshot)
    }

    private func querySourceBreakdown(dbURL: URL) throws -> [ModelKindStatusCount] {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(dbURL.path, &db, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { sqlite3_close(db) }
        var stmt: OpaquePointer?
        let sql = """
        SELECT model, kind, status, COUNT(*)
        FROM generations
        GROUP BY 1, 2, 3
        ORDER BY 1 ASC, 2 ASC, 3 ASC;
        """
        XCTAssertEqual(sqlite3_prepare_v2(db, sql, -1, &stmt, nil), SQLITE_OK)
        defer { sqlite3_finalize(stmt) }
        var out: [ModelKindStatusCount] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            let model = String(cString: sqlite3_column_text(stmt, 0))
            let kind = String(cString: sqlite3_column_text(stmt, 1))
            let status = String(cString: sqlite3_column_text(stmt, 2))
            let count = Int(sqlite3_column_int64(stmt, 3))
            out.append(ModelKindStatusCount(modelID: model, kind: kind, status: status, count: count))
        }
        return out
    }
}
