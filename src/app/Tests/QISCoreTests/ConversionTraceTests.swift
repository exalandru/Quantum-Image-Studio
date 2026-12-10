import Foundation
import XCTest
@testable import QISCore

/// The leftovers of an interrupted local conversion are found through the owner record this app writes into the store's tmp/, and
/// only through it: entries of a live owner and entries nobody recorded stay.
final class ConversionTraceTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-trace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    private func entries() -> [String] { ((try? FileManager.default.contentsOfDirectory(atPath: tmp.path)) ?? []).sorted() }

    private func put(_ name: String, directory: Bool = false) throws {
        let url = tmp.appendingPathComponent(name)
        if directory {
            try FileManager.default.createDirectory(at: url.appendingPathComponent("inner"), withIntermediateDirectories: true)
            try Data("x".utf8).write(to: url.appendingPathComponent("inner/f"))
        } else {
            try Data("x".utf8).write(to: url)
        }
    }

    private func record(_ id: String, pid: Int32, startedAt: Double, files: [String], directories: [String]) throws {
        let r = ConversionTrace.Record(pid: pid, startedAt: startedAt, files: files, directories: directories)
        try JSONEncoder().encode(r).write(to: tmp.appendingPathComponent("\(ConversionTrace.recordPrefix)\(id)\(ConversionTrace.recordSuffix)"))
    }

    /// The pid of a process that has exited.
    private func deadPID() throws -> Int32 {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        try p.run(); p.waitUntilExit()
        return p.processIdentifier
    }

    func testLeftoversOfADeadOwnerAreRemovedWithTheirRecord() throws {
        let dead = try deadPID()
        try put("aaaa.part"); try put("bbbb.part"); try put("anima-convert-1", directory: true); try put("anima-convert-1.partial", directory: true)
        try record("dead", pid: dead, startedAt: 1, files: ["aaaa.part", "bbbb.part", "already-gone.part"], directories: ["anima-convert-1", "anima-convert-1.partial"])
        let report = ConversionTrace.sweep(tmpDir: tmp)
        XCTAssertEqual(entries(), [])
        XCTAssertEqual(report, ConversionTrace.SweepReport(recordsRemoved: 1, entriesRemoved: 4, liveOwners: 0))
    }

    func testEntriesOfALiveOwnerAndForeignEntriesAreKept() throws {
        let dead = try deadPID()
        let me = getpid()
        try put("mine-live.part"); try put("live-convert", directory: true)
        try record("live", pid: me, startedAt: try XCTUnwrap(ConversionTrace.startTime(of: me)), files: ["mine-live.part"], directories: ["live-convert"])
        try put("dead.part")
        try record("dead", pid: dead, startedAt: 1, files: ["dead.part"], directories: [])
        // Not recorded by anyone: another app's writer files, a similarly named folder, a lock file.
        try put("0123.part"); try put("0123.part.lock"); try put("anima-convert-foreign", directory: true); try put("qis-convert-notes.txt")
        ConversionTrace.sweep(tmpDir: tmp)
        XCTAssertEqual(entries(), [
            "0123.part", "0123.part.lock", "anima-convert-foreign", "live-convert",
            "mine-live.part", "qis-convert-live.owner", "qis-convert-notes.txt",
        ])
    }

    func testAReusedPidWithAnotherStartTimeIsNotALiveOwner() throws {
        let me = getpid()
        try put("stale.part")
        try record("reused", pid: me, startedAt: try XCTUnwrap(ConversionTrace.startTime(of: me)) - 3600, files: ["stale.part"], directories: [])
        ConversionTrace.sweep(tmpDir: tmp)
        XCTAssertEqual(entries(), [])
    }

    func testARecordCannotReachOutsideTmpOrDeleteRecords() throws {
        let dead = try deadPID()
        let outside = tmp.deletingLastPathComponent().appendingPathComponent("qis-trace-outside-\(UUID().uuidString)")
        try Data("x".utf8).write(to: outside)
        defer { try? FileManager.default.removeItem(at: outside) }
        try put("other.owner")
        try record("evil", pid: dead, startedAt: 1, files: ["../\(outside.lastPathComponent)", "/etc/hosts", ".", "", "qis-convert-evil\(ConversionTrace.recordSuffix)x"], directories: [".."])
        ConversionTrace.sweep(tmpDir: tmp)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outside.path))
        XCTAssertEqual(entries(), ["other.owner"])
    }

    func testAnUnreadableRecordIsLeftAlone() throws {
        try Data("not json".utf8).write(to: tmp.appendingPathComponent("qis-convert-broken\(ConversionTrace.recordSuffix)"))
        try put("x.part")
        ConversionTrace.sweep(tmpDir: tmp)
        XCTAssertEqual(entries(), ["qis-convert-broken.owner", "x.part"])
    }

    func testTheTraceWritesAnOwnerRecordOfThisProcessAndFinishRemovesIt() throws {
        let trace = ConversionTrace(tmpDir: tmp)
        trace.note(directory: tmp.appendingPathComponent("anima-convert-9", isDirectory: true))
        let names = entries()
        XCTAssertEqual(names.count, 1)
        let r = try JSONDecoder().decode(ConversionTrace.Record.self, from: Data(contentsOf: tmp.appendingPathComponent(names[0])))
        XCTAssertEqual(r.pid, getpid())
        XCTAssertEqual(r.startedAt, try XCTUnwrap(ConversionTrace.startTime(of: getpid())), accuracy: 1.0)
        XCTAssertEqual(r.directories, ["anima-convert-9"])
        XCTAssertEqual(ConversionTrace.sweep(tmpDir: tmp).liveOwners, 1)
        trace.finish()
        XCTAssertEqual(entries(), [])
    }
}
