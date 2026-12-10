import Darwin
import Foundation
import QuantumModels
import QuantumStore

/// What a running local conversion has put into the store's `tmp/` directory, recorded in a small owner record that this app names
/// (`qis-convert-<uuid>.owner`): the owner process (pid and start time), the files its writers created (`<uuid>.part`) and the
/// directories of the converter's output. A conversion that ends normally removes its record after its own clean-up. After a
/// force quit or a crash the record is what identifies the leftovers as this app's, so `sweep` can delete them at the next launch
/// without pattern-matching names it does not own.
final class ConversionTrace: @unchecked Sendable {
    struct Record: Codable, Equatable {
        var pid: Int32
        var startedAt: Double
        var files: [String]
        var directories: [String]
    }

    static let recordPrefix = "qis-convert-"
    static let recordSuffix = ".owner"

    private let tmpDir: URL
    private let recordURL: URL
    private let lock = NSLock()
    private var record: Record

    init(tmpDir: URL, pid: Int32 = getpid(), startedAt: Double? = nil) {
        self.tmpDir = tmpDir
        self.recordURL = tmpDir.appendingPathComponent("\(Self.recordPrefix)\(UUID().uuidString)\(Self.recordSuffix)")
        self.record = Record(pid: pid, startedAt: startedAt ?? Self.startTime(of: pid) ?? 0, files: [], directories: [])
    }

    /// Records a directory (name inside `tmp/`) before the converter creates it.
    func note(directory url: URL) { update { $0.directories.append(url.lastPathComponent) } }

    /// A new writer file of the context, recorded right after it was created.
    func makeWriter(_ context: LocalConversionContext) throws -> HashingWriter {
        let writer = try context.makeWriter()
        update { $0.files.append(writer.url.lastPathComponent) }
        return writer
    }

    /// The conversion has cleaned up after itself: nothing left to find.
    func finish() {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: recordURL)
    }

    private func update(_ change: (inout Record) -> Void) {
        lock.lock(); defer { lock.unlock() }
        change(&record)
        if let data = try? JSONEncoder().encode(record) { try? data.write(to: recordURL, options: .atomic) }
    }

    // MARK: Sweep

    struct SweepReport: Equatable {
        var recordsRemoved = 0
        var entriesRemoved = 0
        var liveOwners = 0
    }

    /// Deletes what the records of dead owners list, and the records. An owner is alive when a process with its pid exists that
    /// started at the recorded time (a reused pid has another start time). Records of live owners, records that cannot be read and
    /// every other entry of `tmp/` stay untouched; a listed name that is not a plain file name inside `tmp/` is ignored.
    @discardableResult
    static func sweep(tmpDir: URL, isAlive: (Int32, Double) -> Bool = { pid, started in
        guard let t = ConversionTrace.startTime(of: pid) else { return false }
        return abs(t - started) < 1.0
    }) -> SweepReport {
        var report = SweepReport()
        let fm = FileManager.default
        guard let names = try? fm.contentsOfDirectory(atPath: tmpDir.path) else { return report }
        for name in names.sorted() where name.hasPrefix(recordPrefix) && name.hasSuffix(recordSuffix) {
            let recordURL = tmpDir.appendingPathComponent(name)
            guard let data = try? Data(contentsOf: recordURL), let record = try? JSONDecoder().decode(Record.self, from: data) else { continue }
            if isAlive(record.pid, record.startedAt) { report.liveOwners += 1; continue }
            for listed in record.files + record.directories where isPlainName(listed) {
                let url = tmpDir.appendingPathComponent(listed)
                if (try? fm.removeItem(at: url)) != nil { report.entriesRemoved += 1 }
            }
            if (try? fm.removeItem(at: recordURL)) != nil { report.recordsRemoved += 1 }
        }
        return report
    }

    private static func isPlainName(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.hasPrefix(recordPrefix)
    }

    /// Start time of process `pid` in seconds since 1970, nil when no such process exists.
    static func startTime(of pid: Int32) -> Double? {
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        guard sysctl(&mib, UInt32(mib.count), &info, &size, nil, 0) == 0, size > 0, info.kp_proc.p_pid == pid else { return nil }
        let t = info.kp_proc.p_starttime
        return Double(t.tv_sec) + Double(t.tv_usec) / 1_000_000
    }
}
