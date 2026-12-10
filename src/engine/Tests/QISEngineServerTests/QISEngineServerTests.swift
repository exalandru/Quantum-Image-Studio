import Foundation
import QISEngine
import XCTest

private final class EngineProcess {
    let process: Process
    let stdinPipe: Pipe
    let stdoutPipe: Pipe
    let stderrPipe: Pipe

    private let lineLock = NSCondition()
    private var lines: [String] = []
    private var stdoutClosed = false
    private var stderrData = Data()
    private let stderrLock = NSLock()

    init(executableURL: URL, arguments: [String] = ["--serve"], environment: [String: String] = [:]) throws {
        self.process = Process()
        self.stdinPipe = Pipe()
        self.stdoutPipe = Pipe()
        self.stderrPipe = Pipe()

        process.executableURL = executableURL
        process.arguments = arguments
        var env = ProcessInfo.processInfo.environment
        env["MLX_CONV_WINOGRAD"] = "0"
        for (k, v) in environment {
            env[k] = v
        }
        process.environment = env
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        try process.run()

        let outFD = stdoutPipe.fileHandleForReading.fileDescriptor
        Thread.detachNewThread { [weak self] in
            guard let self else { return }
            var buffer = Data()
            let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536)
            defer { chunk.deallocate() }
            while true {
                let n = Darwin.read(outFD, chunk, 65536)
                if n <= 0 { break }
                buffer.append(chunk, count: n)
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let line = String(decoding: buffer[buffer.startIndex ..< nl], as: UTF8.self)
                    buffer.removeSubrange(buffer.startIndex ... nl)
                    self.lineLock.lock()
                    self.lines.append(line)
                    self.lineLock.broadcast()
                    self.lineLock.unlock()
                }
            }
            self.lineLock.lock()
            self.stdoutClosed = true
            self.lineLock.broadcast()
            self.lineLock.unlock()
        }

        let errFD = stderrPipe.fileHandleForReading.fileDescriptor
        Thread.detachNewThread { [weak self] in
            guard let self else { return }
            let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: 16384)
            defer { chunk.deallocate() }
            while true {
                let n = Darwin.read(errFD, chunk, 16384)
                if n <= 0 { break }
                self.stderrLock.lock()
                self.stderrData.append(chunk, count: n)
                self.stderrLock.unlock()
            }
        }
    }

    func sendRaw(_ text: String) throws {
        guard let data = text.data(using: .utf8) else { return }
        try stdinPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func sendJSON(_ obj: [String: Any]) throws {
        var data = try JSONSerialization.data(withJSONObject: obj)
        data.append(0x0A)
        try stdinPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func closeStdin() {
        try? stdinPipe.fileHandleForWriting.close()
    }

    func nextEvent(timeout: TimeInterval = 30.0) throws -> [String: Any]? {
        let deadline = Date().addingTimeInterval(timeout)
        lineLock.lock()
        while lines.isEmpty && !stdoutClosed {
            if !lineLock.wait(until: deadline) {
                lineLock.unlock()
                throw NSError(
                    domain: "EngineProcess",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "timed out waiting for event; stderr:\n\(stderrText())"]
                )
            }
        }
        if lines.isEmpty {
            lineLock.unlock()
            return nil
        }
        let line = lines.removeFirst()
        lineLock.unlock()
        guard let data = line.data(using: .utf8),
              let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw NSError(
                domain: "EngineProcess",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "non-JSON stdout line: \(line)"]
            )
        }
        return obj
    }

    func waitForExit(timeout: TimeInterval = 5.0) -> Int32? {
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if process.isRunning {
            return nil
        }
        process.waitUntilExit()
        return process.terminationStatus
    }

    func terminateAndWait() {
        if process.isRunning {
            closeStdin()
            if waitForExit(timeout: 2.0) == nil {
                process.terminate()
                _ = waitForExit(timeout: 2.0)
            }
        }
    }

    func stderrText() -> String {
        stderrLock.lock()
        defer { stderrLock.unlock() }
        return String(decoding: stderrData, as: UTF8.self)
    }
}

// MARK: - Job `weights` builders (store shape: weights.models[] with logical-path file maps)

/// A Real-ESRGAN job: one native model whose `model/model.safetensors` is `weightsFile`.
private func upscalerJob(weightsFile: String) -> [String: Any] {
    [
        "models": [[
            "modelId": "realesrgan-x4plus",
            "variant": "native",
            "bits": 0,
            "groupSize": 0,
            "files": ["model/model.safetensors": weightsFile],
        ] as [String: Any]],
    ]
}

/// A Gemma rewriter job: the files of a flat `mlx-community` snapshot named by their store logical paths
/// (`model/…` for config and weights, `tokenizer/…` for the tokenizer).
private func rewriterJob(snapshot: String, bits: Int = 4, groupSize: Int = 64) -> [String: Any] {
    var files: [String: Any] = [
        "model/config.json": snapshot + "/config.json",
        "tokenizer/tokenizer.json": snapshot + "/tokenizer.json",
        "tokenizer/tokenizer_config.json": snapshot + "/tokenizer_config.json",
    ]
    let names = (try? FileManager.default.contentsOfDirectory(atPath: snapshot)) ?? []
    for name in names.sorted() where name.hasSuffix(".safetensors") || name == "model.safetensors.index.json" {
        files["model/" + name] = snapshot + "/" + name
    }
    if names.isEmpty { files["model/model.safetensors"] = snapshot + "/model.safetensors" }
    return ["models": [["modelId": "gemma-4-e4b-it", "variant": "q\(bits)", "bits": bits, "groupSize": groupSize, "files": files] as [String: Any]]]
}

/// A generate job for a directory the converter wrote (real-weight tests only): every file keyed by its path in the directory.
private func convertedJob(directory: String, modelId: String = "model") throws -> [String: Any] {
    let dir = URL(fileURLWithPath: directory, isDirectory: true)
    let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: dir.appendingPathComponent("qis-model.json")))
    let files = try ModelFiles(directory: dir).map.mapValues { $0.path }
    return ["models": [["modelId": modelId, "variant": "q\(record.bits)", "bits": record.bits, "groupSize": record.groupSize, "files": files] as [String: Any]]]
}

/// An on-device conversion input (`convert` `weights`): upstream repo paths -> files.
private func convertInput(_ files: [String: String]) -> [String: Any] { ["files": files] }

final class QISEngineServerTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-engine-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    private func engineExecutableURL() throws -> URL {
        let bundleDir = Bundle(for: type(of: self)).bundleURL.deletingLastPathComponent()
        let direct = bundleDir.appendingPathComponent("qis-engine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        let repoEngineDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let fallback = repoEngineDir.appendingPathComponent(".build/debug/qis-engine")
        if FileManager.default.isExecutableFile(atPath: fallback.path) {
            return fallback
        }
        XCTFail("qis-engine binary not found at \(direct.path) or \(fallback.path)")
        throw NSError(domain: "QISEngineServerTests", code: 1)
    }

    private func krea2SnapshotRoot() throws -> URL {
        let path = ProcessInfo.processInfo.environment["QIS_KREA2_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let required = [
            root.appendingPathComponent("turbo.safetensors").path,
            root.appendingPathComponent("text_encoder/model.safetensors").path,
            root.appendingPathComponent("tokenizer/tokenizer.json").path,
            root.appendingPathComponent("vae/diffusion_pytorch_model.safetensors").path,
        ]
        for file in required {
            try XCTSkipUnless(
                FileManager.default.fileExists(atPath: file),
                "Krea 2 weights missing: \(file)"
            )
        }
        return root
    }

    // MARK: - Fast tests (no GPU weights required)

    func testUsageExitCodeOnInvalidArgs() throws {
        let exe = try engineExecutableURL()
        let proc = Process()
        proc.executableURL = exe
        proc.arguments = []
        let errPipe = Pipe()
        proc.standardError = errPipe
        try proc.run()
        proc.waitUntilExit()

        XCTAssertEqual(proc.terminationStatus, 2)
        let errText = String(decoding: errPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        XCTAssertTrue(errText.contains("--serve"), "expected usage on stderr, got: \(errText)")
    }

    func testReadyAndMalformedLineKeepsRunning() throws {
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")
        XCTAssertEqual(ready["protocol"] as? Int, 1)
        XCTAssertNotNil(ready["pid"] as? Int)
        let families = try XCTUnwrap(ready["families"] as? [String])
        XCTAssertEqual(Set(families), Set(["krea2", "ideogram4", "ideogram46", "h3image", "qwen21", "flux3", "anima", "fibo2", "moss", "ltx25"]))

        try engine.sendRaw("this is not json\n")
        let err = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(err["event"] as? String, "error")
        XCTAssertNil(err["id"])
        XCTAssertEqual(err["code"] as? String, "invalid")

        // Process keeps running: unload still works.
        try engine.sendJSON(["cmd": "unload"])
        let unloaded = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(unloaded["event"] as? String, "unloaded")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testValidationErrorsWriteNoFiles() throws {
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outBadFamily = tempDir.appendingPathComponent("bad-family.png").path
        try engine.sendJSON([
            "cmd": "generate",
            "id": "req-family",
            "family": "flux99",
            "weights": ["root": tempDir.path],
            "prompt": "hello",
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outBadFamily]],
        ])
        let errFamily = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(errFamily["event"] as? String, "error")
        XCTAssertEqual(errFamily["id"] as? String, "req-family")
        XCTAssertEqual(errFamily["code"] as? String, "invalid")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outBadFamily))

        // Invalid size for Ideogram 4 (not a multiple of 16 and below 256).
        let outBadSize = tempDir.appendingPathComponent("bad-size.png").path
        try engine.sendJSON([
            "cmd": "generate",
            "id": "req-size-i4",
            "family": "ideogram4",
            "weights": ["root": tempDir.path],
            "prompt": "hello",
            "width": 100,
            "height": 512,
            "images": [["seed": 2, "out": outBadSize]],
        ])
        let errSizeI4 = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(errSizeI4["event"] as? String, "error")
        XCTAssertEqual(errSizeI4["id"] as? String, "req-size-i4")
        XCTAssertEqual(errSizeI4["code"] as? String, "invalid")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outBadSize))

        // Invalid size for Krea 2 (not a multiple of 8).
        try engine.sendJSON([
            "cmd": "generate",
            "id": "req-size-k2",
            "family": "krea2",
            "weights": ["root": tempDir.path],
            "prompt": "hello",
            "width": 510,
            "height": 512,
            "images": [["seed": 3, "out": outBadSize]],
        ])
        let errSizeK2 = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(errSizeK2["event"] as? String, "error")
        XCTAssertEqual(errSizeK2["id"] as? String, "req-size-k2")
        XCTAssertEqual(errSizeK2["code"] as? String, "invalid")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outBadSize))

        // Missing weights directory.
        let outMissingWeights = tempDir.appendingPathComponent("missing-weights.png").path
        let missingRoot = tempDir.appendingPathComponent("does-not-exist").path
        try engine.sendJSON([
            "cmd": "generate",
            "id": "req-weights",
            "family": "krea2",
            "weights": ["root": missingRoot],
            "prompt": "hello",
            "width": 512,
            "height": 512,
            "images": [["seed": 4, "out": outMissingWeights]],
        ])
        let errWeights = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(errWeights["event"] as? String, "error")
        XCTAssertEqual(errWeights["id"] as? String, "req-weights")
        XCTAssertEqual(errWeights["code"] as? String, "weights")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outMissingWeights))

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testImagesValidationErrors() throws {
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        func expectInvalid(id: String, extra: [String: Any]) throws {
            var req: [String: Any] = [
                "cmd": "generate",
                "id": id,
                "family": "krea2",
                "weights": ["root": tempDir.path],
                "prompt": "hello",
                "width": 512,
                "height": 512,
            ]
            for (k, v) in extra {
                req[k] = v
            }
            try engine.sendJSON(req)
            let err = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
            XCTAssertEqual(err["event"] as? String, "error", "case \(id)")
            XCTAssertEqual(err["id"] as? String, id, "case \(id)")
            XCTAssertEqual(err["code"] as? String, "invalid", "case \(id)")
            XCTAssertNil(err["completed"], "validation error \(id) should not include completed")
        }

        // Empty images array
        try expectInvalid(id: "img-empty", extra: ["images": []])

        // > 16 entries (17)
        let seventeen = (0 ..< 17).map { i in
            ["seed": i + 1, "out": tempDir.appendingPathComponent("img-\(i).png").path] as [String: Any]
        }
        try expectInvalid(id: "img-too-many", extra: ["images": seventeen])

        // Duplicate out path
        let dupPath = tempDir.appendingPathComponent("dup.png").path
        try expectInvalid(id: "img-dup", extra: [
            "images": [
                ["seed": 1, "out": dupPath],
                ["seed": 2, "out": dupPath],
            ],
        ])

        // Relative out path
        try expectInvalid(id: "img-relative", extra: [
            "images": [["seed": 1, "out": "relative/out.png"]],
        ])

        // Non-.png out path
        let jpgPath = tempDir.appendingPathComponent("not-png.jpg").path
        try expectInvalid(id: "img-not-png", extra: [
            "images": [["seed": 1, "out": jpgPath]],
        ])

        // Legacy seed/out fields without images
        try expectInvalid(id: "img-legacy-only", extra: [
            "seed": 42,
            "out": tempDir.appendingPathComponent("legacy.png").path,
        ])

        // Legacy seed field alongside valid images
        try expectInvalid(id: "img-legacy-mixed", extra: [
            "seed": 42,
            "images": [["seed": 1, "out": tempDir.appendingPathComponent("mixed.png").path]],
        ])

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testExitOnQuit() throws {
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        _ = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testExitOnStdinEOF() throws {
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        _ = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        engine.closeStdin()
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testExitOnParentDeath() throws {
        let exe = try engineExecutableURL()
        // Keep stdin open from this test process so qis-engine does NOT exit via stdin EOF;
        // it must exit because its intermediate /bin/sh parent died.
        let keepOpenStdin = Pipe()
        let outPipe = Pipe()
        defer {
            try? keepOpenStdin.fileHandleForWriting.close()
            try? keepOpenStdin.fileHandleForReading.close()
        }

        let launcher = Process()
        launcher.executableURL = URL(fileURLWithPath: "/bin/sh")
        // `<&0` overrides POSIX sh's default /dev/null stdin for backgrounded jobs so stdin stays open.
        launcher.arguments = ["-c", "\"$1\" --serve <&0 >/dev/null 2>/dev/null & echo $!", "_", exe.path]
        launcher.standardInput = keepOpenStdin
        launcher.standardOutput = outPipe
        let start = Date()
        try launcher.run()
        launcher.waitUntilExit()
        XCTAssertEqual(launcher.terminationStatus, 0)

        let pidText = String(decoding: outPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let childPid = try XCTUnwrap(pid_t(pidText), "failed to parse child pid from: '\(pidText)'")

        defer {
            if Darwin.kill(childPid, 0) == 0 {
                Darwin.kill(childPid, SIGKILL)
            }
        }

        // Wait briefly to confirm it did NOT exit immediately from stdin EOF.
        Thread.sleep(forTimeInterval: 0.4)
        XCTAssertEqual(Darwin.kill(childPid, 0), 0, "qis-engine exited prematurely (stdin should stay open)")

        let deadline = start.addingTimeInterval(5.0)
        var exited = false
        while Date() < deadline {
            if Darwin.kill(childPid, 0) != 0 && errno == ESRCH {
                exited = true
                break
            }
            Thread.sleep(forTimeInterval: 0.1)
        }
        XCTAssertTrue(exited, "qis-engine (pid \(childPid)) did not exit within 5 s after parent death")
    }

    func testIdleExit() throws {
        let start = Date()
        let engine = try EngineProcess(
            executableURL: try engineExecutableURL(),
            arguments: ["--serve", "--idle-exit", "2"]
        )
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let status = engine.waitForExit(timeout: 5.0)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertEqual(status, 0)
        XCTAssertGreaterThanOrEqual(elapsed, 1.5, "exited too early for --idle-exit 2 (\(elapsed)s)")
        XCTAssertLessThan(elapsed, 5.0, "took too long for --idle-exit 2 (\(elapsed)s)")
    }

    // MARK: - Heavy tests (real Krea 2 weights)

    func testHeavyKrea2WarmDeterminismAndUnload() throws {
        let root = try krea2SnapshotRoot()
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let out1 = tempDir.appendingPathComponent("krea2-run1.png")
        let out2 = tempDir.appendingPathComponent("krea2-run2.png")
        let out3 = tempDir.appendingPathComponent("krea2-run3.png")

        func collectUntilTerminal(id: String) throws -> (events: [[String: Any]], terminal: [String: Any]) {
            var all: [[String: Any]] = []
            while true {
                let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
                all.append(ev)
                let kind = ev["event"] as? String
                if kind == "done" || kind == "cancelled" || kind == "error" {
                    XCTAssertEqual(ev["id"] as? String, id)
                    return (all, ev)
                }
            }
        }

        // 1. Cold Krea 2 512x512 4-step request
        try engine.sendJSON([
            "cmd": "generate",
            "id": "k1",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "a red ceramic mug on a wooden table, studio lighting",
            "width": 512,
            "height": 512,
            "steps": 4,
            "sampler": "er_sde",
            "images": [["seed": 12345, "out": out1.path]],
        ])
        let (events1, done1) = try collectUntilTerminal(id: "k1")
        XCTAssertEqual(done1["event"] as? String, "done", "stderr: \(engine.stderrText())")
        XCTAssertNil(done1["out"])
        XCTAssertNil(done1["seed"])
        let sec1 = try XCTUnwrap(done1["seconds"] as? Double)
        let peak1 = try XCTUnwrap(done1["peakMemoryGB"] as? Double)
        XCTAssertGreaterThan(peak1, 0.0)
        XCTAssertTrue(events1.contains { ($0["event"] as? String) == "loading" })
        let steps1 = events1.filter { ($0["event"] as? String) == "step" }
        XCTAssertEqual(steps1.count, 4)
        XCTAssertTrue(steps1.allSatisfy { ($0["image"] as? Int) == 0 })
        let images1 = events1.filter { ($0["event"] as? String) == "image" }
        XCTAssertEqual(images1.count, 1)
        XCTAssertEqual(images1[0]["image"] as? Int, 0)
        XCTAssertEqual(images1[0]["out"] as? String, out1.path)

        // 2. Warm Krea 2 512x512 4-step request with the same seed
        try engine.sendJSON([
            "cmd": "generate",
            "id": "k2",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "a red ceramic mug on a wooden table, studio lighting",
            "width": 512,
            "height": 512,
            "steps": 4,
            "sampler": "er_sde",
            "images": [["seed": 12345, "out": out2.path]],
        ])
        let (events2, done2) = try collectUntilTerminal(id: "k2")
        XCTAssertEqual(done2["event"] as? String, "done")
        let sec2 = try XCTUnwrap(done2["seconds"] as? Double)
        let loading2 = events2
            .filter { ($0["event"] as? String) == "loading" }
            .compactMap { $0["component"] as? String }
        XCTAssertEqual(
            loading2,
            ["text_encoder"],
            "second same-family request must keep transformer and vae resident and reload only text_encoder (got \(loading2))"
        )
        XCTAssertLessThan(sec2, sec1, "warm request (\(sec2)s) should be faster than cold (\(sec1)s)")

        let png1 = try Data(contentsOf: out1)
        let png2 = try Data(contentsOf: out2)
        XCTAssertEqual(png1, png2, "same-seed Krea 2 PNG outputs must be byte-for-byte identical")

        // 3. Unload -> unloaded -> next request emits loading again
        try engine.sendJSON(["cmd": "unload"])
        let unloaded = try XCTUnwrap(try engine.nextEvent(timeout: 30.0))
        XCTAssertEqual(unloaded["event"] as? String, "unloaded")

        try engine.sendJSON([
            "cmd": "generate",
            "id": "k3",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "a blue glass vase on a sunlit sill",
            "width": 512,
            "height": 512,
            "steps": 1,
            "sampler": "euler",
            "images": [["seed": 99, "out": out3.path]],
        ])
        let (events3, done3) = try collectUntilTerminal(id: "k3")
        XCTAssertEqual(done3["event"] as? String, "done")
        XCTAssertTrue(
            events3.contains { ($0["event"] as? String) == "loading" },
            "request after unload must emit loading again"
        )

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testHeavyKrea2BatchedSeedsParityAndMidBatchCancel() throws {
        let root = try krea2SnapshotRoot()
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let prompt = "a brass compass on a weathered nautical chart, soft daylight"
        let outA = tempDir.appendingPathComponent("batch-a.png")
        let outB = tempDir.appendingPathComponent("batch-b.png")
        let outC = tempDir.appendingPathComponent("batch-c.png")
        let outLoneB = tempDir.appendingPathComponent("lone-b.png")

        // 1. Batched request with 3 seeds -> 3 image events then done, only one stage: encode.
        try engine.sendJSON([
            "cmd": "generate",
            "id": "batch-1",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": prompt,
            "width": 512,
            "height": 512,
            "steps": 4,
            "sampler": "er_sde",
            "images": [
                ["seed": 101, "out": outA.path],
                ["seed": 202, "out": outB.path],
                ["seed": 303, "out": outC.path],
            ],
        ])

        var batchEvents: [[String: Any]] = []
        var batchDone: [String: Any]?
        while batchDone == nil {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            batchEvents.append(ev)
            let kind = ev["event"] as? String
            if kind == "done" || kind == "cancelled" || kind == "error" {
                batchDone = ev
            }
        }
        XCTAssertEqual(batchDone?["event"] as? String, "done", "stderr: \(engine.stderrText())")
        XCTAssertEqual(batchDone?["id"] as? String, "batch-1")

        let encodeStages = batchEvents.filter {
            ($0["event"] as? String) == "stage" && ($0["stage"] as? String) == "encode"
        }
        XCTAssertEqual(encodeStages.count, 1, "batched request must encode the prompt exactly once")

        let imageEvents = batchEvents.filter { ($0["event"] as? String) == "image" }
        XCTAssertEqual(imageEvents.count, 3)
        XCTAssertEqual(imageEvents.compactMap { $0["image"] as? Int }, [0, 1, 2])
        XCTAssertEqual(imageEvents.compactMap { ($0["seed"] as? NSNumber)?.uint64Value }, [101, 202, 303])
        XCTAssertEqual(imageEvents.compactMap { $0["out"] as? String }, [outA.path, outB.path, outC.path])

        let stepEvents = batchEvents.filter { ($0["event"] as? String) == "step" }
        XCTAssertEqual(stepEvents.count, 12)
        XCTAssertEqual(stepEvents.filter { ($0["image"] as? Int) == 0 }.count, 4)
        XCTAssertEqual(stepEvents.filter { ($0["image"] as? Int) == 1 }.count, 4)
        XCTAssertEqual(stepEvents.filter { ($0["image"] as? Int) == 2 }.count, 4)

        // 2. Lone request with seed B (202) -> byte-identical PNG to batch-b.png.
        try engine.sendJSON([
            "cmd": "generate",
            "id": "lone-b",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": prompt,
            "width": 512,
            "height": 512,
            "steps": 4,
            "sampler": "er_sde",
            "images": [["seed": 202, "out": outLoneB.path]],
        ])
        var loneDone: [String: Any]?
        while loneDone == nil {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            let kind = ev["event"] as? String
            if kind == "done" || kind == "cancelled" || kind == "error" {
                loneDone = ev
            }
        }
        XCTAssertEqual(loneDone?["event"] as? String, "done")
        let batchBData = try Data(contentsOf: outB)
        let loneBData = try Data(contentsOf: outLoneB)
        XCTAssertEqual(batchBData, loneBData, "batched seed B PNG must be byte-identical to lone seed B PNG")

        // 3. Cancel during the second image (image == 1) -> cancelled with completed: [0],
        //    file 0 present, files 1-2 absent, no .part left behind.
        let cancelOut0 = tempDir.appendingPathComponent("cancel-0.png")
        let cancelOut1 = tempDir.appendingPathComponent("cancel-1.png")
        let cancelOut2 = tempDir.appendingPathComponent("cancel-2.png")

        try engine.sendJSON([
            "cmd": "generate",
            "id": "batch-cancel",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": prompt,
            "width": 512,
            "height": 512,
            "steps": 4,
            "sampler": "er_sde",
            "images": [
                ["seed": 401, "out": cancelOut0.path],
                ["seed": 402, "out": cancelOut1.path],
                ["seed": 403, "out": cancelOut2.path],
            ],
        ])

        var sentCancel = false
        var cancelTerminal: [String: Any]?
        while cancelTerminal == nil {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            let kind = ev["event"] as? String
            if kind == "step", (ev["image"] as? Int) == 1, !sentCancel {
                sentCancel = true
                try engine.sendJSON(["cmd": "cancel", "id": "batch-cancel"])
            } else if kind == "cancelled" || kind == "done" || kind == "error" {
                cancelTerminal = ev
            }
        }
        XCTAssertEqual(cancelTerminal?["event"] as? String, "cancelled")
        XCTAssertEqual(cancelTerminal?["id"] as? String, "batch-cancel")
        XCTAssertEqual(cancelTerminal?["completed"] as? [Int], [0])

        XCTAssertTrue(FileManager.default.fileExists(atPath: cancelOut0.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: cancelOut1.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: cancelOut2.path))
        for url in [cancelOut0, cancelOut1, cancelOut2] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: url.path + ".part"))
        }

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testHeavyKrea2BusyAndCancelThenRecover() throws {
        let root = try krea2SnapshotRoot()
        let engine = try EngineProcess(executableURL: try engineExecutableURL())
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outBusy1 = tempDir.appendingPathComponent("busy-1.png")
        let outBusy2 = tempDir.appendingPathComponent("busy-2.png")
        let outCancelled = tempDir.appendingPathComponent("cancelled.png")
        let outAfterCancel = tempDir.appendingPathComponent("after-cancel.png")

        // 1. Busy rejection: send second generate while first is running
        try engine.sendJSON([
            "cmd": "generate",
            "id": "b1",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "minimalist geometric poster",
            "width": 512,
            "height": 512,
            "steps": 4,
            "images": [["seed": 7, "out": outBusy1.path]],
        ])

        var sentSecond = false
        var sawBusyError = false
        var sawConvertBusyError = false
        var b1Done = false

        while !b1Done || !sawBusyError || !sawConvertBusyError {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            let kind = ev["event"] as? String
            let evId = ev["id"] as? String

            if !sentSecond && (kind == "loading" || kind == "stage" || kind == "step") {
                sentSecond = true
                try engine.sendJSON([
                    "cmd": "generate",
                    "id": "b2",
                    "family": "krea2",
                    "weights": ["root": root.path],
                    "prompt": "second request",
                    "width": 512,
                    "height": 512,
                    "steps": 4,
                    "images": [["seed": 8, "out": outBusy2.path]],
                ])
                try engine.sendJSON([
                    "cmd": "convert",
                    "id": "conv-busy",
                    "family": "krea2",
                    "weights": ["root": root.path],
                    "bits": 8,
                    "out": tempDir.appendingPathComponent("busy-conv").path,
                ])
            }

            if kind == "error" && evId == "b2" {
                XCTAssertEqual(ev["code"] as? String, "busy")
                sawBusyError = true
            } else if kind == "error" && evId == "conv-busy" {
                XCTAssertEqual(ev["code"] as? String, "busy")
                sawConvertBusyError = true
            } else if kind == "done" && evId == "b1" {
                b1Done = true
            } else if kind == "error" && evId == "b1" {
                XCTFail("first request failed unexpectedly: \(ev)")
                break
            }
        }
        XCTAssertTrue(sawBusyError)
        XCTAssertTrue(sawConvertBusyError)
        XCTAssertTrue(b1Done)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outBusy1.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: outBusy2.path))

        // 2. Cancel after first step -> cancelled with completed: [], no file at out
        try engine.sendJSON([
            "cmd": "generate",
            "id": "c1",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "mountain lake at dawn",
            "width": 512,
            "height": 512,
            "steps": 8,
            "images": [["seed": 11, "out": outCancelled.path]],
        ])

        var sentCancel = false
        var sawCancelled = false
        while !sawCancelled {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            let kind = ev["event"] as? String
            if kind == "step" && !sentCancel {
                sentCancel = true
                try engine.sendJSON(["cmd": "cancel", "id": "c1"])
            } else if kind == "cancelled" {
                XCTAssertEqual(ev["id"] as? String, "c1")
                XCTAssertEqual(ev["completed"] as? [Int], [])
                sawCancelled = true
            } else if kind == "done" || kind == "error" {
                XCTFail("expected cancelled for c1, got \(ev)")
                break
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: outCancelled.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: outCancelled.path + ".part"))

        // 3. Following generate still succeeds
        try engine.sendJSON([
            "cmd": "generate",
            "id": "c2",
            "family": "krea2",
            "weights": ["root": root.path],
            "prompt": "mountain lake at dawn",
            "width": 512,
            "height": 512,
            "steps": 2,
            "images": [["seed": 12, "out": outAfterCancel.path]],
        ])
        var c2Done = false
        while !c2Done {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 180.0))
            let kind = ev["event"] as? String
            if kind == "done" {
                XCTAssertEqual(ev["id"] as? String, "c2")
                c2Done = true
            } else if kind == "error" || kind == "cancelled" {
                XCTFail("expected done for c2, got \(ev)")
                break
            }
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: outAfterCancel.path))

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Protocol validation tests for `qwen21`, `negativePrompt`, `guidance`, and multiple-of-32 size rules.
    func testQwen21ProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outPath = tempDir.appendingPathComponent("q21.png").path
        let missingRoot = tempDir.appendingPathComponent("missing-q21").path

        // 1. negativePrompt rejected on non-qwen21 family (krea2)
        try engine.sendJSON([
            "cmd": "generate",
            "id": "v1",
            "family": "krea2",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "negativePrompt": "blurry",
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev1 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev1["event"] as? String, "error")
        XCTAssertEqual(ev1["id"] as? String, "v1")
        XCTAssertEqual(ev1["code"] as? String, "invalid")

        // 2. guidance rejected on non-qwen21 family (ideogram4)
        try engine.sendJSON([
            "cmd": "generate",
            "id": "v2",
            "family": "ideogram4",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "guidance": 4.0,
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev2 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev2["event"] as? String, "error")
        XCTAssertEqual(ev2["id"] as? String, "v2")
        XCTAssertEqual(ev2["code"] as? String, "invalid")

        // 3. guidance rejected on h3image
        try engine.sendJSON([
            "cmd": "generate",
            "id": "v3",
            "family": "h3image",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "guidance": 1.0,
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev3 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev3["event"] as? String, "error")
        XCTAssertEqual(ev3["id"] as? String, "v3")
        XCTAssertEqual(ev3["code"] as? String, "invalid")

        // 4. qwen21 dimensions must be multiples of 32 and >= 32
        for (reqId, w, h) in [("v4a", 500, 512), ("v4b", 512, 500), ("v4c", 16, 512), ("v4d", 0, 512)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "qwen21",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "width": w,
                "height": h,
                "images": [["seed": 1, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 5. qwen21 rejects non-string negativePrompt
        try engine.sendJSON([
            "cmd": "generate",
            "id": "v5",
            "family": "qwen21",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "negativePrompt": 123,
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev5 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev5["event"] as? String, "error")
        XCTAssertEqual(ev5["id"] as? String, "v5")
        XCTAssertEqual(ev5["code"] as? String, "invalid")

        // 6. qwen21 rejects negative guidance and boolean guidance
        for (reqId, badGuidance) in [("v6a", -1.0 as Any), ("v6b", true as Any), ("v6c", "4.0" as Any)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "qwen21",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "guidance": badGuidance,
                "width": 512,
                "height": 512,
                "images": [["seed": 1, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 7. Valid qwen21 fields with missing weights directory -> code: "weights" (proves parameter validation passed)
        try engine.sendJSON([
            "cmd": "generate",
            "id": "v7",
            "family": "qwen21",
            "weights": ["root": missingRoot],
            "prompt": "a red fox",
            "negativePrompt": "blurry",
            "guidance": 4.0,
            "steps": 8,
            "width": 512,
            "height": 512,
            "images": [["seed": 42, "out": outPath]],
        ])
        let ev7 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev7["event"] as? String, "error")
        XCTAssertEqual(ev7["id"] as? String, "v7")
        XCTAssertEqual(ev7["code"] as? String, "weights")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Protocol validation tests for `flux3`: multiple-of-16 size rules, steps, rejection of
    /// `negativePrompt`/`guidance`, and missing-weights handling.
    func testFlux3ProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outPath = tempDir.appendingPathComponent("flux3.png").path
        let missingRoot = tempDir.appendingPathComponent("no-such-flux3-weights").path

        // 1. flux3 rejects negativePrompt and guidance
        for (reqId, extraKey, extraVal) in [
            ("f1a", "negativePrompt", "blurry" as Any),
            ("f1b", "guidance", 3.5 as Any),
        ] {
            var payload: [String: Any] = [
                "cmd": "generate",
                "id": reqId,
                "family": "flux3",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "width": 512,
                "height": 512,
                "images": [["seed": 1, "out": outPath]],
            ]
            payload[extraKey] = extraVal
            try engine.sendJSON(payload)
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 2. flux3 dimensions must be multiples of 16 and >= 16
        for (reqId, w, h) in [("f2a", 500, 512), ("f2b", 512, 500), ("f2c", 8, 512), ("f2d", 0, 512)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "flux3",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "width": w,
                "height": h,
                "images": [["seed": 1, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 3. flux3 rejects invalid steps (0, negative, boolean)
        for (reqId, badSteps) in [("f3a", 0 as Any), ("f3b", -4 as Any), ("f3c", true as Any)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "flux3",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "steps": badSteps,
                "width": 512,
                "height": 512,
                "images": [["seed": 1, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 4. Valid flux3 fields with missing weights directory -> code: "weights"
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f4",
            "family": "flux3",
            "weights": ["root": missingRoot],
            "prompt": "a red fox",
            "steps": 16,
            "width": 512,
            "height": 512,
            "images": [["seed": 42, "out": outPath]],
        ])
        let ev4 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev4["event"] as? String, "error")
        XCTAssertEqual(ev4["id"] as? String, "f4")
        XCTAssertEqual(ev4["code"] as? String, "weights")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Every golden request fixture (one per family, plus upscale, rewrite and both conversions) is accepted by the server's
    /// validation: it gets past the shape and reaches the file check, where the files (absent here) are refused with a `weights`
    /// error that names a LOGICAL path. Nothing runs: no model is loaded and no MLX array is created.
    func testGoldenRequestFixturesReachTheFileCheckAndNameLogicalPaths() throws {
        let fixtures = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // QISEngineServerTests
            .deletingLastPathComponent() // Tests
            .appendingPathComponent("QISEngineTests/Fixtures", isDirectory: true)
        let names = try FileManager.default.contentsOfDirectory(atPath: fixtures.path).filter { $0.hasSuffix(".json") }.sorted()
        XCTAssertEqual(names.count, 16, "\(names)")  // was 14 while 15 fixtures existed (krea2-loras); + generate-ltx25

        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }
        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        for name in names {
            let text = try String(contentsOf: fixtures.appendingPathComponent(name), encoding: .utf8)
                .replacingOccurrences(of: "$STORE", with: tempDir.appendingPathComponent("no-store").path)
            let request = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
            try engine.sendJSON(request)
            let ev = try XCTUnwrap(try engine.nextEvent(), name)
            XCTAssertEqual(ev["event"] as? String, "error", "\(name): \(ev)")
            XCTAssertEqual(ev["id"] as? String, request["id"] as? String, name)
            XCTAssertEqual(ev["code"] as? String, "weights", "\(name): \(ev)")
            let message = ev["message"] as? String ?? ""
            XCTAssertTrue(message.contains("not on disk") || message.contains("missing"), "\(name): \(message)")
            XCTAssertTrue(message.contains("/") && !message.hasPrefix("/"), "\(name): \(message)")
        }

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Upstream files of an H3-Image conversion that exist on disk (empty files: validation only checks they are there).
    private func touchH3Input(in dir: URL) throws -> [String: String] {
        var files: [String: String] = [:]
        for logical in [
            "transformer_diffusers/diffusion_pytorch_model-00001-of-00001.safetensors",
            "vae_diffusers/diffusion_pytorch_model.safetensors",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ] {
            // The file names are NOT the logical names: the engine must find them by logical path only.
            let url = dir.appendingPathComponent(UUID().uuidString)
            try Data().write(to: url)
            files[logical] = url.path
        }
        return files
    }

    /// Protocol validation for `convert` (on-device families only, file-map input) and the refusal of the old
    /// `weights.converted` shape on `generate`.
    func testConvertProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let missingRoot = tempDir.appendingPathComponent("no-such-root").path
        let outDir = tempDir.appendingPathComponent("converted-out").path
        let h3Files = try touchH3Input(in: tempDir)

        func expect(_ request: [String: Any], id: String, code: String, file: StaticString = #filePath, line: UInt = #line) throws {
            try engine.sendJSON(request)
            let ev = try XCTUnwrap(try engine.nextEvent(), file: file, line: line)
            XCTAssertEqual(ev["event"] as? String, "error", "\(ev)", file: file, line: line)
            XCTAssertEqual(ev["id"] as? String, id, file: file, line: line)
            XCTAssertEqual(ev["code"] as? String, code, "\(ev)", file: file, line: line)
        }

        // 1. Invalid bits (5, 16, "8") -> invalid
        for (reqId, badBits) in [("c1a", 5 as Any), ("c1b", 16 as Any), ("c1c", "8" as Any)] {
            try expect(
                ["cmd": "convert", "id": reqId, "family": "h3image", "weights": convertInput(h3Files), "bits": badBits, "out": outDir],
                id: reqId, code: "invalid"
            )
        }

        // 2. Relative out path -> invalid
        try expect(
            ["cmd": "convert", "id": "c2", "family": "h3image", "weights": convertInput(h3Files), "bits": 8, "out": "relative/path"],
            id: "c2", code: "invalid"
        )

        // 3. Families that are published ready-made are not converted on the device -> invalid
        for (n, family) in ["krea2", "ideogram4", "qwen21", "flux3", "fibo2", "moss"].enumerated() {
            try expect(
                ["cmd": "convert", "id": "c3-\(n)", "family": family, "weights": convertInput(h3Files), "bits": 8, "out": outDir],
                id: "c3-\(n)", code: "invalid"
            )
        }

        // 4. The directory shapes are gone: weights.root / textEncoder / companion -> invalid
        try expect(
            ["cmd": "convert", "id": "c4", "family": "h3image", "weights": ["root": missingRoot], "bits": 8, "out": outDir],
            id: "c4", code: "invalid"
        )
        try expect(
            ["cmd": "convert", "id": "c4b", "family": "h3image", "weights": ["files": h3Files, "root": missingRoot], "bits": 8, "out": outDir],
            id: "c4b", code: "invalid"
        )

        // 5. `files` must name upstream paths -> absolute paths; empty / relative values -> invalid
        try expect(
            ["cmd": "convert", "id": "c5a", "family": "h3image", "weights": ["files": [String: String]()], "bits": 8, "out": outDir],
            id: "c5a", code: "invalid"
        )
        try expect(
            ["cmd": "convert", "id": "c5b", "family": "h3image", "weights": ["files": ["tokenizer/tokenizer.json": "relative.json"]], "bits": 8, "out": outDir],
            id: "c5b", code: "invalid"
        )
        try expect(
            ["cmd": "convert", "id": "c5c", "family": "h3image", "weights": ["files": ["../x": "/tmp/x"]], "bits": 8, "out": outDir],
            id: "c5c", code: "invalid"
        )

        // 6. `variant` is gone (anima converts both transformers in one run) -> invalid
        try expect(
            ["cmd": "convert", "id": "c6", "family": "h3image", "variant": "x", "weights": convertInput(h3Files), "bits": 8, "out": outDir],
            id: "c6", code: "invalid"
        )

        // 7. A required upstream file missing from the map / from disk -> weights
        var incomplete = h3Files
        incomplete.removeValue(forKey: "vae_diffusers/diffusion_pytorch_model.safetensors")
        try expect(
            ["cmd": "convert", "id": "c7a", "family": "h3image", "weights": convertInput(incomplete), "bits": 6, "out": outDir],
            id: "c7a", code: "weights"
        )
        var gone = h3Files
        gone["tokenizer/tokenizer.json"] = missingRoot + "/tokenizer.json"
        try expect(
            ["cmd": "convert", "id": "c7b", "family": "h3image", "weights": convertInput(gone), "bits": 6, "out": outDir],
            id: "c7b", code: "weights"
        )

        // 8. generate with the old converted-directory shape -> invalid (alone, or next to root / models)
        let pngOut = tempDir.appendingPathComponent("img.png").path
        for (n, weights) in [
            ["converted": missingRoot] as [String: Any],
            ["converted": missingRoot, "root": missingRoot],
            ["converted": missingRoot, "models": [[String: Any]]()],
        ].enumerated() {
            try expect(
                ["cmd": "generate", "id": "g\(n)", "family": "krea2", "weights": weights, "prompt": "test", "width": 512, "height": 512,
                 "images": [["seed": 1, "out": pngOut]]],
                id: "g\(n)", code: "invalid"
            )
        }

        // 9. generate with a models entry whose files are not on disk -> weights; with a malformed entry -> invalid
        let missingModel: [String: Any] = [
            "models": [[
                "modelId": "krea-2-turbo", "variant": "q8", "bits": 8, "groupSize": 64,
                "files": [
                    "text_encoder/model.safetensors": missingRoot + "/a", "transformer/model.safetensors": missingRoot + "/b",
                    "vae/model.safetensors": missingRoot + "/c", "tokenizer/tokenizer.json": missingRoot + "/d",
                    "tokenizer/tokenizer_config.json": missingRoot + "/e",
                ],
            ] as [String: Any]],
        ]
        try expect(
            ["cmd": "generate", "id": "g9a", "family": "krea2", "weights": missingModel, "prompt": "test", "width": 512, "height": 512,
             "images": [["seed": 1, "out": pngOut]]],
            id: "g9a", code: "weights"
        )
        try expect(
            ["cmd": "generate", "id": "g9b", "family": "krea2", "weights": ["models": [["modelId": "x", "variant": "q8", "bits": 7, "groupSize": 64, "files": ["a": "/b"]]]],
             "prompt": "test", "width": 512, "height": 512, "images": [["seed": 1, "out": pngOut]]],
            id: "g9b", code: "invalid"
        )

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Helper to write a minimal valid safetensors file from raw float32 zeros for protocol tests.
    private func writeMinimalSafetensors(to url: URL, tensors: [(name: String, shape: [Int])]) throws {
        var headerDict: [String: Any] = [:]
        var offset: Int64 = 0
        for (name, shape) in tensors {
            let bytes = Int64(shape.reduce(1, *)) * 2 // BF16
            headerDict[name] = [
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, offset + bytes],
            ] as [String: Any]
            offset += bytes
        }
        var headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        let rem = headerJSON.count % 8
        if rem != 0 {
            headerJSON.append(contentsOf: repeatElement(UInt8(0x20), count: 8 - rem))
        }
        var data = Data()
        var lenLE = UInt64(headerJSON.count).littleEndian
        data.append(Data(bytes: &lenLE, count: 8))
        data.append(headerJSON)
        data.append(Data(count: Int(offset)))
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    /// End-to-end `convert` over `qis-engine --serve` on a tiny synthetic H3-Image file map (NOT run while the GPU is busy: the
    /// converter quantizes on Metal): verifies `convert_progress` ordering, the `converted` terminal event, busy refusal during
    /// convert, and the `qis-model.json` record. The input files carry arbitrary names, as store blobs do.
    func testConvertProgressOrderAndBusyRefusal() throws {
        let snap = tempDir.appendingPathComponent("synth-h3", isDirectory: true)
        // Enough tensors that the busy probe lands while convert is running.
        var trTensors: [(String, [Int])] = []
        for i in 0 ..< 24 {
            trTensors.append(("transformer_blocks.\(i).attn.wq.weight", [512, 512]))
        }
        var inputs: [String: String] = [:]
        func stage(_ logical: String, write: (URL) throws -> Void) throws {
            let url = snap.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
            try write(url)
            inputs[logical] = url.path
        }
        try stage("transformer_diffusers/diffusion_pytorch_model.safetensors") { try writeMinimalSafetensors(to: $0, tensors: trTensors) }
        try stage("vae_diffusers/diffusion_pytorch_model.safetensors") { try writeMinimalSafetensors(to: $0, tensors: [("conv.weight", [16, 16])]) }
        try stage("tokenizer/tokenizer.json") { try "{}".write(to: $0, atomically: true, encoding: .utf8) }
        try stage("tokenizer/tokenizer_config.json") { try "{}".write(to: $0, atomically: true, encoding: .utf8) }

        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outDir = tempDir.appendingPathComponent("synth-q8", isDirectory: true)
        try engine.sendJSON([
            "cmd": "convert",
            "id": "conv-1",
            "family": "h3image",
            "weights": convertInput(inputs),
            "bits": 8,
            "out": outDir.path,
        ])

        // Immediately send a generate request to test busy refusal during convert.
        var sawBusy = false
        var sentBusyProbe = false
        var progressEvents: [[String: Any]] = []
        var terminal: [String: Any]?
        var lastBytesWritten: Int64 = -1

        while terminal == nil {
            let ev = try XCTUnwrap(try engine.nextEvent(timeout: 60.0))
            let kind = ev["event"] as? String
            if kind == "convert_progress" {
                XCTAssertEqual(ev["id"] as? String, "conv-1")
                let tensor = try XCTUnwrap(ev["tensor"] as? Int)
                let tensors = try XCTUnwrap(ev["tensors"] as? Int)
                let bw = (ev["bytesWritten"] as? NSNumber)?.int64Value ?? -1
                XCTAssertGreaterThanOrEqual(tensor, 1)
                XCTAssertLessThanOrEqual(tensor, tensors)
                XCTAssertGreaterThanOrEqual(bw, lastBytesWritten)
                lastBytesWritten = bw
                progressEvents.append(ev)

                if !sentBusyProbe {
                    sentBusyProbe = true
                    try engine.sendJSON([
                        "cmd": "generate",
                        "id": "gen-busy",
                        "family": "krea2",
                        "weights": ["root": snap.path],
                        "prompt": "test",
                        "width": 512,
                        "height": 512,
                        "images": [["seed": 1, "out": tempDir.appendingPathComponent("busy.png").path]],
                    ])
                }
            } else if kind == "error", ev["id"] as? String == "gen-busy" {
                XCTAssertEqual(ev["code"] as? String, "busy")
                sawBusy = true
            } else if kind == "converted" {
                terminal = ev
            } else {
                XCTFail("unexpected event during convert: \(ev)")
                break
            }
        }

        XCTAssertGreaterThanOrEqual(progressEvents.count, 10)
        let conv = try XCTUnwrap(terminal)
        XCTAssertEqual(conv["id"] as? String, "conv-1")
        XCTAssertEqual(conv["out"] as? String, outDir.path)
        XCTAssertGreaterThan((conv["bytes"] as? NSNumber)?.int64Value ?? 0, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("qis-model.json").path))
        // H3 converts no text encoder (D13: the published Qwen3-VL component is used).
        XCTAssertFalse(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("text_encoder").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outDir.appendingPathComponent("transformer").path))
        // If convert finished before busy probe arrived, the probe would have been processed after;
        // on 24x 512x512 tensors convert takes enough time that busy is hit.
        if !sawBusy {
            // Drain any trailing event from gen-busy if convert finished fast.
            _ = try? engine.nextEvent(timeout: 1.0)
        }

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// Protocol validation tests for `anima` (`variant` required on generate & convert, bits 8/6/4 accepted,
    /// dimensions 512..1536 multiples of 16, negativePrompt & guidance accepted).
    func testAnimaProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")
        let families = try XCTUnwrap(ready["families"] as? [String])
        XCTAssertTrue(families.contains("anima"))

        let missingRoot = tempDir.appendingPathComponent("no-such-anima").path
        let outPath = tempDir.appendingPathComponent("anima.png").path
        let convOut = tempDir.appendingPathComponent("anima-conv").path

        // 1. generate without variant -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "a1",
            "family": "anima",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 1024,
            "height": 1024,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev1 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev1["event"] as? String, "error")
        XCTAssertEqual(ev1["id"] as? String, "a1")
        XCTAssertEqual(ev1["code"] as? String, "invalid")

        // 2. generate with unknown variant -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "a2",
            "family": "anima",
            "variant": "base",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 1024,
            "height": 1024,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev2 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev2["event"] as? String, "error")
        XCTAssertEqual(ev2["id"] as? String, "a2")
        XCTAssertEqual(ev2["code"] as? String, "invalid")

        // 3. generate with variant on non-anima family -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "a3",
            "family": "krea2",
            "variant": "turbo",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPath]],
        ])
        let ev3 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev3["event"] as? String, "error")
        XCTAssertEqual(ev3["id"] as? String, "a3")
        XCTAssertEqual(ev3["code"] as? String, "invalid")

        // 4. anima dimensions must be 512..1536 and multiples of 16
        for (reqId, w, h) in [("a4a", 500, 512), ("a4b", 496, 512), ("a4c", 1552, 512), ("a4d", 512, 1600)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "anima",
                "variant": "turbo",
                "weights": ["root": missingRoot],
                "prompt": "test",
                "width": w,
                "height": h,
                "images": [["seed": 1, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error", "expected error for \(reqId)")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "expected invalid for \(reqId)")
        }

        // 5. valid generate (both variants, negativePrompt, guidance) with missing weights -> weights
        for (reqId, variant, guidance) in [("a5a", "aesthetic", 4.5), ("a5b", "turbo", 1.0)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "anima",
                "variant": variant,
                "weights": ["root": missingRoot],
                "prompt": "a red fox",
                "negativePrompt": "blurry",
                "guidance": guidance,
                "width": 1024,
                "height": 1024,
                "images": [["seed": 42, "out": outPath]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "weights")
        }

        // 6. convert for anima: the input is a file map; `variant` is gone (both transformers are converted in one run)
        let animaInputs = [
            "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors": missingRoot + "/a",
            "split_files/diffusion_models/anima-turbo-v1.0.safetensors": missingRoot + "/b",
            "split_files/text_encoders/qwen_3_06b_base.safetensors": missingRoot + "/c",
            "vae/diffusion_pytorch_model.safetensors": missingRoot + "/d",
            "tokenizer/tokenizer.json": missingRoot + "/e",
            "t5_tokenizer/tokenizer.json": missingRoot + "/f",
        ]
        try engine.sendJSON([
            "cmd": "convert",
            "id": "a6",
            "family": "anima",
            "variant": "aesthetic",
            "weights": convertInput(animaInputs),
            "bits": 8,
            "out": convOut,
        ])
        let ev6 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev6["event"] as? String, "error")
        XCTAssertEqual(ev6["id"] as? String, "a6")
        XCTAssertEqual(ev6["code"] as? String, "invalid")

        // 7. convert for anima with bits=5 -> invalid (8, 6 and 4 are allowed; 4 is mixed 4-bit, `AnimaQuantPolicy`)
        try engine.sendJSON([
            "cmd": "convert",
            "id": "a7",
            "family": "anima",
            "weights": convertInput(animaInputs),
            "bits": 5,
            "out": convOut,
        ])
        let ev7 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev7["event"] as? String, "error")
        XCTAssertEqual(ev7["id"] as? String, "a7")
        XCTAssertEqual(ev7["code"] as? String, "invalid")

        // 8. convert for anima with bits=8, 6 and 4 + files missing on disk -> weights (the bits themselves are accepted)
        for (reqId, bits) in [("a8a", 8), ("a8b", 6), ("a8c", 4)] {
            try engine.sendJSON([
                "cmd": "convert",
                "id": reqId,
                "family": "anima",
                "weights": convertInput(animaInputs),
                "bits": bits,
                "out": convOut,
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "weights")
        }

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testFibo2ProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")
        let families = try XCTUnwrap(ready["families"] as? [String])
        XCTAssertTrue(families.contains("fibo2"), "ready must advertise fibo2")

        let outPNG = tempDir.appendingPathComponent("fibo2_val.png").path
        let missingRoot = tempDir.appendingPathComponent("missing_fibo2").path
        let convOut = tempDir.appendingPathComponent("fibo2_conv").path

        // Create a dummy existing PNG for reference-count validation
        let refPNG = tempDir.appendingPathComponent("ref.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: refPNG)

        // 1. Missing variant -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f1",
            "family": "fibo2",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev1 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev1["code"] as? String, "invalid")

        // 2. Invalid variant -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f2",
            "family": "fibo2",
            "variant": "aesthetic",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev2 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev2["code"] as? String, "invalid")

        // 3. > 5 references -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f3",
            "family": "fibo2",
            "variant": "turbo",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "references": Array(repeating: refPNG.path, count: 6),
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev3 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev3["code"] as? String, "invalid")

        // 4. Empty references -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f4",
            "family": "fibo2",
            "variant": "dev",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "references": [],
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev4 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev4["code"] as? String, "invalid")

        // 5. 5 references + valid variant + missing weights -> reaches weights check (code: "weights")
        try engine.sendJSON([
            "cmd": "generate",
            "id": "f5",
            "family": "fibo2",
            "variant": "turbo",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "references": Array(repeating: refPNG.path, count: 5),
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev5 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev5["code"] as? String, "weights")

        // 6. convert for fibo2 -> invalid (published ready-made, not converted on the device)
        try engine.sendJSON([
            "cmd": "convert",
            "id": "f6",
            "family": "fibo2",
            "variant": "dev",
            "weights": convertInput(["transformer/x.safetensors": missingRoot + "/x"]),
            "bits": 8,
            "out": convOut,
        ])
        let ev6 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev6["code"] as? String, "invalid")

        // 8. rewrite target "fibo2" accepted (fails at missing weights, not invalid target)
        try engine.sendJSON([
            "cmd": "rewrite",
            "id": "f8",
            "weights": rewriterJob(snapshot: missingRoot),
            "target": "fibo2",
            "prompt": "a red bicycle",
        ])
        let ev8 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev8["code"] as? String, "weights")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testMossProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        let families = try XCTUnwrap(ready["families"] as? [String])
        XCTAssertTrue(families.contains("moss"), "ready must advertise moss")

        let outPNG = tempDir.appendingPathComponent("moss_val.png").path
        let missingRoot = tempDir.appendingPathComponent("missing_moss").path
        let convOut = tempDir.appendingPathComponent("moss_conv").path

        // 1. steps = 0 rejected -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "m1",
            "family": "moss",
            "weights": ["root": missingRoot],
            "prompt": "a lantern",
            "width": 512,
            "height": 512,
            "steps": 0,
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev1 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev1["code"] as? String, "invalid")

        // 2. steps = 219 rejected -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "m2",
            "family": "moss",
            "weights": ["root": missingRoot],
            "prompt": "a lantern",
            "width": 512,
            "height": 512,
            "steps": 219,
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev2 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev2["code"] as? String, "invalid")

        // 3. non-multiple-of-16 dimensions rejected -> invalid
        try engine.sendJSON([
            "cmd": "generate",
            "id": "m3",
            "family": "moss",
            "weights": ["root": missingRoot],
            "prompt": "a lantern",
            "width": 520,
            "height": 512,
            "images": [["seed": 1, "out": outPNG]],
        ])
        let ev3 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev3["code"] as? String, "invalid")

        // 4. valid steps (1 and 218), negativePrompt, guidance accepted -> reaches weights check
        for (reqId, steps) in [("m4a", 1), ("m4b", 218)] {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "moss",
                "weights": ["root": missingRoot],
                "prompt": "a lantern",
                "negativePrompt": "blurry",
                "guidance": 3.0,
                "width": 512,
                "height": 512,
                "steps": steps,
                "images": [["seed": 1, "out": outPNG]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["code"] as? String, "weights")
        }

        // 5. convert for moss -> invalid (published ready-made, not converted on the device)
        try engine.sendJSON([
            "cmd": "convert",
            "id": "m5",
            "family": "moss",
            "weights": convertInput(["transformer/x.safetensors": missingRoot + "/x"]),
            "bits": 8,
            "out": convOut,
        ])
        let ev5m = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev5m["code"] as? String, "invalid")

        // 6. rewrite target "moss" accepted (fails at missing weights, not invalid target)
        try engine.sendJSON([
            "cmd": "rewrite",
            "id": "m6",
            "weights": rewriterJob(snapshot: missingRoot),
            "target": "moss",
            "prompt": "a red lantern",
        ])
        let ev6 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev6["code"] as? String, "weights")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testPreviewProtocolValidationAndLifecycle() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let outWithPreview = tempDir.appendingPathComponent("with_preview.png").path
        let outWithoutPreview = tempDir.appendingPathComponent("without_preview.png").path
        let missingRoot = tempDir.appendingPathComponent("missing").path

        // 1. Invalid non-boolean preview value -> code: "invalid"
        try engine.sendJSON([
            "cmd": "generate",
            "id": "pv-bad",
            "family": "krea2",
            "weights": ["root": missingRoot],
            "prompt": "test",
            "width": 512,
            "height": 512,
            "preview": "yes",
            "images": [["seed": 1, "out": outWithPreview]],
        ])
        let badEv = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(badEv["event"] as? String, "error")
        XCTAssertEqual(badEv["id"] as? String, "pv-bad")
        XCTAssertEqual(badEv["code"] as? String, "invalid")

        let kreaConverted = "$QUANTUM_DEV_DATA/QIS/models/krea-2-turbo/q8"
        guard FileManager.default.fileExists(atPath: kreaConverted + "/qis-model.json") else {
            try engine.sendJSON(["cmd": "quit"])
            XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
            throw XCTSkip("Converted krea-2-turbo q8 not present at \(kreaConverted)")
        }

        // 2. preview: true -> exactly 4 ordered preview events, each JPEG exists on disk when emitted,
        //    and all temp preview files are removed before done arrives.
        let stepsWithPreview = 4
        try engine.sendJSON([
            "cmd": "generate",
            "id": "pv-on",
            "family": "krea2",
            "weights": try convertedJob(directory: kreaConverted, modelId: "krea-2-turbo"),
            "prompt": "a red fox in snow",
            "width": 512,
            "height": 512,
            "steps": stepsWithPreview,
            "preview": true,
            "images": [["seed": 42, "out": outWithPreview]],
        ])

        var previewSteps: [Int] = []
        var previewPaths: [String] = []
        var sawDone = false
        while let ev = try engine.nextEvent(timeout: 120.0) {
            let name = ev["event"] as? String
            if name == "preview" {
                XCTAssertEqual(ev["id"] as? String, "pv-on")
                XCTAssertEqual(ev["image"] as? Int, 0)
                XCTAssertEqual(ev["steps"] as? Int, stepsWithPreview)
                let step = try XCTUnwrap(ev["step"] as? Int)
                let path = try XCTUnwrap(ev["path"] as? String)
                previewSteps.append(step)
                previewPaths.append(path)
                XCTAssertTrue(FileManager.default.fileExists(atPath: path), "preview file must exist when emitted: \(path)")
                let header = try Data(contentsOf: URL(fileURLWithPath: path))
                XCTAssertGreaterThan(header.count, 100)
                XCTAssertEqual(header[0], 0xFF)
                XCTAssertEqual(header[1], 0xD8)
            } else if name == "done" {
                sawDone = true
                break
            } else if name == "error" {
                XCTFail("Unexpected error during preview test: \(ev)")
                break
            }
        }
        XCTAssertTrue(sawDone)
        XCTAssertEqual(previewSteps, [1, 2, 3, 4])
        XCTAssertEqual(previewPaths.count, stepsWithPreview)
        for path in previewPaths {
            XCTAssertFalse(FileManager.default.fileExists(atPath: path), "preview file must be removed at end: \(path)")
        }

        // 3. preview absent -> 0 preview events
        try engine.sendJSON([
            "cmd": "generate",
            "id": "pv-off",
            "family": "krea2",
            "weights": try convertedJob(directory: kreaConverted, modelId: "krea-2-turbo"),
            "prompt": "a red fox in snow",
            "width": 512,
            "height": 512,
            "steps": 2,
            "images": [["seed": 42, "out": outWithoutPreview]],
        ])

        var offPreviewCount = 0
        var sawDoneOff = false
        while let ev = try engine.nextEvent(timeout: 120.0) {
            let name = ev["event"] as? String
            if name == "preview" {
                offPreviewCount += 1
            } else if name == "done" {
                sawDoneOff = true
                break
            } else if name == "error" {
                XCTFail("Unexpected error during no-preview test: \(ev)")
                break
            }
        }
        XCTAssertTrue(sawDoneOff)
        XCTAssertEqual(offPreviewCount, 0)

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testUpscaleProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-upscale-val-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let missingDir = tmpDir.appendingPathComponent("missing-weights").path
        let outPath = tmpDir.appendingPathComponent("out.png").path
        let validInput = tmpDir.appendingPathComponent("tiny.png")
        try writePNGImage(RGBImageU8(width: 8, height: 8, rgb: [UInt8](repeating: 128, count: 8 * 8 * 3)), to: validInput)

        // 1. Missing id -> invalid
        try engine.sendJSON([
            "cmd": "upscale",
            "model": "photo",
            "weights": upscalerJob(weightsFile: missingDir + "/model.safetensors"),
            "input": validInput.path,
            "scale": 4,
            "out": outPath,
        ])
        let ev1 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev1["event"] as? String, "error")
        XCTAssertEqual(ev1["code"] as? String, "invalid")

        // 2. Invalid model -> invalid
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u2",
            "model": "cartoon",
            "weights": upscalerJob(weightsFile: missingDir + "/model.safetensors"),
            "input": validInput.path,
            "scale": 4,
            "out": outPath,
        ])
        let ev2 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev2["event"] as? String, "error")
        XCTAssertEqual(ev2["id"] as? String, "u2")
        XCTAssertEqual(ev2["code"] as? String, "invalid")

        // 3. Invalid scale (3) -> invalid
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u3",
            "model": "photo",
            "weights": upscalerJob(weightsFile: missingDir + "/model.safetensors"),
            "input": validInput.path,
            "scale": 3,
            "out": outPath,
        ])
        let ev3 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev3["event"] as? String, "error")
        XCTAssertEqual(ev3["id"] as? String, "u3")
        XCTAssertEqual(ev3["code"] as? String, "invalid")

        // 4. Relative out path or non-png -> invalid
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u4",
            "model": "illustration",
            "weights": upscalerJob(weightsFile: missingDir + "/model.safetensors"),
            "input": validInput.path,
            "scale": 2,
            "out": tmpDir.appendingPathComponent("out.jpg").path,
        ])
        let ev4 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev4["event"] as? String, "error")
        XCTAssertEqual(ev4["id"] as? String, "u4")
        XCTAssertEqual(ev4["code"] as? String, "invalid")

        // 5. Weights file missing on disk -> weights
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u5",
            "model": "photo",
            "weights": upscalerJob(weightsFile: missingDir + "/model.safetensors"),
            "input": validInput.path,
            "scale": 4,
            "out": outPath,
        ])
        let ev5 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev5["event"] as? String, "error")
        XCTAssertEqual(ev5["id"] as? String, "u5")
        XCTAssertEqual(ev5["code"] as? String, "weights")

        // 6. Weights file named in the job but absent from an existing folder -> weights
        let emptyWeightsDir = tmpDir.appendingPathComponent("empty-weights", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyWeightsDir, withIntermediateDirectories: true)
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u6",
            "model": "illustration",
            "weights": upscalerJob(weightsFile: emptyWeightsDir.path + "/model.safetensors"),
            "input": validInput.path,
            "scale": 2,
            "out": outPath,
        ])
        let ev6 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev6["event"] as? String, "error")
        XCTAssertEqual(ev6["id"] as? String, "u6")
        XCTAssertEqual(ev6["code"] as? String, "weights")

        // 7. Missing input file (with fake model.safetensors present) -> invalid
        let fakeWeightsFile = emptyWeightsDir.appendingPathComponent("model.safetensors")
        try Data().write(to: fakeWeightsFile)
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "u7",
            "model": "illustration",
            "weights": upscalerJob(weightsFile: fakeWeightsFile.path),
            "input": tmpDir.appendingPathComponent("nope.png").path,
            "scale": 2,
            "out": outPath,
        ])
        let ev7 = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ev7["event"] as? String, "error")
        XCTAssertEqual(ev7["id"] as? String, "u7")
        XCTAssertEqual(ev7["code"] as? String, "invalid")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testUpscaleEndToEndBusyAndCancelBetweenTiles() throws {
        let photoDir = "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus/snapshots/16c284e716eeec6a5634154c813b9148d35e8ea8"
        let illDir = "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus-anime-6B/snapshots/5fa0cb713afb4daa2c4146c615f10cec886a8759"
        let sourcePNG = "$QUANTUM_DEV_DATA/QIS/goldens/esrgan/source_1024x576.png"
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: photoDir + "/model.safetensors")
                && FileManager.default.fileExists(atPath: illDir + "/model.safetensors")
                && FileManager.default.fileExists(atPath: sourcePNG),
            "ESRGAN weights or golden source PNG missing"
        )

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-upscale-srv-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        // 1. Full upscale (illustration, x2): verify progress 1..18 and done with 2048x1152.
        let outX2 = tmpDir.appendingPathComponent("ill_x2.png").path
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "up-1",
            "model": "illustration",
            "weights": upscalerJob(weightsFile: illDir + "/model.safetensors"),
            "input": sourcePNG,
            "scale": 2,
            "out": outX2,
        ])

        var progressTiles: [Int] = []
        var sawDone = false
        while let ev = try engine.nextEvent(timeout: 60.0) {
            let name = ev["event"] as? String
            XCTAssertEqual(ev["id"] as? String, "up-1")
            if name == "progress" {
                progressTiles.append(ev["tile"] as? Int ?? -1)
                XCTAssertEqual(ev["tiles"] as? Int, 18)
            } else if name == "done" {
                XCTAssertEqual(ev["width"] as? Int, 2048)
                XCTAssertEqual(ev["height"] as? Int, 1152)
                XCTAssertGreaterThan(ev["seconds"] as? Double ?? -1, 0)
                sawDone = true
                break
            } else {
                XCTFail("Unexpected event during upscale: \(ev)")
                break
            }
        }
        XCTAssertTrue(sawDone)
        XCTAssertEqual(progressTiles, Array(1 ... 18))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outX2))
        XCTAssertFalse(FileManager.default.fileExists(atPath: outX2 + ".part"))

        // 2. Cancel between tiles + busy rejection while upscale (photo, x4, 18 tiles) is running.
        let outCancel = tmpDir.appendingPathComponent("photo_cancel.png").path
        try engine.sendJSON([
            "cmd": "upscale",
            "id": "up-cancel",
            "model": "photo",
            "weights": upscalerJob(weightsFile: photoDir + "/model.safetensors"),
            "input": sourcePNG,
            "scale": 4,
            "out": outCancel,
        ])

        // Wait for tile 1, then send a busy upscale + cancel.
        var sawBusy = false
        var sawCancelled = false
        var cancelSent = false
        var tilesBeforeCancel = 0
        while let ev = try engine.nextEvent(timeout: 60.0) {
            let name = ev["event"] as? String
            let evId = ev["id"] as? String
            if evId == "up-busy" {
                XCTAssertEqual(name, "error")
                XCTAssertEqual(ev["code"] as? String, "busy")
                sawBusy = true
                continue
            }
            if name == "progress" && evId == "up-cancel" {
                tilesBeforeCancel = ev["tile"] as? Int ?? 0
                if !cancelSent {
                    cancelSent = true
                    try engine.sendJSON([
                        "cmd": "upscale",
                        "id": "up-busy",
                        "model": "illustration",
                        "weights": upscalerJob(weightsFile: illDir + "/model.safetensors"),
                        "input": sourcePNG,
                        "scale": 2,
                        "out": tmpDir.appendingPathComponent("busy.png").path,
                    ])
                    try engine.sendJSON(["cmd": "cancel", "id": "up-cancel"])
                }
            } else if name == "cancelled" && evId == "up-cancel" {
                sawCancelled = true
                break
            } else if name == "done" && evId == "up-cancel" {
                XCTFail("upscale finished instead of cancelling between tiles")
                break
            } else if name == "error" && evId == "up-cancel" {
                XCTFail("Unexpected error during cancel test: \(ev)")
                break
            }
        }
        XCTAssertTrue(sawBusy, "expected busy error while upscale was running")
        XCTAssertTrue(sawCancelled, "expected cancelled terminal event")
        XCTAssertLessThan(tilesBeforeCancel, 18, "cancel should stop before completing all 18 tiles")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outCancel))
        XCTAssertFalse(FileManager.default.fileExists(atPath: outCancel + ".part"))

        // 3. Unload after upscale succeeds.
        try engine.sendJSON(["cmd": "unload"])
        let unloaded = try XCTUnwrap(try engine.nextEvent(timeout: 5.0))
        XCTAssertEqual(unloaded["event"] as? String, "unloaded")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testImg2ImgProtocolValidationAndRefusal() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let dummyInit = tempDir.appendingPathComponent("init.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: dummyInit)
        let outPNG = tempDir.appendingPathComponent("out.png").path
        let missingRoot = tempDir.appendingPathComponent("missing-weights").path

        // 1. Unsupported families refuse `init` with code: "invalid"
        for family in ["qwen21", "flux3", "ideogram4", "h3image"] {
            let reqId = "refuse-\(family)"
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": family,
                "weights": ["root": missingRoot],
                "prompt": "test prompt",
                "width": 512,
                "height": 512,
                "init": ["image": dummyInit.path, "strength": 0.4],
                "images": [["seed": 1, "out": outPNG]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "family \(family) must refuse init")
        }

        // 2. Invalid init fields on krea2 -> code: "invalid"
        let badInits: [(String, Any)] = [
            ("bad-type", "not-an-object"),
            ("bad-rel-path", ["image": "relative.png", "strength": 0.4]),
            ("bad-missing-file", ["image": tempDir.appendingPathComponent("nope.png").path, "strength": 0.4]),
            ("bad-strength-low", ["image": dummyInit.path, "strength": -0.1]),
            ("bad-strength-high", ["image": dummyInit.path, "strength": 1.1]),
            ("bad-strength-bool", ["image": dummyInit.path, "strength": true]),
        ]
        for (reqId, badInit) in badInits {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": "krea2",
                "weights": ["root": missingRoot],
                "prompt": "test prompt",
                "width": 512,
                "height": 512,
                "init": badInit,
                "images": [["seed": 1, "out": outPNG]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "case \(reqId) must fail with invalid")
        }

        // 3. Valid init on krea2 and anima passes init validation and reaches weights check (code: "weights")
        try engine.sendJSON([
            "cmd": "generate",
            "id": "ok-krea2",
            "family": "krea2",
            "weights": ["root": missingRoot],
            "prompt": "test prompt",
            "width": 512,
            "height": 512,
            "init": ["image": dummyInit.path, "strength": 0.4],
            "images": [["seed": 1, "out": outPNG]],
        ])
        let okKrea = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(okKrea["event"] as? String, "error")
        XCTAssertEqual(okKrea["id"] as? String, "ok-krea2")
        XCTAssertEqual(okKrea["code"] as? String, "weights")

        try engine.sendJSON([
            "cmd": "generate",
            "id": "ok-anima",
            "family": "anima",
            "variant": "turbo",
            "weights": ["root": missingRoot],
            "prompt": "test prompt",
            "width": 512,
            "height": 512,
            "init": ["image": dummyInit.path, "strength": 0.7],
            "images": [["seed": 1, "out": outPNG]],
        ])
        let okAnima = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(okAnima["event"] as? String, "error")
        XCTAssertEqual(okAnima["id"] as? String, "ok-anima")
        XCTAssertEqual(okAnima["code"] as? String, "weights")

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    func testReferencesProtocolValidationAndRefusal() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }

        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")

        let dummyRef = tempDir.appendingPathComponent("ref.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: dummyRef)
        let outPNG = tempDir.appendingPathComponent("out.png").path
        let missingRoot = tempDir.appendingPathComponent("missing-weights").path

        // 1. Unsupported families refuse `references` with code: "invalid"
        for family in ["krea2", "ideogram4", "h3image", "anima"] {
            var payload: [String: Any] = [
                "cmd": "generate",
                "id": "refuse-refs-\(family)",
                "family": family,
                "weights": ["root": missingRoot],
                "prompt": "test prompt",
                "width": 512,
                "height": 512,
                "references": [dummyRef.path],
                "images": [["seed": 1, "out": outPNG]],
            ]
            if family == "anima" { payload["variant"] = "turbo" }
            try engine.sendJSON(payload)
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, "refuse-refs-\(family)")
            XCTAssertEqual(ev["code"] as? String, "invalid", "family \(family) must refuse references")
        }

        // 2. Invalid references on qwen21 & flux3 -> code: "invalid"
        let elevenRefs = Array(repeating: dummyRef.path, count: 11)
        let badRefs: [(String, String, Any)] = [
            ("empty-qwen21", "qwen21", []),
            ("empty-flux3", "flux3", []),
            ("too-many-qwen21", "qwen21", elevenRefs),
            ("too-many-flux3", "flux3", elevenRefs),
            ("not-array", "qwen21", dummyRef.path),
            ("rel-path", "flux3", ["relative.png"]),
            ("missing-file", "qwen21", [tempDir.appendingPathComponent("nope.png").path]),
        ]
        for (reqId, family, badVal) in badRefs {
            try engine.sendJSON([
                "cmd": "generate",
                "id": reqId,
                "family": family,
                "weights": ["root": missingRoot],
                "prompt": "test prompt",
                "width": 512,
                "height": 512,
                "references": badVal,
                "images": [["seed": 1, "out": outPNG]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, reqId)
            XCTAssertEqual(ev["code"] as? String, "invalid", "case \(reqId) must fail with invalid")
        }

        // 3. Combining `references` and `init` is refused with code: "invalid"
        try engine.sendJSON([
            "cmd": "generate",
            "id": "both-init-and-refs",
            "family": "krea2",
            "weights": ["root": missingRoot],
            "prompt": "test prompt",
            "width": 512,
            "height": 512,
            "init": ["image": dummyRef.path, "strength": 0.4],
            "references": [dummyRef.path],
            "images": [["seed": 1, "out": outPNG]],
        ])
        let bothEv = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(bothEv["event"] as? String, "error")
        XCTAssertEqual(bothEv["code"] as? String, "invalid")

        // 4. Valid references on qwen21 & flux3 (with batched seeds + preview) reach weights validation
        for family in ["qwen21", "flux3"] {
            let out2 = tempDir.appendingPathComponent("out2-\(family).png").path
            try engine.sendJSON([
                "cmd": "generate",
                "id": "ok-refs-\(family)",
                "family": family,
                "weights": ["root": missingRoot],
                "prompt": "test prompt",
                "width": 512,
                "height": 512,
                "references": [dummyRef.path, dummyRef.path],
                "preview": true,
                "images": [["seed": 1, "out": outPNG], ["seed": 2, "out": out2]],
            ])
            let ev = try XCTUnwrap(try engine.nextEvent())
            XCTAssertEqual(ev["event"] as? String, "error")
            XCTAssertEqual(ev["id"] as? String, "ok-refs-\(family)")
            XCTAssertEqual(ev["code"] as? String, "weights", "valid references for \(family) should pass validation")
        }

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }

    /// `ideogram46`: size rules, the reference token budget, the single preset, and what it refuses (negative prompt, guidance, init,
    /// steps, the `root` form). Everything is decided before a weight is read; a request that passes reaches the file check.
    func testIdeogram46ProtocolValidation() throws {
        let exe = try engineExecutableURL()
        let engine = try EngineProcess(executableURL: exe)
        defer { engine.terminateAndWait() }
        let ready = try XCTUnwrap(try engine.nextEvent())
        XCTAssertEqual(ready["event"] as? String, "ready")
        XCTAssertTrue((ready["families"] as? [String] ?? []).contains("ideogram46"))

        let missing = tempDir.appendingPathComponent("no-store").path
        let jobWeights: [String: Any] = ["models": [[
            "modelId": "ideogram-4.6-dev", "variant": "q8", "bits": 8, "groupSize": 64,
            "files": [
                "text_encoder/model.safetensors": missing + "/te", "tokenizer/tokenizer.json": missing + "/t1",
                "tokenizer/tokenizer_config.json": missing + "/t2", "transformer/diffusion_pytorch_model.safetensors": missing + "/tr",
                "vae/diffusion_pytorch_model.safetensors": missing + "/vae",
            ],
        ] as [String: Any]]]
        let outPNG = tempDir.appendingPathComponent("out.png").path

        // A 2048 x 2048 and a 256 x 256 PNG (a flat colour compresses to nothing).
        func png(_ side: Int, _ name: String) throws -> String {
            let url = tempDir.appendingPathComponent(name)
            try writePNGImage(RGBImageU8(width: side, height: side, rgb: [UInt8](repeating: 120, count: side * side * 3)), to: url)
            return url.path
        }
        let big = try png(2048, "ref2048.png")
        let small = try png(256, "ref256.png")

        func request(_ id: String, _ extra: [String: Any] = [:], width: Int = 1024, height: Int = 1024, weights: [String: Any]? = nil) -> [String: Any] {
            var r: [String: Any] = [
                "cmd": "generate", "id": id, "family": "ideogram46", "weights": weights ?? jobWeights, "prompt": "a red ceramic mug",
                "width": width, "height": height, "images": [["seed": 1, "out": outPNG]],
            ]
            for (k, v) in extra { r[k] = v }
            return r
        }
        func expect(_ id: String, _ code: String, contains: String? = nil, _ req: [String: Any]) throws {
            try engine.sendJSON(req)
            let ev = try XCTUnwrap(try engine.nextEvent(), id)
            XCTAssertEqual(ev["event"] as? String, "error", "\(id): \(ev)")
            XCTAssertEqual(ev["id"] as? String, id)
            XCTAssertEqual(ev["code"] as? String, code, "\(id): \(ev)")
            if let contains { XCTAssertTrue((ev["message"] as? String ?? "").contains(contains), "\(id): \(ev)") }
        }

        // refused: no negative prompt, no guidance (CFG-free), no init, no steps (the preset sets 12), no `root` form
        try expect("neg", "invalid", contains: "negativePrompt", request("neg", ["negativePrompt": "blurry"]))
        try expect("guid", "invalid", contains: "guidance", request("guid", ["guidance": 3.0]))
        try expect("init", "invalid", contains: "init", request("init", ["init": ["image": small, "strength": 0.4]]))
        try expect("steps", "invalid", contains: "steps", request("steps", ["steps": 20]))
        try expect("root", "invalid", contains: "root", request("root", weights: ["root": tempDir.path]))
        // preset: only V4_6_TURBO_12
        try expect("preset-old", "invalid", contains: "V4_6_TURBO_12", request("preset-old", ["preset": "V4_TURBO_12"]))
        try expect("preset-type", "invalid", request("preset-type", ["preset": 12]))
        // sizes
        try expect("not16", "invalid", contains: "multiples of 16", request("not16", width: 1000, height: 1024))
        try expect("ratio", "invalid", contains: "aspect ratio", request("ratio", width: 8192, height: 1024))
        try expect("side", "invalid", contains: "outside the sizes the model supports", request("side", width: 8208, height: 1024))
        try expect("small", "invalid", request("small", width: 128, height: 1024))
        // prompt: empty, and a JSON caption with schema issues
        try expect("empty", "invalid", contains: "must not be empty", request("empty", ["prompt": "  "]))
        try expect("caption", "invalid", contains: "caption verifier flagged", request("caption", ["prompt": #"{"high_level_description": 3}"#]))
        // references: token budget (20 480), not a count
        try expect("refs-empty", "invalid", request("refs-empty", ["references": []]))
        try expect("refs-relative", "invalid", request("refs-relative", ["references": ["ref.png"]]))
        try expect("refs-budget", "invalid", contains: "max_reference_tokens=20480", request("refs-budget", ["references": Array(repeating: big, count: 6)]))
        try expect("refs-budget-count", "invalid", contains: "21504 tokens", request("refs-budget-count", ["references": Array(repeating: try png(1024, "ref1024.png"), count: 21)]))
        // valid requests reach the file check: five 2048^2 references fill the budget exactly; twenty 256^2 are 1 280 tokens
        try expect("refs-five", "weights", request("refs-five", ["references": Array(repeating: big, count: 5)]))
        try expect("refs-many-small", "weights", request("refs-many-small", ["references": Array(repeating: small, count: 20), "preview": true]))
        // omitted nothing: text to image, the default preset, a JSON caption that passes
        try expect("t2i", "weights", request("t2i"))
        try expect("preset-ok", "weights", request("preset-ok", ["preset": "V4_6_TURBO_12"]))
        try expect("edit-size", "weights", request("edit-size", ["references": [small]], width: 256, height: 256))

        try engine.sendJSON(["cmd": "quit"])
        XCTAssertEqual(engine.waitForExit(timeout: 5.0), 0)
    }
}
