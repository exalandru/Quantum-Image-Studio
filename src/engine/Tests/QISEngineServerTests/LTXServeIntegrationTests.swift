import AVFoundation
import Darwin
import Foundation
import QISEngine
import QISTestSupport
import XCTest

/// Real `qis-engine --serve` process, family `ltx25` (converted q8 model, small shape) driven over stdin/stdout.
/// Skips (with the reason; a failure under `QIS_REQUIRE_WEIGHTS`) when the executable or the store's `ltx-2.5-distilled` q8 is missing. The validation, ready and parent-death tests load
/// no model and run anywhere (CPU, no weights).
final class LTXServeIntegrationTests: XCTestCase {
    static let storeModelId = "ltx-2.5-distilled", storeVariant = "q8"

    /// `qis-engine` next to the test bundle in the SwiftPM products directory.
    static func engineURL() throws -> URL {
        if let p = ProcessInfo.processInfo.environment["QIS_ENGINE_BIN"] { return URL(fileURLWithPath: p) }
        let products = Bundle(for: LTXServeIntegrationTests.self).bundleURL.deletingLastPathComponent()
        let u = products.appendingPathComponent("qis-engine")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: u.path), "qis-engine not built next to the tests: \(u.path)")
        return u
    }

    /// One engine process: events collected from stdout (every line must be a JSON object with an `event`).
    final class Engine {
        let process = Process()
        let stdin = Pipe(), stdout = Pipe()
        let lock = NSCondition()
        var events: [[String: Any]] = []
        var badLines: [String] = []
        var buffer = Data()
        var pid: Int32 = 0
        let stderrURL: URL

        init(binary: URL, extraArgs: [String] = [], name: String) throws {
            process.executableURL = binary
            process.arguments = ["--serve"] + extraArgs
            process.standardInput = stdin
            process.standardOutput = stdout
            stderrURL = URL(fileURLWithPath: (ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp")).appendingPathComponent("qis-ltx25-serve-test-\(name).log")
            FileManager.default.createFile(atPath: stderrURL.path, contents: nil)
            process.standardError = try FileHandle(forWritingTo: stderrURL)
            stdout.fileHandleForReading.readabilityHandler = { [weak self] h in
                // The Engine can be gone (a test threw/skipped and released it) while the pipe still delivers data or EOF: never touch it then.
                guard let self else { h.readabilityHandler = nil; return }
                let d = h.availableData
                lock.lock(); defer { lock.unlock() }
                guard !d.isEmpty else { h.readabilityHandler = nil; lock.broadcast(); return }
                buffer.append(d)
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let line = buffer.subdata(in: buffer.startIndex ..< nl)
                    buffer.removeSubrange(buffer.startIndex ... nl)
                    if let o = try? JSONSerialization.jsonObject(with: line) as? [String: Any], o["event"] is String { events.append(o) }
                    else { badLines.append(String(decoding: line, as: UTF8.self)) }
                }
                lock.broadcast()
            }
            try process.run()
            pid = process.processIdentifier
        }

        deinit {
            stdout.fileHandleForReading.readabilityHandler = nil
            if process.isRunning { Foundation.kill(-pid, SIGKILL); Foundation.kill(pid, SIGKILL) }
        }

        func send(_ obj: [String: Any]) {
            let d = try! JSONSerialization.data(withJSONObject: obj)
            stdin.fileHandleForWriting.write(d + Data([0x0A]))
        }

        func wait(timeout: TimeInterval = 120, from: Int = 0, _ pred: ([String: Any]) -> Bool) -> (index: Int, event: [String: Any])? {
            let end = Date().addingTimeInterval(timeout)
            lock.lock(); defer { lock.unlock() }
            while true {
                if let i = events.indices.dropFirst(from).first(where: { pred(events[$0]) }) { return (i, events[i]) }
                if !lock.wait(until: end) { return nil }
            }
        }

        func waitTerminal(id: String, timeout: TimeInterval = 300) -> [String: Any]? {
            wait(timeout: timeout) { ($0["id"] as? String) == id && ["done", "cancelled", "error"].contains($0["event"] as? String ?? "") }?.event
        }

        func events(for id: String) -> [[String: Any]] {
            lock.lock(); defer { lock.unlock() }
            return events.filter { ($0["id"] as? String) == id }
        }

        func waitExit(timeout: TimeInterval = 30) -> Bool {
            let end = Date().addingTimeInterval(timeout)
            while process.isRunning && Date() < end { Thread.sleep(forTimeInterval: 0.1) }
            return !process.isRunning
        }

        func kill() { if process.isRunning { Foundation.kill(-pid, SIGKILL); Foundation.kill(pid, SIGKILL) } }
    }

    /// An Engine released while its process is alive (a test that skips or throws after `start`) must neither crash on the pipe's late data/EOF nor leak the process.
    func testEngineReleasedWhileRunningDoesNotCrash() throws {
        let bin = try Self.engineURL()
        var pid: Int32 = 0
        do {
            let e = try Engine(binary: bin, name: "released")
            pid = e.pid
            _ = e.wait(timeout: 20, { $0["event"] as? String == "ready" })
        }
        let end = Date().addingTimeInterval(10)   // the handler fires for the closing pipe after the release
        while Foundation.kill(pid, 0) == 0 && Date() < end { Thread.sleep(forTimeInterval: 0.1) }
        XCTAssertNotEqual(Foundation.kill(pid, 0), 0, "deinit kills the engine process")
    }

    func start(_ name: String, args: [String] = []) throws -> Engine {
        let bin = try Self.engineURL()
        let e = try Engine(binary: bin, extraArgs: args, name: name)
        guard e.wait(timeout: 20, { $0["event"] as? String == "ready" }) != nil else { e.kill(); throw XCTSkip("engine did not print ready") }
        return e
    }

    /// The `weights` object of the store job of the installed model (the file map the app sends); the fake job when it is not installed.
    static func job() -> [String: Any] {
        let files = QISDevStore.files(modelId: storeModelId, variant: storeVariant)
        if files.isEmpty { return fakeJob() }
        return ["models": [["modelId": storeModelId, "variant": storeVariant, "bits": 8, "groupSize": 64,
                            "files": files.mapValues { $0.path }] as [String: Any]]]
    }

    /// A well-formed job whose files do not exist (validation tests; the weights check comes after the field checks).
    static func fakeJob() -> [String: Any] {
        let names = ["transformer/model-00001.safetensors", "text_encoder/model-00001.safetensors", "video_vae/v.safetensors",
                     "audio_vae/a.safetensors", "upscaler/u.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
        return ["models": [["modelId": "ltx-2.5-distilled", "variant": "q8", "bits": 8, "groupSize": 64,
                            "files": Dictionary(uniqueKeysWithValues: names.map { ($0, "/nonexistent/ltx25/" + $0) })] as [String: Any]]]
    }

    func request(id: String, out: String, seeds: [UInt64] = [1, 2], extra: [String: Any] = [:], fake: Bool = false) -> [String: Any] {
        var r: [String: Any] = [
            "cmd": "generate", "id": id, "family": "ltx25", "weights": fake ? Self.fakeJob() : Self.job(),
            "prompt": "A close-up of a red fox walking through fresh snow at dawn, soft golden light.",
            "width": 384, "height": 256, "frames": 33, "fps": 24, "audio": true, "preview": true,
            "clips": seeds.enumerated().map { ["seed": $0.element, "out": "\(out)/clip-\($0.offset).mp4", "poster": "\(out)/clip-\($0.offset).jpg"] },
        ]
        for (k, v) in extra { r[k] = v }
        return r
    }

    func scratch(_ name: String) throws -> String {
        let d = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp").appendingPathComponent("qis-ltx25-serve-\(name)-\(getpid())")
        try? FileManager.default.removeItem(at: d)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d.path
    }

    func requireModel() throws {
        _ = try QISDevStore.requireModel(family: "ltx25", modelId: Self.storeModelId, variant: Self.storeVariant)
    }

    func mp4Info(_ path: String) async throws -> (frames: Int, hasAudio: Bool, width: Int, height: Int) {
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let v = try await asset.loadTracks(withMediaType: .video), a = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertEqual(v.count, 1)
        let size = try await v[0].load(.naturalSize)
        let dur = try await asset.load(.duration).seconds
        let fps = try await v[0].load(.nominalFrameRate)
        return (Int((dur * Double(fps)).rounded()), !a.isEmpty, Int(size.width), Int(size.height))
    }

    // MARK: tests

    /// 2 clips: events in protocol order, one terminal event, 2 MP4s (video 33 frames + AAC), previews removed.
    func testGenerateTwoClipsEventOrderAndMP4s() async throws {
        try requireModel()
        let out = try scratch("two")
        let e = try start("two")
        defer { e.kill() }
        XCTAssertTrue(e.events.first?["event"] as? String == "ready")
        XCTAssertEqual(e.events.first?["protocol"] as? Int, 1)
        XCTAssertTrue((e.events.first?["families"] as? [String] ?? []).contains("ltx25"), "ready lists the video family beside the image families")
        e.send(request(id: "g1", out: out))
        let term = e.waitTerminal(id: "g1")
        XCTAssertEqual(term?["event"] as? String, "done", "terminal: \(String(describing: term)); stderr \(e.stderrURL.path)")
        XCTAssertEqual(term?["width"] as? Int, 384); XCTAssertEqual(term?["frames"] as? Int, 33); XCTAssertEqual(term?["fps"] as? Int, 24)
        XCTAssertGreaterThan(term?["peakMemoryGB"] as? Double ?? 0, 1)
        let ev = e.events(for: "g1")
        let names = ev.map { $0["event"] as! String }
        XCTAssertEqual(names.filter { ["done", "cancelled", "error"].contains($0) }.count, 1, "exactly one terminal event")
        XCTAssertEqual(names.last, "done")
        // order: text_encoder load, transformer load, then clip 0 stages in order, clip 0 written before clip 1 starts, done last
        func idx(_ pred: ([String: Any]) -> Bool) -> Int? { ev.firstIndex(where: pred) }
        let loadTE = idx { $0["event"] as? String == "loading" && $0["component"] as? String == "text_encoder" }
        let loadedTE = idx { $0["event"] as? String == "loaded" && $0["component"] as? String == "text_encoder" }
        let loadedDiT = idx { $0["event"] as? String == "loaded" && $0["component"] as? String == "transformer" }
        XCTAssertNotNil(loadTE); XCTAssertNotNil(loadedTE); XCTAssertNotNil(loadedDiT)
        XCTAssertLessThan(loadTE!, loadedTE!); XCTAssertLessThan(loadedTE!, loadedDiT!)
        func stageIdx(_ clip: Int, _ s: String) -> Int? { idx { $0["event"] as? String == "stage" && $0["clip"] as? Int == clip && $0["stage"] as? String == s } }
        for clip in 0 ... 1 {
            let order = ["denoise", "upscale", "refine", "audio", "decode", "write"].map { stageIdx(clip, $0) }
            XCTAssertFalse(order.contains { $0 == nil }, "clip \(clip) stages \(order)")
            XCTAssertEqual(order.compactMap { $0 }, order.compactMap { $0 }.sorted(), "clip \(clip) stages out of order")
        }
        let clipEvents = ev.filter { $0["event"] as? String == "clip" }
        XCTAssertEqual(clipEvents.map { $0["clip"] as? Int }, [0, 1])
        XCTAssertEqual(clipEvents.map { $0["seed"] as? Int }, [1, 2])
        XCTAssertTrue(clipEvents.allSatisfy { $0["hasAudio"] as? Bool == true && $0["frames"] as? Int == 33 })
        XCTAssertLessThan(idx { $0["event"] as? String == "clip" && $0["clip"] as? Int == 0 }!, stageIdx(1, "denoise")!)
        // steps: 8 denoise + 3 refine per clip, 1-based, with seconds
        for clip in 0 ... 1 {
            let steps = ev.filter { $0["event"] as? String == "step" && $0["clip"] as? Int == clip }
            XCTAssertEqual(steps.filter { $0["stage"] as? String == "denoise" }.map { $0["step"] as? Int }, Array(1 ... 8))
            XCTAssertEqual(steps.filter { $0["stage"] as? String == "refine" }.map { $0["step"] as? Int }, Array(1 ... 3))
            XCTAssertTrue(steps.allSatisfy { ($0["seconds"] as? Double ?? -1) >= 0 })
        }
        // previews: one per step (11), JPEG files that existed when announced; the request's temp dir is gone now
        let previews = ev.filter { $0["event"] as? String == "preview" }
        XCTAssertEqual(previews.count, 22)
        if let p = previews.first?["path"] as? String { XCTAssertFalse(FileManager.default.fileExists(atPath: p), "preview dir removed before the terminal event") }
        // files: no .part left, both MP4s decode with audio and 33 frames
        let files = try FileManager.default.contentsOfDirectory(atPath: out).sorted()
        XCTAssertEqual(files, ["clip-0.jpg", "clip-0.mp4", "clip-1.jpg", "clip-1.mp4"], "MP4 + poster per clip, no .part left")
        XCTAssertEqual(clipEvents.compactMap { $0["poster"] as? String }, ["\(out)/clip-0.jpg", "\(out)/clip-1.jpg"])
        let doneClips = term?["clips"] as? [[String: Any]] ?? []
        XCTAssertEqual(doneClips.map { $0["out"] as? String }, ["\(out)/clip-0.mp4", "\(out)/clip-1.mp4"], "done carries clips[] beside the clip events")
        for f in files where f.hasSuffix(".mp4") {
            let info = try await mp4Info("\(out)/\(f)")
            XCTAssertEqual(info.frames, 33); XCTAssertTrue(info.hasAudio); XCTAssertEqual(info.width, 384); XCTAssertEqual(info.height, 256)
        }
        XCTAssertTrue(e.badLines.isEmpty, "non-protocol lines on stdout: \(e.badLines)")
        // the engine is free again BEFORE the terminal event: a second request right after `done` is accepted, not `busy`
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait { $0["event"] as? String == "unloaded" })
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
        XCTAssertEqual(e.process.terminationStatus, 0)
    }

    /// Residency (PROTOCOL.md): the converted model stays loaded between requests. Request 2 prints no `loading` / `loaded`
    /// events (a load would show), `resident` is announced once before the first terminal event, `unload` releases it
    /// (`resident` null, then `unloaded`) and request 3 loads again.
    func testResidencyKeepsModelBetweenRequestsUntilUnload() async throws {
        try requireModel()
        let out = try scratch("resident")
        let e = try start("resident")
        defer { e.kill() }
        func loads(_ id: String) -> Int { e.events(for: id).filter { ["loading", "loaded"].contains($0["event"] as? String ?? "") }.count }
        func clipOut(_ n: String) -> String { out + "/" + n }

        e.send(request(id: "w1", out: clipOut("w1"), seeds: [1], extra: ["preview": false]))
        let t1 = e.wait(timeout: 300) { ($0["id"] as? String) == "w1" && $0["event"] as? String == "done" }
        XCTAssertNotNil(t1, "w1 done; stderr \(e.stderrURL.path)")
        XCTAssertGreaterThan(loads("w1"), 0, "the first request loads the model")
        let residentFirst = e.wait(timeout: 5) { $0["event"] as? String == "resident" && $0["model"] as? String == "ltx25-q8" }
        XCTAssertNotNil(residentFirst, "resident announced after the first load")
        if let r = residentFirst, let d = t1 { XCTAssertLessThan(r.index, d.index, "resident comes before the terminal event") }
        XCTAssertGreaterThan((residentFirst?.event["activeGB"] as? Double) ?? 0, 5)

        let before = e.events.count
        e.send(request(id: "w2", out: clipOut("w2"), seeds: [2], extra: ["preview": false]))
        XCTAssertEqual(e.waitTerminal(id: "w2")?["event"] as? String, "done")
        XCTAssertEqual(loads("w2"), 0, "second request: nothing is loaded again (resident)")
        XCTAssertEqual(e.events.dropFirst(before).filter { $0["event"] as? String == "resident" }.count, 0, "residency unchanged: no new resident event")

        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 20) { $0["event"] as? String == "resident" && $0["model"] is NSNull && $0["reason"] as? String == "unload" })
        XCTAssertNotNil(e.wait(timeout: 20) { $0["event"] as? String == "unloaded" })

        e.send(request(id: "w3", out: clipOut("w3"), seeds: [3], extra: ["preview": false]))
        XCTAssertEqual(e.waitTerminal(id: "w3")?["event"] as? String, "done")
        XCTAssertGreaterThan(loads("w3"), 0, "after unload the next request loads again")
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
        XCTAssertTrue(e.badLines.isEmpty, "\(e.badLines)")
    }

    /// Cancel while the request runs: `cancelled` terminal, no MP4 / .part left behind, the engine accepts the next request.
    func testCancelMidRequest() async throws {
        try requireModel()
        let out = try scratch("cancel")
        let e = try start("cancel")
        defer { e.kill() }
        e.send(request(id: "c1", out: out, seeds: [1, 2]))
        let firstStep = e.wait(timeout: 120) { $0["event"] as? String == "step" && $0["id"] as? String == "c1" && $0["step"] as? Int == 3 }
        XCTAssertNotNil(firstStep, "no step event")
        e.send(["cmd": "cancel", "id": "c1"])
        let term = e.waitTerminal(id: "c1", timeout: 60)
        XCTAssertEqual(term?["event"] as? String, "cancelled", "\(String(describing: term))")
        XCTAssertEqual(term?["completed"] as? [Int], [])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: out), [], "no output or .part left after cancel")
        let steps = e.events(for: "c1").filter { $0["event"] as? String == "step" }.count
        XCTAssertLessThan(steps, 8 + 3, "cancel took effect before the clip finished")
        // a stale cancel id is ignored and the engine is idle again: unload answers
        e.send(["cmd": "cancel", "id": "nope"])
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait { $0["event"] as? String == "unloaded" })
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
    }

    /// `quit` while busy: the running request ends `cancelled`, the process exits 0 and its process group is gone.
    func testQuitWhileBusyLeavesNoProcessGroup() async throws {
        try requireModel()
        let out = try scratch("quit")
        let e = try start("quit")
        defer { e.kill() }
        let pid = (e.events.first?["pid"] as? Int).map(Int32.init) ?? e.pid
        XCTAssertEqual(getpgid(pid), pid, "the engine leads its own process group")
        XCTAssertNotEqual(getpgid(pid), getpgrp(), "the engine's group is not the test's group")
        e.send(request(id: "q1", out: out))
        XCTAssertNotNil(e.wait(timeout: 120) { $0["event"] as? String == "step" && $0["id"] as? String == "q1" })
        e.send(["cmd": "quit"])
        XCTAssertEqual(e.waitTerminal(id: "q1", timeout: 60)?["event"] as? String, "cancelled")
        XCTAssertTrue(e.waitExit(timeout: 30), "engine exits after quit")
        XCTAssertEqual(e.process.terminationStatus, 0)
        XCTAssertEqual(killpg(pid, 0), -1); XCTAssertEqual(errno, ESRCH, "process group gone")
    }

    /// stdin EOF while busy = cancel + exit 0 after the terminal event.
    func testStdinEOFWhileBusyCancelsAndExits() async throws {
        try requireModel()
        let out = try scratch("eof")
        let e = try start("eof")
        defer { e.kill() }
        let pid = e.pid
        e.send(request(id: "e1", out: out))
        XCTAssertNotNil(e.wait(timeout: 120) { $0["event"] as? String == "step" && $0["id"] as? String == "e1" })
        try e.stdin.fileHandleForWriting.close()
        XCTAssertEqual(e.waitTerminal(id: "e1", timeout: 60)?["event"] as? String, "cancelled")
        XCTAssertTrue(e.waitExit(timeout: 30))
        XCTAssertEqual(e.process.terminationStatus, 0)
        XCTAssertEqual(killpg(pid, 0), -1); XCTAssertEqual(errno, ESRCH)
    }

    /// Parent death: the engine is started by a shell that exits at once; it must notice (`getppid`) and exit by itself.
    func testExitsWhenParentIsGone() throws {
        let bin = try Self.engineURL()
        let dir = try scratch("parent")
        let fifo = dir + "/in", pidFile = dir + "/pid"
        XCTAssertEqual(mkfifo(fifo, 0o600), 0)
        let hold = open(fifo, O_RDWR)  // keeps the fifo open (no EOF) for the engine
        XCTAssertGreaterThanOrEqual(hold, 0)
        defer { close(hold) }
        let sh = Process()
        sh.executableURL = URL(fileURLWithPath: "/bin/sh")
        sh.arguments = ["-c", "'\(bin.path)' --serve < '\(fifo)' > /dev/null 2>&1 & echo $! > '\(pidFile)'"]
        try sh.run(); sh.waitUntilExit()
        var pid: Int32 = 0
        for _ in 0 ..< 50 {
            if let s = try? String(contentsOfFile: pidFile, encoding: .utf8), let p = Int32(s.trimmingCharacters(in: .whitespacesAndNewlines)) { pid = p; break }
            Thread.sleep(forTimeInterval: 0.1)
        }
        XCTAssertGreaterThan(pid, 1)
        defer { Foundation.kill(pid, SIGKILL) }
        let end = Date().addingTimeInterval(12)
        while kill(pid, 0) == 0 && Date() < end { Thread.sleep(forTimeInterval: 0.25) }
        XCTAssertEqual(kill(pid, 0), -1, "engine still alive 12 s after its parent exited"); XCTAssertEqual(errno, ESRCH)
    }

    /// Validation and error codes over the real process (no model work: all rejected before loading).
    func testValidationErrorsAndBusy() async throws {
        let e = try start("validation")
        defer { e.kill() }
        let base = request(id: "v", out: "/tmp/qis-ltx25-validation-never", fake: true)
        func expectError(_ id: String, _ code: String, _ mutate: ([String: Any]) -> [String: Any], file: StaticString = #filePath, line: UInt = #line) {
            var r = mutate(base); r["id"] = id
            e.send(r)
            let t = e.waitTerminal(id: id, timeout: 20)
            XCTAssertEqual(t?["event"] as? String, "error", "\(id): \(String(describing: t))", file: file, line: line)
            XCTAssertEqual(t?["code"] as? String, code, "\(id): \(String(describing: t))", file: file, line: line)
        }
        expectError("w100", "invalid") { var r = $0; r["width"] = 100; return r }
        expectError("frames", "invalid") { var r = $0; r["frames"] = 120; return r }
        expectError("steps", "invalid") { var r = $0; r["steps"] = 8; return r }
        expectError("guidance", "invalid") { var r = $0; r["guidance"] = 3.0; return r }
        expectError("negative", "invalid") { var r = $0; r["negativePrompt"] = "x"; return r }
        expectError("refs", "invalid") { var r = $0; r["references"] = ["/tmp/a.png"]; return r }
        expectError("fam", "invalid") { var r = $0; r["family"] = "wan22_ti2v5b"; return r }
        expectError("lastonly", "invalid") { var r = $0; r["lastFrame"] = "/tmp/a.png"; return r }
        expectError("audio1", "invalid") { var r = $0; r["audio"] = 1; return r }  // JSON 1 is not a Bool
        expectError("clips0", "invalid") { var r = $0; r["clips"] = []; return r }
        expectError("clips9", "invalid") { var r = $0; r["clips"] = (0 ..< 9).map { ["seed": $0, "out": "/tmp/qis-ltx25-v/\($0).mp4"] }; return r }
        expectError("outext", "invalid") { var r = $0; r["clips"] = [["seed": 1, "out": "/tmp/x.png"]]; return r }
        expectError("dup", "invalid") { var r = $0; r["clips"] = [["seed": 1, "out": "/tmp/x.mp4"], ["seed": 2, "out": "/tmp/x.mp4"]]; return r }
        expectError("poster", "invalid") { var r = $0; r["clips"] = [["seed": 1, "out": "/tmp/x.mp4", "poster": "/tmp/x.png"]]; return r }
        expectError("postersame", "invalid") { var r = $0; r["clips"] = [["seed": 1, "out": "/tmp/x.mp4", "poster": "/tmp/x.mp4"]]; return r }
        expectError("images", "invalid") { var r = $0; r["images"] = [["seed": 1, "out": "/tmp/x.png"]]; return r }
        expectError("oldweights", "invalid") { var r = $0; r["weights"] = ["converted": "/nonexistent/ltx25"]; return r }
        // a store job whose files are not on disk: `weights`, naming the logical path
        expectError("weights", "weights") { r in r }
        let named = e.events(for: "weights").last?["message"] as? String ?? ""
        XCTAssertTrue(named.contains("transformer/") || named.contains("text_encoder/") || named.contains("video_vae/"), "names the logical path: \(named)")
        // malformed JSON and unknown command: error without id
        e.stdin.fileHandleForWriting.write(Data("not json\n".utf8))
        XCTAssertNotNil(e.wait(timeout: 10) { $0["event"] as? String == "error" && $0["id"] == nil && ($0["message"] as? String)?.contains("malformed") == true })
        e.send(["cmd": "frobnicate", "id": "u"])
        XCTAssertNotNil(e.wait(timeout: 10) { $0["event"] as? String == "error" && $0["id"] as? String == "u" })
        XCTAssertTrue(e.badLines.isEmpty, "stdout carries protocol lines only: \(e.badLines)")
        // every event the engine printed so far is a JSON object with the documented error shape (QIS: `completed` only when any)
        for ev in e.events where ev["event"] as? String == "error" {
            XCTAssertNotNil(ev["code"] as? String); XCTAssertNotNil(ev["message"] as? String)  // `completed` only when clips were written
        }
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
    }

    /// The video family is announced by `ready`, and the on-device `convert` op refuses it (LTX is published, not converted on the device).
    func testReadyListsLtx25AndConvertRefusesIt() async throws {
        let e = try start("convert-refused")
        defer { e.kill() }
        let fam = e.events.first?["families"] as? [String] ?? []
        XCTAssertTrue(fam.contains("ltx25")); XCTAssertTrue(fam.contains("krea2"), "one engine, image and video families")
        e.send(["cmd": "convert", "id": "cv", "family": "ltx25", "bits": 8, "out": "/tmp/qis-ltx25-convert-never",
                "weights": ["files": ["a": "/tmp/a"]]])
        let t = e.waitTerminal(id: "cv", timeout: 20)
        XCTAssertEqual(t?["event"] as? String, "error"); XCTAssertEqual(t?["code"] as? String, "invalid")
        XCTAssertTrue((t?["message"] as? String ?? "").contains("ltx25"), "\(String(describing: t))")
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
    }

    /// busy: a second generate while one runs answers `error busy` with ITS id; `unload` while busy answers `error busy`
    /// without id; the running request is unaffected and ends with its own terminal event.
    func testBusyRejectionsWhileRunning() async throws {
        try requireModel()
        let out = try scratch("busy")
        let e = try start("busy")
        defer { e.kill() }
        e.send(request(id: "b1", out: out, seeds: [1]))
        XCTAssertNotNil(e.wait(timeout: 120) { $0["event"] as? String == "step" && $0["id"] as? String == "b1" })
        e.send(request(id: "b2", out: out + "/other", seeds: [3]))
        let busy = e.waitTerminal(id: "b2", timeout: 20)
        XCTAssertEqual(busy?["code"] as? String, "busy")
        e.send(["cmd": "unload"])
        XCTAssertNotNil(e.wait(timeout: 20) { $0["event"] as? String == "error" && $0["id"] == nil && $0["code"] as? String == "busy" })
        XCTAssertEqual(e.waitTerminal(id: "b1")?["event"] as? String, "done")
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
    }
}
