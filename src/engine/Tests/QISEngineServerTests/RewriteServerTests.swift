import Foundation
import QISEngine
import QISTestSupport
import XCTest

private final class RewriteTestProcess {
    let process: Process
    let stdinPipe: Pipe
    let stdoutPipe: Pipe
    let stderrPipe: Pipe

    private let lineLock = NSCondition()
    private var lines: [String] = []
    private var stdoutClosed = false
    private var stderrData = Data()
    private let stderrLock = NSLock()

    init(executableURL: URL) throws {
        self.process = Process()
        self.stdinPipe = Pipe()
        self.stdoutPipe = Pipe()
        self.stderrPipe = Pipe()

        process.executableURL = executableURL
        process.arguments = ["--serve"]
        var env = ProcessInfo.processInfo.environment
        env["MLX_CONV_WINOGRAD"] = "0"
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

    func sendJSON(_ obj: [String: Any]) throws {
        var data = try JSONSerialization.data(withJSONObject: obj)
        data.append(0x0A)
        try stdinPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func nextEvent(timeout: TimeInterval = 120.0) throws -> [String: Any]? {
        let deadline = Date().addingTimeInterval(timeout)
        lineLock.lock()
        while lines.isEmpty && !stdoutClosed {
            if !lineLock.wait(until: deadline) {
                lineLock.unlock()
                throw NSError(
                    domain: "RewriteTestProcess",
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
                domain: "RewriteTestProcess",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "non-JSON stdout line: \(line)"]
            )
        }
        return obj
    }

    func stderrText() -> String {
        stderrLock.lock()
        defer { stderrLock.unlock() }
        return String(decoding: stderrData, as: UTF8.self)
    }

    func terminateAndWait() {
        if process.isRunning {
            try? sendJSON(["cmd": "quit"])
            let deadline = Date().addingTimeInterval(3.0)
            while process.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if process.isRunning {
                process.terminate()
                process.waitUntilExit()
            }
        }
    }
}

/// A rewriter job: the files of a flat `mlx-community` snapshot named by their store logical paths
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
    return ["models": [["modelId": "stylus-4b", "variant": "q\(bits)", "bits": bits, "groupSize": groupSize, "files": files] as [String: Any]]]
}

/// The rewriter job of the installed store model `stylus-4b` q4 (the file map the app sends); skips, or fails in
/// strict mode (`QIS_REQUIRE_WEIGHTS`), when the store does not hold it.
private func storeRewriterJob() throws -> [String: Any] {
    let files = try QISDevStore.requireModel(family: "stylus", modelId: "stylus-4b", variant: "q4")
    return ["models": [["modelId": "stylus-4b", "variant": "q4", "bits": 4, "groupSize": 64,
                        "files": files.mapValues { $0.path }] as [String: Any]]]
}

final class RewriteServerTests: XCTestCase {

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
        throw NSError(domain: "RewriteServerTests", code: 1)
    }

    func testRewriteProtocolValidationErrors() throws {
        let proc = try RewriteTestProcess(executableURL: try engineExecutableURL())
        defer { proc.terminateAndWait() }

        let ready = try XCTUnwrap(proc.nextEvent(timeout: 15))
        XCTAssertEqual(ready["event"] as? String, "ready")

        // 1. Missing id
        try proc.sendJSON(["cmd": "rewrite", "weights": rewriterJob(snapshot: "/tmp"), "target": "krea2", "prompt": "a mug"])
        let e1 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e1["event"] as? String, "error")
        XCTAssertEqual(e1["code"] as? String, "invalid")

        // 2. Unknown target
        try proc.sendJSON(["cmd": "rewrite", "id": "v2", "weights": rewriterJob(snapshot: "/tmp"), "target": "bogus", "prompt": "a mug"])
        let e2 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e2["event"] as? String, "error")
        XCTAssertEqual(e2["id"] as? String, "v2")
        XCTAssertEqual(e2["code"] as? String, "invalid")

        // 3. Empty prompt
        try proc.sendJSON(["cmd": "rewrite", "id": "v3", "weights": rewriterJob(snapshot: "/tmp"), "target": "krea2", "prompt": "   "])
        let e3 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e3["event"] as? String, "error")
        XCTAssertEqual(e3["id"] as? String, "v3")
        XCTAssertEqual(e3["code"] as? String, "invalid")

        // 4. Files of the job missing on disk -> weights
        try proc.sendJSON(["cmd": "rewrite", "id": "v4", "weights": rewriterJob(snapshot: "/nonexistent/rewriter"), "target": "krea2", "prompt": "a mug"])
        let e4 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e4["event"] as? String, "error")
        XCTAssertEqual(e4["id"] as? String, "v4")
        XCTAssertEqual(e4["code"] as? String, "weights")

        // 5. The video target takes a positive `durationSeconds`: a bad one is invalid, a good one gets to the weights check
        for (n, bad) in [("v5", -3.0), ("v6", 0.0)].map({ ($0.0, $0.1) }) {
            try proc.sendJSON(["cmd": "rewrite", "id": n, "weights": rewriterJob(snapshot: "/tmp"), "target": "ltx25", "prompt": "a fox", "durationSeconds": bad])
            let e = try XCTUnwrap(proc.nextEvent())
            XCTAssertEqual(e["id"] as? String, n)
            XCTAssertEqual(e["code"] as? String, "invalid")
        }
        try proc.sendJSON(["cmd": "rewrite", "id": "v7", "weights": rewriterJob(snapshot: "/nonexistent/rewriter"), "target": "ltx25", "prompt": "a fox", "durationSeconds": 5])
        let e7 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e7["id"] as? String, "v7")
        XCTAssertEqual(e7["code"] as? String, "weights", "ltx25 + durationSeconds validate; only the files are missing")

        // 6. `referenceSubject` is a boolean and belongs to `wan22` only
        for (n, target, value) in [("v8", "wan22", "yes" as Any), ("v9", "ltx25", true), ("v10", "krea2", true)] {
            try proc.sendJSON(["cmd": "rewrite", "id": n, "weights": rewriterJob(snapshot: "/tmp"), "target": target, "prompt": "a fox", "referenceSubject": value])
            let e = try XCTUnwrap(proc.nextEvent())
            XCTAssertEqual(e["id"] as? String, n)
            XCTAssertEqual(e["code"] as? String, "invalid", "\(target) \(value)")
        }
        try proc.sendJSON(["cmd": "rewrite", "id": "v11", "weights": rewriterJob(snapshot: "/nonexistent/rewriter"), "target": "wan22", "prompt": "a fox", "referenceSubject": true])
        let e11 = try XCTUnwrap(proc.nextEvent())
        XCTAssertEqual(e11["id"] as? String, "v11")
        XCTAssertEqual(e11["code"] as? String, "weights", "wan22 + referenceSubject validate; only the files are missing")
    }

    func testRewriteBusyAndCancelWithRealStylus() throws {
        _ = try storeRewriterJob()

        let proc = try RewriteTestProcess(executableURL: try engineExecutableURL())
        defer { proc.terminateAndWait() }

        let ready = try XCTUnwrap(proc.nextEvent(timeout: 15))
        XCTAssertEqual(ready["event"] as? String, "ready")

        // Start a qwen21 rewrite (longer output so we can reliably hit busy + cancel)
        try proc.sendJSON([
            "cmd": "rewrite",
            "id": "rw-cancel-1",
            "weights": try storeRewriterJob(),
            "target": "qwen21",
            "prompt": "a sprawling steampunk harbour at dusk with airships, brass cranes, and glowing lanterns",
        ])

        // Wait for loading event so the worker is definitely busy
        let ev1 = try XCTUnwrap(proc.nextEvent(timeout: 30))
        XCTAssertEqual(ev1["event"] as? String, "loading")
        XCTAssertEqual(ev1["component"] as? String, "rewriter")

        // Send a second rewrite while busy -> expect immediate error code: busy
        try proc.sendJSON([
            "cmd": "rewrite",
            "id": "rw-busy-2",
            "weights": try storeRewriterJob(),
            "target": "krea2",
            "prompt": "a mug",
        ])

        var sawBusy = false
        var sawCancelled = false
        var sentCancel = false

        while !sawCancelled {
            guard let ev = try proc.nextEvent(timeout: 60) else {
                XCTFail("Unexpected EOF waiting for cancel")
                break
            }
            let eventName = ev["event"] as? String
            let evID = ev["id"] as? String
            if eventName == "error" && evID == "rw-busy-2" {
                XCTAssertEqual(ev["code"] as? String, "busy")
                sawBusy = true
                if !sentCancel {
                    sentCancel = true
                    try proc.sendJSON(["cmd": "cancel", "id": "rw-cancel-1"])
                }
            } else if eventName == "loaded" && !sentCancel {
                sentCancel = true
                try proc.sendJSON(["cmd": "cancel", "id": "rw-cancel-1"])
            } else if eventName == "cancelled" && evID == "rw-cancel-1" {
                sawCancelled = true
            } else if eventName == "done" && evID == "rw-cancel-1" {
                XCTFail("Expected rw-cancel-1 to be cancelled, but it completed")
                break
            }
        }
        XCTAssertTrue(sawBusy, "Expected busy rejection while rewrite was active")
        XCTAssertTrue(sawCancelled, "Expected cancelled terminal event")

        // Engine must remain alive and unload cleanly
        try proc.sendJSON(["cmd": "unload"])
        let unloaded = try XCTUnwrap(proc.nextEvent(timeout: 15))
        XCTAssertEqual(unloaded["event"] as? String, "unloaded")
    }

    func testRealRewriteAllSixTargetsWithStylus() throws {
        _ = try storeRewriterJob()

        let proc = try RewriteTestProcess(executableURL: try engineExecutableURL())
        defer { proc.terminateAndWait() }

        let ready = try XCTUnwrap(proc.nextEvent(timeout: 15))
        XCTAssertEqual(ready["event"] as? String, "ready")

        let cases: [(target: String, prompt: String, expectedSubstring: String?)] = [
            ("krea2", "a neon sign reading \"QUANTUM STUDIO\" in a rainy alley", "QUANTUM STUDIO"),
            ("qwen21", "un phare breton sous un ciel d'orage avec une affiche « PHARE OUEST »", "PHARE OUEST"),
            ("flux3", "watercolor illustration of a red fox in autumn woods", nil),
            ("h3image", "cinematic photograph of a brass compass on an antique map", nil),
            ("anima", "une jeune magicienne aux cheveux argentés tenant une lanterne", nil),
            ("ideogram46", "a vintage travel poster reading \"ZURICH EXPRESS\" with a red mountain train", "ZURICH EXPRESS"),
            ("fibo2", "a bakery window with a chalk sign reading \"FRESH SOURDOUGH\" at dawn", "FRESH SOURDOUGH"),
        ]

        var sawInitialLoad = false
        for (idx, tc) in cases.enumerated() {
            let reqID = "rw-\(tc.target)"
            try proc.sendJSON([
                "cmd": "rewrite",
                "id": reqID,
                "weights": try storeRewriterJob(),
                "target": tc.target,
                "prompt": tc.prompt,
            ])

            var doneEvent: [String: Any]?
            var loadedThisRequest = false
            while doneEvent == nil {
                guard let ev = try proc.nextEvent(timeout: 120) else {
                    XCTFail("Unexpected EOF on \(tc.target); stderr:\n\(proc.stderrText())")
                    return
                }
                let name = ev["event"] as? String
                if name == "loading" {
                    XCTAssertEqual(ev["component"] as? String, "rewriter")
                    loadedThisRequest = true
                } else if name == "loaded" {
                    XCTAssertEqual(ev["component"] as? String, "rewriter")
                } else if name == "done" {
                    doneEvent = ev
                } else if name == "error" {
                    XCTFail("Rewrite failed for \(tc.target): \(ev)")
                    return
                }
            }

            if idx == 0 {
                XCTAssertTrue(loadedThisRequest, "First rewrite should emit loading/loaded for rewriter")
                sawInitialLoad = true
            } else {
                XCTAssertFalse(loadedThisRequest, "Subsequent rewrite for \(tc.target) should reuse resident rewriter")
            }

            let done = try XCTUnwrap(doneEvent)
            let seconds = try XCTUnwrap(done["seconds"] as? Double)
            let peakGB = try XCTUnwrap(done["peakMemoryGB"] as? Double)
            let pToks = try XCTUnwrap(done["promptTokens"] as? Int)
            let gToks = try XCTUnwrap(done["generationTokens"] as? Int)
            let retried = (done["retried"] as? Bool) ?? false

            let outputText: String
            if tc.target == "ideogram46" {
                outputText = try XCTUnwrap(done["caption"] as? String, "ideogram46 must return 'caption'")
                XCTAssertNil(done["prompt"])
                let errors = Ideogram46CaptionVerifier().verifyRaw(outputText)
                XCTAssertEqual(errors, [], "Ideogram46 caption failed verifier: \(errors)")
            } else {
                outputText = try XCTUnwrap(done["prompt"] as? String, "\(tc.target) must return 'prompt'")
                XCTAssertNil(done["caption"])
            }

            XCTAssertFalse(outputText.isEmpty)
            if let expected = tc.expectedSubstring {
                XCTAssertTrue(outputText.contains(expected), "\(tc.target) output missing verbatim '\(expected)': \(outputText)")
            }
            let checkText = tc.target == "ideogram46" ? RewriteGuarantees.ideogramProseForLanguageCheck(outputText) : outputText
            XCTAssertTrue(RewriteGuarantees.isEnglishOutput(checkText).isEnglish, "\(tc.target) output not English: \(outputText)")

            print(String(
                format: "[P2-EngineRewrite] target=%-9s seconds=%.2f peak=%.2fGB promptTok=%d genTok=%d retried=%@",
                (tc.target as NSString).utf8String!, seconds, peakGB, pToks, gToks, retried ? "true" : "false"
            ))
        }
        XCTAssertTrue(sawInitialLoad)
    }
}
