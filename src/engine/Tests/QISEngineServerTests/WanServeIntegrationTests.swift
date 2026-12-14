import AVFoundation
import Foundation
import QISTestSupport
import XCTest

/// Real `qis-engine --serve` process, family `wan22`, driven over stdin/stdout. The refusal tests need the converted TI2V-5B and I2V-A14B folders (the
/// variant is read from their files) and load no weights; the render tests need the same folders and a GPU. Everything skips with the reason when the
/// folders are not there (`QIS_WAN_CONVERTED`, default `$QUANTUM_DEV_DATA/QIS/converted/wan`).
final class WanServeIntegrationTests: XCTestCase {
    static var converted: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIS_WAN_CONVERTED"] ?? RealWeights.devData("QIS/converted/wan"), isDirectory: true)
    }

    /// The `weights` object of a converted model folder: `models[0].files` maps the logical path (relative to the folder) to the absolute file.
    static func job(_ model: String) throws -> [String: Any] {
        let dir = converted.appendingPathComponent(model, isDirectory: true)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dir.path), "converted model \(model) not found at \(dir.path)")
        var files: [String: String] = [:]
        let en = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil)!
        for case let u as URL in en where !u.hasDirectoryPath && !u.lastPathComponent.hasPrefix(".") {
            let rel = String(u.path.dropFirst(dir.path.count + 1))
            if rel == "qis-model.json" || rel.hasSuffix("ledger.jsonl") { continue }
            files[rel] = u.path
        }
        return ["models": [["modelId": model, "variant": "q8", "bits": 8, "groupSize": 64, "files": files] as [String: Any]]]
    }

    func start(_ name: String) throws -> LTXServeIntegrationTests.Engine {
        let e = try LTXServeIntegrationTests.Engine(binary: try LTXServeIntegrationTests.engineURL(), name: "wan-" + name)
        guard e.wait(timeout: 20, { $0["event"] as? String == "ready" }) != nil else { e.kill(); throw XCTSkip("engine did not print ready") }
        return e
    }

    func scratch(_ name: String) throws -> String {
        let d = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp").appendingPathComponent("qis-wan-serve-\(name)-\(getpid())")
        try? FileManager.default.removeItem(at: d)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d.path
    }

    func request(id: String, model: String, out: String, extra: [String: Any] = [:]) throws -> [String: Any] {
        var r: [String: Any] = [
            "cmd": "generate", "id": id, "family": "wan22", "weights": try Self.job(model),
            "prompt": "A red fox runs through deep snow at dawn, low sun, cinematic tracking shot.",
            "width": 320, "height": 192, "frames": 9, "fps": 24, "steps": 4, "preview": false,
            "clips": [["seed": 7, "out": "\(out)/clip-0.mp4", "poster": "\(out)/clip-0.jpg"]],
        ]
        for (k, v) in extra { r[k] = v }
        return r
    }

    func refused(_ e: LTXServeIntegrationTests.Engine, _ id: String, _ code: String, contains: String, file: StaticString = #filePath, line: UInt = #line) {
        let t = e.waitTerminal(id: id, timeout: 30)
        XCTAssertEqual(t?["event"] as? String, "error", "\(String(describing: t))", file: file, line: line)
        XCTAssertEqual(t?["code"] as? String, code, file: file, line: line)
        XCTAssertTrue((t?["message"] as? String ?? "").contains(contains), "message: \(t?["message"] ?? "nil")", file: file, line: line)
    }

    /// Every refusal of the wan22 `generate`, in the protocol order: fields first, then the variant rules read from the files. No file is written.
    func testRefusals() throws {
        let out = try scratch("refuse")
        let e = try start("refuse")
        defer { e.kill() }
        let png = out + "/first.png"
        FileManager.default.createFile(atPath: png, contents: Data([0x89]))
        func send(_ id: String, _ model: String, _ extra: [String: Any]) throws { e.send(try request(id: id, model: model, out: out, extra: extra)) }

        try send("a1", "ti2v-5b-q8", ["audio": true]); refused(e, "a1", "invalid", contains: "audio")
        try send("a2", "ti2v-5b-q8", ["lastFrame": png]); refused(e, "a2", "invalid", contains: "lastFrame")
        try send("a3", "ti2v-5b-q8", ["references": []]); refused(e, "a3", "invalid", contains: "references")
        try send("a4", "ti2v-5b-q8", ["width": 330]); refused(e, "a4", "invalid", contains: "multiples of 32")
        try send("a5", "ti2v-5b-q8", ["frames": 10]); refused(e, "a5", "invalid", contains: "4k+1")
        try send("a6", "ti2v-5b-q8", ["lightning": true]); refused(e, "a6", "invalid", contains: "Lightning")
        try send("a7", "ti2v-5b-q8", ["steps": 0]); refused(e, "a7", "invalid", contains: "steps")
        try send("a8", "ti2v-5b-q8", ["guidance": 0.5]); refused(e, "a8", "invalid", contains: "guidance")
        try send("a9", "ti2v-5b-q8", ["firstFrame": "/nonexistent.png"]); refused(e, "a9", "invalid", contains: "firstFrame")
        try send("b1", "i2v-a14b-q8", [:]); refused(e, "b1", "invalid", contains: "needs a first-frame image")
        try send("b2", "i2v-a14b-q8", ["firstFrame": png, "lightning": true, "steps": 4]); refused(e, "b2", "invalid", contains: "fixed 4-step")
        try send("b3", "i2v-a14b-q8", ["firstFrame": png, "width": 328]); refused(e, "b3", "invalid", contains: "multiples of 16")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: out), ["first.png"], "refusals write nothing")
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
    }

    /// TI2V-5B text-to-video and image-to-video over the protocol: events in order, an MP4 with the requested frames and size, the poster, no `.part`.
    func testTI2VRendersOverTheProtocol() async throws {
        let out = try scratch("ti2v")
        let r1 = try request(id: "t1", model: "ti2v-5b-q8", out: out)   // skips (model absent) before any process is started
        let e = try start("ti2v")
        defer { e.kill() }
        e.send(r1)
        let term = e.waitTerminal(id: "t1", timeout: 600)
        XCTAssertEqual(term?["event"] as? String, "done", "\(String(describing: term)); stderr \(e.stderrURL.path)")
        XCTAssertEqual(term?["frames"] as? Int, 9); XCTAssertEqual(term?["fps"] as? Int, 24)
        let ev = e.events(for: "t1")
        func idx(_ pred: ([String: Any]) -> Bool) -> Int? { ev.firstIndex(where: pred) }
        let stages = ev.filter { $0["event"] as? String == "stage" }.map { $0["stage"] as? String ?? "" }
        XCTAssertEqual(stages, ["encode", "denoise", "decode", "write"])
        let steps = ev.filter { $0["event"] as? String == "step" }
        XCTAssertEqual(steps.map { $0["step"] as? Int }, [1, 2, 3, 4]); XCTAssertTrue(steps.allSatisfy { $0["stage"] as? String == "denoise" && $0["steps"] as? Int == 4 })
        XCTAssertNotNil(idx { $0["event"] as? String == "clip" && $0["hasAudio"] as? Bool == false })
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: out).sorted(), ["clip-0.jpg", "clip-0.mp4"])
        let asset = AVURLAsset(url: URL(fileURLWithPath: out + "/clip-0.mp4"))
        let v = try await asset.loadTracks(withMediaType: .video)
        XCTAssertEqual(v.count, 1)
        let size = try await v[0].load(.naturalSize)
        XCTAssertEqual(Int(size.width), 320); XCTAssertEqual(Int(size.height), 192)
        let a = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertTrue(a.isEmpty, "Wan 2.2 makes no sound")
        // the same request with a first frame (the poster of the clip just made)
        let first = out + "/first.jpg"
        try FileManager.default.copyItem(atPath: out + "/clip-0.jpg", toPath: first)
        e.send(try request(id: "t2", model: "ti2v-5b-q8", out: out + "/i2v", extra: ["firstFrame": first]))
        XCTAssertEqual(e.waitTerminal(id: "t2", timeout: 600)?["event"] as? String, "done")
        XCTAssertTrue(FileManager.default.fileExists(atPath: out + "/i2v/clip-0.mp4"))
        e.send(["cmd": "quit"])
        XCTAssertTrue(e.waitExit())
        XCTAssertTrue(e.badLines.isEmpty, "\(e.badLines)")
    }
}
