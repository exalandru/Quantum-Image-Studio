import CoreGraphics
import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Test-only fake `qis-engine --serve` speaking PROTOCOL.md v1 with scripted behaviours selected via env:
//
//   FAKE_ENGINE_MODE:
//     - "succeed" (default): emits loading/loaded (first request only), stage, step, writes real PNG, emits image, done
//     - "fail": emits error (code from FAKE_ENGINE_ERROR_CODE, default "internal")
//     - "hang": emits ready then never answers generate
//     - "sigkill_mid": emits 1 step then sends SIGKILL to itself
//     - "sigkill_once": dies with SIGKILL on first request (tracked via FAKE_ENGINE_MARKER_FILE), succeeds after respawn
//     - "ignore_cancel": ignores cancel and finishes normally
//     - "ignore_quit": ignores quit and SIGTERM (for testing stop() escalation to SIGKILL)
//     - "slow_ready": sleeps FAKE_ENGINE_READY_DELAY_MS before emitting ready
//     - "exit_before_ready": exits immediately with code 42 without emitting ready
//
//   FAKE_ENGINE_STEPS: override step count (default: request.steps or 4)
//   FAKE_ENGINE_STEP_DELAY_MS: sleep per step in ms (default: 10)
//   FAKE_ENGINE_LOG_FILE: if set, appends one JSON line per received request (for verifying single-request batches)

signal(SIGPIPE, SIG_IGN)
setvbuf(stderr, nil, _IOLBF, 0)

let env = ProcessInfo.processInfo.environment
let mode = env["FAKE_ENGINE_MODE"] ?? "succeed"
let stepDelayMs = Int(env["FAKE_ENGINE_STEP_DELAY_MS"] ?? "10") ?? 10
let readyDelayMs = Int(env["FAKE_ENGINE_READY_DELAY_MS"] ?? "0") ?? 0
let errorCode = env["FAKE_ENGINE_ERROR_CODE"] ?? "internal"
let errorMessage = env["FAKE_ENGINE_ERROR_MESSAGE"] ?? "scripted failure"
let markerFile = env["FAKE_ENGINE_MARKER_FILE"]
let requestLogFile = env["FAKE_ENGINE_LOG_FILE"]

if mode == "ignore_quit" {
    signal(SIGTERM, SIG_IGN)
}

if mode == "exit_before_ready" {
    fputs("fake-engine: exiting before ready\n", stderr)
    exit(42)
}

if readyDelayMs > 0 {
    usleep(useconds_t(readyDelayMs * 1000))
}

let writeLock = NSLock()
func emit(_ obj: [String: Any]) {
    writeLock.lock()
    defer { writeLock.unlock() }
    guard var data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { return }
    data.append(0x0A)
    data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return }
        _ = Darwin.write(STDOUT_FILENO, base, data.count)
    }
}

func writeTinyPNG(to path: String, width: Int, height: Int, seed: UInt64) {
    let w = max(1, min(width, 64))
    let h = max(1, min(height, 64))
    var pixels = [UInt8](repeating: 0, count: w * h * 4)
    let r = UInt8((seed &* 37) & 0xFF)
    let g = UInt8((seed &* 73) & 0xFF)
    let b = UInt8((seed &* 131) & 0xFF)
    for i in stride(from: 0, to: pixels.count, by: 4) {
        pixels[i] = r
        pixels[i + 1] = g
        pixels[i + 2] = b
        pixels[i + 3] = 255
    }
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: &pixels,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: w * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ), let cgImage = ctx.makeImage() else {
        return
    }
    let url = URL(fileURLWithPath: path)
    let part = URL(fileURLWithPath: path + ".part")
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(part as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        return
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    if CGImageDestinationFinalize(dest) {
        _ = rename(part.path, url.path)
    }
}

func appendRequestLog(_ line: String) {
    guard let logPath = requestLogFile else { return }
    let data = Data((line + "\n").utf8)
    if FileManager.default.fileExists(atPath: logPath) {
        if let fh = try? FileHandle(forWritingTo: URL(fileURLWithPath: logPath)) {
            _ = try? fh.seekToEnd()
            try? fh.write(contentsOf: data)
            try? fh.close()
        }
    } else {
        try? data.write(to: URL(fileURLWithPath: logPath))
    }
}

fputs("fake-engine: started pid=\(getpid()) mode=\(mode)\n", stderr)
emit([
    "event": "ready",
    "protocol": 1,
    "pid": Int(getpid()),
    "families": ["krea2", "ideogram4", "h3image"],
])

let cond = NSCondition()
var busy = false
var activeID: String?
var cancelRequested = false
var quitRequested = false
var pendingGenerate: [String: Any]?
var pendingUnload = false
var loadedFamily: String?

Thread.detachNewThread {
    while let line = readLine(strippingNewline: true) {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let cmd = obj["cmd"] as? String
        else {
            emit(["event": "error", "code": "invalid", "message": "malformed json"])
            continue
        }

        switch cmd {
        case "generate":
            appendRequestLog(line)
            cond.lock()
            if busy {
                let reqID = obj["id"] as? String
                cond.unlock()
                var payload: [String: Any] = ["event": "error", "code": "busy", "message": "engine is busy"]
                if let reqID { payload["id"] = reqID }
                emit(payload)
            } else {
                busy = true
                activeID = obj["id"] as? String
                cancelRequested = false
                pendingGenerate = obj
                cond.broadcast()
                cond.unlock()
            }

        case "cancel":
            let targetID = obj["id"] as? String
            cond.lock()
            if mode != "ignore_cancel", busy, activeID == targetID {
                cancelRequested = true
            }
            cond.unlock()

        case "unload":
            cond.lock()
            if busy {
                cond.unlock()
                emit(["event": "error", "code": "busy", "message": "busy"])
            } else {
                busy = true
                pendingUnload = true
                cond.broadcast()
                cond.unlock()
            }

        case "quit":
            if mode == "ignore_quit" {
                continue
            }
            cond.lock()
            quitRequested = true
            if busy { cancelRequested = true }
            cond.broadcast()
            cond.unlock()
            return

        default:
            emit(["event": "error", "code": "invalid", "message": "unknown cmd \(cmd)"])
        }
    }

    if mode == "ignore_quit" {
        // Stay alive until SIGKILL arrives.
        while true { sleep(60) }
    }
    cond.lock()
    quitRequested = true
    if busy { cancelRequested = true }
    cond.broadcast()
    cond.unlock()
}

while true {
    cond.lock()
    while pendingGenerate == nil && !pendingUnload && !quitRequested {
        cond.wait()
    }
    if pendingGenerate == nil && !pendingUnload && quitRequested {
        cond.unlock()
        break
    }
    let gen = pendingGenerate
    pendingGenerate = nil
    let doUnload = pendingUnload
    pendingUnload = false
    cond.unlock()

    if doUnload {
        loadedFamily = nil
        emit(["event": "unloaded"])
    } else if let obj = gen {
        let id = (obj["id"] as? String) ?? "unknown"
        let family = (obj["family"] as? String) ?? "krea2"
        let width = (obj["width"] as? Int) ?? 512
        let height = (obj["height"] as? Int) ?? 512
        let steps = Int(env["FAKE_ENGINE_STEPS"] ?? "") ?? ((obj["steps"] as? Int) ?? 4)
        let images = (obj["images"] as? [[String: Any]]) ?? []

        if mode == "hang" {
            while true {
                cond.lock()
                let q = quitRequested
                cond.unlock()
                if q { break }
                usleep(20_000)
            }
        } else if mode == "fail" {
            emit(["event": "error", "id": id, "code": errorCode, "message": errorMessage])
        } else {
            if loadedFamily != family {
                emit(["event": "loading", "id": id, "component": "text_encoder"])
                emit(["event": "loaded", "id": id, "component": "text_encoder", "seconds": 0.01])
                emit(["event": "loading", "id": id, "component": "transformer"])
                emit(["event": "loaded", "id": id, "component": "transformer", "seconds": 0.01])
                emit(["event": "loading", "id": id, "component": "vae"])
                emit(["event": "loaded", "id": id, "component": "vae", "seconds": 0.01])
                loadedFamily = family
            }

            emit(["event": "stage", "id": id, "stage": "encode"])

            var completed: [Int] = []
            var wasCancelled = false

            outer: for (imgIdx, entry) in images.enumerated() {
                let seed = (entry["seed"] as? NSNumber)?.uint64Value ?? UInt64(imgIdx + 1)
                let out = (entry["out"] as? String) ?? "/tmp/fake.png"

                emit(["event": "stage", "id": id, "stage": "denoise"])
                for step in 1...max(1, steps) {
                    cond.lock()
                    let c = cancelRequested
                    cond.unlock()
                    if c {
                        wasCancelled = true
                        break outer
                    }
                    if stepDelayMs > 0 {
                        usleep(useconds_t(stepDelayMs * 1000))
                    }
                    emit([
                        "event": "step",
                        "id": id,
                        "image": imgIdx,
                        "step": step,
                        "steps": steps,
                        "seconds": Double(stepDelayMs) / 1000.0,
                    ])
                    if mode == "sigkill_mid" && step == 1 {
                        kill(getpid(), SIGKILL)
                    }
                    if mode == "sigkill_once", let marker = markerFile, !FileManager.default.fileExists(atPath: marker) {
                        try? Data("killed".utf8).write(to: URL(fileURLWithPath: marker))
                        kill(getpid(), SIGKILL)
                    }
                }

                cond.lock()
                let c2 = cancelRequested
                cond.unlock()
                if c2 {
                    wasCancelled = true
                    break outer
                }

                emit(["event": "stage", "id": id, "stage": "decode"])
                writeTinyPNG(to: out, width: width, height: height, seed: seed)
                completed.append(imgIdx)
                emit([
                    "event": "image",
                    "id": id,
                    "image": imgIdx,
                    "seed": NSNumber(value: seed),
                    "out": out,
                    "seconds": 0.05,
                ])
            }

            if wasCancelled {
                emit(["event": "cancelled", "id": id, "completed": completed])
            } else {
                emit([
                    "event": "done",
                    "id": id,
                    "width": width,
                    "height": height,
                    "seconds": 0.1,
                    "peakMemoryGB": 1.25,
                ])
            }
        }
    }

    cond.lock()
    busy = false
    activeID = nil
    cancelRequested = false
    let shouldQuit = quitRequested
    cond.unlock()
    if shouldQuit { break }
}

exit(0)
