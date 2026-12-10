import CoreGraphics
import CryptoKit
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
let convertMode = env["FAKE_ENGINE_CONVERT_MODE"] ?? "succeed"
let convertTensorDelayMs = Int(env["FAKE_ENGINE_CONVERT_DELAY_MS"] ?? "10") ?? 10
let convertTensorsPerComponent = Int(env["FAKE_ENGINE_CONVERT_TENSORS"] ?? "4") ?? 4
let upscaleTiles = Int(env["FAKE_ENGINE_UPSCALE_TILES"] ?? "4") ?? 4
let upscaleTileDelayMs = Int(env["FAKE_ENGINE_UPSCALE_DELAY_MS"] ?? "10") ?? 10
let rewriteMode = env["FAKE_ENGINE_REWRITE_MODE"] ?? "succeed"
let rewriteDelayMs = Int(env["FAKE_ENGINE_REWRITE_DELAY_MS"] ?? "20") ?? 20
let rewriteCustomOutput = env["FAKE_ENGINE_REWRITE_OUTPUT"]
let rewriteErrorMessage = env["FAKE_ENGINE_REWRITE_ERROR"] ?? "scripted rewrite failure"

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
    "families": ["krea2", "ideogram4", "h3image", "qwen21", "flux3", "anima"],
])

let cond = NSCondition()
var busy = false
var activeID: String?
var cancelRequested = false
var quitRequested = false
var pendingGenerate: [String: Any]?
var pendingConvert: [String: Any]?
var pendingUpscale: [String: Any]?
var pendingRewrite: [String: Any]?
var pendingUnload = false
var loadedFamily: String?
var rewriterLoaded = false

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

        case "convert":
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
                pendingConvert = obj
                cond.broadcast()
                cond.unlock()
            }

        case "upscale":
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
                pendingUpscale = obj
                cond.broadcast()
                cond.unlock()
            }

        case "rewrite":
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
                pendingRewrite = obj
                cond.broadcast()
                cond.unlock()
            }

        case "cancel":
            appendRequestLog(line)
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
    while pendingGenerate == nil && pendingConvert == nil && pendingUpscale == nil && pendingRewrite == nil && !pendingUnload && !quitRequested {
        cond.wait()
    }
    if pendingGenerate == nil && pendingConvert == nil && pendingUpscale == nil && pendingRewrite == nil && !pendingUnload && quitRequested {
        cond.unlock()
        break
    }
    let gen = pendingGenerate
    pendingGenerate = nil
    let conv = pendingConvert
    pendingConvert = nil
    let upsc = pendingUpscale
    pendingUpscale = nil
    let rw = pendingRewrite
    pendingRewrite = nil
    let doUnload = pendingUnload
    pendingUnload = false
    cond.unlock()

    if doUnload {
        loadedFamily = nil
        rewriterLoaded = false
        emit(["event": "unloaded"])
    } else if let obj = rw {
        let id = (obj["id"] as? String) ?? "unknown"
        let target = (obj["target"] as? String) ?? "krea2"
        let prompt = (obj["prompt"] as? String) ?? ""

        if !rewriterLoaded {
            emit(["event": "loading", "id": id, "component": "rewriter"])
            emit(["event": "loaded", "id": id, "component": "rewriter", "seconds": 0.01])
            rewriterLoaded = true
        }

        let chunks = max(1, rewriteDelayMs / 10)
        var wasCancelled = false
        for _ in 0..<chunks {
            cond.lock()
            let c = cancelRequested
            cond.unlock()
            if c {
                wasCancelled = true
                break
            }
            if rewriteDelayMs > 0 {
                usleep(10_000)
            }
        }
        if !wasCancelled {
            cond.lock()
            wasCancelled = cancelRequested
            cond.unlock()
        }

        if wasCancelled {
            emit(["event": "cancelled", "id": id])
        } else if rewriteMode == "fail" || mode == "fail" {
            emit(["event": "error", "id": id, "code": errorCode, "message": rewriteErrorMessage])
        } else {
            var payload: [String: Any] = [
                "event": "done",
                "id": id,
                "seconds": 0.05,
                "peakMemoryGB": 4.9,
                "promptTokens": 120,
                "generationTokens": 80,
                "retried": false,
            ]
            if target == "ideogram4" {
                let caption = rewriteCustomOutput ?? """
                {"high_level_description":"A rich editorial scene of \(prompt) in warm natural light.","style_description":{"aesthetics":"clean natural photography","lighting":"soft daylight","photo":"50mm lens","medium":"photograph"},"compositional_deconstruction":{"background":"A softly blurred studio backdrop.","elements":[{"type":"obj","desc":"The main subject of \(prompt)."}]}}
                """
                payload["caption"] = caption
            } else {
                payload["prompt"] = rewriteCustomOutput ?? "Enhanced: \(prompt), warm morning light, rich textures and shallow depth of field."
            }
            emit(payload)
        }
    } else if let obj = upsc {
        let id = (obj["id"] as? String) ?? "unknown"
        let scale = (obj["scale"] as? Int) ?? 4
        let inputPath = (obj["input"] as? String) ?? ""
        let outPath = (obj["out"] as? String) ?? "/tmp/fake-upscale.png"

        if mode == "fail" {
            emit(["event": "error", "id": id, "code": errorCode, "message": errorMessage])
        } else {
            var inW = 64
            var inH = 64
            if let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: inputPath) as CFURL, nil),
               let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] {
                if let w = props[kCGImagePropertyPixelWidth] as? Int, w > 0 { inW = w }
                if let h = props[kCGImagePropertyPixelHeight] as? Int, h > 0 { inH = h }
            }
            let outW = inW * scale
            let outH = inH * scale
            let totalTiles = max(1, upscaleTiles)
            var wasCancelled = false
            for tile in 1...totalTiles {
                cond.lock()
                let c = cancelRequested
                cond.unlock()
                if c {
                    wasCancelled = true
                    break
                }
                if upscaleTileDelayMs > 0 {
                    usleep(useconds_t(upscaleTileDelayMs * 1000))
                }
                emit(["event": "progress", "id": id, "tile": tile, "tiles": totalTiles])
            }
            if wasCancelled {
                try? FileManager.default.removeItem(atPath: outPath + ".part")
                emit(["event": "cancelled", "id": id])
            } else {
                writeTinyPNG(to: outPath, width: outW, height: outH, seed: 777)
                emit([
                    "event": "done",
                    "id": id,
                    "width": outW,
                    "height": outH,
                    "seconds": 0.05,
                    "peakMemoryGB": 1.5,
                ])
            }
        }
    } else if let obj = conv {
        loadedFamily = nil
        let id = (obj["id"] as? String) ?? "unknown"
        let family = (obj["family"] as? String) ?? "krea2"
        let bits = (obj["bits"] as? Int) ?? 8
        let outPath = (obj["out"] as? String) ?? "/tmp/fake-converted"
        let outURL = URL(fileURLWithPath: outPath, isDirectory: true)
        let partialURL = URL(fileURLWithPath: outPath + ".partial", isDirectory: true)
        let fm = FileManager.default

        // A1a contract: `weights.files` (upstream path -> absolute file), no `variant`, `h3image` | `anima` only.
        let upstreamFiles = ((obj["weights"] as? [String: Any])?["files"] as? [String: String]) ?? [:]
        if convertMode == "fail" {
            emit(["event": "error", "id": id, "code": errorCode, "message": errorMessage])
        } else if family != "h3image" && family != "anima" {
            emit(["event": "error", "id": id, "code": "invalid", "message": "convert supports h3image and anima only"])
        } else if upstreamFiles.isEmpty || obj["variant"] != nil {
            emit(["event": "error", "id": id, "code": "invalid", "message": "convert needs weights.files and takes no variant"])
        } else if let missing = upstreamFiles.sorted(by: { $0.key < $1.key }).first(where: { !fm.fileExists(atPath: $0.value) }) {
            // A1a contract: a file that is not on disk is `weights`, naming the logical path.
            emit(["event": "error", "id": id, "code": "weights", "message": "missing upstream file \(missing.key)"])
        } else {
            try? fm.removeItem(at: partialURL)
            try? fm.createDirectory(at: partialURL, withIntermediateDirectories: true)

            // h3image: transformer + vae + tokenizer (the text encoder is the published one); anima: both DiTs and the rest.
            let components = family == "h3image"
                ? ["transformer", "vae", "tokenizer"]
                : ["text_encoder", "text_conditioner", "transformer_aesthetic", "transformer_turbo", "vae", "tokenizer", "t5_tokenizer"]
            var bytesWritten: Int64 = 0
            var wasCancelled = false

            outerConv: for comp in components {
                let compDir = partialURL.appendingPathComponent(comp, isDirectory: true)
                try? fm.createDirectory(at: compDir, withIntermediateDirectories: true)
                let count = max(1, convertTensorsPerComponent)
                for t in 1...count {
                    cond.lock()
                    let c = cancelRequested
                    cond.unlock()
                    if c {
                        wasCancelled = true
                        break outerConv
                    }
                    if convertTensorDelayMs > 0 {
                        usleep(useconds_t(convertTensorDelayMs * 1000))
                    }
                    bytesWritten += 1024
                    emit([
                        "event": "convert_progress",
                        "id": id,
                        "component": comp,
                        "tensor": t,
                        "tensors": count,
                        "bytesWritten": NSNumber(value: bytesWritten),
                    ])
                }
            }

            if wasCancelled {
                try? fm.removeItem(at: partialURL)
                emit(["event": "cancelled", "id": id])
            } else {
                // Write a valid qis-model.json + dummy files with real SHA-256 (or corrupted if convertMode == "corrupt_sha")
                var compManifests: [String: Any] = [:]
                var totalBytes: Int64 = 0
                let fileSpecs: [(String, String, Bool)] = components.map { comp in
                    switch comp {
                    case "vae": return (comp, "vae/diffusion_pytorch_model.safetensors", false)
                    case "tokenizer", "t5_tokenizer": return (comp, "\(comp)/tokenizer.json", false)
                    case "text_conditioner": return (comp, "text_conditioner/model.safetensors", false)
                    case "text_encoder": return (comp, "text_encoder/model.safetensors", true)
                    default: return (comp, "\(comp)/diffusion_pytorch_model.safetensors", true)
                    }
                }
                for (compName, relPath, isQuant) in fileSpecs {
                    let payload = Data("fake-\(family)-q\(bits)-\(compName)".utf8)
                    let fileURL = partialURL.appendingPathComponent(relPath, isDirectory: false)
                    try? fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try? payload.write(to: fileURL)
                    let digest = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
                    let sha = (convertMode == "corrupt_sha" && compName.hasPrefix("transformer"))
                        ? String(repeating: "0", count: 64)
                        : digest
                    let sz = Int64(payload.count)
                    totalBytes += sz
                    var cObj: [String: Any] = [
                        "quantized": isQuant,
                        "files": [["path": relPath, "bytes": sz, "sha256": sha]],
                        "totalBytes": sz,
                    ]
                    if isQuant {
                        cObj["bits"] = bits
                        cObj["groupSize"] = 64
                    }
                    compManifests[compName] = cObj
                }
                let manifestObj: [String: Any] = [
                    "formatVersion": 2,
                    "family": family,
                    "modelId": (obj["modelId"] as? String) ?? family,
                    "sourceRepo": (obj["sourceRepo"] as? String) ?? "",
                    "sourceRevision": (obj["sourceRevision"] as? String) ?? "",
                    "bits": bits,
                    "groupSize": 64,
                    "predicateVersion": 1,
                    "components": compManifests,
                ]
                if let mData = try? JSONSerialization.data(withJSONObject: manifestObj, options: [.prettyPrinted, .sortedKeys]) {
                    try? mData.write(to: partialURL.appendingPathComponent("qis-model.json"))
                }
                try? fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                if fm.fileExists(atPath: outURL.path) {
                    try? fm.removeItem(at: outURL)
                }
                _ = rename(partialURL.path, outURL.path)
                emit([
                    "event": "converted",
                    "id": id,
                    "out": outURL.path,
                    "bytes": NSNumber(value: totalBytes),
                    "seconds": 0.1,
                    "peakMemoryGB": 0.5,
                ])
            }
        }
    } else if let obj = gen {
        let id = (obj["id"] as? String) ?? "unknown"
        let family = (obj["family"] as? String) ?? "krea2"
        let width = (obj["width"] as? Int) ?? 512
        let height = (obj["height"] as? Int) ?? 512
        let steps = Int(env["FAKE_ENGINE_STEPS"] ?? "") ?? ((obj["steps"] as? Int) ?? 4)
        let images = (obj["images"] as? [[String: Any]]) ?? []
        // PROTOCOL.md `loras`: krea2 only, objects {modelId, weight 0...2, files}; accepted and echoed in `done`.
        var echoedLoRAs: [[String: Any]]?
        var lorasError: String?
        if let raw = obj["loras"] {
            if family != "krea2" {
                lorasError = "loras is only valid for krea2"
            } else if let list = raw as? [[String: Any]] {
                var echoed: [[String: Any]] = []
                for l in list {
                    guard let mid = l["modelId"] as? String, !mid.isEmpty,
                          let w = (l["weight"] as? NSNumber)?.doubleValue, w.isFinite, w >= 0, w <= 2,
                          let files = l["files"] as? [String: String], !files.isEmpty,
                          files.values.allSatisfy({ $0.hasPrefix("/") })
                    else { lorasError = "invalid loras entry"; break }
                    echoed.append(["modelId": mid, "weight": w, "files": files])
                }
                if lorasError == nil { echoedLoRAs = echoed }
            } else {
                lorasError = "loras must be an array of objects"
            }
        }

        if let lorasError {
            emit(["event": "error", "id": id, "code": "invalid", "message": lorasError])
        } else if mode == "hang" {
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
                var donePayload: [String: Any] = [
                    "event": "done",
                    "id": id,
                    "width": width,
                    "height": height,
                    "seconds": 0.1,
                    "peakMemoryGB": 1.25,
                ]
                if let echoedLoRAs { donePayload["loras"] = echoedLoRAs }
                emit(donePayload)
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
