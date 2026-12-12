import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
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
//   `ltx25` (video, PROTOCOL.md): validates the request like the engine, emits stage / step (denoise 8, refine 3) / preview / clip
//   events and writes a tiny real MP4 (AVFoundation, H.264 + AAC when `audio`) and a poster JPEG per clip; honours the same modes
//   (fail, hang, sigkill_mid, sigkill_once, ignore_cancel). FAKE_ENGINE_STEP_DELAY_MS is the delay per step.
//   Extra knobs: FAKE_ENGINE_SKIP_CLIP_EVENTS=1 (only `done.clips[]` reports the clips), FAKE_ENGINE_NO_POSTER_FILES=1 (the poster
//   file is removed after the `clip` event), FAKE_ENGINE_KILL_AFTER_CLIPS=n (SIGKILL after n finished clips).
//
//     - "hang_once": behaves as "hang" in the first process that claims FAKE_ENGINE_MARKER_FILE (creates it), as "succeed" in later ones
//
//   FAKE_ENGINE_CANCEL_DELAY_MS: a `cancel` takes effect only after this many ms (mode "succeed" and the others that honour cancel)
//   FAKE_ENGINE_UNLOAD_BUSY=1: answers every `unload` with an id-less `error busy`, without unloading
//   FAKE_ENGINE_STRAY_BUSY=1: after receiving a `generate`, emits an id-less `error busy` before processing it
//
//   FAKE_ENGINE_STEPS: override step count (default: request.steps or 4)
//   FAKE_ENGINE_STEP_DELAY_MS: sleep per step in ms (default: 10)
//   FAKE_ENGINE_LOG_FILE: if set, appends one JSON line per received request (for verifying single-request batches)

signal(SIGPIPE, SIG_IGN)
setvbuf(stderr, nil, _IOLBF, 0)

let env = ProcessInfo.processInfo.environment
let requestedMode = env["FAKE_ENGINE_MODE"] ?? "succeed"
let mode: String = {
    guard requestedMode == "hang_once" else { return requestedMode }
    guard let marker = env["FAKE_ENGINE_MARKER_FILE"] else { return "hang" }
    if FileManager.default.fileExists(atPath: marker) { return "succeed" }
    FileManager.default.createFile(atPath: marker, contents: Data())
    return "hang"
}()
let cancelDelayMs = Int(env["FAKE_ENGINE_CANCEL_DELAY_MS"] ?? "0") ?? 0
let unloadBusy = env["FAKE_ENGINE_UNLOAD_BUSY"] == "1"
let strayBusy = env["FAKE_ENGINE_STRAY_BUSY"] == "1"
let stepDelayMs = Int(env["FAKE_ENGINE_STEP_DELAY_MS"] ?? "10") ?? 10
let readyDelayMs = Int(env["FAKE_ENGINE_READY_DELAY_MS"] ?? "0") ?? 0
let errorCode = env["FAKE_ENGINE_ERROR_CODE"] ?? "internal"
let errorMessage = env["FAKE_ENGINE_ERROR_MESSAGE"] ?? "scripted failure"
let markerFile = env["FAKE_ENGINE_MARKER_FILE"]
let requestLogFile = env["FAKE_ENGINE_LOG_FILE"]
// ADR 0008 content filter (only when the request carries `contentFilter`): FAKE_ENGINE_CF_FLAG_SEEDS="1,3" flags those seeds,
// FAKE_ENGINE_CF_MODE = "error" (every output: classifier error) | "none" (no verdict at all, like an engine that ignores the field).
let cfFlagSeeds = Set((env["FAKE_ENGINE_CF_FLAG_SEEDS"] ?? "").split(separator: ",").compactMap { UInt64($0) })
let cfMode = env["FAKE_ENGINE_CF_MODE"] ?? "clean"
func contentFilterVerdict(_ obj: [String: Any], seed: UInt64) -> [String: Any]? {
    guard obj["contentFilter"] != nil, cfMode != "none" else { return nil }
    if cfMode == "error" { return ["error": "scripted classifier failure"] }
    return cfFlagSeeds.contains(seed) ? ["score": 0.93, "flagged": true] : ["score": 0.02, "flagged": false]
}
let convertMode = env["FAKE_ENGINE_CONVERT_MODE"] ?? "succeed"
let convertTensorDelayMs = Int(env["FAKE_ENGINE_CONVERT_DELAY_MS"] ?? "10") ?? 10
let convertTensorsPerComponent = Int(env["FAKE_ENGINE_CONVERT_TENSORS"] ?? "4") ?? 4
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
    "families": ["krea2", "ideogram46", "h3image", "qwen21", "flux3", "anima", "ltx25", "wan22"],
])

let cond = NSCondition()
var busy = false
var activeID: String?
var cancelRequested = false
var quitRequested = false
var pendingGenerate: [String: Any]?
var pendingConvert: [String: Any]?
var pendingRewrite: [String: Any]?
var pendingUnload = false
var loadedFamily: String?
var rewriterLoaded = false

// MARK: - ltx25 (video)

enum FakeVideoError: Error { case writer(String) }

func makePixelBuffer(width: Int, height: Int, color: (UInt8, UInt8, UInt8)) -> CVPixelBuffer? {
    var pb: CVPixelBuffer?
    CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &pb)
    guard let pb else { return nil }
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    guard let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(pb)
    for y in 0..<height {
        for x in 0..<width {
            let o = y * stride + x * 4
            let bar = (x * 8 / width) % 2 == 0
            base[o] = bar ? color.2 : 255 - color.2
            base[o + 1] = bar ? color.1 : 255 - color.1
            base[o + 2] = bar ? color.0 : 255 - color.0
            base[o + 3] = 255
        }
    }
    return pb
}

func sineSampleBuffer(startFrame: Int, frameCount: Int, sampleRate: Double = 48000) -> CMSampleBuffer? {
    var asbd = AudioStreamBasicDescription(mSampleRate: sampleRate, mFormatID: kAudioFormatLinearPCM,
                                           mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: 8,
                                           mFramesPerPacket: 1, mBytesPerFrame: 8, mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
    var fmt: CMAudioFormatDescription?
    guard CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil,
                                         extensions: nil, formatDescriptionOut: &fmt) == noErr, let fmt else { return nil }
    var samples = [Float](repeating: 0, count: frameCount * 2)
    for i in 0..<frameCount {
        let v = Float(0.25 * sin(2 * Double.pi * 440 * Double(startFrame + i) / sampleRate))
        samples[2 * i] = v; samples[2 * i + 1] = v
    }
    let bytes = samples.count * MemoryLayout<Float>.size
    var block: CMBlockBuffer?
    guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil, customBlockSource: nil,
                                             offsetToData: 0, dataLength: bytes, flags: 0, blockBufferOut: &block) == noErr, let block else { return nil }
    guard CMBlockBufferAssureBlockMemory(block) == noErr,
          samples.withUnsafeBytes({ CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes) }) == noErr else { return nil }
    var sb: CMSampleBuffer?
    guard CMAudioSampleBufferCreateReadyWithPacketDescriptions(
        allocator: nil, dataBuffer: block, formatDescription: fmt, sampleCount: frameCount,
        presentationTimeStamp: CMTime(value: CMTimeValue(startFrame), timescale: Int32(sampleRate)), packetDescriptions: nil, sampleBufferOut: &sb) == noErr
    else { return nil }
    return sb
}

/// Writes `frames` coloured frames (and, optionally, a 440 Hz AAC track of the same length) to `url` as an MP4.
func writeMP4(to url: URL, width: Int, height: Int, frames: Int, fps: Int, seed: UInt64, audio: Bool) throws {
    try? FileManager.default.removeItem(at: url)
    let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
    let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
        AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height])
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoInput, sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
    writer.add(videoInput)
    var audioInput: AVAssetWriterInput?
    if audio {
        var layout = AudioChannelLayout()
        layout.mChannelLayoutTag = kAudioChannelLayoutTag_Stereo
        let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 96000,
            AVChannelLayoutKey: Data(bytes: &layout, count: MemoryLayout<AudioChannelLayout>.size)])
        writer.add(a)
        audioInput = a
    }
    guard writer.startWriting() else { throw FakeVideoError.writer(writer.error?.localizedDescription ?? "startWriting failed") }
    writer.startSession(atSourceTime: .zero)
    func waitReady(_ input: AVAssetWriterInput) { while !input.isReadyForMoreMediaData { usleep(1000) } }
    let base = (UInt8(truncatingIfNeeded: seed &* 37), UInt8(truncatingIfNeeded: seed &* 73), UInt8(truncatingIfNeeded: seed &* 131))
    for i in 0..<frames {
        waitReady(videoInput)
        let tint = UInt8(truncatingIfNeeded: Int(base.0) + i * 9)
        guard let pb = makePixelBuffer(width: width, height: height, color: (tint, base.1, base.2)),
              adaptor.append(pb, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: Int32(fps))) else {
            throw FakeVideoError.writer(writer.error?.localizedDescription ?? "append video failed")
        }
    }
    videoInput.markAsFinished()
    if let audioInput {
        let total = Int(Double(frames) / Double(fps) * 48000)
        var done = 0
        while done < total {
            let n = min(4800, total - done)
            waitReady(audioInput)
            guard let sb = sineSampleBuffer(startFrame: done, frameCount: n), audioInput.append(sb) else {
                throw FakeVideoError.writer(writer.error?.localizedDescription ?? "append audio failed")
            }
            done += n
        }
        audioInput.markAsFinished()
    }
    let sem = DispatchSemaphore(value: 0)
    writer.finishWriting { sem.signal() }
    sem.wait()
    guard writer.status == .completed else { throw FakeVideoError.writer(writer.error?.localizedDescription ?? "finishWriting failed") }
}

/// A tiny JPEG (the same stripes as frame 0) at `path`, written `<path>.part` then renamed.
func writeTinyJPEG(to path: String, width: Int, height: Int, seed: UInt64) {
    let w = max(1, min(width, 64)), h = max(1, min(height, 64))
    var pixels = [UInt8](repeating: 255, count: w * h * 4)
    let c = (UInt8(truncatingIfNeeded: seed &* 37), UInt8(truncatingIfNeeded: seed &* 73), UInt8(truncatingIfNeeded: seed &* 131))
    for y in 0..<h {
        for x in 0..<w {
            let o = (y * w + x) * 4
            let bar = (x * 8 / w) % 2 == 0
            pixels[o] = bar ? c.0 : 255 - c.0
            pixels[o + 1] = bar ? c.1 : 255 - c.1
            pixels[o + 2] = bar ? c.2 : 255 - c.2
        }
    }
    guard let ctx = CGContext(data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
          let image = ctx.makeImage() else { return }
    let part = path + ".part"
    try? FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: part) as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
    CGImageDestinationAddImage(dest, image, nil)
    if CGImageDestinationFinalize(dest) { _ = rename(part, path) }
}

/// The `ltx25` `generate` of PROTOCOL.md: validation, events, files.
func runLTX(_ obj: [String: Any]) {
    let id = (obj["id"] as? String) ?? "unknown"
    func invalid(_ message: String) { emit(["event": "error", "id": id, "code": "invalid", "message": message]) }

    // Rejected fields (distilled schedule: no steps, guidance, CFG, references, init, loras ...).
    for key in ["steps", "guidance", "negativePrompt", "references", "init", "loras", "sampler", "preset", "variant", "minArea", "images"]
    where obj[key] != nil {
        invalid("\(key) is not valid for ltx25")
        return
    }
    guard let prompt = obj["prompt"] as? String, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        invalid("prompt is empty")
        return
    }
    guard let width = obj["width"] as? Int, let height = obj["height"] as? Int, width >= 64, height >= 64, width % 64 == 0, height % 64 == 0 else {
        invalid("width and height must be multiples of 64")
        return
    }
    guard let frames = obj["frames"] as? Int, frames >= 9, (frames - 1) % 8 == 0 else {
        invalid("frames must be 8k+1 and >= 9")
        return
    }
    guard let fps = obj["fps"] as? Int, (1...120).contains(fps) else {
        invalid("fps must be in 1...120")
        return
    }
    let firstFrame = obj["firstFrame"] as? String
    let lastFrame = obj["lastFrame"] as? String
    if lastFrame != nil && firstFrame == nil {
        invalid("lastFrame requires firstFrame")
        return
    }
    for p in [firstFrame, lastFrame].compactMap({ $0 }) where !p.hasPrefix("/") || !FileManager.default.fileExists(atPath: p) {
        invalid("image path is not absolute or does not exist: \(p)")
        return
    }
    var wantsAudio = true
    if let raw = obj["audio"] {
        guard let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else {
            invalid("audio must be a bool")
            return
        }
        wantsAudio = n.boolValue
    }
    guard let clips = obj["clips"] as? [[String: Any]], (1...8).contains(clips.count) else {
        invalid("clips must hold 1...8 entries")
        return
    }
    var seenPaths = Set<String>()
    for c in clips {
        guard let out = c["out"] as? String, out.hasPrefix("/"), out.hasSuffix(".mp4"), seenPaths.insert(out).inserted else {
            invalid("bad clip out path")
            return
        }
        if let p = c["poster"] as? String {
            guard p.hasPrefix("/"), p.hasSuffix(".jpg"), seenPaths.insert(p).inserted else {
                invalid("bad clip poster path")
                return
            }
        }
    }
    let preview = (obj["preview"] as? Bool) ?? false
    let denoiseSteps = 8
    let refineSteps = 3

    if mode == "hang" {
        while true {
            cond.lock()
            let q = quitRequested
            cond.unlock()
            if q { return }
            usleep(20_000)
        }
    }
    if mode == "fail" {
        emit(["event": "error", "id": id, "code": errorCode, "message": errorMessage])
        return
    }

    let started = Date()
    let previewDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-engine-\(getpid())/\(id)", isDirectory: true)
    if preview { try? FileManager.default.createDirectory(at: previewDir, withIntermediateDirectories: true) }
    func cleanupPreview() { if preview { try? FileManager.default.removeItem(at: previewDir) } }

    // One resident generation family at a time (image or video).
    if loadedFamily != "ltx25" {
        for c in ["text_encoder", "transformer", "vae", "audio_vae", "upscaler"] {
            emit(["event": "loading", "id": id, "component": c])
            emit(["event": "loaded", "id": id, "component": c, "seconds": 0.01])
        }
        emit(["event": "resident", "model": "ltx25-q8", "activeGB": 44.0, "reason": loadedFamily == nil ? "load" : "model_change"])
        loadedFamily = "ltx25"
    }

    var finished: [[String: Any]] = []
    var completed: [Int] = []
    func isCancelled() -> Bool {
        cond.lock()
        defer { cond.unlock() }
        return cancelRequested && mode != "ignore_cancel"
    }
    emit(["event": "stage", "id": id, "clip": 0, "stage": "encode"])
    for (index, clip) in clips.enumerated() {
        let seed = (clip["seed"] as? NSNumber)?.uint64Value ?? UInt64(index + 1)
        let out = clip["out"] as! String
        let posterPath = clip["poster"] as? String
        let clipStart = Date()
        func abort() {
            try? FileManager.default.removeItem(atPath: out + ".part")
            cleanupPreview()
            emit(["event": "cancelled", "id": id, "completed": completed])
        }
        for (stage, count) in [("denoise", denoiseSteps), ("refine", refineSteps)] {
            if stage == "refine" { emit(["event": "stage", "id": id, "clip": index, "stage": "upscale"]) }
            emit(["event": "stage", "id": id, "clip": index, "stage": stage])
            for s in 1...count {
                if isCancelled() {
                    abort()
                    return
                }
                if stepDelayMs > 0 { usleep(useconds_t(stepDelayMs * 1000)) }
                emit(["event": "step", "id": id, "clip": index, "stage": stage, "step": s, "steps": count,
                      "seconds": Double(stepDelayMs) / 1000.0])
                if preview {
                    let overall = (stage == "refine" ? denoiseSteps : 0) + s
                    let p = previewDir.appendingPathComponent("preview-\(index)-\(overall).jpg").path
                    writeTinyJPEG(to: p, width: 16, height: 16, seed: seed &+ UInt64(overall))
                    emit(["event": "preview", "id": id, "clip": index, "step": overall, "steps": denoiseSteps + refineSteps, "path": p])
                }
                if mode == "sigkill_mid" && index == 0 && stage == "denoise" && s == 1 { kill(getpid(), SIGKILL) }
                if mode == "sigkill_once", let marker = markerFile, !FileManager.default.fileExists(atPath: marker) {
                    try? Data("killed".utf8).write(to: URL(fileURLWithPath: marker))
                    kill(getpid(), SIGKILL)
                }
            }
        }
        if isCancelled() {
            abort()
            return
        }
        if wantsAudio { emit(["event": "stage", "id": id, "clip": index, "stage": "audio"]) }
        emit(["event": "stage", "id": id, "clip": index, "stage": "decode"])
        emit(["event": "stage", "id": id, "clip": index, "stage": "write"])
        let scale = min(1.0, 128.0 / Double(max(width, height, 1)))
        let w = max(64, Int(Double(width) * scale) / 16 * 16)
        let h = max(64, Int(Double(height) * scale) / 16 * 16)
        do {
            try? FileManager.default.createDirectory(atPath: (out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try writeMP4(to: URL(fileURLWithPath: out + ".part"), width: w, height: h, frames: min(frames, 12), fps: fps, seed: seed, audio: wantsAudio)
            try? FileManager.default.removeItem(atPath: out)
            try FileManager.default.moveItem(atPath: out + ".part", toPath: out)
        } catch {
            try? FileManager.default.removeItem(atPath: out + ".part")
            cleanupPreview()
            emit(["event": "error", "id": id, "code": "internal", "message": "\(error)", "completed": completed])
            return
        }
        if let posterPath { writeTinyJPEG(to: posterPath, width: w, height: h, seed: seed) }
        completed.append(index)
        var clipEvent: [String: Any] = ["event": "clip", "id": id, "clip": index, "seed": NSNumber(value: seed), "out": out,
                                        "seconds": Date().timeIntervalSince(clipStart), "frames": frames, "hasAudio": wantsAudio]
        var entry: [String: Any] = ["clip": index, "seed": NSNumber(value: seed), "out": out, "frames": frames, "hasAudio": wantsAudio]
        if let posterPath {
            clipEvent["poster"] = posterPath
            entry["poster"] = posterPath
        }
        if let v = contentFilterVerdict(obj, seed: seed) { clipEvent["contentFilter"] = v; entry["contentFilter"] = v }
        finished.append(entry)
        if env["FAKE_ENGINE_NO_POSTER_FILES"] == "1", let posterPath { try? FileManager.default.removeItem(atPath: posterPath) }
        if env["FAKE_ENGINE_SKIP_CLIP_EVENTS"] != "1" { emit(clipEvent) }
        if let n = Int(env["FAKE_ENGINE_KILL_AFTER_CLIPS"] ?? ""), completed.count == n { kill(getpid(), SIGKILL) }
    }
    cleanupPreview()
    emit(["event": "done", "id": id, "seconds": Date().timeIntervalSince(started), "peakMemoryGB": 44.5, "width": width, "height": height,
          "frames": frames, "fps": fps, "clips": finished])
}

/// The `wan22` `generate` of PROTOCOL.md: validation, events (encode / denoise steps / decode / write, no sound, no preview, no `resident`), files.
/// The variant is read from the job's model id (`...i2v-a14b...`: multiples of 16, first frame required; otherwise TI2V-5B: multiples of 32).
func runWan(_ obj: [String: Any]) {
    let id = (obj["id"] as? String) ?? "unknown"
    func invalid(_ message: String) { emit(["event": "error", "id": id, "code": "invalid", "message": message]) }
    for key in ["audio", "lastFrame", "videoDecoder", "init", "loras", "sampler", "preset", "variant", "minArea", "images"] where obj[key] != nil {
        invalid("\(key) is not supported by family wan22")
        return
    }
    let modelId = (((obj["weights"] as? [String: Any])?["models"] as? [[String: Any]])?.first?["modelId"] as? String) ?? ""
    let i2v = modelId.contains("i2v-a14b")
    let r2v = modelId.contains("skyreels")      // SkyReels V3 R2V: references (1...4) instead of a first frame, the 16 grid
    let references = obj["references"] as? [String]
    if obj["references"] != nil && (references == nil || !r2v || !(1...4).contains(references!.count)) { invalid("references must be 1...4 image paths and only SkyReels R2V takes them"); return }
    if r2v && references == nil { invalid("skyreels-v3-r2v needs 1 to 4 reference images"); return }
    if let refs = references { for p in refs where !p.hasPrefix("/") || !FileManager.default.fileExists(atPath: p) { invalid("reference is not absolute or does not exist: \(p)"); return } }
    if r2v && obj["firstFrame"] != nil { invalid("skyreels-v3-r2v takes reference images, not a first frame"); return }
    guard let prompt = obj["prompt"] as? String, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { invalid("prompt is empty"); return }
    let multiple = i2v || r2v ? 16 : 32
    guard let width = obj["width"] as? Int, let height = obj["height"] as? Int, width > 0, height > 0, width % multiple == 0, height % multiple == 0 else {
        invalid("width and height must be positive multiples of \(multiple)")
        return
    }
    guard let frames = obj["frames"] as? Int, frames >= 5, (frames - 1) % 4 == 0 else { invalid("frames must be 4k+1 (>= 5)"); return }
    guard let fps = obj["fps"] as? Int, (1...120).contains(fps) else { invalid("fps must be in 1...120"); return }
    let lightning = (obj["lightning"] as? Bool) ?? false
    if lightning && (obj["steps"] != nil || obj["guidance"] != nil) { invalid("Lightning has a fixed 4-step schedule: steps and guidance are not allowed"); return }
    if lightning && !i2v { invalid("Lightning exists for the A14B models only"); return }
    var steps = 30
    if let s = obj["steps"] { guard let n = s as? Int, (1...100).contains(n) else { invalid("steps must be 1...100"); return }; steps = n }
    if lightning { steps = 4 }
    let firstFrame = obj["firstFrame"] as? String
    if let p = firstFrame, !p.hasPrefix("/") || !FileManager.default.fileExists(atPath: p) { invalid("firstFrame is not absolute or does not exist: \(p)"); return }
    if i2v && firstFrame == nil { invalid("i2v-a14b needs a first-frame image"); return }
    guard let clips = obj["clips"] as? [[String: Any]], (1...8).contains(clips.count) else { invalid("clips must hold 1...8 entries"); return }
    var seen = Set<String>()
    for c in clips {
        guard let out = c["out"] as? String, out.hasPrefix("/"), out.hasSuffix(".mp4"), seen.insert(out).inserted else { invalid("bad clip out path"); return }
        if let p = c["poster"] as? String { guard p.hasPrefix("/"), p.hasSuffix(".jpg"), seen.insert(p).inserted else { invalid("bad clip poster path"); return } }
    }
    if mode == "fail" { emit(["event": "error", "id": id, "code": errorCode, "message": errorMessage]); return }
    let started = Date()
    func isCancelled() -> Bool { cond.lock(); defer { cond.unlock() }; return cancelRequested && mode != "ignore_cancel" }
    var finished: [[String: Any]] = []
    var completed: [Int] = []
    for (index, clip) in clips.enumerated() {
        let seed = (clip["seed"] as? NSNumber)?.uint64Value ?? UInt64(index + 1)
        let out = clip["out"] as! String
        let posterPath = clip["poster"] as? String
        let clipStart = Date()
        if index == 0 { for c in ["text_encoder", "vae", "transformer"] { emit(["event": "loading", "id": id, "component": c]); emit(["event": "loaded", "id": id, "component": c, "seconds": 0.01]) } }
        emit(["event": "stage", "id": id, "clip": index, "stage": "encode"])
        emit(["event": "stage", "id": id, "clip": index, "stage": "denoise"])
        for s in 1...steps {
            if isCancelled() { emit(["event": "cancelled", "id": id, "completed": completed]); return }
            if stepDelayMs > 0 { usleep(useconds_t(stepDelayMs * 1000)) }
            emit(["event": "step", "id": id, "clip": index, "stage": "denoise", "step": s, "steps": steps, "seconds": Double(stepDelayMs) / 1000.0])
        }
        emit(["event": "stage", "id": id, "clip": index, "stage": "decode"])
        emit(["event": "stage", "id": id, "clip": index, "stage": "write"])
        let scale = min(1.0, 128.0 / Double(max(width, height, 1)))
        let w = max(64, Int(Double(width) * scale) / 16 * 16), h = max(64, Int(Double(height) * scale) / 16 * 16)
        do {
            try? FileManager.default.createDirectory(atPath: (out as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try writeMP4(to: URL(fileURLWithPath: out + ".part"), width: w, height: h, frames: min(frames, 12), fps: fps, seed: seed, audio: false)
            try? FileManager.default.removeItem(atPath: out)
            try FileManager.default.moveItem(atPath: out + ".part", toPath: out)
        } catch {
            try? FileManager.default.removeItem(atPath: out + ".part")
            emit(["event": "error", "id": id, "code": "internal", "message": "\(error)", "completed": completed])
            return
        }
        if let posterPath { writeTinyJPEG(to: posterPath, width: w, height: h, seed: seed) }
        completed.append(index)
        var clipEvent: [String: Any] = ["event": "clip", "id": id, "clip": index, "seed": NSNumber(value: seed), "out": out, "seconds": Date().timeIntervalSince(clipStart), "frames": frames, "hasAudio": false]
        var entry: [String: Any] = ["clip": index, "seed": NSNumber(value: seed), "out": out, "frames": frames, "hasAudio": false]
        if let posterPath { clipEvent["poster"] = posterPath; entry["poster"] = posterPath }
        if let v = contentFilterVerdict(obj, seed: seed) { clipEvent["contentFilter"] = v; entry["contentFilter"] = v }
        finished.append(entry)
        emit(clipEvent)
    }
    emit(["event": "done", "id": id, "seconds": Date().timeIntervalSince(started), "peakMemoryGB": 19.7, "width": width, "height": height, "frames": frames, "fps": fps, "clips": finished])
}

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
            if strayBusy { emit(["event": "error", "code": "busy", "message": "stray busy"]) }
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

        case "check":
            // ADR 0008 re-check of held outputs: FAKE_ENGINE_CHECK_MODE = clean (default) | flag | error | busy.
            appendRequestLog(line)
            let reqID = obj["id"] as? String
            cond.lock(); let isBusy = busy; cond.unlock()
            if isBusy || env["FAKE_ENGINE_CHECK_MODE"] == "busy" {
                var payload: [String: Any] = ["event": "error", "code": "busy", "message": "engine is busy"]
                if let reqID { payload["id"] = reqID }
                emit(payload)
            } else {
                let mode = env["FAKE_ENGINE_CHECK_MODE"] ?? "clean"
                let files = (obj["files"] as? [[String: Any]]) ?? []
                let results: [[String: Any]] = files.map { f in
                    let verdict: [String: Any]
                    switch mode {
                    case "flag": verdict = ["score": 0.93, "flagged": true]
                    case "error": verdict = ["error": "scripted classifier failure"]
                    default: verdict = ["score": 0.02, "flagged": false]
                    }
                    return ["path": f["path"] as? String ?? "", "contentFilter": verdict]
                }
                emit(["event": "checked", "id": reqID ?? "", "results": results])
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
            let honour = mode != "ignore_cancel" && busy && activeID == targetID
            if honour && cancelDelayMs == 0 {
                cancelRequested = true
            }
            cond.unlock()
            if honour && cancelDelayMs > 0 {
                Thread.detachNewThread {
                    usleep(useconds_t(cancelDelayMs * 1000))
                    cond.lock()
                    if busy, activeID == targetID { cancelRequested = true }
                    cond.unlock()
                }
            }

        case "unload":
            if unloadBusy {
                emit(["event": "error", "code": "busy", "message": "busy"])
                continue
            }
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
    while pendingGenerate == nil && pendingConvert == nil && pendingRewrite == nil && !pendingUnload && !quitRequested {
        cond.wait()
    }
    if pendingGenerate == nil && pendingConvert == nil && pendingRewrite == nil && !pendingUnload && quitRequested {
        cond.unlock()
        break
    }
    let gen = pendingGenerate
    pendingGenerate = nil
    let conv = pendingConvert
    pendingConvert = nil
    let rw = pendingRewrite
    pendingRewrite = nil
    let doUnload = pendingUnload
    pendingUnload = false
    cond.unlock()

    if doUnload {
        if loadedFamily != nil { emit(["event": "resident", "model": NSNull(), "activeGB": 0.0, "reason": "unload"]) }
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
            if target == "ideogram46" {
                let caption = rewriteCustomOutput ?? """
                {"high_level_description":"A rich editorial scene of \(prompt) in warm natural light.","style_description":{"aesthetics":"clean natural photography","lighting":"soft daylight","photo":"50mm lens","medium":"photograph"},"compositional_deconstruction":{"background":"A softly blurred studio backdrop.","elements":[{"type":"obj","desc":"The main subject of \(prompt)."}]}}
                """
                payload["caption"] = caption
            } else {
                payload["prompt"] = rewriteCustomOutput ?? "Enhanced: \(prompt), warm morning light, rich textures and shallow depth of field."
            }
            emit(payload)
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
        if mode == "hang" {
            while true {
                cond.lock()
                let q = quitRequested
                cond.unlock()
                if q { break }
                usleep(20_000)
            }
        } else if convertMode == "fail" {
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
    } else if let obj = gen, (obj["family"] as? String) == "ltx25" {
        runLTX(obj)
    } else if let obj = gen, (obj["family"] as? String) == "wan22" {
        runWan(obj)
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
                emit(["event": "resident", "model": "\(family)-q8", "activeGB": 1.0,
                      "reason": loadedFamily == nil ? "load" : "model_change"])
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
                var imageEvent: [String: Any] = [
                    "event": "image",
                    "id": id,
                    "image": imgIdx,
                    "seed": NSNumber(value: seed),
                    "out": out,
                    "seconds": 0.05,
                ]
                if let v = contentFilterVerdict(obj, seed: seed) { imageEvent["contentFilter"] = v }
                emit(imageEvent)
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
