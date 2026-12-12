import Darwin
import Foundation

// MARK: - Protocol Event Types (PROTOCOL.md v1)

public enum EngineComponent: String, Codable, Equatable, Sendable {
    case textEncoder = "text_encoder"
    case transformer = "transformer"
    case vae = "vae"
    case rewriter = "rewriter"
    /// `ltx25` only.
    case audioVAE = "audio_vae"
    case upscaler = "upscaler"
}

public enum EngineStage: String, Codable, Equatable, Sendable {
    case encode = "encode"
    case denoise = "denoise"
    case decode = "decode"
    /// `ltx25` only (its stages: encode, denoise, upscale, refine, audio, decode, write).
    case upscale = "upscale"
    case refine = "refine"
    case audio = "audio"
    case write = "write"
}

/// One finished clip of `done.clips[]` (`PROTOCOL.md` `ltx25`).
public struct EngineClipResult: Equatable, Sendable {
    public var clip: Int
    public var seed: UInt64
    public var out: String
    public var poster: String?
    public var frames: Int
    public var hasAudio: Bool
    /// ADR 0008: the content filter's verdict on the clip (nil when the request did not ask for one).
    public var contentFilter: EngineFilterVerdict?

    public init(clip: Int, seed: UInt64, out: String, poster: String? = nil, frames: Int, hasAudio: Bool,
                contentFilter: EngineFilterVerdict? = nil) {
        self.clip = clip; self.seed = seed; self.out = out; self.poster = poster; self.frames = frames; self.hasAudio = hasAudio
        self.contentFilter = contentFilter
    }
}

public enum EngineErrorCode: String, Codable, Equatable, Sendable {
    case busy = "busy"
    case invalid = "invalid"
    case weights = "weights"
    case `internal` = "internal"
}

/// One file's verdict in a `checked` event (the answer to `check`: re-scoring outputs the app held).
public struct EngineCheckResult: Equatable, Sendable {
    public var path: String
    public var verdict: EngineFilterVerdict
    public init(path: String, verdict: EngineFilterVerdict) { self.path = path; self.verdict = verdict }
}

/// A file for `check`: an image, or a clip when `frames` is set.
public struct EngineCheckFile: Equatable, Sendable {
    public var path: String
    public var frames: Int?
    public var fps: Int?
    public init(path: String, frames: Int? = nil, fps: Int? = nil) { self.path = path; self.frames = frames; self.fps = fps }
}

/// Every event defined by `src/engine/PROTOCOL.md`.
public enum EngineEvent: Equatable, Sendable {
    case ready(protocolVersion: Int, pid: Int32, families: [String])
    case loading(id: String, component: EngineComponent)
    case loaded(id: String, component: EngineComponent, seconds: Double)
    case stage(id: String, stage: EngineStage)
    case step(id: String, image: Int, step: Int, steps: Int, seconds: Double)
    case preview(id: String, image: Int, step: Int, steps: Int, path: String)
    /// `contentFilter`: the classifier's verdict, present when the request carried a `contentFilter` object (ADR 0008).
    case image(id: String, image: Int, seed: UInt64, out: String, seconds: Double, contentFilter: EngineFilterVerdict? = nil)
    case done(id: String, width: Int, height: Int, seconds: Double, peakMemoryGB: Double)
    case rewriteDone(
        id: String,
        prompt: String?,
        caption: String?,
        seconds: Double,
        peakMemoryGB: Double,
        promptTokens: Int,
        generationTokens: Int,
        retried: Bool
    )
    /// `check` answer: one verdict per file asked, in order.
    case checked(id: String, results: [EngineCheckResult])
    case convertProgress(id: String, component: String, tensor: Int, tensors: Int, bytesWritten: Int64)
    case converted(id: String, out: String, bytes: Int64, seconds: Double, peakMemoryGB: Double)
    case cancelled(id: String, completed: [Int])
    case error(id: String?, code: EngineErrorCode, message: String, completed: [Int])
    case unloaded
    // `ltx25` (video) events: they carry a `clip` index where the image families carry `image`.
    case clipStage(id: String, clip: Int, stage: EngineStage)
    /// `step` is 1-based inside `stage` (`denoise` 1...8, `refine` 1...3), `steps` is that stage's count.
    case clipStep(id: String, clip: Int, stage: EngineStage, step: Int, steps: Int, seconds: Double)
    /// `step` / `steps` are overall (1...11).
    case clipPreview(id: String, clip: Int, step: Int, steps: Int, path: String)
    case clip(
        id: String, clip: Int, seed: UInt64, out: String, poster: String?, seconds: Double, frames: Int, hasAudio: Bool,
        contentFilter: EngineFilterVerdict? = nil
    )
    case videoDone(
        id: String, width: Int, height: Int, frames: Int, fps: Int, seconds: Double, peakMemoryGB: Double, clips: [EngineClipResult]
    )
    /// The resident generation family changed (`model` = `"<family>-q<bits>"` or nil, `reason`: load | unload | model_change | memory_pressure).
    case resident(model: String?, activeGB: Double, reason: String)
}

public enum EngineEventParser {
    public static func parse(_ line: String) -> EngineEvent? {
        guard line.hasPrefix("{"),
              let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let eventName = obj["event"] as? String
        else {
            return nil
        }

        switch eventName {
        case "checked":
            guard let id = obj["id"] as? String, let raw = obj["results"] as? [[String: Any]] else { return nil }
            let results = raw.compactMap { r -> EngineCheckResult? in
                guard let path = r["path"] as? String, let v = EngineFilterVerdict.parse(r["contentFilter"]) else { return nil }
                return EngineCheckResult(path: path, verdict: v)
            }
            return .checked(id: id, results: results)

        case "ready":
            guard let proto = intValue(obj["protocol"]),
                  let pid = intValue(obj["pid"]),
                  let families = obj["families"] as? [String]
            else { return nil }
            return .ready(protocolVersion: proto, pid: Int32(pid), families: families)

        case "loading":
            guard let id = obj["id"] as? String,
                  let compRaw = obj["component"] as? String,
                  let comp = EngineComponent(rawValue: compRaw)
            else { return nil }
            return .loading(id: id, component: comp)

        case "loaded":
            guard let id = obj["id"] as? String,
                  let compRaw = obj["component"] as? String,
                  let comp = EngineComponent(rawValue: compRaw),
                  let seconds = doubleValue(obj["seconds"])
            else { return nil }
            return .loaded(id: id, component: comp, seconds: seconds)

        case "stage":
            guard let id = obj["id"] as? String,
                  let stageRaw = obj["stage"] as? String,
                  let stage = EngineStage(rawValue: stageRaw)
            else { return nil }
            if let clip = intValue(obj["clip"]) { return .clipStage(id: id, clip: clip, stage: stage) }
            return .stage(id: id, stage: stage)

        case "step":
            if let id = obj["id"] as? String, let clip = intValue(obj["clip"]),
               let stageRaw = obj["stage"] as? String, let stage = EngineStage(rawValue: stageRaw),
               let step = intValue(obj["step"]), let steps = intValue(obj["steps"]) {
                return .clipStep(id: id, clip: clip, stage: stage, step: step, steps: steps, seconds: doubleValue(obj["seconds"]) ?? 0)
            }
            guard let id = obj["id"] as? String,
                  let image = intValue(obj["image"]),
                  let step = intValue(obj["step"]),
                  let steps = intValue(obj["steps"]),
                  let seconds = doubleValue(obj["seconds"])
            else { return nil }
            return .step(id: id, image: image, step: step, steps: steps, seconds: seconds)

        case "preview":
            if let id = obj["id"] as? String, let clip = intValue(obj["clip"]),
               let step = intValue(obj["step"]), let steps = intValue(obj["steps"]), let path = obj["path"] as? String {
                return .clipPreview(id: id, clip: clip, step: step, steps: steps, path: path)
            }
            guard let id = obj["id"] as? String,
                  let image = intValue(obj["image"]),
                  let step = intValue(obj["step"]),
                  let steps = intValue(obj["steps"]),
                  let path = obj["path"] as? String
            else { return nil }
            return .preview(id: id, image: image, step: step, steps: steps, path: path)

        case "image":
            guard let id = obj["id"] as? String,
                  let image = intValue(obj["image"]),
                  let seed = uint64Value(obj["seed"]),
                  let out = obj["out"] as? String,
                  let seconds = doubleValue(obj["seconds"])
            else { return nil }
            return .image(id: id, image: image, seed: seed, out: out, seconds: seconds, contentFilter: EngineFilterVerdict.parse(obj["contentFilter"]))

        case "clip":
            guard let id = obj["id"] as? String,
                  let clip = intValue(obj["clip"]),
                  let seed = uint64Value(obj["seed"]),
                  let out = obj["out"] as? String,
                  let frames = intValue(obj["frames"])
            else { return nil }
            return .clip(
                id: id, clip: clip, seed: seed, out: out, poster: obj["poster"] as? String,
                seconds: doubleValue(obj["seconds"]) ?? 0, frames: frames, hasAudio: (obj["hasAudio"] as? Bool) ?? false,
                contentFilter: EngineFilterVerdict.parse(obj["contentFilter"])
            )

        case "resident":
            return .resident(
                model: obj["model"] as? String, activeGB: doubleValue(obj["activeGB"]) ?? 0, reason: (obj["reason"] as? String) ?? ""
            )

        case "done":
            guard let id = obj["id"] as? String,
                  let seconds = doubleValue(obj["seconds"]),
                  let peakMemoryGB = doubleValue(obj["peakMemoryGB"])
            else { return nil }
            if obj["prompt"] != nil || obj["caption"] != nil {
                let prompt = obj["prompt"] as? String
                let caption = obj["caption"] as? String
                let promptTokens = intValue(obj["promptTokens"]) ?? 0
                let genTokens = intValue(obj["generationTokens"]) ?? 0
                let retried = (obj["retried"] as? Bool) ?? false
                return .rewriteDone(
                    id: id,
                    prompt: prompt,
                    caption: caption,
                    seconds: seconds,
                    peakMemoryGB: peakMemoryGB,
                    promptTokens: promptTokens,
                    generationTokens: genTokens,
                    retried: retried
                )
            }
            guard let width = intValue(obj["width"]),
                  let height = intValue(obj["height"])
            else { return nil }
            if let frames = intValue(obj["frames"]), let fps = intValue(obj["fps"]) {
                let clips: [EngineClipResult] = ((obj["clips"] as? [[String: Any]]) ?? []).compactMap { c in
                    guard let clip = intValue(c["clip"]), let seed = uint64Value(c["seed"]), let out = c["out"] as? String,
                          let f = intValue(c["frames"])
                    else { return nil }
                    return EngineClipResult(
                        clip: clip, seed: seed, out: out, poster: c["poster"] as? String, frames: f, hasAudio: (c["hasAudio"] as? Bool) ?? false,
                        contentFilter: EngineFilterVerdict.parse(c["contentFilter"])
                    )
                }
                return .videoDone(
                    id: id, width: width, height: height, frames: frames, fps: fps,
                    seconds: seconds, peakMemoryGB: peakMemoryGB, clips: clips
                )
            }
            return .done(id: id, width: width, height: height, seconds: seconds, peakMemoryGB: peakMemoryGB)

        case "convert_progress":
            guard let id = obj["id"] as? String,
                  let component = obj["component"] as? String,
                  let tensor = intValue(obj["tensor"]),
                  let tensors = intValue(obj["tensors"]),
                  let bytesWritten = int64Value(obj["bytesWritten"])
            else { return nil }
            return .convertProgress(
                id: id,
                component: component,
                tensor: tensor,
                tensors: tensors,
                bytesWritten: bytesWritten
            )

        case "converted":
            guard let id = obj["id"] as? String,
                  let out = obj["out"] as? String,
                  let bytes = int64Value(obj["bytes"]),
                  let seconds = doubleValue(obj["seconds"]),
                  let peakMemoryGB = doubleValue(obj["peakMemoryGB"])
            else { return nil }
            return .converted(id: id, out: out, bytes: bytes, seconds: seconds, peakMemoryGB: peakMemoryGB)

        case "cancelled":
            guard let id = obj["id"] as? String else { return nil }
            let completed = intArrayValue(obj["completed"]) ?? []
            return .cancelled(id: id, completed: completed)

        case "error":
            guard let codeRaw = obj["code"] as? String,
                  let code = EngineErrorCode(rawValue: codeRaw),
                  let message = obj["message"] as? String
            else { return nil }
            let id = obj["id"] as? String
            let completed = intArrayValue(obj["completed"]) ?? []
            return .error(id: id, code: code, message: message, completed: completed)

        case "unloaded":
            return .unloaded

        default:
            return nil
        }
    }

    private static func intValue(_ raw: Any?) -> Int? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        return num.intValue
    }

    private static func int64Value(_ raw: Any?) -> Int64? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        return num.int64Value
    }

    private static func uint64Value(_ raw: Any?) -> UInt64? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        return num.uint64Value
    }

    private static func doubleValue(_ raw: Any?) -> Double? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        return num.doubleValue
    }

    private static func intArrayValue(_ raw: Any?) -> [Int]? {
        guard let arr = raw as? [Any] else { return nil }
        return arr.compactMap { intValue($0) }
    }
}

// MARK: - Outcome & Errors

public enum EngineStopReason: String, Equatable, Sendable {
    case requested
    case idle
    case died
}

/// The upstream files of a local conversion by upstream repo path (`PROTOCOL.md` `convert`): path → absolute file in the store's tmp.
public struct EngineConvertWeights: Codable, Equatable, Sendable {
    public var files: [String: String]

    public init(files: [String: String]) {
        self.files = files
    }
}

/// Wire payload for `PROTOCOL.md` `convert` request (`h3image` and `anima` only).
public struct EngineConvertRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var family: String
    public var modelId: String
    public var weights: EngineConvertWeights
    public var bits: Int
    public var out: String
    /// Recorded in the converter's `qis-model.json` (optional on the wire).
    public var sourceRepo: String?
    public var sourceRevision: String?

    public init(
        id: String,
        family: String,
        modelId: String,
        weights: EngineConvertWeights,
        bits: Int,
        out: String,
        sourceRepo: String? = nil,
        sourceRevision: String? = nil
    ) {
        self.cmd = "convert"
        self.id = id
        self.family = family
        self.modelId = modelId
        self.weights = weights
        self.bits = bits
        self.out = out
        self.sourceRepo = sourceRepo
        self.sourceRevision = sourceRevision
    }

    public func toJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}

public enum EngineConvertOutcome: Equatable, Sendable {
    case converted(out: String, bytes: Int64, seconds: Double, peakMemoryGB: Double)
    case cancelled
    case error(code: EngineErrorCode, message: String)
    case died(message: String, exitCode: Int32, signal: Int32?)
}

public enum EngineGenerateOutcome: Equatable, Sendable {
    case done(width: Int, height: Int, seconds: Double, peakMemoryGB: Double)
    case cancelled(completed: [Int])
    case error(code: EngineErrorCode, message: String, completed: [Int])
    case died(message: String, exitCode: Int32, signal: Int32?)
}

/// Wire payload for `PROTOCOL.md` `rewrite` request.
public struct EngineRewriteRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var weights: EngineWeights
    public var target: String
    public var prompt: String
    /// The clip length of a video target (`ltx25`), in seconds; omitted for images (PROTOCOL.md `durationSeconds`).
    public var durationSeconds: Double?
    /// `wan22` only: the subject comes from reference images the rewriter cannot see (SkyReels R2V); omitted when false
    /// (PROTOCOL.md `referenceSubject`).
    public var referenceSubject: Bool?

    public init(
        id: String,
        weights: EngineWeights,
        target: String,
        prompt: String,
        durationSeconds: Double? = nil,
        referenceSubject: Bool = false
    ) {
        self.durationSeconds = durationSeconds
        self.referenceSubject = referenceSubject ? true : nil
        self.cmd = "rewrite"
        self.id = id
        self.weights = weights
        self.target = target
        self.prompt = prompt
    }

    public func toJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}

public enum EngineRewriteOutcome: Equatable, Sendable {
    case done(
        text: String,
        seconds: Double,
        peakMemoryGB: Double,
        promptTokens: Int,
        generationTokens: Int,
        retried: Bool
    )
    case cancelled
    case error(code: EngineErrorCode, message: String)
    case died(message: String, exitCode: Int32, signal: Int32?)
}

public enum EngineHostError: Error, LocalizedError, Equatable {
    case pipeFailed(errno: Int32)
    case spawnFailed(path: String, errno: Int32, message: String)
    case readyTimeout(seconds: Double)
    case exitedBeforeReady(message: String)
    case writeFailed(message: String)
    case busy
    case protocolError(String)

    public var errorDescription: String? {
        switch self {
        case .pipeFailed(let err):
            return "pipe() failed: \(String(cString: strerror(err)))"
        case .spawnFailed(let path, _, let message):
            return "Cannot start engine (\(message)): \(path)"
        case .readyTimeout(let seconds):
            return "The engine did not become ready within \(String(format: "%.1f", seconds)) s"
        case .exitedBeforeReady(let message):
            return message
        case .writeFailed(let message):
            return message
        case .busy:
            return "The engine is already running a request"
        case .protocolError(let message):
            return message
        }
    }
}

// MARK: - EngineHost

/// Persistent `qis-engine --serve` host process (QVU `MLXServer` pattern).
///
/// Spawns the engine in its own process group (`POSIX_SPAWN_SETPGROUP`), speaks JSON lines on stdin/stdout,
/// appends stderr to `logs/engine.log`, waits for `ready`, serialises one request at a time, stops on idle,
/// lazily respawns on the next request after a death, and escalates `stop()` via
/// `quit` -> `quitGraceSeconds` (3 s) -> `killpg SIGTERM` -> `termGraceSeconds` (10 s) -> `killpg SIGKILL`.
public final class EngineHost: @unchecked Sendable {
    public static let defaultCancelGraceSeconds: Double = 10.0

    public struct Config: Sendable {
        public var executable: URL
        public var arguments: [String]
        public var logURL: URL?
        public var environment: [String: String]
        public var idleSeconds: Double
        public var idleCheckInterval: Double
        public var readyTimeoutSeconds: Double
        public var quitGraceSeconds: Double
        public var termGraceSeconds: Double
        /// How long a request may run on after the host sent its `cancel`; then the engine process is terminated.
        public var cancelGraceSeconds: Double

        public init(
            executable: URL,
            arguments: [String] = ["--serve"],
            logURL: URL? = nil,
            environment: [String: String] = [:],
            idleSeconds: Double = Double(Settings.defaultEngineIdleSeconds),
            idleCheckInterval: Double = 5.0,
            readyTimeoutSeconds: Double = 30.0,
            quitGraceSeconds: Double = 3.0,
            termGraceSeconds: Double = 10.0,
            cancelGraceSeconds: Double = EngineHost.defaultCancelGraceSeconds
        ) {
            self.executable = executable
            self.arguments = arguments
            self.logURL = logURL
            self.environment = environment
            self.idleSeconds = idleSeconds
            self.idleCheckInterval = idleCheckInterval
            self.readyTimeoutSeconds = readyTimeoutSeconds
            self.quitGraceSeconds = quitGraceSeconds
            self.termGraceSeconds = termGraceSeconds
            self.cancelGraceSeconds = cancelGraceSeconds
        }
    }

    private final class ChildSession: @unchecked Sendable {
        let pid: pid_t
        var stdinFD: Int32
        var isReady = false
        var families: [String] = []
        var stopRequested = false
        var stopReason: EngineStopReason = .died
        var readyWaiters: [CheckedContinuation<Void, Error>] = []

        let exitCondition = NSCondition()
        var exited = false
        var waitStatus: Int32 = 0

        init(pid: pid_t, stdinFD: Int32) {
            self.pid = pid
            self.stdinFD = stdinFD
        }

        func markExited(status: Int32) {
            exitCondition.lock()
            self.waitStatus = status
            self.exited = true
            exitCondition.broadcast()
            exitCondition.unlock()
        }

        func waitForExit(timeout: TimeInterval) -> Bool {
            let deadline = Date().addingTimeInterval(timeout)
            exitCondition.lock()
            defer { exitCondition.unlock() }
            while !exited {
                if !exitCondition.wait(until: deadline) {
                    return exited
                }
            }
            return true
        }

        func waitForExitIndefinitely() {
            exitCondition.lock()
            defer { exitCondition.unlock() }
            while !exited {
                exitCondition.wait()
            }
        }
    }

    private struct ActiveGenerate {
        let id: String
        let family: String
        let onEvent: (@Sendable (EngineEvent) -> Void)?
        let finish: (EngineGenerateOutcome) -> Void
        var cancelSent = false
    }

    private struct ActiveConvert {
        let id: String
        let family: String
        let onEvent: (@Sendable (EngineEvent) -> Void)?
        let finish: (EngineConvertOutcome) -> Void
        var cancelSent = false
    }

    private struct ActiveRewrite {
        let id: String
        let onEvent: (@Sendable (EngineEvent) -> Void)?
        let finish: (EngineRewriteOutcome) -> Void
        var cancelSent = false
    }

    private struct ActiveUnload {
        let finish: (Result<Void, Error>) -> Void
    }

    public let config: Config
    public var clock: @Sendable () -> Date = { Date() }
    /// Optional dynamic provider for idle timeout (e.g., reading `Settings.engineIdleSeconds`).
    public var idleSecondsProvider: (@Sendable () -> Double)?
    /// Called on a background thread when the child process terminates.
    public var onStop: (@Sendable (EngineStopReason) -> Void)?
    /// Further listeners of the same event (the model source ends the warm engine's store leases here).
    private var stopObservers: [@Sendable (EngineStopReason) -> Void] = []

    /// Calls `observer` (on a background thread) whenever the child process terminates, besides `onStop`.
    public func addStopObserver(_ observer: @escaping @Sendable (EngineStopReason) -> Void) {
        lock.withLock { stopObservers.append(observer) }
    }

    private func notifyStopped(_ reason: EngineStopReason) {
        onStop?(reason)
        let observers = lock.withLock { stopObservers }
        for o in observers { o(reason) }
    }

    private let lock = NSLock()
    private var session: ChildSession?
    private var activeGenerate: ActiveGenerate?
    private var activeConvert: ActiveConvert?
    private var activeRewrite: ActiveRewrite?
    private var activeUnload: ActiveUnload?
    /// Ids the caller asked to cancel before the request was registered with the host: the cancel is sent when it is.
    private var earlyCancels: Set<String> = []
    private var gpuSlotHeld = false
    private var gpuWaiters: [CheckedContinuation<Void, Never>] = []
    private var lastUse: Date = Date()
    private var idleTimer: DispatchSourceTimer?
    private var spawnCount = 0
    private var residentFamily: String?
    private var residentModelName: String?

    public init(config: Config) {
        self.config = config
    }

    deinit {
        stop(reason: .requested)
    }

    // MARK: - State

    public var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return session != nil
    }

    public var processID: pid_t? {
        lock.lock()
        defer { lock.unlock() }
        return session?.pid
    }

    public var isBusy: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeGenerate != nil
            || activeConvert != nil
            || activeRewrite != nil
            || activeUnload != nil
    }

    public var isConverting: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeConvert != nil
    }

    /// Acquires exclusive access to the GPU job slot (FIFO).
    /// Used by `GenerationQueue` and the conversion flow so a generation waits while a conversion runs
    /// and vice versa, while downloads run freely in parallel.
    public func acquireGPUSlot() async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let acquired: Bool = lock.withLock {
                if !gpuSlotHeld {
                    gpuSlotHeld = true
                    return true
                }
                gpuWaiters.append(cont)
                return false
            }
            if acquired {
                cont.resume()
            }
        }
    }

    /// Releases the exclusive GPU job slot and wakes the next FIFO waiter if any.
    public func releaseGPUSlot() {
        let next: CheckedContinuation<Void, Never>? = lock.withLock {
            if !gpuWaiters.isEmpty {
                return gpuWaiters.removeFirst()
            }
            gpuSlotHeld = false
            return nil
        }
        next?.resume()
    }

    public var starts: Int {
        lock.lock()
        defer { lock.unlock() }
        return spawnCount
    }

    public var readyFamilies: [String] {
        lock.lock()
        defer { lock.unlock() }
        return session?.families ?? []
    }

    /// The last `resident` event's model (`"ltx25-q8"`, `"krea2-q8"`), nil when the engine reported nothing resident or is not running.
    public var residentModel: String? {
        lock.lock()
        defer { lock.unlock() }
        return session != nil ? residentModelName : nil
    }

    public var loadedFamily: String? {
        lock.lock()
        defer { lock.unlock() }
        return session != nil ? residentFamily : nil
    }

    // MARK: - Lifecycle

    /// Ensures the engine process is running and has emitted its `ready` event.
    public func startIfNeeded() async throws {
        let (currentSession, alreadyReady): (ChildSession, Bool) = try lock.withLock {
            if let existing = session {
                return (existing, existing.isReady)
            }
            let spawned = try spawnLocked()
            return (spawned, false)
        }

        if alreadyReady {
            return
        }

        let timeout = config.readyTimeoutSeconds
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            enum Action {
                case ready
                case failed(Error)
                case wait
            }
            let action: Action = lock.withLock {
                if currentSession.isReady {
                    return .ready
                }
                if session !== currentSession {
                    if currentSession.exited {
                        let desc = Self.describeUnexpectedExit(waitStatus: currentSession.waitStatus)
                        return .failed(EngineHostError.exitedBeforeReady(message: desc.message))
                    } else {
                        return .failed(EngineHostError.exitedBeforeReady(message: "The engine stopped before becoming ready"))
                    }
                }
                currentSession.readyWaiters.append(cont)
                return .wait
            }
            switch action {
            case .ready:
                cont.resume()
                return
            case .failed(let err):
                cont.resume(throwing: err)
                return
            case .wait:
                break
            }

            DispatchQueue.global().asyncAfter(deadline: .now() + timeout) { [weak self, weak currentSession] in
                guard let self, let currentSession else { return }
                let timedOutWaiters: [CheckedContinuation<Void, Error>] = self.lock.withLock {
                    if self.session === currentSession && !currentSession.isReady && !currentSession.readyWaiters.isEmpty {
                        let list = currentSession.readyWaiters
                        currentSession.readyWaiters.removeAll()
                        return list
                    }
                    return []
                }
                if !timedOutWaiters.isEmpty {
                    self.stop(reason: .requested)
                    for w in timedOutWaiters {
                        w.resume(throwing: EngineHostError.readyTimeout(seconds: timeout))
                    }
                }
            }
        }
    }

    /// Sends one `generate` request and awaits its terminal outcome (`done`, `cancelled`, `error`, or `died`).
    public func generate(
        _ request: EngineGenerateRequest,
        onEvent: (@Sendable (EngineEvent) -> Void)? = nil
    ) async throws -> EngineGenerateOutcome {
        try await send(wire: try request.toJSONData(), id: request.id, family: request.family, onEvent: onEvent)
    }

    /// Sends one `ltx25` `generate` request (video: `clips`, not `images`); same lifecycle and outcomes as the image `generate`.
    /// `clip` / `stage` / `step` / `preview` events and `done.clips[]` arrive through `onEvent`.
    public func generate(
        _ request: EngineVideoRequest,
        onEvent: (@Sendable (EngineEvent) -> Void)? = nil
    ) async throws -> EngineGenerateOutcome {
        try await send(wire: try request.toJSONData(), id: request.id, family: request.family, onEvent: onEvent)
    }

    private func send(
        wire wireData: Data,
        id requestID: String,
        family requestFamily: String,
        onEvent: (@Sendable (EngineEvent) -> Void)?
    ) async throws -> EngineGenerateOutcome {
        try await startIfNeeded()

        return try await withCheckedThrowingContinuation { (cont: CheckedContinuation<EngineGenerateOutcome, Error>) in
            let fdResult: Result<Int32, Error> = lock.withLock {
                guard let activeSession = session, activeSession.isReady else {
                    return .failure(EngineHostError.writeFailed(message: "Engine is not running"))
                }
                guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else {
                    return .failure(EngineHostError.busy)
                }
                lastUse = clock()
                activeGenerate = ActiveGenerate(id: requestID, family: requestFamily, onEvent: onEvent) { outcome in
                    cont.resume(returning: outcome)
                }
                return .success(activeSession.stdinFD)
            }
            switch fdResult {
            case .failure(let err):
                cont.resume(throwing: err)
            case .success(let fd):
                if !writeLine(wireData, to: fd) {
                    let pending: ActiveGenerate? = lock.withLock {
                        let p = activeGenerate
                        activeGenerate = nil
                        lastUse = clock()
                        return p
                    }
                    pending?.finish(.died(message: "Failed to write request to engine stdin", exitCode: -1, signal: nil))
                } else {
                    sendEarlyCancel(id: requestID)
                }
            }
        }
    }

    /// Sends one `convert` request and awaits its terminal outcome (`converted`, `cancelled`, `error`, or `died`).
    public func convert(
        _ request: EngineConvertRequest,
        onEvent: (@Sendable (EngineEvent) -> Void)? = nil
    ) async throws -> EngineConvertOutcome {
        try await startIfNeeded()
        let wireData = try request.toJSONData()

        return try await withCheckedThrowingContinuation { (cont: CheckedContinuation<EngineConvertOutcome, Error>) in
            let fdResult: Result<Int32, Error> = lock.withLock {
                guard let activeSession = session, activeSession.isReady else {
                    return .failure(EngineHostError.writeFailed(message: "Engine is not running"))
                }
                guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else {
                    return .failure(EngineHostError.busy)
                }
                lastUse = clock()
                residentFamily = nil
                activeConvert = ActiveConvert(id: request.id, family: request.family, onEvent: onEvent) { outcome in
                    cont.resume(returning: outcome)
                }
                return .success(activeSession.stdinFD)
            }
            switch fdResult {
            case .failure(let err):
                cont.resume(throwing: err)
            case .success(let fd):
                if !writeLine(wireData, to: fd) {
                    let pending: ActiveConvert? = lock.withLock {
                        let p = activeConvert
                        activeConvert = nil
                        lastUse = clock()
                        return p
                    }
                    pending?.finish(.died(message: "Failed to write convert request to engine stdin", exitCode: -1, signal: nil))
                } else {
                    sendEarlyCancel(id: request.id)
                }
            }
        }
    }

    private final class CheckBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: [EngineCheckResult]?
        func set(_ v: [EngineCheckResult]) { lock.withLock { value = v } }
        func get() -> [EngineCheckResult]? { lock.withLock { value } }
    }

    /// Asks the engine to score files that already exist (`check`): the content filter's re-check of held outputs. Needs the engine
    /// idle (`EngineHostError.busy` otherwise) and shares the rewrite slot. One verdict per file, in order; a file the engine could not
    /// score gets `.failed`. Throws when the engine could not answer at all.
    public func checkContent(id: String, weights: String, threshold: Double? = nil, files: [EngineCheckFile]) async throws -> [EngineCheckResult] {
        try await startIfNeeded()
        var filter: [String: Any] = ["weights": weights]
        if let threshold { filter["threshold"] = threshold }
        let wire: [String: Any] = [
            "cmd": "check", "id": id, "contentFilter": filter,
            "files": files.map { f -> [String: Any] in
                var o: [String: Any] = ["path": f.path]
                if let n = f.frames { o["frames"] = n }
                if let n = f.fps { o["fps"] = n }
                return o
            },
        ]
        let wireData = try JSONSerialization.data(withJSONObject: wire, options: [.sortedKeys])
        let box = CheckBox()
        let outcome: EngineRewriteOutcome = try await withCheckedThrowingContinuation { cont in
            let fdResult: Result<Int32, Error> = lock.withLock {
                guard let activeSession = session, activeSession.isReady else {
                    return .failure(EngineHostError.writeFailed(message: "Engine is not running"))
                }
                guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else {
                    return .failure(EngineHostError.busy)
                }
                lastUse = clock()
                activeRewrite = ActiveRewrite(id: id, onEvent: { event in
                    if case .checked(_, let r) = event { box.set(r) }
                }) { outcome in cont.resume(returning: outcome) }
                return .success(activeSession.stdinFD)
            }
            switch fdResult {
            case .failure(let err):
                cont.resume(throwing: err)
            case .success(let fd):
                if !writeLine(wireData, to: fd) {
                    let pending: ActiveRewrite? = lock.withLock { let p = activeRewrite; activeRewrite = nil; lastUse = clock(); return p }
                    pending?.finish(.died(message: "Failed to write check request to engine stdin", exitCode: -1, signal: nil))
                }
            }
        }
        switch outcome {
        case .done:
            guard let results = box.get() else { throw EngineHostError.protocolError("check answered without results") }
            return results
        case .cancelled: throw EngineHostError.protocolError("check cancelled")
        case .error(let code, let message): throw EngineHostError.protocolError("\(code.rawValue): \(message)")
        case .died(let message, _, _): throw EngineHostError.protocolError(message)
        }
    }

    /// Sends one `rewrite` request and awaits its terminal outcome (`done`, `cancelled`, `error`, or `died`).
    public func rewrite(
        _ request: EngineRewriteRequest,
        onEvent: (@Sendable (EngineEvent) -> Void)? = nil
    ) async throws -> EngineRewriteOutcome {
        try await startIfNeeded()
        let wireData = try request.toJSONData()

        return try await withCheckedThrowingContinuation { (cont: CheckedContinuation<EngineRewriteOutcome, Error>) in
            let fdResult: Result<Int32, Error> = lock.withLock {
                guard let activeSession = session, activeSession.isReady else {
                    return .failure(EngineHostError.writeFailed(message: "Engine is not running"))
                }
                guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else {
                    return .failure(EngineHostError.busy)
                }
                lastUse = clock()
                activeRewrite = ActiveRewrite(id: request.id, onEvent: onEvent) { outcome in
                    cont.resume(returning: outcome)
                }
                return .success(activeSession.stdinFD)
            }
            switch fdResult {
            case .failure(let err):
                cont.resume(throwing: err)
            case .success(let fd):
                if !writeLine(wireData, to: fd) {
                    let pending: ActiveRewrite? = lock.withLock {
                        let p = activeRewrite
                        activeRewrite = nil
                        lastUse = clock()
                        return p
                    }
                    pending?.finish(.died(message: "Failed to write rewrite request to engine stdin", exitCode: -1, signal: nil))
                } else {
                    sendEarlyCancel(id: request.id)
                }
            }
        }
    }

    /// Sends cooperative `cancel` for the given request ID. When the request has not ended `config.cancelGraceSeconds` later,
    /// the engine process is stopped through the `stop` escalation and the request ends `cancelled` (`escalateCancel`).
    /// A cancel for an id the host does not know yet is kept and sent as soon as that request is registered.
    public func cancel(id: String) {
        enum Action { case none, send(ChildSession, Int32, arm: Bool) }
        let action: Action = lock.withLock {
            guard let s = session, s.stdinFD >= 0 else { return .none }
            var arm = false
            if activeGenerate?.id == id {
                arm = !activeGenerate!.cancelSent
                activeGenerate?.cancelSent = true
            } else if activeConvert?.id == id {
                arm = !activeConvert!.cancelSent
                activeConvert?.cancelSent = true
            } else if activeRewrite?.id == id {
                arm = !activeRewrite!.cancelSent
                activeRewrite?.cancelSent = true
            } else {
                earlyCancels.insert(id)
                return .none
            }
            return .send(s, s.stdinFD, arm: arm)
        }
        guard case .send(let s, let fd, let arm) = action else { return }
        writeCancel(id: id, to: fd)
        if arm {
            DispatchQueue.global().asyncAfter(deadline: .now() + config.cancelGraceSeconds) { [weak self] in
                self?.escalateCancel(id: id, session: s)
            }
        }
    }

    private func writeCancel(id: String, to fd: Int32) {
        guard let data = try? JSONSerialization.data(withJSONObject: ["cmd": "cancel", "id": id]) else { return }
        _ = writeLine(data, to: fd)
    }

    private func sendEarlyCancel(id: String) {
        let pending = lock.withLock { earlyCancels.remove(id) != nil }
        if pending { cancel(id: id) }
    }

    /// The grace period of a cancel is over: when `id` is still the active request on this very process, the engine is stopped
    /// (`quit`, SIGTERM to the group, SIGKILL) and the request ends `cancelled`. The next request spawns a fresh engine.
    private func escalateCancel(id: String, session s: ChildSession) {
        guard let stopping = detachForStop(reason: .requested, cancelling: id, ifSession: s) else { return }
        DispatchQueue.global().async { [config] in
            Self.escalateTermination(session: stopping, config: config)
        }
    }

    /// Sends `unload` to release all resident models and awaits `unloaded`.
    public func unload() async throws {
        enum PreCheck {
            case notRunning
            case busy
            case proceed
        }
        let pre: PreCheck = lock.withLock {
            guard let activeSession = session, activeSession.isReady else { return .notRunning }
            guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else { return .busy }
            return .proceed
        }
        switch pre {
        case .notRunning: return
        case .busy: throw EngineHostError.busy
        case .proceed: break
        }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            enum StartUnload {
                case notRunning
                case busy
                case writeFD(Int32)
            }
            let action: StartUnload = lock.withLock {
                guard let activeSession = session, activeSession.isReady else { return .notRunning }
                guard activeGenerate == nil, activeConvert == nil, activeRewrite == nil, activeUnload == nil else { return .busy }
                lastUse = clock()
                activeUnload = ActiveUnload { result in
                    cont.resume(with: result)
                }
                return .writeFD(activeSession.stdinFD)
            }
            switch action {
            case .notRunning:
                cont.resume()
            case .busy:
                cont.resume(throwing: EngineHostError.busy)
            case .writeFD(let fd):
                let data = Data("{\"cmd\":\"unload\"}".utf8)
                if !writeLine(data, to: fd) {
                    let pending: ActiveUnload? = lock.withLock {
                        let p = activeUnload
                        activeUnload = nil
                        lastUse = clock()
                        return p
                    }
                    pending?.finish(.failure(EngineHostError.writeFailed(message: "Failed to write unload to engine stdin")))
                }
            }
        }
    }

    /// Stops the engine with `quit` -> `quitGraceSeconds` (3 s) -> `killpg SIGTERM` -> `termGraceSeconds` (10 s) -> `killpg SIGKILL`.
    public func stop(reason: EngineStopReason = .requested) {
        guard let stoppingSession = detachForStop(reason: reason) else { return }
        DispatchQueue.global().async { [config] in
            Self.escalateTermination(session: stoppingSession, config: config)
        }
    }

    /// Stops the engine and awaits full process reaping (`waitpid`).
    public func stopAndWait(reason: EngineStopReason = .requested) async {
        guard let stoppingSession = detachForStop(reason: reason) else { return }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async { [config] in
                Self.escalateTermination(session: stoppingSession, config: config)
                cont.resume()
            }
        }
    }

    /// Evaluates idle timeout (called periodically by timer and directly by tests with a fake clock).
    public func checkIdle() {
        let limit = idleSecondsProvider?() ?? config.idleSeconds
        guard limit > 0 else { return }
        lock.lock()
        let shouldStop = session != nil
            && activeGenerate == nil
            && activeConvert == nil
            && activeRewrite == nil
            && activeUnload == nil
            && clock().timeIntervalSince(lastUse) >= limit
        lock.unlock()
        if shouldStop {
            stop(reason: .idle)
        }
    }

    // MARK: - Honest Death Labels

    /// Translates a POSIX `waitpid` status into a plain-English failure message.
    public static func describeUnexpectedExit(waitStatus: Int32) -> (message: String, exitCode: Int32, signal: Int32?) {
        let sig = waitStatus & 0x7f
        if sig == 0 {
            let code = (waitStatus >> 8) & 0xff
            return ("The engine exited unexpectedly (exit status \(code))", code, nil)
        } else {
            let code = 128 + sig
            let message: String
            switch sig {
            case SIGKILL:
                message = "The engine was killed by the system (out of memory?)"
            case SIGSEGV:
                message = "The engine crashed (segmentation fault, SIGSEGV)"
            case SIGABRT:
                message = "The engine aborted unexpectedly (SIGABRT)"
            case SIGBUS:
                message = "The engine crashed (bus error, SIGBUS)"
            case SIGTERM:
                message = "The engine was terminated externally (SIGTERM)"
            default:
                message = "The engine was terminated by signal \(sig)"
            }
            return (message, code, sig)
        }
    }

    // MARK: - Internals

    /// Detaches the current process (`ifSession`: only when it is that one; `cancelling`: the request with that id, which must still
    /// be active, ends `cancelled` instead of `died`; with no such request nothing is detached).
    private func detachForStop(reason: EngineStopReason, cancelling cancelID: String? = nil, ifSession expected: ChildSession? = nil) -> ChildSession? {
        lock.lock()
        guard let activeSession = session, expected == nil || expected === activeSession else {
            lock.unlock()
            return nil
        }
        if let cancelID, activeGenerate?.id != cancelID, activeConvert?.id != cancelID, activeRewrite?.id != cancelID {
            lock.unlock()
            return nil
        }
        activeSession.stopRequested = true
        activeSession.stopReason = reason
        let fd = activeSession.stdinFD
        activeSession.stdinFD = -1
        session = nil
        residentFamily = nil
        residentModelName = nil
        idleTimer?.cancel()
        idleTimer = nil

        let waiters = activeSession.readyWaiters
        activeSession.readyWaiters.removeAll()
        let gen = activeGenerate
        activeGenerate = nil
        let conv = activeConvert
        activeConvert = nil
        let rw = activeRewrite
        activeRewrite = nil
        let unl = activeUnload
        activeUnload = nil
        lock.unlock()

        if fd >= 0 {
            let quit = Data("{\"cmd\":\"quit\"}\n".utf8)
            _ = quit.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                return Darwin.write(fd, base, quit.count)
            }
            Darwin.close(fd)
        }

        for w in waiters {
            w.resume(throwing: EngineHostError.exitedBeforeReady(message: "The engine was stopped"))
        }
        if let gen {
            if gen.id == cancelID {
                gen.onEvent?(.cancelled(id: gen.id, completed: []))
                gen.finish(.cancelled(completed: []))
            } else {
                gen.finish(.died(message: "The engine was stopped", exitCode: 0, signal: nil))
            }
        }
        if let conv {
            if conv.id == cancelID {
                conv.onEvent?(.cancelled(id: conv.id, completed: []))
                conv.finish(.cancelled)
            } else {
                conv.finish(.died(message: "The engine was stopped", exitCode: 0, signal: nil))
            }
        }
        if let rw {
            if rw.id == cancelID {
                rw.onEvent?(.cancelled(id: rw.id, completed: []))
                rw.finish(.cancelled)
            } else {
                rw.finish(.died(message: "The engine was stopped", exitCode: 0, signal: nil))
            }
        }
        unl?.finish(.failure(EngineHostError.writeFailed(message: "The engine was stopped")))
        notifyStopped(reason)
        return activeSession
    }

    private static func escalateTermination(session: ChildSession, config: Config) {
        if session.waitForExit(timeout: config.quitGraceSeconds) {
            return
        }
        _ = killpg(session.pid, SIGTERM)
        if session.waitForExit(timeout: config.termGraceSeconds) {
            return
        }
        _ = killpg(session.pid, SIGKILL)
        session.waitForExitIndefinitely()
    }

    private func spawnLocked() throws -> ChildSession {
        var inPipe: [Int32] = [0, 0]
        var outPipe: [Int32] = [0, 0]
        guard pipe(&inPipe) == 0 else {
            throw EngineHostError.pipeFailed(errno: errno)
        }
        guard pipe(&outPipe) == 0 else {
            let err = errno
            Darwin.close(inPipe[0])
            Darwin.close(inPipe[1])
            throw EngineHostError.pipeFailed(errno: err)
        }

        // Prevent SIGPIPE from terminating the host when writing to a crashed child's stdin.
        _ = fcntl(inPipe[1], F_SETNOSIGPIPE, 1)

        var fa: posix_spawn_file_actions_t? = nil
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_adddup2(&fa, inPipe[0], STDIN_FILENO)
        posix_spawn_file_actions_adddup2(&fa, outPipe[1], STDOUT_FILENO)
        for fd in inPipe + outPipe {
            posix_spawn_file_actions_addclose(&fa, fd)
        }

        if let logURL = config.logURL {
            try? FileManager.default.createDirectory(
                at: logURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, logURL.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        }

        var attr: posix_spawnattr_t? = nil
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP))
        posix_spawnattr_setpgroup(&attr, 0)

        var env = ProcessInfo.processInfo.environment
        env["MLX_CONV_WINOGRAD"] = env["MLX_CONV_WINOGRAD"] ?? "0"
        for (k, v) in config.environment {
            env[k] = v
        }

        let args = [config.executable.path] + config.arguments
        let cArgs = args.map { strdup($0) } + [nil]
        let cEnv = env.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer {
            cArgs.forEach { free($0) }
            cEnv.forEach { free($0) }
        }

        var child: pid_t = 0
        let rc = posix_spawn(&child, config.executable.path, &fa, &attr, cArgs, cEnv)
        Darwin.close(inPipe[0])
        Darwin.close(outPipe[1])

        guard rc == 0 else {
            Darwin.close(inPipe[1])
            Darwin.close(outPipe[0])
            throw EngineHostError.spawnFailed(
                path: config.executable.path,
                errno: rc,
                message: String(cString: strerror(rc))
            )
        }

        let newSession = ChildSession(pid: child, stdinFD: inPipe[1])
        self.session = newSession
        self.spawnCount += 1
        self.lastUse = clock()

        let timer = DispatchSource.makeTimerSource(queue: .global())
        timer.schedule(deadline: .now() + config.idleCheckInterval, repeating: config.idleCheckInterval)
        timer.setEventHandler { [weak self] in
            self?.checkIdle()
        }
        self.idleTimer = timer
        timer.resume()

        let readFD = outPipe[0]
        Thread.detachNewThread { [weak self] in
            var buffer = Data()
            let chunkSize = 65536
            let chunk = UnsafeMutablePointer<UInt8>.allocate(capacity: chunkSize)
            defer { chunk.deallocate() }

            while true {
                let n = Darwin.read(readFD, chunk, chunkSize)
                if n < 0 {
                    if errno == EINTR { continue }
                    break
                }
                if n == 0 { break }
                buffer.append(chunk, count: n)
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let line = String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self)
                    buffer.removeSubrange(buffer.startIndex...nl)
                    self?.handleLine(line, from: newSession)
                }
            }
            if !buffer.isEmpty {
                let tail = String(decoding: buffer, as: UTF8.self)
                buffer.removeAll()
                self?.handleLine(tail, from: newSession)
            }
            Darwin.close(readFD)

            var status: Int32 = 0
            while waitpid(child, &status, 0) < 0 && errno == EINTR {}
            newSession.markExited(status: status)
            self?.handleProcessExit(session: newSession, status: status)
        }

        return newSession
    }

    private func handleLine(_ line: String, from sourceSession: ChildSession) {
        guard let event = EngineEventParser.parse(line) else { return }

        switch event {
        case .ready(_, _, let families):
            lock.lock()
            let waiters: [CheckedContinuation<Void, Error>]
            if session === sourceSession {
                sourceSession.isReady = true
                sourceSession.families = families
                lastUse = clock()
                waiters = sourceSession.readyWaiters
                sourceSession.readyWaiters.removeAll()
            } else {
                waiters = []
            }
            lock.unlock()
            for w in waiters {
                w.resume()
            }

        case .unloaded:
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            residentFamily = nil
            residentModelName = nil
            let pending = activeUnload
            activeUnload = nil
            lastUse = clock()
            lock.unlock()
            pending?.finish(.success(()))

        case .loading(let id, _),
             .loaded(let id, _, _):
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            if let pending = activeGenerate, pending.id == id {
                if case .loaded = event {
                    residentFamily = pending.family
                }
                lock.unlock()
                pending.onEvent?(event)
            } else if let pending = activeRewrite, pending.id == id {
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
            } else {
                lock.unlock()
            }

        case .stage(let id, _),
             .step(let id, _, _, _, _),
             .preview(let id, _, _, _, _),
             .image(let id, _, _, _, _, _),
             .clipStage(let id, _, _),
             .clipStep(let id, _, _, _, _, _),
             .clipPreview(let id, _, _, _, _),
             .clip(let id, _, _, _, _, _, _, _, _):
            lock.lock()
            guard session === sourceSession, let pending = activeGenerate, pending.id == id else {
                lock.unlock()
                return
            }
            lock.unlock()
            pending.onEvent?(event)

        case .resident(let model, _, _):
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            residentModelName = model
            residentFamily = model.flatMap { $0.split(separator: "-", maxSplits: 1).first.map(String.init) }
            let pending = activeGenerate
            lock.unlock()
            pending?.onEvent?(event)

        case .videoDone(let id, let width, let height, _, _, let seconds, let peakMemoryGB, _):
            lock.lock()
            guard session === sourceSession, let pending = activeGenerate, pending.id == id else { lock.unlock(); return }
            if residentModelName == nil { residentFamily = pending.family }
            activeGenerate = nil
            lastUse = clock()
            lock.unlock()
            pending.onEvent?(event)
            pending.finish(.done(width: width, height: height, seconds: seconds, peakMemoryGB: peakMemoryGB))

        case .done(let id, let width, let height, let seconds, let peakMemoryGB):
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            if let pending = activeGenerate, pending.id == id {
                residentFamily = pending.family
                activeGenerate = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.done(width: width, height: height, seconds: seconds, peakMemoryGB: peakMemoryGB))
            } else {
                lock.unlock()
            }

        case .checked(let id, _):
            lock.lock()
            guard session === sourceSession, let pending = activeRewrite, pending.id == id else {
                lock.unlock()
                return
            }
            activeRewrite = nil
            lastUse = clock()
            lock.unlock()
            pending.onEvent?(event)
            pending.finish(.done(text: "", seconds: 0, peakMemoryGB: 0, promptTokens: 0, generationTokens: 0, retried: false))

        case .rewriteDone(let id, let prompt, let caption, let seconds, let peakMemoryGB, let promptTokens, let generationTokens, let retried):
            lock.lock()
            guard session === sourceSession, let pending = activeRewrite, pending.id == id else {
                lock.unlock()
                return
            }
            activeRewrite = nil
            lastUse = clock()
            lock.unlock()
            pending.onEvent?(event)
            let text = caption ?? prompt ?? ""
            pending.finish(.done(
                text: text,
                seconds: seconds,
                peakMemoryGB: peakMemoryGB,
                promptTokens: promptTokens,
                generationTokens: generationTokens,
                retried: retried
            ))

        case .convertProgress(let id, _, _, _, _):
            lock.lock()
            guard session === sourceSession, let pending = activeConvert, pending.id == id else {
                lock.unlock()
                return
            }
            lastUse = clock()
            lock.unlock()
            pending.onEvent?(event)

        case .converted(let id, let out, let bytes, let seconds, let peakMemoryGB):
            lock.lock()
            guard session === sourceSession, let pending = activeConvert, pending.id == id else {
                lock.unlock()
                return
            }
            activeConvert = nil
            lastUse = clock()
            lock.unlock()
            pending.onEvent?(event)
            pending.finish(.converted(out: out, bytes: bytes, seconds: seconds, peakMemoryGB: peakMemoryGB))

        case .cancelled(let id, let completed):
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            if let pending = activeGenerate, pending.id == id {
                activeGenerate = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.cancelled(completed: completed))
            } else if let pending = activeConvert, pending.id == id {
                activeConvert = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.cancelled)
            } else if let pending = activeRewrite, pending.id == id {
                activeRewrite = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.cancelled)
            } else {
                lock.unlock()
            }

        case .error(let id, let code, let message, let completed):
            lock.lock()
            guard session === sourceSession else { lock.unlock(); return }
            if let id, let pending = activeGenerate, pending.id == id {
                activeGenerate = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.error(code: code, message: message, completed: completed))
            } else if let id, let pending = activeConvert, pending.id == id {
                activeConvert = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.error(code: code, message: message))
            } else if let id, let pending = activeRewrite, pending.id == id {
                activeRewrite = nil
                lastUse = clock()
                lock.unlock()
                pending.onEvent?(event)
                pending.finish(.error(code: code, message: message))
            } else if id == nil, let unloadPending = activeUnload {
                activeUnload = nil
                lastUse = clock()
                lock.unlock()
                unloadPending.finish(.failure(EngineHostError.protocolError("\(code.rawValue): \(message)")))
            } else {
                lock.unlock()
            }
        }
    }

    private func handleProcessExit(session exitedSession: ChildSession, status: Int32) {
        lock.lock()
        let wasCurrent = (session === exitedSession)
        let wasStopRequested = exitedSession.stopRequested
        var fdToClose: Int32 = -1
        var waiters: [CheckedContinuation<Void, Error>] = []
        var gen: ActiveGenerate?
        var conv: ActiveConvert?
        var rw: ActiveRewrite?
        var unl: ActiveUnload?

        if wasCurrent {
            session = nil
            residentFamily = nil
            residentModelName = nil
            idleTimer?.cancel()
            idleTimer = nil
            fdToClose = exitedSession.stdinFD
            exitedSession.stdinFD = -1
            waiters = exitedSession.readyWaiters
            exitedSession.readyWaiters.removeAll()
            gen = activeGenerate
            activeGenerate = nil
            conv = activeConvert
            activeConvert = nil
            rw = activeRewrite
            activeRewrite = nil
            unl = activeUnload
            activeUnload = nil
        }
        lock.unlock()

        if fdToClose >= 0 {
            Darwin.close(fdToClose)
        }

        guard wasCurrent else { return }

        let desc = Self.describeUnexpectedExit(waitStatus: status)
        for w in waiters {
            w.resume(throwing: EngineHostError.exitedBeforeReady(message: desc.message))
        }
        if let gen {
            gen.finish(.died(message: desc.message, exitCode: desc.exitCode, signal: desc.signal))
        }
        if let conv {
            conv.finish(.died(message: desc.message, exitCode: desc.exitCode, signal: desc.signal))
        }
        if let rw {
            rw.finish(.died(message: desc.message, exitCode: desc.exitCode, signal: desc.signal))
        }
        if let unl {
            unl.finish(.failure(EngineHostError.writeFailed(message: desc.message)))
        }
        if !wasStopRequested {
            notifyStopped(.died)
        }
    }

    private func writeLine(_ jsonData: Data, to fd: Int32) -> Bool {
        guard fd >= 0 else { return false }
        var payload = jsonData
        payload.append(0x0A)
        return payload.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            var written = 0
            while written < payload.count {
                let n = Darwin.write(fd, base.advanced(by: written), payload.count - written)
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                written += n
            }
            return true
        }
    }
}
