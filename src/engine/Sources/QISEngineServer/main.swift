import Foundation
import MLX
import QISEngine

private func printUsage() {
    fputs("Usage: qis-engine --serve [--idle-exit SEC] | qis-engine --self-check\n", stderr)
}

private struct ServerConfig {
    let idleExitSeconds: Double?
}

private func parseArgs(_ args: [String]) -> ServerConfig? {
    var sawServe = false
    var idleExit: Double?
    var i = 0
    while i < args.count {
        switch args[i] {
        case "--serve":
            if sawServe { return nil }
            sawServe = true
            i += 1
        case "--idle-exit":
            guard idleExit == nil, i + 1 < args.count,
                  let val = Double(args[i + 1]),
                  val.isFinite, val > 0
            else {
                return nil
            }
            idleExit = val
            i += 2
        default:
            return nil
        }
    }
    guard sawServe else { return nil }
    return ServerConfig(idleExitSeconds: idleExit)
}

enum WorkItem {
    case generate(GenerateRequest)
    case convert(ConvertRequest)
    case upscale(UpscaleRequest)
    case rewrite(RewriteRequest)
    case unload
    /// System memory pressure while idle: release every resident model, announce `resident`; no terminal event, no `unloaded`.
    case pressure
}

signal(SIGPIPE, SIG_IGN)
setvbuf(stderr, nil, _IOLBF, 0)

let args = Array(CommandLine.arguments.dropFirst())

// `--self-check`: resources a packaged engine needs at run time, no weights, no GPU. Exit 0 = healthy.
if args == ["--self-check"] {
    let problems = QISSelfCheck.run()
    for problem in problems { fputs("self-check FAILED: \(problem)\n", stderr) }
    if problems.isEmpty { print("self-check ok") }
    exit(problems.isEmpty ? 0 : 1)
}

// The per-run view directories (D9) live under the engine's temp directory; remove them on every exit path.
atexit { ViewDirectory.removeAll() }
private let config: ServerConfig
if let parsed = parseArgs(args) {
    config = parsed
} else {
    printUsage()
    exit(2)
}

if let metallibPath = ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"],
   FileManager.default.fileExists(atPath: metallibPath)
{
    GPU.metallib = URL(fileURLWithPath: metallibPath)
}

let writer = EventWriter()
let runner = EngineRunner(writer: writer)

let condition = NSCondition()
var busy = false
var activeRequestId: String?
var cancelRequested = false
var quitRequested = false
var pendingWork: WorkItem?
var lastActivity = Date()
let initialParent = getppid()

// Emit `ready` before reading anything from stdin.
writer.emitReady()

// Memory pressure from the system (`warning` / `critical`): the resident models go, whatever the family (image or video). Idle: now,
// as a work item (so it never races a request); busy: when the running request ends, before its terminal event.
var pressureWhileBusy = false
runner.consumePressure = {
    condition.lock()
    defer { condition.unlock() }
    let p = pressureWhileBusy
    pressureWhileBusy = false
    return p
}
// The engine is free BEFORE a generate's terminal event is written (a host that sends its next request on seeing `done` never gets
// `busy`): the runner calls this right before it emits the terminal event; the loop below then must not touch the state again.
var freedEarly = false
runner.freeEngine = {
    condition.lock()
    busy = false
    activeRequestId = nil
    cancelRequested = false
    lastActivity = Date()
    freedEarly = true
    condition.unlock()
}
let pressureSource = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global())
pressureSource.setEventHandler {
    logError("memory pressure: releasing resident models")
    condition.lock()
    if busy {
        pressureWhileBusy = true
        condition.unlock()
    } else {
        busy = true
        activeRequestId = nil
        pendingWork = .pressure
        lastActivity = Date()
        condition.broadcast()
        condition.unlock()
    }
}
pressureSource.resume()

// Reader thread: reads JSON-line requests from stdin.
Thread.detachNewThread {
    while let line = readLine(strippingNewline: true) {
        guard let data = line.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data),
              let obj = raw as? [String: Any],
              let cmd = obj["cmd"] as? String
        else {
            writer.emitError(id: nil, code: .invalid, message: "malformed JSON request")
            continue
        }

        switch cmd {
        case "generate":
            condition.lock()
            let currentlyBusy = busy
            condition.unlock()

            if currentlyBusy {
                let reqId = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                if let reqId {
                    writer.emitError(id: reqId, code: .busy, message: "engine is busy")
                } else {
                    writer.emitError(id: nil, code: .invalid, message: "generate requires a non-empty string field 'id'")
                }
                continue
            }

            do {
                let req = try RequestValidator.parseAndValidateGenerate(obj)
                condition.lock()
                if busy {
                    condition.unlock()
                    writer.emitError(id: req.id, code: .busy, message: "engine is busy")
                } else {
                    busy = true
                    activeRequestId = req.id
                    cancelRequested = false
                    pendingWork = .generate(req)
                    lastActivity = Date()
                    condition.broadcast()
                    condition.unlock()
                }
            } catch let err as RequestValidationError {
                writer.emitError(id: err.id, code: err.code, message: err.message)
            } catch {
                let reqId = obj["id"] as? String
                writer.emitError(id: reqId, code: .invalid, message: "\(error)")
            }

        case "convert":
            condition.lock()
            let currentlyBusyConvert = busy
            condition.unlock()

            if currentlyBusyConvert {
                let reqId = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                if let reqId {
                    writer.emitError(id: reqId, code: .busy, message: "engine is busy")
                } else {
                    writer.emitError(id: nil, code: .invalid, message: "convert requires a non-empty string field 'id'")
                }
                continue
            }

            do {
                let req = try RequestValidator.parseAndValidateConvert(obj)
                condition.lock()
                if busy {
                    condition.unlock()
                    writer.emitError(id: req.id, code: .busy, message: "engine is busy")
                } else {
                    busy = true
                    activeRequestId = req.id
                    cancelRequested = false
                    pendingWork = .convert(req)
                    lastActivity = Date()
                    condition.broadcast()
                    condition.unlock()
                }
            } catch let err as RequestValidationError {
                writer.emitError(id: err.id, code: err.code, message: err.message)
            } catch {
                let reqId = obj["id"] as? String
                writer.emitError(id: reqId, code: .invalid, message: "\(error)")
            }

        case "upscale":
            condition.lock()
            let currentlyBusyUpscale = busy
            condition.unlock()

            if currentlyBusyUpscale {
                let reqId = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                if let reqId {
                    writer.emitError(id: reqId, code: .busy, message: "engine is busy")
                } else {
                    writer.emitError(id: nil, code: .invalid, message: "upscale requires a non-empty string field 'id'")
                }
                continue
            }

            do {
                let req = try RequestValidator.parseAndValidateUpscale(obj)
                condition.lock()
                if busy {
                    condition.unlock()
                    writer.emitError(id: req.id, code: .busy, message: "engine is busy")
                } else {
                    busy = true
                    activeRequestId = req.id
                    cancelRequested = false
                    pendingWork = .upscale(req)
                    lastActivity = Date()
                    condition.broadcast()
                    condition.unlock()
                }
            } catch let err as RequestValidationError {
                writer.emitError(id: err.id, code: err.code, message: err.message)
            } catch {
                let reqId = obj["id"] as? String
                writer.emitError(id: reqId, code: .invalid, message: "\(error)")
            }

        case "rewrite":
            condition.lock()
            let currentlyBusyRewrite = busy
            condition.unlock()

            if currentlyBusyRewrite {
                let reqId = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                if let reqId {
                    writer.emitError(id: reqId, code: .busy, message: "engine is busy")
                } else {
                    writer.emitError(id: nil, code: .invalid, message: "rewrite requires a non-empty string field 'id'")
                }
                continue
            }

            do {
                let req = try RequestValidator.parseAndValidateRewrite(obj)
                condition.lock()
                if busy {
                    condition.unlock()
                    writer.emitError(id: req.id, code: .busy, message: "engine is busy")
                } else {
                    busy = true
                    activeRequestId = req.id
                    cancelRequested = false
                    pendingWork = .rewrite(req)
                    lastActivity = Date()
                    condition.broadcast()
                    condition.unlock()
                }
            } catch let err as RequestValidationError {
                writer.emitError(id: err.id, code: err.code, message: err.message)
            } catch {
                let reqId = obj["id"] as? String
                writer.emitError(id: reqId, code: .invalid, message: "\(error)")
            }

        case "cancel":
            guard let targetId = obj["id"] as? String, !targetId.isEmpty else {
                writer.emitError(id: nil, code: .invalid, message: "cancel requires a non-empty string field 'id'")
                continue
            }
            condition.lock()
            if busy, activeRequestId == targetId {
                cancelRequested = true
            }
            condition.unlock()

        case "unload":
            condition.lock()
            if busy {
                condition.unlock()
                writer.emitError(id: nil, code: .busy, message: "cannot unload while a request is running")
            } else {
                busy = true
                activeRequestId = nil
                pendingWork = .unload
                lastActivity = Date()
                condition.broadcast()
                condition.unlock()
            }

        case "quit":
            condition.lock()
            quitRequested = true
            if busy, activeRequestId != nil {
                cancelRequested = true
            }
            condition.broadcast()
            condition.unlock()
            return

        default:
            let reqId = obj["id"] as? String
            writer.emitError(id: reqId, code: .invalid, message: "unknown command '\(cmd)'")
        }
    }

    // EOF on stdin: host is gone; cancel any running request and exit cleanly.
    condition.lock()
    quitRequested = true
    if busy, activeRequestId != nil {
        cancelRequested = true
    }
    condition.broadcast()
    condition.unlock()
}

// Watchdog thread: polls getppid() every 2 s and enforces optional --idle-exit.
Thread.detachNewThread {
    let pollStep: TimeInterval = config.idleExitSeconds != nil ? 0.25 : 2.0
    var elapsedSinceParentCheck: TimeInterval = 0.0
    while true {
        Thread.sleep(forTimeInterval: pollStep)
        elapsedSinceParentCheck += pollStep

        if elapsedSinceParentCheck >= 2.0 {
            elapsedSinceParentCheck = 0.0
            let currentParent = getppid()
            if currentParent != initialParent || currentParent == 1 {
                exit(0)
            }
        }

        if let idleLimit = config.idleExitSeconds {
            condition.lock()
            let shouldExit = !busy && pendingWork == nil && Date().timeIntervalSince(lastActivity) >= idleLimit
            condition.unlock()
            if shouldExit {
                exit(0)
            }
        }
    }
}

// Worker loop (on main thread for full 8 MB stack).
while true {
    condition.lock()
    while pendingWork == nil && !quitRequested {
        condition.wait()
    }
    if pendingWork == nil && quitRequested {
        condition.unlock()
        break
    }
    let work = pendingWork!
    pendingWork = nil
    condition.unlock()

    switch work {
    case .generate(let req):
        runner.run(req) {
            condition.lock()
            let cancelled = cancelRequested
            condition.unlock()
            return cancelled
        }
    case .convert(let req):
        runner.runConvert(req) {
            condition.lock()
            let cancelled = cancelRequested
            condition.unlock()
            return cancelled
        }
    case .upscale(let req):
        runner.runUpscale(req) {
            condition.lock()
            let cancelled = cancelRequested
            condition.unlock()
            return cancelled
        }
    case .rewrite(let req):
        runner.runRewrite(req) {
            condition.lock()
            let cancelled = cancelRequested
            condition.unlock()
            return cancelled
        }
    case .unload:
        runner.unload()
        writer.emitUnloaded()
    case .pressure:
        runner.releaseUnderMemoryPressure()
    }

    condition.lock()
    let dropNow = pressureWhileBusy
    pressureWhileBusy = false
    condition.unlock()
    // Pressure that arrived during a request: drop before the next one (the request's own terminal event is already out).
    if dropNow { runner.releaseUnderMemoryPressure() }

    condition.lock()
    if freedEarly {
        freedEarly = false  // already free (a new request may be running: leave its state alone)
    } else {
        busy = false
        activeRequestId = nil
        cancelRequested = false
        lastActivity = Date()
    }
    let shouldQuit = quitRequested
    condition.unlock()

    if shouldQuit {
        break
    }
}

exit(0)
