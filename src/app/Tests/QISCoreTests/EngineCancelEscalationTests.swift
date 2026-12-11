import Foundation
import XCTest
@testable import QISCore

/// A request the user cancels ends whatever the engine does (the host terminates the process after `cancelGraceSeconds`),
/// a healthy long request is never cut off, an `unload` or a stray id-less `busy` never ends the active request.
/// Every wait is on a completion; the 60 s timeouts only keep a broken build from hanging the suite.
final class EngineCancelEscalationTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    private func fakeEngineURL() throws -> URL {
        let productsDir = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        for dir in [productsDir, productsDir.deletingLastPathComponent()] {
            let exe = dir.appendingPathComponent("FakeQISEngine")
            if FileManager.default.isExecutableFile(atPath: exe.path) { return exe }
        }
        throw XCTSkip("FakeQISEngine binary not found")
    }

    private func makeHost(_ engineEnv: [String: String], grace: Double) throws -> EngineHost {
        var environment = ["FAKE_ENGINE_STEPS": "2", "FAKE_ENGINE_STEP_DELAY_MS": "5"]
        environment.merge(engineEnv) { _, new in new }
        return EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(), logURL: tmp.appendingPathComponent("engine.log"), environment: environment,
            quitGraceSeconds: 0.2, termGraceSeconds: 0.5, cancelGraceSeconds: grace))
    }

    private func request(_ id: String, steps: Int = 2) -> EngineGenerateRequest {
        EngineGenerateRequest(
            cmd: "generate", id: id, family: "krea2", weights: TestWeights.sample(), prompt: "a mug", width: 64, height: 64,
            images: [EngineGenerateImageTarget(seed: 1, out: tmp.appendingPathComponent("\(id).png").path)], steps: steps)
    }

    /// Starts `body` and returns an expectation fulfilled with its result.
    private func run<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) -> (XCTestExpectation, Box<T>) {
        let done = expectation(description: "request ended")
        let box = Box<T>()
        Task {
            do { box.set(.success(try await body())) } catch { box.set(.failure(error)) }
            done.fulfill()
        }
        return (done, box)
    }

    final class Box<T: Sendable>: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Result<T, Error>?
        func set(_ v: Result<T, Error>) { lock.withLock { value = v } }
        func get() -> Result<T, Error>? { lock.withLock { value } }
    }

    /// Waits until the host has the request registered (the fake engine answers `hang` with silence, so there is no event to wait on).
    private func waitUntilBusy(_ host: EngineHost) async throws {
        for _ in 0..<2000 where !host.isBusy { try await Task.sleep(nanoseconds: 5_000_000) }
        XCTAssertTrue(host.isBusy)
    }

    // MARK: - (a) a cancel ends within the grace

    func testCancelOfHungGenerateEndsCancelledAndNextRequestRunsOnFreshEngine() async throws {
        let marker = tmp.appendingPathComponent("hung.marker").path
        let host = try makeHost(["FAKE_ENGINE_MODE": "hang_once", "FAKE_ENGINE_MARKER_FILE": marker], grace: 0.3)
        defer { host.stop() }
        let first = request("hung")
        let (done, box) = run { try await host.generate(first) }
        try await waitUntilBusy(host)
        let firstPID = try XCTUnwrap(host.processID)
        host.cancel(id: "hung")
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.cancelled)? = box.get() else { return XCTFail("expected cancelled, got \(String(describing: box.get()))") }

        let second = try await host.generate(request("next"))
        guard case .done = second else { return XCTFail("the next request must succeed: \(second)") }
        XCTAssertEqual(host.starts, 2)
        XCTAssertNotEqual(host.processID, firstPID)
        // The old process is being stopped (`quit`, then SIGTERM, then SIGKILL) while the next engine already runs: wait until it is gone.
        for _ in 0..<2000 where kill(firstPID, 0) == 0 { try await Task.sleep(nanoseconds: 5_000_000) }
        XCTAssertEqual(kill(firstPID, 0), -1, "the stuck engine process is gone")
    }

    func testCancelIgnoredByAResponsiveEngineStillEndsCancelled() async throws {
        let host = try makeHost(["FAKE_ENGINE_MODE": "ignore_cancel", "FAKE_ENGINE_STEPS": "400", "FAKE_ENGINE_STEP_DELAY_MS": "20"], grace: 0.3)
        defer { host.stop() }
        let first = request("ignored", steps: 400)
        let (done, box) = run { try await host.generate(first) }
        try await waitUntilBusy(host)
        host.cancel(id: "ignored")
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.cancelled)? = box.get() else { return XCTFail("expected cancelled, got \(String(describing: box.get()))") }
        XCTAssertFalse(host.isBusy)
    }

    func testCancelOfHungConvertEndsCancelled() async throws {
        let host = try makeHost(["FAKE_ENGINE_MODE": "hang"], grace: 0.3)
        defer { host.stop() }
        let upstream = tmp.appendingPathComponent("up.safetensors")
        try Data("x".utf8).write(to: upstream)
        let req = EngineConvertRequest(
            id: "conv", family: "h3image", modelId: "minimax-h3-image",
            weights: EngineConvertWeights(files: ["transformer_diffusers/a.safetensors": upstream.path]), bits: 8,
            out: tmp.appendingPathComponent("out").path)
        let (done, box) = run { try await host.convert(req) }
        try await waitUntilBusy(host)
        host.cancel(id: "conv")
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.cancelled)? = box.get() else { return XCTFail("expected cancelled, got \(String(describing: box.get()))") }
    }

    func testCancelSentBeforeTheRequestIsRegisteredStillEnds() async throws {
        let host = try makeHost(["FAKE_ENGINE_MODE": "hang"], grace: 0.3)
        defer { host.stop() }
        try await host.startIfNeeded()
        host.cancel(id: "early")
        let first = request("early")
        let (done, box) = run { try await host.generate(first) }
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.cancelled)? = box.get() else { return XCTFail("expected cancelled, got \(String(describing: box.get()))") }
    }

    func testCancelAnsweredInTimeIsNotEscalated() async throws {
        let host = try makeHost(["FAKE_ENGINE_CANCEL_DELAY_MS": "100", "FAKE_ENGINE_STEPS": "600", "FAKE_ENGINE_STEP_DELAY_MS": "20"], grace: 3600)
        defer { host.stop() }
        let first = request("slow", steps: 600)
        let (done, box) = run { try await host.generate(first) }
        try await waitUntilBusy(host)
        let pid = try XCTUnwrap(host.processID)
        host.cancel(id: "slow")
        host.cancel(id: "slow")   // a repeated cancel arms nothing new
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.cancelled)? = box.get() else { return XCTFail("expected cancelled, got \(String(describing: box.get()))") }
        XCTAssertEqual(host.starts, 1)
        XCTAssertEqual(host.processID, pid, "the engine that answered the cancel keeps running")
    }

    // MARK: - (b) a dying engine ends the request at once

    func testEngineDyingMidRequestFailsTheRequest() async throws {
        let host = try makeHost(["FAKE_ENGINE_MODE": "sigkill_mid"], grace: 3600)
        defer { host.stop() }
        let outcome = try await host.generate(request("dies"))
        guard case .died(_, _, let signal) = outcome else { return XCTFail("expected died, got \(outcome)") }
        XCTAssertEqual(signal, SIGKILL)
    }

    // MARK: - (c) no watchdog on a healthy request

    func testHealthyLongRequestIsNeverCutOff() async throws {
        // The grace is far shorter than the request, and no cancel was sent.
        let host = try makeHost(["FAKE_ENGINE_STEPS": "100", "FAKE_ENGINE_STEP_DELAY_MS": "20"], grace: 0.05)
        defer { host.stop() }
        let outcome = try await host.generate(request("long", steps: 100))
        guard case .done = outcome else { return XCTFail("expected done, got \(outcome)") }
        XCTAssertEqual(host.starts, 1)
    }

    // MARK: - (d) unload and id-less busy never end the active request

    func testUnloadWhileARequestRunsRefusesAndLeavesTheRequestAlone() async throws {
        let host = try makeHost(["FAKE_ENGINE_STEPS": "100", "FAKE_ENGINE_STEP_DELAY_MS": "20"], grace: 3600)
        defer { host.stop() }
        let first = request("busy", steps: 100)
        let (done, box) = run { try await host.generate(first) }
        try await waitUntilBusy(host)
        do { try await host.unload(); XCTFail("unload during a request must be refused") } catch let e as EngineHostError { XCTAssertEqual(e, .busy) }
        await fulfillment(of: [done], timeout: 60)
        guard case .success(.done)? = box.get() else { return XCTFail("the request must finish done, got \(String(describing: box.get()))") }
    }

    func testIdLessBusyErrorIsNotAttributedToTheActiveRequest() async throws {
        let host = try makeHost(["FAKE_ENGINE_STRAY_BUSY": "1"], grace: 3600)
        defer { host.stop() }
        let outcome = try await host.generate(request("stray"))
        guard case .done = outcome else { return XCTFail("a stray busy must not fail the request: \(outcome)") }
    }

    func testBusyAnswerToAnUnloadFailsTheUnloadOnly() async throws {
        let host = try makeHost(["FAKE_ENGINE_UNLOAD_BUSY": "1"], grace: 3600)
        defer { host.stop() }
        try await host.startIfNeeded()
        do { try await host.unload(); XCTFail("the engine refused") } catch let e as EngineHostError {
            guard case .protocolError = e else { return XCTFail("expected protocolError, got \(e)") }
        }
        let outcome = try await host.generate(request("after"))
        guard case .done = outcome else { return XCTFail("the engine stays usable: \(outcome)") }
        XCTAssertEqual(host.starts, 1)
    }
}

/// The same through the generation queue: a cancelled job whose engine hangs ends `cancelled`, the next job completes.
@MainActor
final class QueueCancelEscalationTests: XCTestCase {
    func testCancelledJobOfAHungEngineEndsCancelledAndTheNextJobCompletes() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-qcancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let productsDir = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let exe = productsDir.appendingPathComponent("FakeQISEngine")
        guard FileManager.default.isExecutableFile(atPath: exe.path) else { throw XCTSkip("FakeQISEngine binary not found") }

        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let host = EngineHost(config: EngineHost.Config(
            executable: exe, logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_MODE": "hang_once", "FAKE_ENGINE_MARKER_FILE": root.appendingPathComponent("m").path,
                          "FAKE_ENGINE_STEP_DELAY_MS": "3"],
            quitGraceSeconds: 0.2, termGraceSeconds: 0.5, cancelGraceSeconds: 0.3))
        env.source.bind(engine: host)
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        try queue.start()
        let project = try store.createProject(title: "Hung")
        let hung = try store.appendGeneration(
            projectID: project.id, prompt: "hangs", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [1], createdAt: 10)
        let next = try store.appendGeneration(
            projectID: project.id, prompt: "next", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [2], createdAt: 20)
        try queue.enqueue(hung)
        try queue.enqueue(next)
        for _ in 0..<4000 where !host.isBusy { try await Task.sleep(nanoseconds: 5_000_000) }
        XCTAssertTrue(host.isBusy, "the first job reached the engine")
        try queue.cancel(id: hung.id)
        let idle = expectation(description: "queue idle")
        Task { await queue.waitUntilIdle(); idle.fulfill() }
        await fulfillment(of: [idle], timeout: 60)

        XCTAssertEqual(try store.getGeneration(id: hung.id)?.status, .cancelled)
        XCTAssertNil(try store.getGeneration(id: hung.id)?.error)
        XCTAssertEqual(try store.getGeneration(id: next.id)?.status, .completed)
        XCTAssertEqual(host.starts, 2)
        host.stop()
        await queue.shutdown()
    }
}
