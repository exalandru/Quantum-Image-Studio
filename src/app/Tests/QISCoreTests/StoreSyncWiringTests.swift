import Foundation
import QuantumModels
import QuantumStore
import XCTest
@testable import QISCore

/// Store sync (QuantumKit spec §4.4) as QIS wires it: the Portal (another process, same store root) installs a model and
/// starts a download; QIS's cached rows follow without a reload call, and the other process's download shows as such.
@MainActor
final class StoreSyncWiringTests: XCTestCase {
    

    func testAnotherProcessInstallReachesTheCachedRowsWithoutAReloadCall() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        env.source.models.changeDebounce = 0.1
        await env.source.start()
        let m = env.source.models
        let row = try XCTUnwrap(m.rows.first { $0.inCatalogue && $0.modelIds.count == 1 && $0.installedVariant == nil && !$0.variants.isEmpty })
        let id = row.modelIds[0], v = row.variants.last!
        let portal = ModelStore(layout: env.store.layout, bundleId: "com.exalandru.portal")
        let cached = try await m.catalogueClient.cached(store: env.store)
        let entry = try XCTUnwrap(cached?.models.first { $0.modelId == id })
        let minRelease = m.requirements.models.first { $0.modelId == id }?.minRelease ?? 1
        _ = try await portal.install(entry: entry, variant: v, app: m.requirementKey, minRelease: minRelease,
                                     transport: env.transport, acceptLicense: { _ in true })
        let seen = await eventually { m.row(row.id)?.installedVariant == v }
        XCTAssertTrue(seen, "the installed row did not follow the other process's install")
        
        // …and its removal.
        try await portal.removeRequirement(app: m.requirementKey, modelId: id, variant: v)
        let gone = await eventually { m.row(row.id)?.installedVariant == nil }
        XCTAssertTrue(gone)
    }

    func testADownloadInAnotherProcessShowsAsDownloadingThereAndGetDoesNotStartAnother() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        env.source.models.changeDebounce = 0.1
        await env.source.start()
        let m = env.source.models
        let row = try XCTUnwrap(m.rows.first { $0.inCatalogue && $0.modelIds.count == 1 && $0.installedVariant == nil && !$0.variants.isEmpty })
        let portal = ModelStore(layout: env.store.layout, bundleId: "com.exalandru.portal")
        let tracker = try await portal.claimDownload(modelId: row.modelIds[0], variant: row.variants.last!, bytesTotal: 1000)
        let seen = await eventually { m.externalDownloads[row.id]?.appName == "Portal" }
        XCTAssertTrue(seen)
        m.get(row.id)
        XCTAssertFalse(m.isInstalling, "no duplicate download while the Portal downloads it")
        tracker.finish()
        let cleared = await eventually { m.externalDownloads[row.id] == nil }
        XCTAssertTrue(cleared)
    }

    private func eventually(_ cond: @MainActor () -> Bool) async -> Bool {
        for _ in 0..<200 { if cond() { return true }; try? await Task.sleep(nanoseconds: 25_000_000) }
        return cond()
    }
}
