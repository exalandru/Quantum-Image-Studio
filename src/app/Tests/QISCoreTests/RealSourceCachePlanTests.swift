import XCTest
@testable import QISCore

/// Read-only: plans (never executes) "Delete original weights" on the dev source cache, so the
/// sizes the alert would show can be checked against the real Hugging Face layout.
final class RealSourceCachePlanTests: XCTestCase {
    func testPlanOnRealSourceCacheIsReadOnly() throws {
        let root = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/AI Models/Diffusion", isDirectory: true)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: root.appendingPathComponent("hub").path))
        for model in Catalogue.models where model.status == .available {
            guard let plan = try? SourceCacheCleaner.planDeletion(for: model, in: root) else { continue }
            print("[RealPlan] \(model.id) freed=\(String(format: "%.1f", Double(plan.freedBytes) / 1e9)) GB")
        }
    }
}
