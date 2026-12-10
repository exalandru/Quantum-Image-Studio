import XCTest
@testable import QISCore

final class UpscalerHandoffTests: XCTestCase {
    func testInstalledUpscalerOpensTheFileWhateverElseIsInstalled() {
        XCTAssertEqual(UpscalerHandoff.decide(upscalerInstalled: true, portalInstalled: true), .openInUpscaler)
        XCTAssertEqual(UpscalerHandoff.decide(upscalerInstalled: true, portalInstalled: false), .openInUpscaler)
    }

    func testMissingUpscalerOffersThePortalWhenItIsInstalledElseTheDownload() {
        XCTAssertEqual(UpscalerHandoff.decide(upscalerInstalled: false, portalInstalled: true), .offerPortal)
        XCTAssertEqual(UpscalerHandoff.decide(upscalerInstalled: false, portalInstalled: false), .offerDownload)
    }
}
