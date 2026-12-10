import AppKit
import Foundation
import QISCore
import QuantumModels

/// The two suite apps the Upscale control talks to.
public enum UpscalerApps {
    /// Quantum Upscaler (`com.exalandru.qu`).
    public static let upscalerBundleId = SuiteApp.qu.bundleId
    /// Quantum Portal (`com.exalandru.portal`), where Quantum Upscaler is installed from.
    public static let portalBundleId = ModelsSheet.portalBundleId
}

/// The few things the Upscale control needs from the desktop; tests and `qis-verify` inject a fake.
@MainActor
public protocol SuiteAppLauncher: AnyObject {
    /// True when an app with this bundle id is installed.
    func isInstalled(bundleId: String) -> Bool
    /// Opens `file` in the app with this bundle id.
    func open(file: URL, inAppWithBundleId bundleId: String)
    /// Launches (or brings forward) the app with this bundle id.
    func openApp(bundleId: String)
    /// Opens a web page in the default browser.
    func openWebPage(_ url: URL)
}

/// The real desktop: `NSWorkspace`.
@MainActor
public final class WorkspaceSuiteLauncher: SuiteAppLauncher {
    public init() {}

    public func isInstalled(bundleId: String) -> Bool {
        NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) != nil
    }

    public func open(file: URL, inAppWithBundleId bundleId: String) {
        guard let app = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) else { return }
        NSWorkspace.shared.open([file], withApplicationAt: app, configuration: NSWorkspace.OpenConfiguration())
    }

    public func openApp(bundleId: String) {
        guard let app = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) else { return }
        NSWorkspace.shared.openApplication(at: app, configuration: NSWorkspace.OpenConfiguration())
    }

    public func openWebPage(_ url: URL) { NSWorkspace.shared.open(url) }
}

/// The open "Quantum Upscaler is not installed" popover: which button it offers and the control it hangs from.
public struct UpscalerOffer: Equatable {
    public var handoff: UpscalerHandoff
    /// Identifier of the control that opened it (the panel button shows its `on` state meanwhile).
    public var controlID: String
    /// The control's frame in window coordinates; nil when it was not measured.
    public var anchor: CGRect?
}
