import Foundation

/// What the "Upscale in Quantum Upscaler" control does, decided from what is installed on this Mac.
public enum UpscalerHandoff: Equatable, Sendable {
    /// Quantum Upscaler is installed: the item's file opens in it.
    case openInUpscaler
    /// Not installed, Quantum Portal is: a popover offers to open the Portal.
    case offerPortal
    /// Not installed, no Portal: a popover offers the download page.
    case offerDownload

    public static func decide(upscalerInstalled: Bool, portalInstalled: Bool) -> UpscalerHandoff {
        if upscalerInstalled { return .openInUpscaler }
        return portalInstalled ? .offerPortal : .offerDownload
    }
}
