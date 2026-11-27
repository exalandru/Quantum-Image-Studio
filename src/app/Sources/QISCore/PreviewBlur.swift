import Foundation

/// Blur curve for partially-denoised live previews, ported verbatim from QDS
/// `src/dashboard/src/playground/preview-blur.ts`.
public enum PreviewBlur {
    /// At the very first step, and whenever there is no step count to go on.
    public static let maxBlurPx: Double = 20.0

    /// `floorNumerator / total`, clamped: the blur a run still carries at its end.
    public static let floorNumerator: Double = 48.0
    public static let minFloorPx: Double = 0.5
    public static let maxFloorPx: Double = 6.0

    /// Above 1 = fall away early, ease out late.
    public static let ease: Double = 1.6

    /// The residual blur at the end of a run of `total` steps.
    public static func floorFor(total: Double) -> Double {
        min(maxFloorPx, max(minFloorPx, floorNumerator / total))
    }

    public static func floorFor(total: Int) -> Double {
        floorFor(total: Double(total))
    }

    /// Blur in pixels for `step` of `total`.
    /// Falls back to `maxBlurPx` when `total` is non-finite or `<= 0`.
    public static func previewBlurPx(step: Double, total: Double) -> Double {
        guard total.isFinite && total > 0 else { return maxBlurPx }
        let done = min(1.0, max(0.0, step / total))
        let floor = floorFor(total: total)
        return floor + (maxBlurPx - floor) * pow(1.0 - done, ease)
    }

    public static func previewBlurPx(step: Int, total: Int) -> Double {
        previewBlurPx(step: Double(step), total: Double(total))
    }

    /// How much to inflate the frame so its blurred edges stay outside the box.
    public static func previewScale(blurPx: Double) -> Double {
        1.0 + blurPx / 200.0
    }
}
