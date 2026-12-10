import Foundation
import MLX

/// Patchify / unpatchify of the video (b c f h w <-> b (f h w) c) and audio (b c t f <-> b t (c f)) latents.
public enum LTXLatents {
    public static func patchifyVideo(_ x: MLXArray) -> MLXArray {
        x.transposed(0, 2, 3, 4, 1).reshaped(x.dim(0), -1, x.dim(1))
    }
    public static func unpatchifyVideo(_ x: MLXArray, frames: Int, height: Int, width: Int) -> MLXArray {
        x.reshaped(x.dim(0), frames, height, width, x.dim(2)).transposed(0, 4, 1, 2, 3)
    }
    public static func patchifyAudio(_ x: MLXArray) -> MLXArray {
        x.transposed(0, 2, 1, 3).reshaped(x.dim(0), x.dim(2), -1)
    }
    public static func unpatchifyAudio(_ x: MLXArray, channels: Int = 8, melBins: Int = 16) -> MLXArray {
        x.reshaped(x.dim(0), x.dim(1), channels, melBins).transposed(0, 2, 1, 3)
    }
    /// Audio latent frames for a clip: `round(frames / fps * 25)`.
    public static func audioFrames(videoFrames: Int, fps: Double) -> Int {
        Int((Double(videoFrames) / fps * 25.0).rounded(.toNearestOrEven))
    }
}
