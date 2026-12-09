import Foundation
import MLX

/// The 13-tap feature stack of the Qwen3 prompt encoders of Ideogram 4 and 4.6.
public enum IdeogramTextFeatures {
    /// `torch.stack(selected, 0).permute(1, 2, 3, 0).reshape(B, L, hidden * taps)` (hidden-major, tap-minor), multiplied by the
    /// attention mask, as float32.
    // ref: pipeline_ideogram4_6.py:768-795 (`_encode_text`)
    public static func stackTaps(_ selected: [MLXArray], attentionMask: MLXArray) -> MLXArray {
        let stackedLayers = stacked(selected, axis: 0).transposed(1, 2, 3, 0)
        let b = stackedLayers.dim(0)
        let l = stackedLayers.dim(1)
        let hidden = stackedLayers.dim(2)
        let numLayers = stackedLayers.dim(3)
        var embeds = stackedLayers.reshaped(b, l, hidden * numLayers)
        embeds = embeds * attentionMask.expandedDimensions(axis: -1).asType(embeds.dtype)
        return embeds.asType(.float32)
    }
}
