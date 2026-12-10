import Foundation
import MLX

/// Live preview: the projected x0 of the clip's middle latent frame -> RGB with the linear map of
/// `PreviewMapData` (fitted by `tools/goldens/fit_preview_map.py`). One RGB pixel per latent position.
enum PreviewMap {
    static func rgb(x0: MLXArray, baseTokens: Int, grid: (Int, Int, Int)) -> (bytes: [UInt8], width: Int, height: Int)? {
        guard PreviewMapData.a.count == 3 * 128 else { return nil }
        let tpf = grid.1 * grid.2
        let mid = grid.0 / 2
        let tokens = x0[0, (mid * tpf) ..< ((mid + 1) * tpf)].asType(.float32)  // (h*w, 128)
        let a = MLXArray(PreviewMapData.a, [3, 128]), b = MLXArray(PreviewMapData.b)
        let rgb = clip(matmul(tokens, a.T) + b, min: 0, max: 1) * 255
        let u8 = round(rgb).asType(.uint8)
        eval(u8)
        return (u8.asArray(UInt8.self), grid.2, grid.1)
    }
}
