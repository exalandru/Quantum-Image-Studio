import Foundation
import MLX

/// Packed sequence layout for a MiniMax-H3-Image text2image request (`[text | generated image]`),
/// matching `diffusers/modular_pipelines/minimax_h3_image/before_denoise.py`.
public struct H3ImagePackedLayout {
    public let outputHeight: Int
    public let outputWidth: Int
    public let canvasHeight: Int
    public let canvasWidth: Int
    public let latentHeight: Int
    public let latentWidth: Int
    public let numTextTokens: Int
    public let numImageRows: Int
    /// `[seqLen, 3]` float32 `(t, h, w)` coordinates (computed in float64 per reference, downcast to float32 for MLX).
    public let positionIds: MLXArray
    /// `[seqLen]` int32 modality tags (`1` = text, `0` = image).
    public let tokenTags: MLXArray
    /// `[numImageRows]` int32 sequence indices of image rows.
    public let imageIndices: MLXArray
    /// `[numTextTokens]` int32 sequence indices of text rows.
    public let textIndices: MLXArray
    /// `[seqLen]` int32 timestep indices (all 0 for text2image).
    public let timestepIndices: MLXArray

    public var sequenceLength: Int { numTextTokens + numImageRows }
}

public enum H3ImageLayout {
    private static let ropeSpatialScale: Double = 32.0

    /// Resolves the canvas `(height, width)` on which MiniMax-H3-Image generates an image,
    /// matching `get_image_canvas_size` in `before_denoise.py`.
    public static func canvasSize(
        height: Int,
        width: Int,
        minGenerationArea: Int = H3ImageConstants.defaultMinGenerationArea,
        multiple: Int = 32
    ) -> (height: Int, width: Int) {
        let scale = max(1.0, (Double(minGenerationArea) / Double(width * height)).squareRoot())
        // Python's `round()` uses round-half-to-even (`.toNearestOrEven`).
        let h = max(multiple, Int((Double(height) * scale / Double(multiple)).rounded(.toNearestOrEven)) * multiple)
        let w = max(multiple, Int((Double(width) * scale / Double(multiple)).rounded(.toNearestOrEven)) * multiple)
        return (h, w)
    }

    /// One aspect-normalized spatial rotary axis, matching `_spatial_position_grid` in `before_denoise.py`.
    public static func spatialPositionGrid(dim: Int, patch: Int, sqrtArea: Double) -> [Double] {
        let ratio = Double(dim) / sqrtArea
        let left = (1.0 - ratio) / 2.0
        let count = dim / patch
        let step = ratio / Double(count)
        return (0 ..< count).map { i in
            (left + Double(i) * step) * ropeSpatialScale
        }
    }

    /// Builds the packed `[text | generated image]` layout for a text2image request.
    public static func buildText2Image(
        numTextTokens: Int,
        height: Int,
        width: Int,
        minGenerationArea: Int = H3ImageConstants.defaultMinGenerationArea,
        vaeSpatialCompressionRatio: Int = 16,
        patchSize: (Int, Int, Int) = (1, 2, 2)
    ) -> H3ImagePackedLayout {
        let (_, patchH, patchW) = patchSize
        let multiple = vaeSpatialCompressionRatio * patchW
        let (canvasH, canvasW) = canvasSize(
            height: height,
            width: width,
            minGenerationArea: minGenerationArea,
            multiple: multiple
        )
        let latentH = canvasH / vaeSpatialCompressionRatio
        let latentW = canvasW / vaeSpatialCompressionRatio
        let gridH = latentH / patchH
        let gridW = latentW / patchW
        let numImageRows = gridH * gridW
        let seqLen = numTextTokens + numImageRows

        var posFlat = [Float](repeating: 0, count: seqLen * 3)
        for i in 0 ..< numTextTokens {
            posFlat[i * 3] = Float(i)
        }

        let sqrtArea = Double(latentH * latentW).squareRoot()
        let hGrid = spatialPositionGrid(dim: latentH, patch: patchH, sqrtArea: sqrtArea)
        let wGrid = spatialPositionGrid(dim: latentW, patch: patchW, sqrtArea: sqrtArea)
        let rotaryTime = Float(numTextTokens)

        var row = numTextTokens
        for hi in 0 ..< gridH {
            let hVal = Float(hGrid[hi])
            for wi in 0 ..< gridW {
                posFlat[row * 3] = rotaryTime
                posFlat[row * 3 + 1] = hVal
                posFlat[row * 3 + 2] = Float(wGrid[wi])
                row += 1
            }
        }

        var tags = [Int32](repeating: H3ImageConstants.imageTag, count: seqLen)
        for i in 0 ..< numTextTokens {
            tags[i] = H3ImageConstants.textTag
        }

        let textIdx = (0 ..< numTextTokens).map { Int32($0) }
        let imgIdx = (numTextTokens ..< seqLen).map { Int32($0) }

        return H3ImagePackedLayout(
            outputHeight: height,
            outputWidth: width,
            canvasHeight: canvasH,
            canvasWidth: canvasW,
            latentHeight: latentH,
            latentWidth: latentW,
            numTextTokens: numTextTokens,
            numImageRows: numImageRows,
            positionIds: MLXArray(posFlat).reshaped(seqLen, 3),
            tokenTags: MLXArray(tags),
            imageIndices: MLXArray(imgIdx),
            textIndices: MLXArray(textIdx),
            timestepIndices: MLXArray.zeros([seqLen], dtype: .int32)
        )
    }

    /// Packs `(B, C, H, W)` (or `(B, C, 1, H, W)`) latents into `(B, numPatches, C * patchH * patchW)`,
    /// matching `patchify_video_latents` in `before_denoise.py`.
    public static func patchifyLatents(
        _ latents: MLXArray,
        patchSize: (Int, Int, Int) = (1, 2, 2)
    ) -> MLXArray {
        let (patchT, patchH, patchW) = patchSize
        let lat5D: MLXArray
        if latents.ndim == 4 {
            lat5D = latents.expandedDimensions(axis: 2)
        } else {
            lat5D = latents
        }
        let b = lat5D.dim(0)
        let c = lat5D.dim(1)
        let t = lat5D.dim(2)
        let h = lat5D.dim(3)
        let w = lat5D.dim(4)
        precondition(t % patchT == 0 && h % patchH == 0 && w % patchW == 0)

        let reshaped = lat5D.reshaped(b, c, t / patchT, patchT, h / patchH, patchH, w / patchW, patchW)
        let permuted = reshaped.transposed(0, 2, 4, 6, 1, 3, 5, 7)
        let numPatches = (t / patchT) * (h / patchH) * (w / patchW)
        return permuted.reshaped(b, numPatches, c * patchT * patchH * patchW)
    }

    /// Unpacks `(B, numPatches, C * patchH * patchW)` (or `(numPatches, C * patchH * patchW)`)
    /// into `(B, C, latentHeight, latentWidth)`, matching `MiniMaxH3ImageAfterDenoiseStep`.
    public static func unpatchifyLatents(
        _ rows: MLXArray,
        latentHeight: Int,
        latentWidth: Int,
        channels: Int = 24,
        patchSize: (Int, Int, Int) = (1, 2, 2)
    ) -> MLXArray {
        let (_, patchH, patchW) = patchSize
        let rows3D = rows.ndim == 2 ? rows.expandedDimensions(axis: 0) : rows
        let b = rows3D.dim(0)
        let gridH = latentHeight / patchH
        let gridW = latentWidth / patchW

        let reshaped = rows3D.reshaped(b, gridH, gridW, channels, patchH, patchW)
        let permuted = reshaped.transposed(0, 3, 1, 4, 2, 5)
        return permuted.reshaped(b, channels, latentHeight, latentWidth)
    }

    /// Draws initial Gaussian noise `(1, C, latentHeight, latentWidth)` in float32 using `MLXRandom`,
    /// then packs it into `(1, numPatches, C * patchH * patchW)`.
    public static func createNoise(
        seed: UInt64,
        latentHeight: Int,
        latentWidth: Int,
        channels: Int = 24,
        patchSize: (Int, Int, Int) = (1, 2, 2)
    ) -> MLXArray {
        let key = MLXRandom.key(seed)
        let z = MLXRandom.normal([1, channels, 1, latentHeight, latentWidth], dtype: .float32, key: key)
        return patchifyLatents(z, patchSize: patchSize)
    }
}
