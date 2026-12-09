import Foundation
import MLX

/// The packed sequence of one prompt (batch 1): `[text tokens][reference latent tokens][output image tokens]`.
///
/// Pure integer bookkeeping (no MLX), so it can be checked by hand against the reference.
// ref: pipeline_ideogram4_6.py:595-727 (`_reference_position_ids`, `_build_inputs`); the engine runs one prompt, so the left padding
// of the reference (`pad_len`) is always 0.
public struct Ideogram46Layout: Sendable, Equatable {
    public let numText: Int
    public let numRef: Int
    public let numImage: Int
    public let gridH: Int
    public let gridW: Int
    /// `(L, 3)` row-major `(t, h, w)` mRoPE positions.
    public let positionIds: [Int32]
    /// `(L,)` segment id: 1 for every token of the sample (padding would be -1).
    public let segmentIds: [Int32]
    /// `(L,)` per-token role: 3 text, 5 reference latent, 2 output image.
    public let indicator: [Int32]

    public var seqLen: Int { numText + numRef + numImage }
    /// Position of the first reference token / first output image token.
    public var refStart: Int { numText }
    public var imageStart: Int { numText + numRef }

    /// `(t, h, w)` positions of the reference tokens, anchored just past the text tokens.
    ///
    /// Reproduces Qwen-VL mRoPE over a `[vision_start, image tokens] * num_images` sequence: each reference's grid starts one position
    /// past the previous reference's block (the vision_start token consumes that one position), and the whole run is translated so the
    /// first reference lands on `startPosition`.
    // ref: pipeline_ideogram4_6.py:595-615 (`_reference_position_ids`)
    public static func referencePositionIds(grids: [(h: Int, w: Int)], startPosition: Int) -> [Int32] {
        var rows: [Int32] = []
        var nextStart = 0
        for (gridH, gridW) in grids {
            let offset = nextStart + 1  // ref: :608
            for h in 0 ..< gridH {
                for w in 0 ..< gridW {
                    rows.append(Int32(0 + offset))  // t
                    rows.append(Int32(h + offset))
                    rows.append(Int32(w + offset))
                }
            }
            nextStart = offset + max(gridH, gridW)  // ref: :613
        }
        guard let minValue = rows.min() else { return [] }
        let shift = Int32(startPosition) - minValue  // ref: :615 (`- position_ids.min() + start_position`)
        return rows.map { $0 + shift }
    }

    public static func make(
        numText: Int,
        referenceGrids: [(h: Int, w: Int)],
        outputGridH: Int,
        outputGridW: Int
    ) -> Ideogram46Layout {
        let numRef = referenceGrids.reduce(0) { $0 + $1.h * $1.w }
        let numImage = outputGridH * outputGridW
        let total = numText + numRef + numImage
        var positions = [Int32](repeating: 0, count: total * 3)
        let segments = [Int32](repeating: 1, count: total)  // ref: :712-713 (segment id 1 for the whole sample)
        var indicator = [Int32](repeating: Ideogram46Constants.sequencePaddingIndicator, count: total)

        // text: (i, i, i)  ref: :694-701
        for i in 0 ..< numText {
            positions[i * 3] = Int32(i)
            positions[i * 3 + 1] = Int32(i)
            positions[i * 3 + 2] = Int32(i)
            indicator[i] = Ideogram46Constants.llmTokenIndicator
        }
        // references  ref: :703-710
        if numRef > 0 {
            let ref = referencePositionIds(grids: referenceGrids, startPosition: numText)
            for k in 0 ..< numRef {
                let row = numText + k
                positions[row * 3] = ref[k * 3]
                positions[row * 3 + 1] = ref[k * 3 + 1]
                positions[row * 3 + 2] = ref[k * 3 + 2]
                indicator[row] = Ideogram46Constants.inputImageLatentIndicator
            }
        }
        // output image: (0, h, w) + 65536  ref: :657-662
        let off = Ideogram46Constants.imagePositionOffset
        for h in 0 ..< outputGridH {
            for w in 0 ..< outputGridW {
                let row = numText + numRef + h * outputGridW + w
                positions[row * 3] = 0 + off
                positions[row * 3 + 1] = Int32(h) + off
                positions[row * 3 + 2] = Int32(w) + off
                indicator[row] = Ideogram46Constants.outputImageIndicator
            }
        }
        return Ideogram46Layout(
            numText: numText, numRef: numRef, numImage: numImage, gridH: outputGridH, gridW: outputGridW,
            positionIds: positions, segmentIds: segments, indicator: indicator
        )
    }
}
