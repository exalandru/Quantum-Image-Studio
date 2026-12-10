import Foundation
import MLX
import MLXRandom

extension DiffusionVideoDecoder {
    /// Decodes under a byte budget (MLX memory, weights excluded). When the whole clip fits (`planTiling`) the decode is the
    /// untiled `decode` (same result); otherwise stages 1-3 run once on the whole volume and stages 4-5 per tile with the official
    /// overlaps and trapezoid blend (`DiffVAETiling`). Output frames `(f, H*32, W*32, 3)` float32 in [0, 1] arrive in order through
    /// `onFrames`, in slices of at most 256 MB, so the caller never holds the whole float32 clip.
    ///
    /// `noise`: one whole-clip pixel noise volume of `noiseShape(forLatentShape:)` (each tile takes its slice, so a tiled decode of a
    /// seed is as close as possible to the untiled one), or nil to draw it from the engine RNG. `isCancelled` is polled between
    /// tiles. Returns false when cancelled.
    @discardableResult
    public func decodeTiled(
        _ latent: MLXArray, noise: MLXArray? = nil, budgetBytes: Int, isCancelled: () -> Bool = { false },
        onFrames: (MLXArray) -> Void
    ) -> Bool {
        let plan = plan(latentShape: latent.shape, budgetBytes: budgetBytes, forcedLayout: nil)
        return decodeTiled(latent, noise: noise, plan: plan, isCancelled: isCancelled, onFrames: onFrames)
    }

    /// Decodes with a given plan (the tile layout of `planTiling`, or one forced by a test).
    func decodeTiled(_ latent: MLXArray, noise: MLXArray?, plan: DiffVAEPlan, isCancelled: () -> Bool = { false }, onFrames: (MLXArray) -> Void) -> Bool {
        guard plan.tiled, let layout = plan.layout else {
            let out = decode(latent, noise: noise)
            eval(out)
            emit(out, from: 0, count: out.dim(0), onFrames: onFrames)
            return !isCancelled()
        }
        return decodeTiled(latent, noise: noise, layout: layout, isCancelled: isCancelled, onFrames: onFrames)
    }

    /// Emits `out[from ..< from + count]` in slices of `emitSliceBytes`.
    private func emit(_ out: MLXArray, from: Int, count: Int, onFrames: (MLXArray) -> Void) {
        let frameBytes = out.dim(1) * out.dim(2) * out.dim(3) * 4
        let per = max(1, DiffVAEMemoryModel.emitSliceBytes / max(1, frameBytes))
        var i = from
        while i < from + count {
            let n = min(per, from + count - i)
            let part = out[i ..< (i + n)]
            eval(part)
            onFrames(part)
            i += n
        }
    }

    /// Stages 1-3 on the whole (padded, ghosted) volume -> the stage-4 input feature `(1, T + ghost, H, W, C)`.
    func stagesOneToThree(_ latent: MLXArray, geo: Geometry) -> MLXArray {
        let zn = stats.unNormalize(latent.asType(computeDtype))
        var x = zn.transposed(0, 2, 3, 4, 1)
        x = Self.edgePad(x, axis: 1, before: geo.pad[0].before, after: geo.pad[0].after)
        x = Self.edgePad(x, axis: 2, before: geo.pad[1].before, after: geo.pad[1].after)
        x = Self.edgePad(x, axis: 3, before: geo.pad[2].before, after: geo.pad[2].after)
        x = Self.edgePad(x, axis: 1, before: 0, after: config.ghostLatentFrames)
        x = convIn(x)
        for s in 0 ..< config.detStageCount - 1 {
            for block in stages[s] { x = block(x, mlpBudget: mlpBudgetBytes) }
            x = upsamples[s](x)
            eval(x)
        }
        return x
    }

    /// Stage 4 + stage 5 of one tile (official `_decode_one_tile`, `diffusion_video_decoder.py:770`): stage-4 blocks and the up3
    /// hop on the feature slice (the leading duplicate frame is dropped only on the origin tile), the ghost crop on the last
    /// tile, the stage-5 diffusion step on the tile's noise slice. Returns `(1, F, H, W, 3)` x0 in [-1, 1], cropped to the tile's
    /// pixel extent (`crop_pixels_to_content`).
    func decodeTile(feat: MLXArray, tile: DiffVAETile, noise: MLXArray) -> MLXArray {
        let last = config.detStageCount - 1
        let t1 = tile.padTrailing ? feat.dim(1) : tile.inT.upperBound  // the last tile also takes the ghost cells
        var x = feat[0..., tile.inT.lowerBound ..< t1, tile.inH, tile.inW, 0...]
        for block in stages[last] { x = block(x, mlpBudget: mlpBudgetBytes) }
        x = upsamples[last](x, dropLeading: tile.isOrigin)
        if tile.padTrailing {  // official `crop_trailing_context_natten_pad`
            let ghost = config.ghostLatentFrames * config.timeScale
            let contentT = max(x.dim(1) - ghost, 1)
            x = Self.narrow(x, axis: 1, start: 0, length: min(x.dim(1), max(contentT, config.stage5Kernel[0])))
        }
        eval(x)
        // noise slice -> the stage-5 canvas (official `resize_axis(..., repeat_last)` on frames; space is exact)
        var n = noise[0..., 0..., tile.outT, tile.outH, tile.outW]
        let frames = x.dim(1)
        if n.dim(2) < frames {
            n = concatenated([n, broadcast(n[0..., 0..., (n.dim(2) - 1) ..< n.dim(2)], to: [1, n.dim(1), frames - n.dim(2), n.dim(3), n.dim(4)])], axis: 2)
        } else if n.dim(2) > frames {
            n = n[0..., 0..., 0 ..< frames]
        }
        let shape = [1, config.outChannels, frames, x.dim(2) * config.patchSize, x.dim(3) * config.patchSize]
        precondition(n.shape == shape, "DiffusionVideoDecoder tile: noise slice \(n.shape) vs stage-5 canvas \(shape)")
        var x0 = stage5(context: x, noise: n, noiseShape: shape)
        let want = tile.outT.count
        precondition(x0.dim(1) >= want, "DiffusionVideoDecoder tile: \(x0.dim(1)) frames for a \(want)-frame tile")
        if x0.dim(1) > want { x0 = Self.narrow(x0, axis: 1, start: 0, length: want) }
        return x0
    }

    /// The tiled decode proper. Mirrors `_decode_pixels` (`diffusion_video_decoder.py:1460`): temporal groups of tiles share a
    /// full-HxW accumulator; after a group only its exclusive frames are emitted and the trailing overlap is kept as a stub that
    /// the next group adds to (the masks are complementary, so no weight buffer: `masks_are_complementary`).
    func decodeTiled(
        _ latent: MLXArray, noise: MLXArray?, layout: DiffVAETileLayout, forceWeights: Bool = false, isCancelled: () -> Bool, onFrames: (MLXArray) -> Void
    ) -> Bool {
        precondition(latent.ndim == 5 && latent.dim(0) == 1 && latent.dim(1) == config.inChannels, "DiffusionVideoDecoder: latent must be (1, \(config.inChannels), T, H, W)")
        let geo = geometry(t: latent.dim(2), h: latent.dim(3), w: latent.dim(4))
        let g = DiffVAETileGeometry(config)
        let work = [latent.dim(2) + geo.pad[0].before + geo.pad[0].after, latent.dim(3) + geo.pad[1].before + geo.pad[1].after, latent.dim(4) + geo.pad[2].before + geo.pad[2].after]
        let s4 = stage4Cells(latentWork: work)
        guard let tiles = g.schedule(s4: s4, layout: layout) else { preconditionFailure("DiffusionVideoDecoder: invalid tile layout \(layout) for stage-4 shape \(s4)") }
        // complementary masks (sum to 1): plain accumulation; otherwise a weight buffer and a division at emit (official `_finalize`)
        let complementary = !forceWeights && DiffVAETiling.masksComplementary(tiles, full: [geo.noiseShape[2], geo.noiseShape[3], geo.noiseShape[4]])
        let accDtype: DType = computeDtype == .bfloat16 ? .float16 : computeDtype
        let t0 = Date()
        let tracePeak: (String) -> Void = { name in
            self.trace?("[tiled] \(name): +\(String(format: "%.1f", Date().timeIntervalSince(t0))) s, MLX peak \(String(format: "%.2f", Double(Memory.peakMemory) / 1e9)) GB, active \(String(format: "%.2f", Double(Memory.activeMemory) / 1e9)) GB")
        }

        let noiseVolume: MLXArray
        if let noise {
            precondition(noise.shape == geo.noiseShape, "DiffusionVideoDecoder: noise must be \(geo.noiseShape), got \(noise.shape)")
            noiseVolume = noise.asType(computeDtype)
        } else {
            noiseVolume = MLXRandom.normal(geo.noiseShape, dtype: computeDtype)
        }
        eval(noiseVolume)
        let feat = stagesOneToThree(latent, geo: geo)
        eval(feat)
        tracePeak("stages 1-3 (feature \(feat.shape))")
        precondition(feat.dim(1) == s4[0] + stage4GhostCells(latentWork: work), "DiffusionVideoDecoder: stage-4 feature \(feat.shape) vs expected \(s4)")

        // temporal groups: consecutive tiles with the same output frame range
        var groups: [[DiffVAETile]] = []
        for t in tiles {
            if let l = groups.last?.first, l.outT == t.outT { groups[groups.count - 1].append(t) } else { groups.append([t]) }
        }
        let pixelH = geo.noiseShape[3], pixelW = geo.noiseShape[4]
        let s = config.spaceScale
        var stub: MLXArray?  // (overlap frames, H, W, 3) accumulator dtype
        var stubWeights: MLXArray?  // (overlap frames, H, W, 1) float32, only when the masks are not complementary
        var emittedUpTo = 0  // global frame index of the next frame to emit
        for (gi, group) in groups.enumerated() {
            let range = group[0].outT
            let frames = range.count
            var buffer = MLXArray.zeros([frames, pixelH, pixelW, config.outChannels], dtype: accDtype)
            var weights: MLXArray? = complementary ? nil : MLXArray.zeros([frames, pixelH, pixelW, 1], dtype: .float32)
            eval(buffer)
            for tile in group {
                if isCancelled() { return false }
                let x0 = decodeTile(feat: feat, tile: tile, noise: noiseVolume)  // (1, F, h, w, 3)
                let mt = MLXArray(tile.maskT).reshaped(-1, 1, 1, 1), mh = MLXArray(tile.maskH).reshaped(1, -1, 1, 1), mw = MLXArray(tile.maskW).reshaped(1, 1, -1, 1)
                let blend = mt * mh * mw  // (f, h, w, 1)
                let scaled = x0[0].asType(accDtype).asType(.float32) * blend
                if let w = weights {
                    weights![0 ..< tile.outT.count, tile.outH, tile.outW, 0...] = w[0 ..< tile.outT.count, tile.outH, tile.outW, 0...] + blend
                    eval(weights!)
                }
                let region = buffer[0 ..< tile.outT.count, tile.outH, tile.outW, 0...]
                buffer[0 ..< tile.outT.count, tile.outH, tile.outW, 0...] = (region.asType(.float32) + scaled).asType(accDtype)
                eval(buffer)
            }
            tracePeak("group \(gi + 1)/\(groups.count) frames \(range)")
            if let st = stub {  // blend the previous group's trailing overlap
                let n = st.dim(0)
                buffer[0 ..< n] = (buffer[0 ..< n].asType(.float32) + st.asType(.float32)).asType(accDtype)
                if let sw = stubWeights, let w = weights {
                    weights![0 ..< n] = w[0 ..< n] + sw
                    eval(weights!)
                }
                eval(buffer)
                stub = nil
                stubWeights = nil
            }
            let exclusive: Int
            if gi + 1 < groups.count {
                exclusive = min(max(0, groups[gi + 1][0].outT.lowerBound - range.lowerBound), frames)
                if exclusive < frames {
                    let kept = buffer[exclusive ..< frames] + MLXArray(Float(0)).asType(accDtype)
                    eval(kept)
                    stub = kept
                    if let w = weights {
                        let kw = w[exclusive ..< frames] + MLXArray(Float(0))
                        eval(kw)
                        stubWeights = kw
                    }
                }
            } else {
                exclusive = frames
            }
            // emit the exclusive frames: content crop, (x + 1) / 2 clamp, float32 (official `_crop_emit` + `to_rgb`)
            let keep = min(exclusive, geo.content.frames - range.lowerBound)
            if keep > 0 {
                var part = buffer[0 ..< keep].asType(.float32)
                if let w = weights { part = part / maximum(w[0 ..< keep], MLXArray(Float(1e-8))) }
                part = part[0..., geo.pad[1].before * s.h ..< (geo.pad[1].before * s.h + geo.content.height), geo.pad[2].before * s.w ..< (geo.pad[2].before * s.w + geo.content.width), 0...]
                let perSlice = max(1, DiffVAEMemoryModel.emitSliceBytes / max(1, part.dim(1) * part.dim(2) * part.dim(3) * 4))
                var i = 0
                while i < keep {
                    let n = min(perSlice, keep - i)
                    let out = clip((part[i ..< (i + n)] + 1) * 0.5, min: 0, max: 1)
                    eval(out)
                    onFrames(out)
                    i += n
                }
                emittedUpTo = range.lowerBound + keep
            }
            buffer = MLXArray(0)
            weights = nil
            Memory.clearCache()
        }
        tracePeak("done (\(emittedUpTo) frames)")
        return true
    }
}
