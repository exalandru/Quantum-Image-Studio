import Foundation
import MLX

// Tiled decode of the DiffVAE: schedule, blend masks and the byte-budget planner. The official code is
// `ltx_core/model/video_vae/diffusion_tiling.py` + `ltx_core/tiling.py` @ c3a7efb1 (file:line next to each piece).
//
// Only stages 4-5 are tiled; stages 1-3 run once on the whole volume. Tiles are laid out on the stage-4 INPUT grid (cells);
// one cell is `(up3.t, up3.h * patch, up3.w * patch)` = (2, 8, 8) pixels for the shipped file.

/// One interval of one axis (official `DimensionInterval`, `tiling.py:78`).
struct DiffVAEInterval: Equatable {
    var start: Int, end: Int, leftRamp: Int, rightRamp: Int
    var length: Int { end - start }
}

enum DiffVAETiling {
    /// Official `split_by_size(size, overlap, min_tile_size)` (`tiling.py:174-222`, `_grow_last_tile_to_min` `:140`,
    /// `_validate_tile_intervals` `:157`). nil = the layout is invalid (the official code raises).
    static func splitBySize(length: Int, size: Int, overlap: Int, minTile: Int) -> [DiffVAEInterval]? {
        guard size > 0, overlap >= 0, overlap < size, minTile >= 1 else { return nil }
        if length < minTile || length <= size { return [DiffVAEInterval(start: 0, end: length, leftRamp: 0, rightRamp: 0)] }
        let amount = (length + size - 2 * overlap - 1) / (size - overlap)
        var iv = [DiffVAEInterval(start: 0, end: size, leftRamp: 0, rightRamp: overlap)]
        if amount > 2 {
            for i in 1 ..< (amount - 1) {
                iv.append(DiffVAEInterval(start: i * (size - overlap), end: i * (size - overlap) + size, leftRamp: overlap, rightRamp: overlap))
            }
        }
        iv.append(DiffVAEInterval(start: (amount - 1) * (size - overlap), end: length, leftRamp: overlap, rightRamp: 0))
        if iv.count > 1, iv[iv.count - 1].length < minTile {  // grow the short last tile leftward
            let last = iv[iv.count - 1], prev = iv[iv.count - 2]
            let newStart = last.end - minTile
            let ov = prev.end - newStart
            iv[iv.count - 2].rightRamp = ov
            iv[iv.count - 1] = DiffVAEInterval(start: newStart, end: last.end, leftRamp: ov, rightRamp: 0)
        }
        // validation
        guard iv.first!.start == 0, iv.last!.end == length else { return nil }
        for (i, x) in iv.enumerated() {
            if x.length < minTile || x.leftRamp < 0 || x.rightRamp < 0 || x.leftRamp > x.length || x.rightRamp > x.length { return nil }
            if i > 0 {
                let o = iv[i - 1].end - x.start
                if o < 0 || iv[i - 1].rightRamp != o || x.leftRamp != o { return nil }
            }
        }
        return iv
    }

    /// Official `_propagate_interval_through_upsample_hops` for one hop (`diffusion_tiling.py:909`): times the stride; on the
    /// causal temporal axis with stride 2 the duplicate frame is dropped (`end -= 1`, and `start -= 1` unless the origin).
    static func propagate(_ iv: DiffVAEInterval, stride: Int, causal: Bool) -> DiffVAEInterval {
        var start = iv.start * stride, end = iv.end * stride
        if causal && stride == 2 {
            end -= 1
            if iv.start != 0 { start -= 1 }
        }
        return DiffVAEInterval(start: start, end: end, leftRamp: iv.leftRamp * stride, rightRamp: iv.rightRamp * stride)
    }

    /// Official `compute_trapezoidal_mask_1d(length, left, right, left_starts_from_0=False)` (`tiling.py:13-49`), float32:
    /// the left ramp is `linspace(0, 1, left + 2)[1:-1]`, the right ramp `linspace(1, 0, right + 2)[1:-1]`; the two overlapping
    /// ramps of neighbouring tiles sum to 1 (partition of unity, so no weight buffer is needed).
    static func trapezoid(length: Int, left: Int, right: Int) -> [Float] {
        let l = max(0, min(left, length)), r = max(0, min(right, length))
        var m = [Float](repeating: 1, count: length)
        if l > 0 { for i in 0 ..< l { m[i] *= Float(Double(i + 1) / Double(l + 1)) } }
        if r > 0 { for i in 0 ..< r { m[length - r + i] *= Float(Double(r - i) / Double(r + 1)) } }
        return m
    }

    /// Official `masks_are_complementary` (`tiling.py:550`): per axis the masks of the unique out-slices sum to 1 everywhere, so the
    /// blend needs no weight buffer. False e.g. when a grown short last tile makes ramps overlap inside one tile.
    static func masksComplementary(_ tiles: [DiffVAETile], full: [Int]) -> Bool {
        for ax in 0 ..< 3 {
            var acc = [Float](repeating: 0, count: full[ax])
            var seen = Set<[Int]>()
            for t in tiles {
                let r = [t.outT, t.outH, t.outW][ax]
                guard seen.insert([r.lowerBound, r.upperBound]).inserted else { continue }
                for (i, v) in [t.maskT, t.maskH, t.maskW][ax].enumerated() { acc[r.lowerBound + i] += v }
            }
            if acc.contains(where: { abs($0 - 1) > 1e-5 }) { return false }
        }
        return true
    }

    static func roundUp(_ v: Int, _ m: Int) -> Int { (v + m - 1) / m * m }
    static func ceilDiv(_ a: Int, _ b: Int) -> Int { (a + b - 1) / b }
}

/// Tile sizes (in stage-4 cells) and overlaps (cells) of a tiled decode, plus the tile schedule they produce.
struct DiffVAETileLayout: Equatable {
    var tileCells: [Int]  // (t, h, w)
    var overlapCells: [Int]
}

struct DiffVAETile {
    var inT: Range<Int>, inH: Range<Int>, inW: Range<Int>  // stage-4 cells
    var outT: Range<Int>, outH: Range<Int>, outW: Range<Int>  // pixels
    var maskT: [Float], maskH: [Float], maskW: [Float]
    var isOrigin: Bool
    var padTrailing: Bool
}

/// What the stage-4 -> pixel step of a config looks like; everything the tiling needs from the header.
struct DiffVAETileGeometry {
    let pixelScale: [Int]  // pixels per stage-4 cell (t, h, w)
    let halos: [[Int]]  // [stage 4, stage 5] one-sided halo in cells
    let minTile: [Int]  // official `compute_tile_min_size`
    let overlapPixels: (frames: Int, hw: Int)  // official `recommended_pixel_overlaps`
    let up3: [Int]
    let patch: Int

    init(_ c: DiffVAEConfig) {
        let up3 = c.upsamples[c.upsamples.count - 1].stride
        self.up3 = up3
        patch = c.patchSize
        pixelScale = [up3[0], up3[1] * c.patchSize, up3[2] * c.patchSize]
        // `compute_tile_halos` (diffusion_tiling.py:783)
        let k4 = c.stageKernels[c.detStageCount - 1], d4 = c.stageDepths[c.detStageCount - 1]
        let k5 = c.stage5Kernel, d5 = c.stageDepths[c.stageDepths.count - 1]
        let h4 = (0 ..< 3).map { d4 * (k4[$0] / 2) }
        let h5 = (0 ..< 3).map { DiffVAETiling.ceilDiv(d5 * (k5[$0] / 2), up3[$0]) }
        halos = [h4, h5]
        // `compute_tile_min_size` (:774)
        minTile = (0 ..< 3).map { max(k4[$0], DiffVAETiling.ceilDiv(k5[$0], up3[$0])) }
        // `recommended_pixel_overlaps` (:843)
        let dom = (0 ..< 3).map { max(h4[$0], h5[$0]) }
        overlapPixels = (DiffVAETiling.roundUp(dom[0] * pixelScale[0], 8), DiffVAETiling.roundUp(max(dom[1], dom[2]) * pixelScale[1], 32))
    }

    /// The official overlaps (40 frames / 160 px for the shipped file) in cells.
    var overlapCells: [Int] { [overlapPixels.frames / pixelScale[0], overlapPixels.hw / pixelScale[1], overlapPixels.hw / pixelScale[2]] }

    /// Official `prepare_tile_schedule` (`diffusion_tiling.py:458-542`) for a stage-4 shape `s4 = (T, H, W)` (content cells,
    /// without the ghost). nil when a layout is invalid. Tiles come in t-major order, so tiles with the same temporal slice
    /// are consecutive (official `group_tiles_by_temporal_slice`).
    func schedule(s4: [Int], layout: DiffVAETileLayout) -> [DiffVAETile]? {
        var perAxis: [[(iv: DiffVAEInterval, px: DiffVAEInterval)]] = []
        for a in 0 ..< 3 {
            let size = max(layout.tileCells[a], layout.overlapCells[a] + 1)  // official `lower_threshold = max(2, overlap + 1)`
            guard let ivs = DiffVAETiling.splitBySize(length: s4[a], size: max(2, size), overlap: layout.overlapCells[a], minTile: minTile[a]) else { return nil }
            perAxis.append(ivs.map { iv in
                // time: causal propagate by the up3 stride; space: stride, then the patch (pure scaling)
                let px = a == 0
                    ? DiffVAETiling.propagate(iv, stride: up3[0], causal: true)
                    : DiffVAETiling.propagate(DiffVAETiling.propagate(iv, stride: up3[a], causal: false), stride: patch, causal: false)
                return (iv, px)
            })
        }
        var tiles: [DiffVAETile] = []
        for t in perAxis[0] { for h in perAxis[1] { for w in perAxis[2] {
            func mask(_ p: DiffVAEInterval) -> [Float] { DiffVAETiling.trapezoid(length: p.length, left: p.leftRamp, right: p.rightRamp) }
            tiles.append(DiffVAETile(
                inT: t.iv.start ..< t.iv.end, inH: h.iv.start ..< h.iv.end, inW: w.iv.start ..< w.iv.end,
                outT: t.px.start ..< t.px.end, outH: h.px.start ..< h.px.end, outW: w.px.start ..< w.px.end,
                maskT: mask(t.px), maskH: mask(h.px), maskW: mask(w.px),
                isOrigin: t.iv.start == 0, padTrailing: t.iv.end == s4[0]))
        } } }
        return tiles
    }
}

// MARK: - memory model and planner

/// Plan of a budgeted decode: untiled when everything fits, else the tile layout with the lowest overlap waste that fits.
public struct DiffVAEPlan: CustomStringConvertible {
    public let tiled: Bool
    /// Stage-4 cells per tile (t, h, w); the whole stage-4 extent when `tiled` is false.
    public let tileCells: [Int]
    public let tileCount: Int
    /// Modelled peak of the decode (MLX memory), bytes, without the weights.
    public let estimatedPeakBytes: Int
    /// False when even the smallest legal tile exceeds the budget (the smallest is used anyway).
    public let fits: Bool
    /// `processed volume / unique volume` of the tile layout (1 when untiled).
    public let overlapWaste: Double
    let layout: DiffVAETileLayout?

    public var description: String {
        tiled
            ? "tiled \(tileCount) tiles of \(tileCells) stage-4 cells (waste x\(String(format: "%.2f", overlapWaste))), modelled peak \(String(format: "%.1f", Double(estimatedPeakBytes) / 1e9)) GB\(fits ? "" : ", DOES NOT FIT the budget")"
            : "untiled, modelled peak \(String(format: "%.1f", Double(estimatedPeakBytes) / 1e9)) GB"
    }
}

/// Byte cost of the decode derived from the stage shapes (no constants per resolution). Activations are counted in units of
/// `c5 * dtypeBytes` per stage-5 token; `stage5TokenCoef` is the measured number of such units one token costs while a tile is
/// being decoded (stage-5 context + x + q/k/v + attention out + residual + the stage-4 upsample projection + the pixel output).
struct DiffVAEMemoryModel {
    let config: DiffVAEConfig
    let dtypeBytes: Int
    let accumulatorBytes: Int
    let mlpBudget: Int
    /// Measured (qis-bench `--budget-gb`, M3 Ultra, bf16; weights ~0.8 GB subtracted): the transient of a stage-5 tile is
    /// 6.6-7.4 x `tokens * c5 * dtypeBytes` (+ the 1 GiB MLP chunk) at 1344x768x241 (tile 64 x 80 x 104 tokens-cells) and 768x512x121.
    /// 8 keeps the model 5-8 % above the measurement.
    static let stage5TokenCoef = 8.0
    /// The untiled path is one shot (no way to back off): its estimate carries 10 % on top.
    static let untiledSafety = 1.1
    /// Measured: whole-volume stages 1-3, peak / (largest stage input + projection output + shuffled output).
    static let stages123Coef = 1.0
    /// Frames emitted per callback are limited to this many bytes of float32 output.
    static let emitSliceBytes = 256 << 20

    init(config: DiffVAEConfig, dtype: DType, mlpBudget: Int) {
        self.config = config
        dtypeBytes = dtype == .float32 ? 4 : 2
        accumulatorBytes = dtype == .float32 ? 4 : 2  // fp16 accumulator for bf16 (official `accumulator_dtype_for`)
        self.mlpBudget = mlpBudget
    }

    /// Resident stage-4 input feature `(T + ghost, H, W, c4)`.
    func featureBytes(s4: [Int], ghostCells: Int) -> Int { (s4[0] + ghostCells) * s4[1] * s4[2] * config.stageChannels[config.detStageCount - 1] * dtypeBytes }

    /// Whole-volume stages 1-3 (they are never tiled): per hop the input, the projection output and the shuffled output are alive.
    func stages123PeakBytes(latentWork: [Int]) -> Int {
        var cells = latentWork[0] * latentWork[1] * latentWork[2]
        var peak = 0
        for s in 0 ..< 3 {
            let (stride, red) = config.upsamples[s]
            let p = stride[0] * stride[1] * stride[2]
            let c = config.stageChannels[s]
            let projOut = cells * c * p / red * dtypeBytes
            let live = cells * c * dtypeBytes + 2 * projOut + mlpBudget
            peak = max(peak, Int(Double(live) * Self.stages123Coef))
            cells *= p
        }
        return peak
    }

    /// One stage-5 tile of `cells` stage-4 cells (the last tile also carries `ghostCells` extra time cells).
    func tileBytes(cells: [Int], ghostCells: Int, geometry g: DiffVAETileGeometry) -> Int {
        let tokens = (cells[0] + ghostCells) * g.up3[0] * cells[1] * g.up3[1] * cells[2] * g.up3[2]
        return Int(Double(tokens * config.stage5Channels * dtypeBytes) * Self.stage5TokenCoef) + mlpBudget
    }

    /// Group buffer + the retained overlap stub of the temporal blend, full output H x W, RGB, accumulator dtype.
    func accumulatorTotalBytes(pixelH: Int, pixelW: Int, tilePixelFrames: Int, overlapFrames: Int) -> Int {
        pixelH * pixelW * config.outChannels * accumulatorBytes * (tilePixelFrames + overlapFrames)
    }
}

extension DiffusionVideoDecoder {
    /// Plans a decode of a latent of `shape` `(1, 128, T, H, W)` under `budgetBytes` of MLX memory (weights excluded).
    public func planTiling(latentShape shape: [Int], budgetBytes: Int) -> DiffVAEPlan {
        plan(latentShape: shape, budgetBytes: budgetBytes, forcedLayout: nil)
    }

    func plan(latentShape shape: [Int], budgetBytes: Int, forcedLayout: DiffVAETileLayout?) -> DiffVAEPlan {
        let g = DiffVAETileGeometry(config)
        let geo = geometry(t: shape[2], h: shape[3], w: shape[4])
        let work = [shape[2] + geo.pad[0].before + geo.pad[0].after, shape[3] + geo.pad[1].before + geo.pad[1].after, shape[4] + geo.pad[2].before + geo.pad[2].after]
        let s4 = stage4Cells(latentWork: work)
        let ghostCells = stage4GhostCells(latentWork: work)
        let model = DiffVAEMemoryModel(config: config, dtype: computeDtype, mlpBudget: mlpBudgetBytes)
        let pixelFrames = geo.contextThw[0], pixelH = geo.contextThw[1] * config.patchSize, pixelW = geo.contextThw[2] * config.patchSize
        let noiseBytes = pixelFrames * pixelH * pixelW * config.outChannels * model.dtypeBytes
        let phaseA = noiseBytes + model.stages123PeakBytes(latentWork: work)
        let feature = model.featureBytes(s4: s4, ghostCells: ghostCells)
        let overlap = g.overlapCells
        let overlapFrames = overlap[0] * g.pixelScale[0]
        let totalCells = s4[0] * s4[1] * s4[2]

        func peak(_ cells: [Int]) -> Int {
            let acc = model.accumulatorTotalBytes(pixelH: pixelH, pixelW: pixelW, tilePixelFrames: cells[0] * g.pixelScale[0], overlapFrames: overlapFrames)
            return max(phaseA, noiseBytes + feature + acc + DiffVAEMemoryModel.emitSliceBytes + model.tileBytes(cells: cells, ghostCells: ghostCells, geometry: g))
        }
        if let l = forcedLayout {
            let n = g.schedule(s4: s4, layout: l)?.count ?? 0
            let e = peak(l.tileCells)
            return DiffVAEPlan(tiled: n > 1, tileCells: l.tileCells, tileCount: n, estimatedPeakBytes: e, fits: e <= budgetBytes, overlapWaste: 1, layout: l)
        }
        // untiled: stages 1-3, then the whole stage 5 and the whole float32 output (counted twice for the clamp temporaries)
        let wholeOut = pixelFrames * pixelH * pixelW * config.outChannels * 4
        let untiledPeak = Int(Double(max(phaseA, noiseBytes + model.tileBytes(cells: s4, ghostCells: 0, geometry: g) + 2 * wholeOut)) * DiffVAEMemoryModel.untiledSafety)
        if untiledPeak <= budgetBytes {
            return DiffVAEPlan(tiled: false, tileCells: s4, tileCount: 1, estimatedPeakBytes: untiledPeak, fits: true, overlapWaste: 1, layout: nil)
        }
        // tiled: tile sizes on the official grid (pixel size multiples of 8 frames / 32 px = 4 cells), overlaps official;
        // minimise the overlap waste among the layouts that fit; none fits -> the smallest peak.
        func sizes(_ a: Int) -> [Int] {
            var r = [s4[a]]
            var s = DiffVAETiling.roundUp(overlap[a] + 1, 4)
            while s < s4[a] { r.append(s); s += 4 }
            return r
        }
        func count(_ d: Int, _ s: Int, _ o: Int) -> Int { d <= s ? 1 : (d + s - 2 * o - 1) / (s - o) }
        var best: (waste: Double, cells: [Int], n: Int, peak: Int)?
        var smallest: (cells: [Int], n: Int, peak: Int)?
        for st in sizes(0) { for sh in sizes(1) { for sw in sizes(2) {
            let cells = [st, sh, sw]
            let n = count(s4[0], st, overlap[0]) * count(s4[1], sh, overlap[1]) * count(s4[2], sw, overlap[2])
            let p = peak(cells)
            let waste = Double(n * st * sh * sw) / Double(max(1, totalCells))
            if p <= budgetBytes, best == nil || waste < best!.waste - 1e-9 || (abs(waste - best!.waste) < 1e-9 && n < best!.n) { best = (waste, cells, n, p) }
            if smallest == nil || p < smallest!.peak { smallest = (cells, n, p) }
        } } }
        if let b = best {
            return DiffVAEPlan(tiled: true, tileCells: b.cells, tileCount: b.n, estimatedPeakBytes: b.peak, fits: true, overlapWaste: b.waste, layout: DiffVAETileLayout(tileCells: b.cells, overlapCells: overlap))
        }
        let s = smallest!
        return DiffVAEPlan(tiled: true, tileCells: s.cells, tileCount: s.n, estimatedPeakBytes: s.peak, fits: false, overlapWaste: Double(s.n * s.cells.reduce(1, *)) / Double(max(1, totalCells)),
                           layout: DiffVAETileLayout(tileCells: s.cells, overlapCells: overlap))
    }

    func stage4Cells(latentWork w: [Int]) -> [Int] { config.stage4Cells(latentWork: w) }
    func stage4GhostCells(latentWork w: [Int]) -> Int { config.stage4GhostCells(latentWork: w) }
}

extension DiffVAEConfig {
    /// Stage-4 input cells `(T, H, W)` of a (floor-padded) latent, ghost excluded: official `stage4_thw_from_latent`
    /// (`diffusion_tiling.py:748`).
    func stage4Cells(latentWork w: [Int]) -> [Int] {
        var (t, h, x) = (w[0], w[1], w[2])
        for i in 0 ..< 3 {
            let s = upsamples[i].stride
            t *= s[0]; h *= s[1]; x *= s[2]
            if s[0] == 2 { t -= 1 }
        }
        return [t, h, x]
    }

    /// Extra stage-4 time cells the ghost latent frames add.
    func stage4GhostCells(latentWork w: [Int]) -> Int {
        stage4Cells(latentWork: [w[0] + ghostLatentFrames, w[1], w[2]])[0] - stage4Cells(latentWork: w)[0]
    }
}
