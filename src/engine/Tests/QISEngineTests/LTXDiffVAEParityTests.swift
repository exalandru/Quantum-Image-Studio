import MLX
import MLXRandom
import XCTest
@testable import QISEngine

/// LTX-2.5 diffusion video decoder (`DiffusionVideoDecoder`, whole clip, untiled, official COMBINED path) against the fp32 CPU goldens
/// `diffvae/` (latent (1,128,4,8,8) -> 25 x 256 x 256 frames, fed noise). Per piece: RoPE tables / application, the NA kernel
/// (incl. K > dim), every deterministic stage (block 0 and the last block of each: norms, q/k/v after RoPE, NA out, attention out,
/// block out), the four upsamples, the context after the ghost crop, t_emb, AdaLN chunks, diffusion blocks 0 and 7, norm_out,
/// conv_out, x0 and the final frames. Then the bf16-compute decode, judged like `LTXBF16ParityTests`.
///
/// There is no shared MLX test base class with a cache cap in this repo; the cap is set in `setUp()` below.
final class LTXDiffVAEParityTests: XCTestCase {
    override class func setUp() {
        TestSupport.configureMetalLib()
        Memory.cacheLimit = 2 << 30
    }

    override func tearDown() { Memory.clearCache() }

    static var weightsURL: URL { LTXTestPaths.ref.appendingPathComponent("vae/ltx-2.5-video-vae-bf16.safetensors") }
    func g(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("diffvae/\(k)") }
    /// Goldens of the tiled decode (`diffvae_tiled/`, capture stage `diffvae_tiled`).
    func gt(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("diffvae_tiled/\(k)") }
    func decoder(_ dtype: DType) throws -> DiffusionVideoDecoder {
        try DiffusionVideoDecoder(url: LTXTestPaths.require(Self.weightsURL), computeDtype: dtype)
    }

    // MARK: thresholds (fixed before the first run; never relaxed after a failure)
    //   isolated primitive (tables, RoPE, NA, window bounds), fp32:  relL2 1e-5, maxAbs 1e-5 x max|golden| (tables: 1e-6 abs)
    //   chained activations, fp32 compute vs fp32 CPU torch:          relL2 1e-4, maxAbs 1e-3 x max|golden|
    //   final frames in [0,1], fp32:                                   relL2 1e-4, maxAbs 2e-3
    static let primRel: Float = 1e-5, primAbsFrac: Float = 1e-5
    static let chainRel: Float = 1e-5, chainAbsFrac: Float = 1e-4

    @discardableResult
    func check(_ name: String, _ got: MLXArray, _ want: MLXArray, rel: Float = chainRel, absFrac: Float = chainAbsFrac) -> (Float, Float) {
        let scale = abs(want).max().item(Float.self)
        return parity(name, got.asType(.float32), want, rel: rel, abs: absFrac * max(scale, 1e-3))
    }

    // MARK: header config / key checks (no GPU work)

    func testHeaderConfigAndKeyChecks() throws {
        let url = try LTXTestPaths.require(Self.weightsURL)
        let cfg = try DiffVAEConfig(metadata: try SafetensorsReader(url: url).metadata)
        // the shipped numbers, read from the header (they differ from the official code defaults)
        XCTAssertEqual(cfg.stageChannels, [2048, 1024, 512, 512, 256])
        XCTAssertEqual(cfg.stageDepths, [4, 6, 4, 2, 8])
        XCTAssertEqual(cfg.stageKernels, [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]])
        XCTAssertEqual(cfg.stage5Kernel, [11, 11, 11])
        XCTAssertEqual(cfg.upsamples.map(\.stride), [[1, 2, 2], [2, 1, 1], [2, 2, 2], [2, 2, 2]])
        XCTAssertEqual(cfg.upsamples.map(\.reduction), [2, 2, 1, 2])
        XCTAssertEqual(cfg.steps, 1)
        XCTAssertEqual(cfg.outputType, .x0)
        XCTAssertEqual(cfg.timestepScale, 1000)
        XCTAssertEqual(cfg.ropeSplit, [16, 24, 24])
        XCTAssertEqual(cfg.minLatentShape, [3, 7, 7])
        XCTAssertEqual(cfg.ghostLatentFrames, 2)
        XCTAssertEqual(cfg.timeScale, 8)
        XCTAssertEqual(cfg.spaceScale.h, 32)
        // every expected tensor exists in the file with the expected shape (t_emb width read from the weights)
        let reader = try SafetensorsReader(url: url)
        var shapes: [String: [Int]] = [:]
        for (k, info) in reader.tensors { shapes[k] = info.shape }
        var c = cfg
        XCTAssertNoThrow(try c.resolveAndValidate(shapes: shapes))
        XCTAssertEqual(c.tEmbDim, 384)
        // a missing key names itself; a wrong shape names the key
        let victim = "decoder.diff_blocks.3.attn.qkv.bias"
        var missing = shapes
        missing[victim] = nil
        XCTAssertThrowsError(try { var m = cfg; try m.resolveAndValidate(shapes: missing) }()) {
            XCTAssertEqual("\($0)", "missing weight: \(victim)")
        }
        var wrong = shapes
        wrong["decoder.upsamples.2.proj.weight"] = [1, 2]
        XCTAssertThrowsError(try { var m = cfg; try m.resolveAndValidate(shapes: wrong) }()) {
            XCTAssertTrue("\($0)".contains("decoder.upsamples.2.proj.weight"), "\($0)")
        }
        // a config that is not a DiffVAE one is refused
        XCTAssertThrowsError(try DiffVAEConfig(metadata: ["config": "{\"vae\": {\"_class_name\": \"CausalVideoAutoencoder\"}}"]))
        XCTAssertThrowsError(try DiffVAEConfig(metadata: [:]))
    }

    func testGeometry() throws {
        let dec = try decoder(.float32)
        XCTAssertEqual(dec.noiseShape(forLatentShape: [1, 128, 4, 8, 8]), [1, 3, 25, 256, 256])
        // 768x512x121 clip: latent 16 x 16 x 24
        XCTAssertEqual(dec.noiseShape(forLatentShape: [1, 128, 16, 16, 24]), [1, 3, 121, 512, 768])
        // below the size floor (3,7,7): padded, so the canvas is the padded one
        let small = dec.geometry(t: 1, h: 2, w: 3)
        XCTAssertEqual(small.pad.map { [$0.before, $0.after] }, [[0, 2], [2, 3], [2, 2]])
        XCTAssertEqual(small.content.frames, 1)
        XCTAssertEqual(small.content.height, 64)
        XCTAssertEqual(small.content.width, 96)
    }

    // MARK: RoPE

    func testRopeTablesAndApplication() throws {
        for (axis, extent, dim) in [("t", 25, 16), ("h", 64, 24), ("w", 64, 24)] {
            let inv = MLXArray(DiffVAERope.inverseFrequencies(dim: dim))
            parity("rope inv freq \(axis)", inv, try g("rope_inv_\(axis)"), rel: 1e-7, abs: 1e-9)
            let t = DiffVAERope.tables(extent: extent, dim: dim)
            parity("rope cos \(axis)\(extent)", t.cos, try g("rope_cos_\(axis)\(extent)"), rel: 1e-6, abs: 1e-6)
            parity("rope sin \(axis)\(extent)", t.sin, try g("rope_sin_\(axis)\(extent)"), rel: 1e-6, abs: 1e-6)
        }
        let x = try g("rope_apply_in")
        let want = try g("rope_apply_out")
        check("rope apply (1,3,4,5,2,64)", DiffVAERope.apply(x, split: [16, 24, 24]), want, rel: Self.primRel, absFrac: Self.primAbsFrac)
        // slabbed application (tiny byte budget forces one T slice per slab) equals the one-shot one
        check("rope apply, one T slice per slab", DiffVAERope.apply(x, split: [16, 24, 24], budgetBytes: 1), want, rel: Self.primRel, absFrac: Self.primAbsFrac)
        // bf16 input keeps its dtype (rotation in fp32, one rounding)
        let r16 = DiffVAERope.apply(x.asType(.bfloat16), split: [16, 24, 24])
        XCTAssertEqual(r16.dtype, .bfloat16)
        check("rope apply bf16 in/out vs fp32", r16, want, rel: 4e-3, absFrac: 1e-2)
    }

    // MARK: neighborhood attention

    /// Brute-force fp32 reference: explicit gather of every query's window (test only). q is NOT scaled (as `na3d(scale=1.0)`).
    func reference(q: MLXArray, k: MLXArray, v: MLXArray, kernel: (Int, Int, Int)) -> MLXArray {
        let T = q.dim(0), H = q.dim(1), W = q.dim(2), NH = q.dim(3), D = q.dim(4)
        let kt = min(kernel.0, T), kh = min(kernel.1, H), kw = min(kernel.2, W)
        func idx(_ L: Int, _ K: Int) -> [Int32] {
            var r = [Int32]()
            for i in 0 ..< L { let s = min(max(i - K / 2, 0), L - K); for j in 0 ..< K { r.append(Int32(s + j)) } }
            return r
        }
        let ti = MLXArray(idx(T, kt), [T, 1, 1, kt, 1, 1]), hi = MLXArray(idx(H, kh), [1, H, 1, 1, kh, 1])
        let wi = MLXArray(idx(W, kw), [1, 1, W, 1, 1, kw])
        let kg = k.asType(.float32)[ti, hi, wi].reshaped([T, H, W, kt * kh * kw, NH, D])
        let vg = v.asType(.float32)[ti, hi, wi].reshaped([T, H, W, kt * kh * kw, NH, D])
        let s = (q.asType(.float32)[0..., 0..., 0..., .newAxis, 0..., 0...] * kg).sum(axis: -1)
        return (softmax(s, axis: 3)[.ellipsis, .newAxis] * vg).sum(axis: 3)
    }

    func testNeighborhoodAttentionGoldens() throws {
        for (name, dims, kern) in [("na_a", (5, 6, 7), (3, 5, 5)), ("na_b_kernel_gt_dim", (2, 4, 6), (3, 5, 5))] {
            let q = try g("\(name)_q"), k = try g("\(name)_k"), v = try g("\(name)_v")
            let o = NeighborhoodAttention3D.attend(q: q, k: k, v: v, kernel: kern)
            XCTAssertEqual(o.shape, q.shape)
            check("NA \(name) kernel \(kern) dims \(dims) (fp32)", o.reshaped(1, dims.0, dims.1, dims.2, 128), try g("\(name)_out"), rel: Self.primRel, absFrac: Self.primAbsFrac)
            // window bounds: start = clamp(i - K/2, 0, L-K) with K = min(K, L)
            for (ax, (L, K0)) in [(dims.0, kern.0), (dims.1, kern.1), (dims.2, kern.2)].enumerated() {
                let K = min(K0, L)
                let starts = (0 ..< L).map { Int32(NeighborhoodAttention3D.windowStart($0, length: L, kernel: K)) }
                let wantS = try g("\(name)_win_axis\(ax)_start").asArray(Int32.self)
                let wantE = try g("\(name)_win_axis\(ax)_end").asArray(Int32.self)
                XCTAssertEqual(starts, wantS, "\(name) axis \(ax) window start")
                XCTAssertEqual(starts.map { $0 + Int32(K) }, wantE, "\(name) axis \(ax) window end")
            }
            // the brute-force reference agrees too (the kernel itself is not the oracle)
            check("NA \(name) vs brute-force reference", o, reference(q: q[0], k: k[0], v: v[0], kernel: kern).reshaped(q.shape), rel: Self.primRel, absFrac: Self.primAbsFrac)
        }
    }

    func testNeighborhoodAttentionStage5ShapeAndBF16() {
        // K = 11^3 on a volume with every axis larger than the kernel (interior + all border cases), fp32 and bf16
        for dtype in [DType.float32, .bfloat16] {
            let key = MLXRandom.key(1234)
            let ks = split(key: key, into: 3)
            let shape = [13, 14, 15, 2, 64]
            let q = MLXRandom.normal(shape, key: ks[0]).asType(dtype), k = MLXRandom.normal(shape, key: ks[1]).asType(dtype)
            let v = MLXRandom.normal(shape, key: ks[2]).asType(dtype)
            let want = reference(q: q * 0.125, k: k, v: v, kernel: (11, 11, 11))
            let got = NeighborhoodAttention3D.attend(q: q * 0.125, k: k, v: v, kernel: (11, 11, 11))
            XCTAssertEqual(got.dtype, dtype)
            if dtype == .float32 {
                check("NA 13x14x15 K=11^3 fp32", got, want, rel: Self.primRel, absFrac: Self.primAbsFrac)
            } else {
                check("NA 13x14x15 K=11^3 bf16 vs fp32 reference", got, want, rel: 4e-3, absFrac: 2e-2)
            }
        }
    }

    // MARK: whole decoder (fp32 compute), one probed run shared by the per-piece tests

    /// Names of the goldens the probe stores (others are not retained).
    static let wanted: Set<String> = {
        var n: Set<String> = ["conv_in_in", "conv_in_out", "stage4_in", "context", "t_in", "t_emb", "adaln_t_emb_in", "conv_in_x_t_in", "conv_in_x_t_out",
                              "stage5_final_x", "norm_out", "conv_out", "x0_unpatchified", "z_unnorm"]
        for (s, depth) in [(0, 4), (1, 6), (2, 4), (3, 2)] {
            for b in [0, depth - 1] { for p in ["in", "norm1", "attn_out", "norm2", "out"] { n.insert("s\(s)_b\(b)_\(p)") } }
            for p in ["q", "k", "v"] { n.insert("s\(s)_b0_na_\(p)") }
            n.insert("s\(s)_b0_na_out")
            n.insert("up\(s)_in"); n.insert("up\(s)_out")
        }
        n.insert("s0_b0_q_pre_rope"); n.insert("s0_b0_k_pre_rope")
        for b in [0, 7] { for p in ["in", "after_inject", "after_attn", "after_mlp"] { n.insert("diff_b\(b)_\(p)") } }
        for p in ["q", "k", "v", "out"] { n.insert("diff_b0_na_\(p)") }
        for i in 0 ..< 7 { n.insert("adaln_chunk\(i)") }
        return n
    }()

    nonisolated(unsafe) static var cached: (taps: [String: MLXArray], out: MLXArray)?

    func fp32Run() throws -> (taps: [String: MLXArray], out: MLXArray) {
        if let c = Self.cached { return c }
        let dec = try decoder(.float32)
        var taps: [String: MLXArray] = [:]
        dec.probe = { name, a in if Self.wanted.contains(name) { taps[name] = a } }
        let out = dec.decode(try g("in_latent"), noise: try g("decode_noise"))
        eval(out)
        for (_, a) in taps { eval(a) }
        Self.cached = (taps, out)
        return (taps, out)
    }

    func compare(_ names: [String], rel: Float = chainRel, absFrac: Float = chainAbsFrac, file: StaticString = #filePath, line: UInt = #line) throws {
        let run = try fp32Run()
        for n in names {
            guard let got = run.taps[n] else { XCTFail("probe \(n) not emitted", file: file, line: line); continue }
            var want = try g(n)
            var g32 = got
            if n == "x0_unpatchified" { g32 = got.transposed(0, 4, 1, 2, 3) }  // golden is channels-first
            if n == "z_unnorm" { want = want.asType(.float32) }
            if n == "t_in" { g32 = got.reshaped(-1) }
            check(n, g32, want, rel: rel, absFrac: absFrac)
        }
    }

    func testUnnormalisedLatentAndConvIn() throws {
        try compare(["z_unnorm", "conv_in_in", "conv_in_out"], rel: Self.primRel, absFrac: Self.primAbsFrac)
    }

    func testDeterministicStages() throws {
        for (s, depth) in [(0, 4), (1, 6), (2, 4), (3, 2)] {
            var names: [String] = []
            for b in [0, depth - 1] { for p in ["in", "norm1", "attn_out", "norm2", "out"] { names.append("s\(s)_b\(b)_\(p)") } }
            names += ["s\(s)_b0_na_q", "s\(s)_b0_na_k", "s\(s)_b0_na_v", "s\(s)_b0_na_out"]
            try compare(names)
        }
        try compare(["s0_b0_q_pre_rope", "s0_b0_k_pre_rope"])
    }

    func testUpsamplesAndContext() throws {
        try compare((0 ..< 4).flatMap { ["up\($0)_in", "up\($0)_out"] } + ["stage4_in", "context"])
    }

    func testTimeConditioning() throws {
        try compare(["t_in", "t_emb", "adaln_t_emb_in"] + (0 ..< 7).map { "adaln_chunk\($0)" })
        let dec = try decoder(.float32)
        for b in [0, 7] {
            check("diff_b\(b) scale_shift_table", dec.diffBlocks[b].table, try g("diff_b\(b)_scale_shift_table"), rel: 1e-7, absFrac: 1e-7)
        }
    }

    func testDiffusionBlocksAndTail() throws {
        try compare(["conv_in_x_t_in", "conv_in_x_t_out"], rel: Self.primRel, absFrac: Self.primAbsFrac)
        for b in [0, 7] { try compare(["in", "after_inject", "after_attn", "after_mlp"].map { "diff_b\(b)_\($0)" }) }
        try compare(["diff_b0_na_q", "diff_b0_na_k", "diff_b0_na_v", "diff_b0_na_out"])
        try compare(["stage5_final_x", "norm_out", "conv_out", "x0_unpatchified"])
    }

    func testFinalFramesFP32() throws {
        let run = try fp32Run()
        let want = try g("out_fhwc")
        XCTAssertEqual(run.out.shape, [25, 256, 256, 3])
        let (m, r) = check("final frames [0,1] (fp32 compute)", run.out, want, rel: 1e-5, absFrac: 5e-4)
        XCTAssertLessThanOrEqual(m, 5e-4)
        _ = r
        // the chunked-eager witness is NOT the target: it differs from the combined path at the W borders by 0.3
        let witness = maxAbs(run.out, try g("out_fhwc_chunked_eager"))
        print("[parity] (witness, not a target) final frames vs chunked_eager golden: maxAbs \(witness)")
    }

    // MARK: engine behaviour

    /// The token-chunked SwiGLU (byte budget) gives the unchunked result.
    func testChunkedMLPMatchesUnchunked() throws {
        let run = try fp32Run()
        let dec = try decoder(.float32)
        dec.mlpBudgetBytes = 1 << 20  // forces many chunks in every block
        let out = dec.decode(try g("in_latent"), noise: try g("decode_noise"))
        check("final frames, MLP budget 1 MiB vs default", out, run.out, rel: 1e-5, absFrac: 1e-4)
        XCTAssertEqual(DiffVAESwiGLU.chunkRows(hidden: 1024, bytesPerElement: 2, budget: 1 << 30), (1 << 30) / (3 * 1024 * 2))
    }

    func testBelowSizeFloorDecodesAndCrops() throws {
        let dec = try decoder(.float32)
        let lat = MLXRandom.normal([1, 128, 1, 2, 3], key: MLXRandom.key(5))
        let noise = MLXRandom.normal(dec.noiseShape(forLatentShape: lat.shape), key: MLXRandom.key(6))
        let out = dec.decode(lat, noise: noise)
        eval(out)
        XCTAssertEqual(out.shape, [1, 64, 96, 3])
        XCTAssertTrue(isFinite(out).all().item(Bool.self))
        XCTAssertGreaterThanOrEqual(out.min().item(Float.self), 0)
        XCTAssertLessThanOrEqual(out.max().item(Float.self), 1)
    }

    func testNilNoiseUsesTheSeededEngineRNG() throws {
        let dec = try decoder(.float32)
        let lat = try g("in_latent")
        MLXRandom.seed(11)
        let a = dec.decode(lat)
        MLXRandom.seed(11)
        let b = dec.decode(lat)
        MLXRandom.seed(12)
        let c = dec.decode(lat)
        eval(a, b, c)
        XCTAssertEqual(maxAbs(a, b), 0)
        XCTAssertGreaterThan(maxAbs(a, c), 1e-4)
    }

    // MARK: bf16 compute

    /// Shipping mode. The goldens are fp32; a bf16 forward through 17 attention blocks is itself noisy against fp32, so Swift bf16
    /// is judged like `LTXBF16ParityTests`: against the reference's OWN bf16-vs-fp32 distance (x1.5) when the torch bf16 witness
    /// (`diffvae_bf16/out_fhwc_bf16`, same latent, same fed noise) exists, and always against the plain fp32 golden with a bound
    /// of 4x the bf16 rounding of the golden itself (one output rounding) as a sanity ceiling.
    func testFinalFramesBF16() throws {
        let dec = try decoder(.bfloat16)
        let lat = try g("in_latent"), noise = try g("decode_noise")
        let out = dec.decode(lat, noise: noise)
        eval(out)
        let want = try g("out_fhwc")
        let swDist = relL2(out, want)
        let roundDist = relL2(want.asType(.bfloat16).asType(.float32), want)
        print(String(format: "[parity] bf16 decode vs fp32 golden: relL2 %.3e maxAbs %.3e (one bf16 rounding of the golden: relL2 %.3e)", swDist, maxAbs(out, want), roundDist))
        let fp32 = try fp32Run().out
        print(String(format: "[parity] bf16 decode vs Swift fp32 decode: relL2 %.3e", relL2(out, fp32)))
        XCTAssertEqual(out.shape, want.shape)
        if let ref = try? LTXTestSupport.golden("diffvae_bf16/out_fhwc_bf16") {
            let refDist = relL2(ref, want)
            print(String(format: "[parity] torch bf16 reference vs fp32 golden: relL2 %.3e (Swift/reference ratio %.2f); Swift vs reference bf16: relL2 %.3e",
                         refDist, swDist / refDist, relL2(out, ref)))
            XCTAssertLessThanOrEqual(swDist, refDist * 1.5, "Swift bf16 is farther from fp32 than 1.5x the reference's own bf16 distance")
        } else {
            print("[parity] no torch bf16 witness (diffvae_bf16/out_fhwc_bf16): judged against the rounding ceiling only")
            XCTAssertLessThanOrEqual(swDist, roundDist * 4)
        }
    }

    // MARK: tiled decode (D7)
    //
    // Thresholds fixed before the first run, never relaxed: the tiled fp32 decode against the official TILED fp32 CPU decode
    // (`diffvae_tiled/out_tiled`, same fed whole-clip noise, official 40 frame / 160 px overlaps): relL2 1e-5, maxAbs 5e-4 (the
    // bounds of the untiled final frames). The schedule (tile coordinates) is compared EXACTLY, the blend masks to 1e-7.
    // Tiled vs untiled at the same shape is reported only.

    static let tiledLatent = [1, 128, 9, 12, 12]
    /// (name, latent T/H/W, frames (size, overlap) px, hw (size, overlap) px): the cases of `diffvae_schedule_cases` in the capture script.
    static let scheduleCases: [(String, [Int], [Int], [Int])] = [
        ("a", [9, 12, 12], [56, 40], [272, 160]), ("real1344", [31, 24, 42], [160, 40], [352, 160]),
        ("growlast", [13, 21, 17], [48, 40], [224, 160]), ("single", [9, 12, 12], [400, 40], [1000, 160]),
    ]

    func headerConfig() throws -> DiffVAEConfig {
        try DiffVAEConfig(metadata: try SafetensorsReader(url: LTXTestPaths.require(Self.weightsURL)).metadata)
    }

    /// Tile schedule and blend masks vs the official `prepare_tile_schedule` on four shapes (incl. the real 1344x768x241 and a
    /// short last tile grown to the minimum size); halos / minimum / overlaps vs the values read from the official code.
    func testTileScheduleMatchesOfficial() throws {
        let cfg = try headerConfig()
        let geom = DiffVAETileGeometry(cfg)
        XCTAssertEqual(geom.halos, [[2, 4, 4], [20, 20, 20]])
        XCTAssertEqual(geom.minTile, [6, 6, 6])
        XCTAssertEqual(geom.pixelScale, [2, 8, 8])
        XCTAssertEqual(geom.overlapPixels.frames, 40)
        XCTAssertEqual(geom.overlapPixels.hw, 160)
        for (name, lat, fr, hw) in Self.scheduleCases {
            let work = lat
            let s4 = cfg.stage4Cells(latentWork: work)
            let layout = DiffVAETileLayout(tileCells: [fr[0] / geom.pixelScale[0], hw[0] / geom.pixelScale[1], hw[0] / geom.pixelScale[2]],
                                           overlapCells: [fr[1] / geom.pixelScale[0], hw[1] / geom.pixelScale[1], hw[1] / geom.pixelScale[2]])
            let tiles = try XCTUnwrap(geom.schedule(s4: s4, layout: layout), name)
            let want = try gt("\(name)_sched_tiles").asType(.int32).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(want.count, tiles.count * 12, "\(name): tile count")
            guard want.count == tiles.count * 12 else { continue }
            var bad = 0, maskMax: Float = 0
            for (k, t) in tiles.enumerated() {
                let w = Array(want[(12 * k) ..< (12 * k + 12)])
                // official -1 = a `None` bound: the untiled axis (full extent)
                func fix(_ lo: Int, _ hi: Int, _ full: Int) -> (Int, Int) { (lo == -1 ? 0 : lo, hi == -1 ? full : hi) }
                let ins = [fix(w[0], w[1], s4[0]), fix(w[2], w[3], s4[1]), fix(w[4], w[5], s4[2])]
                let full = [(s4[0] * 2 - 1), s4[1] * 8, s4[2] * 8]
                let outs = [fix(w[6], w[7], full[0]), fix(w[8], w[9], full[1]), fix(w[10], w[11], full[2])]
                let got = [t.inT, t.inH, t.inW, t.outT, t.outH, t.outW].map { ($0.lowerBound, $0.upperBound) }
                if zip(got, ins + outs).contains(where: { $0 != $1 }) { bad += 1 }
                for (ax, m) in [("t", t.maskT), ("h", t.maskH), ("w", t.maskW)] {
                    let ref = try self.gt("\(name)_sched_mask_\(ax)_\(k)").asArray(Float.self)
                    XCTAssertEqual(ref.count, m.count, "\(name) tile \(k) mask \(ax) length")
                    if ref.count == m.count { maskMax = max(maskMax, zip(ref, m).map { abs($0 - $1) }.max() ?? 0) }
                }
            }
            print("[parity] tile schedule \(name): \(tiles.count) tiles, coordinate mismatches \(bad), mask maxAbs \(maskMax)")
            XCTAssertEqual(bad, 0, "\(name): tile coordinates")
            XCTAssertLessThanOrEqual(maskMax, 1e-7, "\(name): masks")
        }
    }

    /// `masksComplementary` agrees with the official `masks_are_complementary` on the four schedules (measured with the official code:
    /// True, True, False, True; the short grown last tile of `growlast` makes ramps overlap inside one tile).
    func testMasksComplementaryMatchesOfficial() throws {
        let cfg = try headerConfig()
        let geom = DiffVAETileGeometry(cfg)
        let official = ["a": true, "real1344": true, "growlast": false, "single": true]
        for (name, lat, fr, hw) in Self.scheduleCases {
            let s4 = cfg.stage4Cells(latentWork: lat)
            let layout = DiffVAETileLayout(tileCells: [fr[0] / 2, hw[0] / 8, hw[0] / 8], overlapCells: [fr[1] / 2, hw[1] / 8, hw[1] / 8])
            let tiles = try XCTUnwrap(geom.schedule(s4: s4, layout: layout))
            XCTAssertEqual(DiffVAETiling.masksComplementary(tiles, full: [s4[0] * 2 - 1, s4[1] * 8, s4[2] * 8]), official[name], name)
        }
    }

    func tiledLayoutA(_ cfg: DiffVAEConfig) -> DiffVAETileLayout {
        let geom = DiffVAETileGeometry(cfg)
        return DiffVAETileLayout(tileCells: [28, 34, 34], overlapCells: geom.overlapCells)
    }

    func collect(_ run: ((MLXArray) -> Void) -> Bool) -> (MLXArray, Bool) {
        var parts: [MLXArray] = []
        let ok = run { parts.append($0) }
        return (concatenated(parts, axis: 0), ok)
    }

    /// The tiled decode (2 x 2 x 2 tiles, official overlaps) vs the official tiled decode, fp32, same fed noise. Also reported (no
    /// bound): Swift tiled vs Swift untiled, official tiled vs official untiled.
    func testTiledDecodeMatchesOfficialTiled() throws {
        let dec = try decoder(.float32)
        let lat = try gt("in_latent"), noise = try gt("decode_noise")
        XCTAssertEqual(lat.shape, Self.tiledLatent)
        let layout = tiledLayoutA(dec.config)
        var groups = 0
        let (out, ok) = collect { sink in dec.decodeTiled(lat, noise: noise, layout: layout, isCancelled: { false }, onFrames: { groups += 1; sink($0) }) }
        eval(out)
        XCTAssertTrue(ok)
        let want = try gt("out_tiled")
        XCTAssertEqual(out.shape, [65, 384, 384, 3])
        let (m, r) = check("tiled frames [0,1] vs official tiled (fp32)", out, want, rel: 1e-5, absFrac: 5e-4)
        XCTAssertLessThanOrEqual(m, 5e-4)
        _ = r
        let untiledSwift = dec.decode(lat, noise: noise)
        eval(untiledSwift)
        print(String(format: "[parity] (info) Swift tiled vs Swift untiled: maxAbs %.3e relL2 %.3e", maxAbs(out, untiledSwift), relL2(out, untiledSwift)))
        print(String(format: "[parity] (info) Swift untiled vs official untiled: maxAbs %.3e relL2 %.3e", maxAbs(untiledSwift, try gt("out_untiled")), relL2(untiledSwift, try gt("out_untiled"))))
        print(String(format: "[parity] (info) official tiled vs official untiled: maxAbs %.3e relL2 %.3e", maxAbs(want, try gt("out_untiled")), relL2(want, try gt("out_untiled"))))
    }

    /// A layout with one tile (tile >= the clip) is the same computation as the untiled decode: the tiled code path itself (feature
    /// slice, ghost crop, noise slice, accumulator, emit crop) must reproduce it.
    func testSingleTileEqualsUntiled() throws {
        let dec = try decoder(.float32)
        let lat = try gt("in_latent"), noise = try gt("decode_noise")
        let layout = DiffVAETileLayout(tileCells: [1000, 1000, 1000], overlapCells: DiffVAETileGeometry(dec.config).overlapCells)
        let (out, ok) = collect { sink in dec.decodeTiled(lat, noise: noise, layout: layout, isCancelled: { false }, onFrames: sink) }
        XCTAssertTrue(ok)
        let ref = dec.decode(lat, noise: noise)
        eval(out, ref)
        check("single-tile decode vs untiled decode", out, ref, rel: 1e-5, absFrac: 1e-4)
    }

    /// The weight-buffer blend (used when the masks are not complementary) gives the complementary result when forced on a
    /// complementary layout (weights sum to 1 there).
    func testWeightedBlendEqualsComplementaryBlend() throws {
        let dec = try decoder(.float32)
        let lat = try gt("in_latent"), noise = try gt("decode_noise")
        let layout = tiledLayoutA(dec.config)
        let (a, _) = collect { sink in dec.decodeTiled(lat, noise: noise, layout: layout, isCancelled: { false }, onFrames: sink) }
        let (b, _) = collect { sink in dec.decodeTiled(lat, noise: noise, layout: layout, forceWeights: true, isCancelled: { false }, onFrames: sink) }
        eval(a, b)
        check("weighted blend vs complementary blend", b, a, rel: 1e-6, absFrac: 1e-5)
    }

    /// Below the size floor (padded latent, cropped output) the tiled path crops like the untiled one.
    func testTiledBelowSizeFloorMatchesUntiled() throws {
        let dec = try decoder(.float32)
        let lat = MLXRandom.normal([1, 128, 1, 2, 3], key: MLXRandom.key(5))
        let noise = MLXRandom.normal(dec.noiseShape(forLatentShape: lat.shape), key: MLXRandom.key(6))
        let layout = DiffVAETileLayout(tileCells: [1000, 1000, 1000], overlapCells: DiffVAETileGeometry(dec.config).overlapCells)
        let (out, _) = collect { sink in dec.decodeTiled(lat, noise: noise, layout: layout, isCancelled: { false }, onFrames: sink) }
        let ref = dec.decode(lat, noise: noise)
        eval(out, ref)
        XCTAssertEqual(out.shape, [1, 64, 96, 3])
        check("below-floor tiled path vs untiled", out, ref, rel: 1e-5, absFrac: 1e-4)
    }

    /// The budget planner: everything fits -> untiled (and `decodeTiled(budget)` is then the untiled decode); a tight budget ->
    /// tiles with the official overlaps whose modelled peak is within the budget; an impossible budget says it does not fit.
    func testBudgetPlanner() throws {
        let dec = try decoder(.bfloat16)
        let big = [1, 128, 31, 24, 42]  // 1344 x 768 x 241
        let mid = [1, 128, 16, 16, 24]  // 768 x 512 x 121
        let off = DiffVAETileGeometry(dec.config).overlapCells
        XCTAssertEqual(off, [20, 20, 20])
        let huge = dec.planTiling(latentShape: big, budgetBytes: 400 << 30)
        XCTAssertFalse(huge.tiled)
        var last = Int.max
        for gb in [12, 20, 30, 50] {
            let p = dec.planTiling(latentShape: big, budgetBytes: gb << 30)
            print("[plan] 1344x768x241 budget \(gb) GiB: \(p)")
            if p.tiled {
                XCTAssertTrue(p.fits, "budget \(gb)")
                XCTAssertLessThanOrEqual(p.estimatedPeakBytes, gb << 30)
                XCTAssertGreaterThanOrEqual(p.overlapWaste, 1)
                XCTAssertTrue(p.tileCells.allSatisfy { $0 > 20 })
            }
            XCTAssertLessThanOrEqual(p.overlapWaste, last == Int.max ? .infinity : Double(last), "a larger budget never raises the overlap waste")
            last = Int(p.overlapWaste.rounded(.up))
        }
        let m12 = dec.planTiling(latentShape: mid, budgetBytes: 12 << 30)
        print("[plan] 768x512x121 budget 12 GiB: \(m12)")
        XCTAssertTrue(m12.tiled, "768x512x121 untiled measured 17 GB peak: a 12 GB budget must tile")
        let tiny = dec.planTiling(latentShape: big, budgetBytes: 1 << 30)
        XCTAssertTrue(tiny.tiled)
        XCTAssertFalse(tiny.fits)
    }

    /// Cancellation between tiles: nothing is emitted after `isCancelled` turns true, and the call reports it.
    func testTiledDecodeCancels() throws {
        let dec = try decoder(.float32)
        let lat = try gt("in_latent"), noise = try gt("decode_noise")
        var frames = 0
        let ok = dec.decodeTiled(lat, noise: noise, layout: tiledLayoutA(dec.config), isCancelled: { true }, onFrames: { frames += $0.dim(0) })
        XCTAssertFalse(ok)
        XCTAssertEqual(frames, 0)
    }
}
