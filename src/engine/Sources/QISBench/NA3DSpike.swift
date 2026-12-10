// D4 spike: 3D neighborhood attention (NATTEN na3d semantics) in MLX. Bench-only; nothing in QISEngine.
//   qis-bench na3d-spike correctness [--strategy brick|metal|all] [--brick b|bt,bh,bw]
//   qis-bench na3d-spike bench --strategy brick|metal --shape stage5|det1|T,H,W,NH,KT,KH,KW [--brick b] [--frames N] [--runs 3]
import Foundation
import MLX
import MLXFast
import MLXRandom

private let D = 64

// MARK: - window helpers

private func windowStart(_ i: Int, _ L: Int, _ K: Int) -> Int { min(max(i - K / 2, 0), L - K) }

// MARK: - brute-force reference (explicit gather, fp32)

/// q,k,v: (T,H,W,NH,D). Returns fp32 (T,H,W,NH,D).
func na3dReference(q: MLXArray, k: MLXArray, v: MLXArray, kernel: (Int, Int, Int)) -> MLXArray {
    let T = q.dim(0), H = q.dim(1), W = q.dim(2), NH = q.dim(3)
    let kt = min(kernel.0, T), kh = min(kernel.1, H), kw = min(kernel.2, W)
    func idx(_ L: Int, _ K: Int) -> [Int32] {
        var r = [Int32]()
        for i in 0 ..< L { let s = windowStart(i, L, K); for j in 0 ..< K { r.append(Int32(s + j)) } }
        return r
    }
    let ti = MLXArray(idx(T, kt), [T, 1, 1, kt, 1, 1])
    let hi = MLXArray(idx(H, kh), [1, H, 1, 1, kh, 1])
    let wi = MLXArray(idx(W, kw), [1, 1, W, 1, 1, kw])
    let kf = k.asType(.float32), vf = v.asType(.float32)
    // (T,H,W,kt,kh,kw,NH,D)
    let kg = kf[ti, hi, wi].reshaped([T, H, W, kt * kh * kw, NH, D])
    let vg = vf[ti, hi, wi].reshaped([T, H, W, kt * kh * kw, NH, D])
    let qf = q.asType(.float32) * Float(1.0 / Double(D).squareRoot())
    // scores (T,H,W,NH,kvol)
    let s = (qf[0..., 0..., 0..., .newAxis, 0..., 0...] * kg).sum(axis: -1)  // (T,H,W,kvol,NH)
    let p = softmax(s, axis: 3)
    return (p[.ellipsis, .newAxis] * vg).sum(axis: 3)
}

// MARK: - Strategy 1: brick-batched masked SDPA

private struct AxisPlan {
    var L: Int, K: Int, b: Int, nb: Int, kb: Int
    var keyIdx: [[Int32]]  // [nb][kb] gather indices (clamped)
    var mask: [[Bool]]  // [nb][b*kb] visible[qi][kj]
    init(L: Int, kernel: Int, brick: Int) {
        self.L = L
        K = min(kernel, L)
        b = min(brick, L)
        nb = (L + b - 1) / b
        kb = b + K - 1
        keyIdx = []
        mask = []
        for n in 0 ..< nb {
            let q0 = n * b
            let ks = windowStart(q0, L, K)
            keyIdx.append((0 ..< kb).map { Int32(min(ks + $0, L - 1)) })
            var m = [Bool](repeating: false, count: b * kb)
            for qi in 0 ..< b {
                let st = windowStart(q0 + qi, L, K)
                for j in 0 ..< kb {
                    let pos = ks + j
                    m[qi * kb + j] = pos >= st && pos < st + K
                }
            }
            mask.append(m)
        }
    }
}

/// seqTarget: approx number of (brick) sequences per SDPA call.
func na3dBrick(
    q: MLXArray, k: MLXArray, v: MLXArray, kernel: (Int, Int, Int), brick: (Int, Int, Int),
    seqTarget: Int = 256
) -> MLXArray {
    let T = q.dim(0), H = q.dim(1), W = q.dim(2), NH = q.dim(3)
    let pt = AxisPlan(L: T, kernel: kernel.0, brick: brick.0)
    let ph = AxisPlan(L: H, kernel: kernel.1, brick: brick.1)
    let pw = AxisPlan(L: W, kernel: kernel.2, brick: brick.2)
    let nq = pt.b * ph.b * pw.b, nk = pt.kb * ph.kb * pw.kb
    let qp = padded(
        q, widths: [
            IntOrPair((0, pt.nb * pt.b - T)), IntOrPair((0, ph.nb * ph.b - H)),
            IntOrPair((0, pw.nb * pw.b - W)), IntOrPair((0, 0)), IntOrPair((0, 0)),
        ])
    let scale = Float(1.0 / Double(D).squareRoot())
    let mw = MLXArray(pw.mask.flatMap { $0 }, [1, pw.nb, 1, 1, pw.b, 1, 1, pw.kb])
    let wIdx = MLXArray(pw.keyIdx.flatMap { $0 }, [pw.nb * pw.kb])
    let hc = max(1, seqTarget / pw.nb)
    var tRows = [MLXArray]()
    for bt in 0 ..< pt.nb {
        let tIdx = MLXArray(pt.keyIdx[bt], [pt.kb])
        let kt0 = take(k, tIdx, axis: 0)
        let vt0 = take(v, tIdx, axis: 0)
        let mt = MLXArray(pt.mask[bt], [1, 1, pt.b, 1, 1, pt.kb, 1, 1])
        var hRows = [MLXArray]()
        var h0 = 0
        while h0 < ph.nb {
            let h1 = min(h0 + hc, ph.nb)
            let n = h1 - h0
            // queries -> (n*nbw, NH, nq, D)
            var qb = qp[(bt * pt.b) ..< ((bt + 1) * pt.b), (h0 * ph.b) ..< (h1 * ph.b)]
            qb = qb.reshaped([pt.b, n, ph.b, pw.nb, pw.b, NH, D]).transposed(1, 3, 5, 0, 2, 4, 6)
                .reshaped([n * pw.nb, NH, nq, D])
            // keys -> (n*nbw, NH, nk, D)
            let hIdx = MLXArray(ph.keyIdx[h0 ..< h1].flatMap { $0 }, [n * ph.kb])
            func gatherKV(_ x: MLXArray) -> MLXArray {
                let y = take(take(x, hIdx, axis: 1), wIdx, axis: 2)
                return y.reshaped([pt.kb, n, ph.kb, pw.nb, pw.kb, NH, D]).transposed(1, 3, 5, 0, 2, 4, 6)
                    .reshaped([n * pw.nb, NH, nk, D])
            }
            let kb = gatherKV(kt0), vb = gatherKV(vt0)
            let mh = MLXArray(
                ph.mask[h0 ..< h1].flatMap { $0 }, [n, 1, 1, ph.b, 1, 1, ph.kb, 1])
            let vis = logicalAnd(logicalAnd(mt, mh), mw)  // (n,nbw,qt,qh,qw,kt,kh,kw)
            let mask = vis.reshaped([n * pw.nb, 1, nq, nk])
            let o = MLXFast.scaledDotProductAttention(
                queries: qb, keys: kb, values: vb, scale: scale, mask: mask)
            let ob = o.reshaped([n, pw.nb, NH, pt.b, ph.b, pw.b, D]).transposed(3, 0, 4, 1, 5, 2, 6)
                .reshaped([pt.b, n * ph.b, pw.nb * pw.b, NH, D])
            eval(ob)
            hRows.append(ob)
            h0 = h1
        }
        let row = hRows.count == 1 ? hRows[0] : concatenated(hRows, axis: 1)
        tRows.append(row)
    }
    var out = tRows.count == 1 ? tRows[0] : concatenated(tRows, axis: 0)
    out = out[0 ..< T, 0 ..< H, 0 ..< W]
    return out
}

// MARK: - Strategy 2: custom Metal kernel (one thread per query-head, online softmax fp32)

private let metalSource = """
    uint w = thread_position_in_grid.x;
    uint h = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;
    if (w >= (uint)W || h >= (uint)H) return;
    uint head = z % NH;
    uint t = z / NH;
    int st = clamp((int)t - KT / 2, 0, T - KT);
    int sh = clamp((int)h - KH / 2, 0, H - KH);
    int sw = clamp((int)w - KW / 2, 0, W - KW);
    const long rowStride = (long)NH * 64;
    long qoff = ((((long)t * H + h) * W + w) * NH + head) * 64;
    float qv[64];
    for (int d = 0; d < 64; d++) qv[d] = float(q[qoff + d]) * 0.125f;
    float acc[64];
    for (int d = 0; d < 64; d++) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int dt = 0; dt < KT; dt++) {
      for (int dh = 0; dh < KH; dh++) {
        long base = ((((long)(st + dt) * H + (sh + dh)) * W + sw) * NH + head) * 64;
        float s[KW];
        float rm = -INFINITY;
        for (int dw = 0; dw < KW; dw++) {
          const device T_* kp = k + base + dw * rowStride;
          float a = 0.0f;
          for (int d = 0; d < 64; d++) a += qv[d] * float(kp[d]);
          s[dw] = a;
          rm = max(rm, a);
        }
        float mn = max(m, rm);
        float alpha = exp(m - mn);
        l *= alpha;
        for (int d = 0; d < 64; d++) acc[d] *= alpha;
        for (int dw = 0; dw < KW; dw++) {
          float p = exp(s[dw] - mn);
          l += p;
          const device T_* vp = v + base + dw * rowStride;
          for (int d = 0; d < 64; d++) acc[d] += p * float(vp[d]);
        }
        m = mn;
      }
    }
    float inv = 1.0f / l;
    for (int d = 0; d < 64; d++) out[qoff + d] = static_cast<T_>(acc[d] * inv);
    """

func na3dMetal(q: MLXArray, k: MLXArray, v: MLXArray, kernel: (Int, Int, Int)) -> MLXArray {
    let T = q.dim(0), H = q.dim(1), W = q.dim(2), NH = q.dim(3)
    let kt = min(kernel.0, T), kh = min(kernel.1, H), kw = min(kernel.2, W)
    let kern = MLXFast.metalKernel(
        name: "na3d_thread", inputNames: ["q", "k", "v"], outputNames: ["out"], source: metalSource)
    let tgx = min(32, W)
    return kern(
        [q, k, v],
        template: [
            ("T_", q.dtype), ("T", T), ("H", H), ("W", W), ("NH", NH), ("KT", kt), ("KH", kh), ("KW", kw),
        ],
        grid: (W, H, T * NH), threadGroup: (tgx, min(4, H), 1),
        outputShapes: [q.shape], outputDTypes: [q.dtype])[0]
}

// MARK: - harness

private func errStats(_ a: MLXArray, ref: MLXArray) -> (maxAbs: Float, relL2: Float) {
    let d = a.asType(.float32) - ref
    let maxAbs = abs(d).max().item(Float.self)
    let rel = (sqrt((d * d).sum()) / sqrt((ref * ref).sum())).item(Float.self)
    return (maxAbs, rel)
}

private func parseBrick(_ s: String) -> (Int, Int, Int) {
    let p = s.split(separator: ",").compactMap { Int($0) }
    if p.count == 3 { return (p[0], p[1], p[2]) }
    return (p[0], p[0], p[0])
}

private func runStrategy(
    _ name: String, _ brick: (Int, Int, Int), q: MLXArray, k: MLXArray, v: MLXArray,
    kernel: (Int, Int, Int)
) -> MLXArray {
    switch name {
    case "brick": return na3dBrick(q: q, k: k, v: v, kernel: kernel, brick: brick)
    case "metal": return na3dMetal(q: q, k: k, v: v, kernel: kernel)
    default: fatalError("unknown strategy \(name)")
    }
}

private func correctness(strategies: [String], brick: (Int, Int, Int)) {
    let cases: [((Int, Int, Int), (Int, Int, Int), Int)] = [
        ((13, 14, 15), (11, 11, 11), 2),
        ((5, 9, 9), (3, 7, 7), 2),
        ((5, 6, 7), (11, 11, 11), 2),  // kernel > dim
    ]
    var allOK = true
    for (dims, kern, nh) in cases {
        for dtype in [DType.float32, .bfloat16] {
            MLXRandom.seed(1234)
            let shape = [dims.0, dims.1, dims.2, nh, D]
            let q = MLXRandom.normal(shape).asType(dtype)
            let k = MLXRandom.normal(shape).asType(dtype)
            let v = MLXRandom.normal(shape).asType(dtype)
            let ref = na3dReference(q: q, k: k, v: v, kernel: kern)
            eval(ref)
            for s in strategies {
                let o = runStrategy(s, brick, q: q, k: k, v: v, kernel: kern)
                eval(o)
                let e = errStats(o, ref: ref)
                // fp32 should be ~1e-5; bf16 ~ bf16 rounding of output (<~1e-2 rel)
                let ok = dtype == .float32 ? (e.relL2 < 1e-4) : (e.relL2 < 1.5e-2)
                if !ok { allOK = false }
                print(
                    "CORR \(s) brick=\(brick) dims=\(dims) K=\(kern) \(dtype): maxAbs=\(e.maxAbs) relL2=\(e.relL2) \(ok ? "OK" : "FAIL")"
                )
            }
        }
    }
    print(allOK ? "CORRECTNESS: ALL OK" : "CORRECTNESS: FAILURES")
}

private func bench(strategy: String, shape: String, brick: (Int, Int, Int), frames: Int?, runs: Int) {
    var T: Int, H: Int, W: Int, NH: Int, kern: (Int, Int, Int)
    switch shape {
    case "stage5": (T, H, W, NH, kern) = (121, 128, 192, 4, (11, 11, 11))
    case "det1": (T, H, W, NH, kern) = (18, 16, 24, 32, (3, 7, 7))
    default:
        let p = shape.split(separator: ",").compactMap { Int($0) }
        (T, H, W, NH, kern) = (p[0], p[1], p[2], p[3], (p[4], p[5], p[6]))
    }
    if let frames { T = frames }
    Memory.cacheLimit = 8 * 1024 * 1024 * 1024
    MLXRandom.seed(7)
    let dims = [T, H, W, NH, D]
    let q = MLXRandom.normal(dims).asType(.bfloat16)
    let k = MLXRandom.normal(dims).asType(.bfloat16)
    let v = MLXRandom.normal(dims).asType(.bfloat16)
    eval(q, k, v)
    let inputBytes = 3 * q.nbytes
    GPU.resetPeakMemory()
    var times = [Double]()
    var lastOut: MLXArray? = nil
    for r in 0 ... runs {
        let t0 = Date()
        let o = runStrategy(strategy, brick, q: q, k: k, v: v, kernel: kern)
        eval(o)
        let dt = Date().timeIntervalSince(t0)
        if r == 0 { print(String(format: "warmup: %.3f s", dt)) } else { times.append(dt) }
        if r == runs { lastOut = o }
    }
    let med = times.sorted()[times.count / 2]
    let peak = Double(Memory.peakMemory) / 1e9
    let flops = 4.0 * Double(T * H * W) * Double(kern.0 * kern.1 * kern.2) * Double(NH * D)
    print("BENCH strategy=\(strategy) brick=\(brick) shape=\(shape) T=\(T) H=\(H) W=\(W) NH=\(NH) K=\(kern)")
    print("  times: \(times.map { String(format: "%.3f", $0) }.joined(separator: ", ")) s; median \(String(format: "%.3f", med)) s")
    print(String(format: "  effective useful TFLOP/s: %.2f", flops / med / 1e12))
    print(String(format: "  peak GPU mem: %.2f GB (inputs %.2f GB, out %.2f GB)", peak, Double(inputBytes) / 1e9, Double(q.nbytes) / 1e9))
    if let lo = lastOut {
        print("  finite output: \(isFinite(lo.asType(.float32)).all().item(Bool.self))")
    }
    if shape == "stage5" && frames == nil {
        print(String(format: "  extrapolated 8 blocks: %.2f s (threshold 25 s)", med * 8))
    }
}

func runNA3DSpike(_ args: [String]) {
    func opt(_ name: String) -> String? {
        if let i = args.firstIndex(of: name), i + 1 < args.count { return args[i + 1] }
        return nil
    }
    let mode = args.count > 1 ? args[1] : "correctness"
    let strategy = opt("--strategy") ?? "all"
    let brick = parseBrick(opt("--brick") ?? "6")
    switch mode {
    case "correctness":
        correctness(strategies: strategy == "all" ? ["brick", "metal"] : [strategy], brick: brick)
    case "bench":
        bench(
            strategy: strategy, shape: opt("--shape") ?? "stage5", brick: brick,
            frames: opt("--frames").flatMap { Int($0) }, runs: Int(opt("--runs") ?? "3") ?? 3)
    default:
        print("usage: qis-bench na3d-spike correctness|bench ...")
    }
}
