import Foundation
import MLX
import MLXFast

/// 3D neighborhood attention with NATTEN `na3d` semantics (non-causal, dilation 1), as the official DiffVAE decoder calls it
/// (`scale=1.0`: the caller already scaled Q).
///
/// Window of a query at index `i` on an axis of length `L` with kernel `K` (`K = min(K, L)`):
/// `start = clamp(i - K/2, 0, L - K)`, keys `start ..< start + K`. The window shifts inward at the borders instead of
/// shrinking (official `fallback_na/eager.py`).
///
/// Implementation: one Metal thread per (query, head); the thread streams its own window straight from device memory with an
/// fp32 online softmax (a running max updated once per row of `KW` keys), so no key gather and no score matrix is ever
/// materialised (peak = the output). Chosen over a brick-batched masked SDPA in the D4 spike (14.7 s vs 21 s for the 8 stage-5
/// blocks, 6.1 GB vs 11-12.5 GB).
public enum NeighborhoodAttention3D {
    /// First key index of the window of query `i` on an axis of length `length` with (already clamped) kernel `kernel`.
    static func windowStart(_ i: Int, length: Int, kernel: Int) -> Int { min(max(i - kernel / 2, 0), length - kernel) }

    private static let source = """
        uint w = thread_position_in_grid.x;
        uint h = thread_position_in_grid.y;
        uint z = thread_position_in_grid.z;
        if (w >= (uint)W || h >= (uint)H) return;
        uint head = z % NH;
        uint t = z / NH;
        int st = clamp((int)t - KT / 2, 0, T - KT);
        int sh = clamp((int)h - KH / 2, 0, H - KH);
        int sw = clamp((int)w - KW / 2, 0, W - KW);
        const long rowStride = (long)NH * HD;
        long qoff = ((((long)t * H + h) * W + w) * NH + head) * HD;
        float qv[HD];
        for (int d = 0; d < HD; d++) qv[d] = float(q[qoff + d]);
        float acc[HD];
        for (int d = 0; d < HD; d++) acc[d] = 0.0f;
        float m = -INFINITY, l = 0.0f;
        for (int dt = 0; dt < KT; dt++) {
          for (int dh = 0; dh < KH; dh++) {
            long base = ((((long)(st + dt) * H + (sh + dh)) * W + sw) * NH + head) * HD;
            float s[KW];
            float rm = -INFINITY;
            for (int dw = 0; dw < KW; dw++) {
              const device T_* kp = k + base + dw * rowStride;
              float a = 0.0f;
              for (int d = 0; d < HD; d++) a += qv[d] * float(kp[d]);
              s[dw] = a;
              rm = max(rm, a);
            }
            float mn = max(m, rm);
            float alpha = exp(m - mn);
            l *= alpha;
            for (int d = 0; d < HD; d++) acc[d] *= alpha;
            for (int dw = 0; dw < KW; dw++) {
              float p = exp(s[dw] - mn);
              l += p;
              const device T_* vp = v + base + dw * rowStride;
              for (int d = 0; d < HD; d++) acc[d] += p * float(vp[d]);
            }
            m = mn;
          }
        }
        float inv = 1.0f / l;
        for (int d = 0; d < HD; d++) out[qoff + d] = static_cast<T_>(acc[d] * inv);
        """

    nonisolated(unsafe) private static let metalKernel = MLXFast.metalKernel(
        name: "na3d_thread", inputNames: ["q", "k", "v"], outputNames: ["out"], source: source)

    /// `q`, `k`, `v`: `(T, H, W, NH, D)` or `(1, T, H, W, NH, D)` (one clip), same dtype, contiguous. Returns the same shape
    /// and dtype as `q`. `kernel` is the window `(KT, KH, KW)`; an axis shorter than its kernel uses the whole axis.
    public static func attend(q: MLXArray, k: MLXArray, v: MLXArray, kernel: (Int, Int, Int)) -> MLXArray {
        let batched = q.ndim == 6
        if batched { precondition(q.dim(0) == 1, "NeighborhoodAttention3D: one clip at a time") }
        let shape5 = batched ? Array(q.shape.dropFirst()) : q.shape
        precondition(shape5.count == 5 && k.shape == q.shape && v.shape == q.shape, "NeighborhoodAttention3D: q/k/v must be (T,H,W,NH,D)")
        precondition(k.dtype == q.dtype && v.dtype == q.dtype, "NeighborhoodAttention3D: q/k/v dtype mismatch")
        let (T, H, W, NH, D) = (shape5[0], shape5[1], shape5[2], shape5[3], shape5[4])
        let kt = min(kernel.0, T), kh = min(kernel.1, H), kw = min(kernel.2, W)
        let flat = [T, H, W, NH, D]
        let tgx = min(32, W)
        let o = Self.metalKernel(
            [q.reshaped(flat), k.reshaped(flat), v.reshaped(flat)],
            template: [
                ("T_", q.dtype), ("T", T), ("H", H), ("W", W), ("NH", NH), ("HD", D), ("KT", kt), ("KH", kh), ("KW", kw),
            ],
            grid: (W, H, T * NH), threadGroup: (tgx, min(4, H), 1),
            outputShapes: [flat], outputDTypes: [q.dtype])[0]
        return batched ? o.reshaped([1] + flat) : o
    }
}
