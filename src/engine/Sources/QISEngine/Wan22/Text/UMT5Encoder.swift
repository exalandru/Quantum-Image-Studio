import Foundation
import MLX
import MLXFast

/// umT5-XXL encoder (`wan/modules/t5.py`: `T5Encoder` with `shared_pos=False`), the text conditioner of every Wan 2.2 variant.
///
/// Differences from the official forward that do not change the result: the official call pads the prompt to 512 tokens and masks the
/// padding with `finfo.min` (exactly zero softmax weight), then keeps `[:seq_len]`; here only the real tokens are encoded (no padding, no
/// mask). The relative-position buckets depend only on the distance between tokens, so the real-token rows are the same numbers.
/// Weights: bf16 as shipped, or Linear weights stored as MLX affine q8 (`.weight` packed + `.scales` + `.biases`, `LTXLinear`).
public final class UMT5Encoder {
    struct Block {
        let norm1: MLXArray, norm2: MLXArray
        let q: WanLinear, k: WanLinear, v: WanLinear, o: WanLinear
        let gate: WanLinear, fc1: WanLinear, fc2: WanLinear
        let relBias: MLXArray  // (buckets, heads)
    }
    public let config: UMT5Config
    let dtype: DType
    let embedding: MLXArray
    let finalNorm: MLXArray
    let blocks: [Block]

    /// `dtype`: compute dtype (bf16 in production, fp32 for the exact-twin parity runs).
    public init(weights s: LTXWeights, config: UMT5Config = .xxl, dtype: DType = .bfloat16) throws {
        self.config = config
        self.dtype = dtype
        embedding = try s["token_embedding.weight"]
        finalNorm = try s["norm.weight"]
        blocks = try (0..<config.layers).map { i in
            let b = s.sub("blocks.\(i).")
            return Block(
                norm1: try b["norm1.weight"], norm2: try b["norm2.weight"],
                q: try WanLinear(b, "attn.q", dtype: dtype), k: try WanLinear(b, "attn.k", dtype: dtype), v: try WanLinear(b, "attn.v", dtype: dtype), o: try WanLinear(b, "attn.o", dtype: dtype),
                gate: try WanLinear(b, "ffn.gate.0", dtype: dtype), fc1: try WanLinear(b, "ffn.fc1", dtype: dtype), fc2: try WanLinear(b, "ffn.fc2", dtype: dtype),
                relBias: try b["pos_embedding.embedding.weight"])
        }
    }

    public convenience init(url: URL, config: UMT5Config = .xxl, dtype: DType = .bfloat16) throws {
        try self.init(weights: try LTXWeights.load(url: url), config: config, dtype: dtype)
    }

    /// `T5RelativeEmbedding._relative_position_bucket` (bidirectional) for an `n` x `n` window, host-side in Double.
    /// The official code evaluates the logarithm in float32; the bucket index is its truncation, and no distance in 0..<512 lies within
    /// float32 rounding of an integer boundary (checked against the official bucket table in the parity test).
    static func bucketTable(_ n: Int, buckets: Int, maxDist: Int) -> [Int32] {
        let nb = buckets / 2, maxExact = nb / 2
        var out = [Int32](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0..<n {
                let rel = j - i  // arange(lk) - arange(lq)
                var bucket = rel > 0 ? nb : 0
                let r = abs(rel)
                var v = r
                if r >= maxExact {
                    let large = maxExact + Int(Float(log(Double(Float(r) / Float(maxExact))) / log(Double(maxDist) / Double(maxExact)) * Double(nb - maxExact)))
                    v = min(large, nb - 1)
                }
                bucket += v
                out[i * n + j] = Int32(bucket)
            }
        }
        return out
    }

    /// Final-layer-norm output for one prompt, `(ids.count, dim)` in the compute dtype.
    /// `taps`: layer indices whose output is also returned (parity only).
    public func encode(_ ids: [Int32], taps: Set<Int> = []) -> (output: MLXArray, taps: [Int: MLXArray]) {
        let n = ids.count
        let c = config
        let heads = c.heads, hd = c.dimAttn / heads
        var x = embedding[MLXArray(ids)].asType(dtype)
        let table = MLXArray(Self.bucketTable(n, buckets: c.buckets, maxDist: c.maxDist), [n, n])
        var recorded: [Int: MLXArray] = [:]
        func norm(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
            MLXFast.rmsNorm(x, weight: w.dtype == x.dtype ? w : w.asType(x.dtype), eps: c.eps)
        }
        for (li, b) in blocks.enumerated() {
            // attention: no 1/sqrt(d) scaling, additive per-layer relative bias
            let h = norm(x, b.norm1)
            func split(_ t: MLXArray) -> MLXArray { t.reshaped(1, n, heads, hd).transposed(0, 2, 1, 3) }
            let q = split(b.q(h)), k = split(b.k(h)), v = split(b.v(h))
            let bias = b.relBias.asType(dtype)[table].transposed(2, 0, 1).reshaped(1, heads, n, n)
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0, mask: .array(bias))
            x = x + b.o(a.transposed(0, 2, 1, 3).reshaped(1, n, c.dimAttn))
            // gated FFN: fc1(x) * gelu_tanh(gate(x))
            let f = norm(x, b.norm2)
            x = x + b.fc2(b.fc1(f) * geluTanh(b.gate(f)))
            if taps.contains(li) { recorded[li] = x[0] }
        }
        return (norm(x, finalNorm)[0], recorded)
    }
}
