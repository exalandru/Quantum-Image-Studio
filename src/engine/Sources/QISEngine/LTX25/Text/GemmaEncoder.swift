import Foundation
import MLX
import MLXNN
@_spi(GemmaEncoder) import MLXLLM
@_spi(GemmaEncoder) import MLXLMCommon

/// Gemma 4 12B (LTX-tuned `gemma4_unified`) text backbone used as a feature extractor: all 49 hidden states.
/// The decoder layers are mlx-swift-lm's `Gemma4DecoderLayer` (SPI), weights come straight from the LTX
/// text-encoder safetensors (`model.layers.N...`, no remap). Attention mask: causal + left-padding on every layer
/// (the sliding window of 1024 equals the prompt length, so it never bites).
public final class GemmaEncoder {
    public let model: Gemma4TextModel
    public let hiddenSize: Int

    public static let maxLength = 1024

    public convenience init(textEncoderURL: URL, dtype: DType = .bfloat16) throws {
        try self.init(files: [textEncoderURL], dtype: dtype)
    }

    /// Measurement hook: quantize the official bf16 weights in memory (`bitsFor(key)` -> bits or nil) before they are
    /// loaded, exactly as the converter does (`quantized(wb, groupSize: 64, bits:)`).
    public convenience init(textEncoderURL: URL, dtype: DType = .bfloat16, quantizeAtLoad bitsFor: @escaping (String) -> Int?) throws {
        try self.init(files: [textEncoderURL], dtype: dtype, quantizeAtLoad: bitsFor)
    }

    /// `files`: the official single file or the converted shards. Quantized layers (`<path>.scales` present) are
    /// swapped for `QuantizedLinear` before the weights are loaded; bit width follows from the stored shapes.
    /// `facts`: the job's `bits` / `groupSize`, checked against the stored Linears before the layers are built.
    public init(files: [URL], dtype: DType = .bfloat16, facts: (bits: Int, groupSize: Int)? = nil,
                quantizeAtLoad bitsFor: ((String) -> Int?)? = nil) throws {
        guard let first = files.first else { throw LTXError.message("text encoder: no files") }
        let header = try SafetensorsReader(url: first)
        guard let cfgStr = header.metadata["gemma_config"], let cfgData = cfgStr.data(using: .utf8),
              let root = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
              let text = root["text_config"]
        else { throw LTXError.message("text encoder file has no gemma_config metadata") }
        let config = try JSONDecoder().decode(Gemma4TextConfiguration.self, from: JSONSerialization.data(withJSONObject: text))
        hiddenSize = config.hiddenSize
        model = Gemma4TextModel(config)
        var all: [String: MLXArray] = [:]
        for f in files {
            for (k, v) in try loadSafetensors(f) where k.hasPrefix("model.") { all[k] = v }
        }
        if let facts { try LTXQuantFacts.verify(all, component: "text_encoder", bits: facts.bits, groupSize: facts.groupSize) }
        if let bitsFor {
            for k in Array(all.keys) {
                guard k.hasSuffix(".weight"), let bits = bitsFor(k), let w = all[k] else { continue }
                let (wq, sc, bi) = quantized(w.dtype == .bfloat16 ? w : w.asType(.bfloat16), groupSize: LTXLinear.groupSize, bits: bits, mode: .affine)
                let base = String(k.dropLast(".weight".count))
                all[k] = wq; all["\(base).scales"] = sc; all["\(base).biases"] = bi!
            }
        }
        // quantized modules: the stored triplet decides, per path
        // (per layer: layers 40-47 have no v_proj, and a sparse array breaks `quantize(model:)` on the whole model)
        for (i, layer) in model.model.layers.enumerated() {
            quantize(model: layer) { path, module in
                guard module is Linear, let w = all["model.layers.\(i).\(path).weight"], let sc = all["model.layers.\(i).\(path).scales"] else { return nil }
                return (LTXLinear.groupSize, w.dim(1) * 32 / (sc.dim(1) * LTXLinear.groupSize), .affine)
            }
        }
        var params: [String: MLXArray] = [:]
        for (k, v) in all {
            let isPacked = k.hasSuffix(".scales") || k.hasSuffix(".biases") || (v.dtype == .uint32)
            params[k] = (isPacked || v.dtype == dtype) ? v : v.asType(dtype)
        }
        try model.update(parameters: ModuleParameters.unflattened(params), verify: [.all])
        eval(model)
    }

    /// Additive (1,1,T,T) mask: causal AND key-not-padding. `attentionMask`: (1, T) with 1 = real token.
    static func mask(_ attentionMask: MLXArray, dtype: DType) -> MLXArray {
        let t = attentionMask.dim(1)
        let idx = MLXArray(0 ..< Int32(t))
        let causal = idx.reshaped(1, t) .<= idx.reshaped(t, 1)  // [i, j]: j <= i
        let keep = causal .&& (attentionMask.reshaped(1, t) .> 0)
        // -Float.greatestFiniteMagnitude rounds to -inf in bf16 (max 3.3895e38), which turns fully-masked padding rows
        // into NaN; use a value representable in every dtype.
        let neg = MLXArray(dtype == .float32 ? -Float.greatestFiniteMagnitude : -3.0e38).asType(dtype)
        return which(keep, MLXArray(0).asType(dtype), neg).reshaped(1, 1, t, t)
    }

    /// The 49 hidden states: scaled embedding, one per layer, the last one passed through the final norm
    /// (HF `output_hidden_states` convention).
    public func allHiddenStates(tokenIds: MLXArray, attentionMask: MLXArray, onLayer: ((Int) -> Void)? = nil) -> [MLXArray] {
        let inner = model.model
        var h = inner.embedTokens(tokenIds) * inner.embedScale
        var states: [MLXArray] = [h]
        let m = MLXFast.ScaledDotProductAttentionMaskMode.array(Self.mask(attentionMask, dtype: h.dtype))
        for (i, layer) in inner.layers.enumerated() {
            let (out, _, _) = layer(h, mask: m, cache: nil, perLayerInput: nil, sharedKV: nil, positionOffset: nil)
            h = out
            eval(h)
            states.append(h)
            onLayer?(i)
        }
        states[states.count - 1] = inner.norm(states[states.count - 1])
        eval(states[states.count - 1])
        return states
    }
}
