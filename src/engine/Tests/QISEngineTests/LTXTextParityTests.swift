import MLX
import XCTest
@testable import QISEngine

/// Gemma 4 12B conditioner + feature extractor + connectors against the official PyTorch fp32 goldens
/// (`text_fp32`, tokens from `tokens`). fp32 compute on bf16-resident weights.
final class LTXTextParityTests: XCTestCase {
    override class func setUp() { TestSupport.configureMetalLib() }

    func testGemmaHiddenStatesFeaturesAndContexts() throws {
        let te = try LTXTestPaths.require(LTXTestPaths.textEncoder)
        let dit = try LTXTestPaths.require(LTXTestPaths.transformer)
        for k in ["tokens/fox_ids", "text_fp32/fox_hidden_48", "text_fp32/fox_ctx_video"] {
            _ = try LTXTestSupport.golden(k)
        }
        let ids = try LTXTestSupport.golden("tokens/fox_ids").asType(.int32).reshaped(1, -1)
        let mask = try LTXTestSupport.golden("tokens/fox_mask").asType(.int32).reshaped(1, -1)
        let valid = Int(mask.sum().item(Int32.self))
        let enc = try GemmaEncoder(textEncoderURL: te, dtype: .float32)
        let states = enc.allHiddenStates(tokenIds: ids, attentionMask: mask)
        XCTAssertEqual(states.count, 49)
        let t = ids.dim(1)
        for layer in [0, 1, 24, 47, 48] {
            let want = try LTXTestSupport.golden("text_fp32/fox_hidden_\(layer)")  // (T, 3840)
            // padding rows are garbage in both implementations: compare the real tokens only
            parity("gemma hidden[\(layer)] (valid tokens)", states[layer][0, (t - valid)..., 0...], want[(t - valid)..., 0...],
                   rel: layer == 0 ? 1e-6 : 5e-3)
        }
        let textStore = try LTXWeights.load(url: te, keep: { $0.hasPrefix("text_embedding_projection.") })
        let ditStore = try LTXWeights.load(
            url: dit, prefix: "model.diffusion_model.",
            keep: { $0.contains("_embeddings_connector.") })
        let cond = try TextConditioner(textStore: textStore, ditStore: ditStore, computeDtype: .float32)
        // features / contexts from the GOLDEN hidden states are not available beyond 5 layers: use our own states
        let (fv, fa) = cond.features(states, mask: mask)
        parity("feature extractor video", fv[0], try LTXTestSupport.golden("text_fp32/fox_feat_video"), rel: 5e-3)
        parity("feature extractor audio", fa[0], try LTXTestSupport.golden("text_fp32/fox_feat_audio"), rel: 5e-3)
        let (cv, ca) = cond.contexts(states, mask: mask)
        parity("connector video context", cv[0], try LTXTestSupport.golden("text_fp32/fox_ctx_video"), rel: 5e-3)
        parity("connector audio context", ca[0], try LTXTestSupport.golden("text_fp32/fox_ctx_audio"), rel: 5e-3)
    }

    /// Production path: bf16 compute, prompt left-padded to 1024 tokens. All states finite; real-token states close
    /// to the unpadded bf16 run (padding must not leak).
    func testBF16PaddedToMaxLengthIsFiniteAndMatchesUnpadded() throws {
        let te = try LTXTestPaths.require(LTXTestPaths.textEncoder)
        let ids = try LTXTestSupport.golden("tokens/fox_ids").asType(.int32).reshaped(1, -1)
        let t = ids.dim(1)
        let enc = try GemmaEncoder(textEncoderURL: te, dtype: .bfloat16)
        let plain = enc.allHiddenStates(tokenIds: ids, attentionMask: MLXArray.ones([1, t], dtype: .int32))
        let pad = 1024 - t
        let pids = concatenated([MLXArray.zeros([1, pad], dtype: .int32), ids], axis: 1)
        let pmask = concatenated([MLXArray.zeros([1, pad], dtype: .int32), MLXArray.ones([1, t], dtype: .int32)], axis: 1)
        let padded = enc.allHiddenStates(tokenIds: pids, attentionMask: pmask)
        for l in [1, 24, 48] {
            let bad = (.!isFinite(padded[l].asType(.float32))).sum().item(Int.self)
            XCTAssertEqual(bad, 0, "layer \(l) has non-finite values")
            parity("padded vs unpadded bf16 hidden[\(l)] (real tokens)", padded[l][0, pad...], plain[l][0], rel: 2e-2)
        }
    }
}
