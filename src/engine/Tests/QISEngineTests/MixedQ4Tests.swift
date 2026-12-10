import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Mixed 4-bit models (Anima and LTX-2.5): the converters write the right width per tensor kind at `bits: 4`, the loaders accept a
/// mixed model and refuse a wrong width, and the job accepts `bits: 4`. Everything is synthetic (tiny tensors, no weights, no GPU).
final class MixedQ4Tests: XCTestCase {
    private var tempDir: URL!

    override func invokeTest() {
        Device.withDefaultDevice(.cpu) { super.invokeTest() }
    }

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-q4-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
    }

    // MARK: helpers

    private func w(_ rows: Int = 64, _ cols: Int = 64) -> MLXArray {
        MLXRandom.normal([rows, cols]).asType(.bfloat16)
    }

    private func write(_ url: URL, _ entries: [(String, MLXArray)], metadata: [String: String] = [:]) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let planned = try entries.map { try PlannedOutputTensor(name: $0.0, dtype: SafetensorsDType.from(mlxDType: $0.1.dtype), shape: $0.1.shape) }
        let writer = try SafetensorsSingleShardWriter(url: url, plannedTensors: planned, metadata: metadata)
        for (name, array) in entries { eval(array); try writer.append(name: name, array: array) }
        _ = try writer.finalize()
    }

    /// Width of every Linear of `file` by output key (`.weight` of a quantized triplet), nil for a tensor stored dense.
    private func widths(_ file: URL, groupSize: Int = 64) throws -> [String: Int?] {
        let tensors = try loadSafetensors(file)
        var out: [String: Int?] = [:]
        for (key, t) in tensors where key.hasSuffix(".weight") {
            let base = String(key.dropLast(".weight".count))
            if let s = tensors[base + ".scales"] {
                out[base] = LTXQuantFacts.bits(packed: t.shape, scales: s.shape, groupSize: groupSize) ?? -1
            } else if t.ndim == 2 {
                out[base] = .some(nil)  // a dense matrix
            }
        }
        return out
    }

    private func shard(_ dir: URL) throws -> URL {
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "safetensors" }
        XCTAssertEqual(files.count, 1, "\(dir.lastPathComponent) holds one shard")
        return try XCTUnwrap(files.first)
    }

    // MARK: - the protocol surface

    func testEveryFamilyOffersFourBits() {
        XCTAssertEqual(QISQuantizationPredicate.supportedBits(for: .anima), [8, 6, 4])
        XCTAssertEqual(QISQuantizationPredicate.supportedBits(for: .ltx25), [8, 6, 4])
        for f in QISModelFamily.allCases { XCTAssertEqual(QISQuantizationPredicate.supportedBits(for: f), [8, 6, 4], "\(f)") }
    }

    func testJobsAcceptBitsFourForAnimaAndLTX() throws {
        let blob = tempDir.appendingPathComponent("blob"); try Data("x".utf8).write(to: blob)
        func model(_ id: String, _ keys: [String]) -> [String: Any] {
            ["modelId": id, "variant": "q4", "bits": 4, "groupSize": 64, "files": Dictionary(uniqueKeysWithValues: keys.map { ($0, blob.path) })]
        }
        let ltxKeys = ["transformer/model-00001.safetensors", "text_encoder/model-00001.safetensors", "video_vae/v.safetensors", "audio_vae/a.safetensors",
                       "upscaler/u.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
        let ltx = try LTXSource(job: try JobWeights.parse(["models": [model("ltx-2.5-distilled", ltxKeys)]]))
        XCTAssertEqual(ltx.bits, 4)
        XCTAssertEqual(LTXResidency.identity(ltx)?.model, "ltx25-q4", "a q4 LTX model is resident like q8 / q6")

        let animaKeys = ["text_encoder/model.safetensors", "text_conditioner/c.safetensors", "transformer_aesthetic/t.safetensors",
                         "transformer_turbo/t.safetensors", "vae/v.safetensors", "tokenizer/tokenizer.json", "t5_tokenizer/tokenizer.json"]
        let anima = try QISStoreModel(family: .anima, weights: try JobWeights.parse(["models": [model("anima", animaKeys)]]))
        XCTAssertEqual(try anima.bits(for: .textEncoder), 4)
        XCTAssertEqual(try anima.bits(for: .transformerTurbo), 4)
        // a width that is not 8 / 6 / 4 is still refused by the job parser
        XCTAssertThrowsError(try JobWeights.parse(["models": [["modelId": "anima", "variant": "q5", "bits": 5, "groupSize": 64, "files": ["a/b.safetensors": blob.path]] as [String: Any]]]))
    }

    // MARK: - Anima

    func testAnimaPolicyProtectsTheSensitivePaths() {
        let p = AnimaQuantPolicy.self
        let protected = [
            "time_embed.t_embedder.linear_1.weight", "time_embed.t_embedder.linear_2.weight", "norm_out.linear_1.weight", "norm_out.linear_2.weight",
            "proj_out.weight", "transformer_blocks.12.attn2.to_q.weight", "transformer_blocks.12.attn2.to_k.weight", "transformer_blocks.12.attn2.to_v.weight",
            "transformer_blocks.12.attn2.to_out.0.weight", "transformer_blocks.12.norm1.linear_1.weight", "transformer_blocks.12.norm2.linear_2.weight",
            "transformer_blocks.12.norm3.linear_1.weight", "transformer_blocks.0.attn1.to_q.weight", "transformer_blocks.0.ff.net.2.weight",
            "transformer_blocks.27.attn1.to_v.weight", "transformer_blocks.27.ff.net.0.proj.weight",
        ]
        let bulk = [
            "transformer_blocks.1.attn1.to_q.weight", "transformer_blocks.12.attn1.to_k.weight", "transformer_blocks.12.attn1.to_v.weight",
            "transformer_blocks.12.attn1.to_out.0.weight", "transformer_blocks.12.ff.net.0.proj.weight", "transformer_blocks.12.ff.net.2.weight",
            "transformer_blocks.26.attn1.to_q.weight",
        ]
        for k in protected {
            XCTAssertEqual(p.storedBits(component: .transformerAesthetic, key: k, requested: 4), 8, k)
            XCTAssertEqual(p.storedBits(component: .transformerTurbo, key: k, requested: 6), 6, "q6 stays uniform: \(k)")
            XCTAssertEqual(p.storedBits(component: .transformerAesthetic, key: k, requested: 8), 8, k)
        }
        for k in bulk {
            XCTAssertEqual(p.storedBits(component: .transformerAesthetic, key: k, requested: 4), 4, k)
            XCTAssertEqual(p.storedBits(component: .transformerTurbo, key: k, requested: 4), 4, k)
            XCTAssertEqual(p.storedBits(component: .transformerAesthetic, key: k, requested: 6), 6, k)
        }
        XCTAssertEqual(p.storedBits(component: .textEncoder, key: "layers.3.mlp.down_proj.weight", requested: 4), 8, "the Qwen3-0.6B encoder stays at 8 in q4")
        XCTAssertEqual(p.storedBits(component: .textEncoder, key: "layers.3.mlp.down_proj.weight", requested: 6), 6)
        XCTAssertEqual(QISQuantizationPredicate.storedBits(family: .krea2, component: .textEncoder, key: "layers.0.mlp.up_proj.weight", requested: 4), 4, "other families stay uniform")
    }

    /// A synthetic Anima snapshot (both ComfyUI checkpoints, the encoder, VAE, tokenizers) converted at `bits`.
    private func convertSyntheticAnima(bits: Int) throws -> (out: URL, result: QISConvertResult) {
        MLXRandom.seed(7)
        let root = tempDir.appendingPathComponent("anima-src-\(bits)", isDirectory: true)
        let pre = "model.diffusion_model."
        func checkpoint() -> [(String, MLXArray)] {
            [
                (pre + "x_embedder.proj.1.weight", w(64, 68)),  // in = 68: never quantized
                (pre + "t_embedder.1.linear_1.weight", w()), (pre + "t_embedder.1.linear_2.weight", w(192, 64)),
                (pre + "t_embedding_norm.weight", MLXRandom.normal([64]).asType(.bfloat16)),
                (pre + "final_layer.adaln_modulation.1.weight", w()), (pre + "final_layer.linear.weight", w()),
                (pre + "blocks.0.self_attn.q_proj.weight", w()), (pre + "blocks.0.mlp.layer1.weight", w()),
                (pre + "blocks.5.self_attn.q_proj.weight", w()), (pre + "blocks.5.self_attn.output_proj.weight", w()),
                (pre + "blocks.5.mlp.layer1.weight", w()), (pre + "blocks.5.mlp.layer2.weight", w()),
                (pre + "blocks.5.self_attn.q_norm.weight", MLXRandom.normal([64]).asType(.bfloat16)),
                (pre + "blocks.5.cross_attn.q_proj.weight", w()), (pre + "blocks.5.cross_attn.k_proj.weight", w()),
                (pre + "blocks.5.adaln_modulation_self_attn.1.weight", w()), (pre + "blocks.5.adaln_modulation_mlp.2.weight", w()),
                (pre + "blocks.27.self_attn.q_proj.weight", w()),
                (pre + "llm_adapter.blocks.0.self_attn.q_proj.weight", w()),
            ]
        }
        try write(root.appendingPathComponent("split_files/diffusion_models/anima-aesthetic-v1.1.safetensors"), checkpoint())
        try write(root.appendingPathComponent("split_files/diffusion_models/anima-turbo-v1.0.safetensors"), checkpoint())
        try write(root.appendingPathComponent("split_files/text_encoders/qwen_3_06b_base.safetensors"), [
            ("embed_tokens.weight", w(16, 64)), ("layers.0.self_attn.q_proj.weight", w()), ("layers.0.mlp.down_proj.weight", w()), ("layers.3.mlp.gate_proj.weight", w()),
        ])
        try write(root.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"), [("conv.weight", w())])
        for d in ["tokenizer", "t5_tokenizer"] {
            let dir = root.appendingPathComponent(d, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try "{}".write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        }
        let out = tempDir.appendingPathComponent("anima-q\(bits)", isDirectory: true)
        let result = try QISModelConverter.convert(family: .anima, source: QISConvertSource(root: root), bits: bits, out: out)
        return (out, result)
    }

    func testAnimaConverterWritesTheMixedWidthsAtFourBits() throws {
        let (out, result) = try convertSyntheticAnima(bits: 4)
        XCTAssertEqual(result.manifest.bits, 4)
        let dense: Int? = nil
        let expectedDiT: [String: Int?] = [
            "patch_embed.proj": dense,                          // 68 input columns: dense bf16
            "time_embed.t_embedder.linear_1": 8, "time_embed.t_embedder.linear_2": 8,
            "norm_out.linear_1": 8, "proj_out": 8,
            "transformer_blocks.0.attn1.to_q": 8, "transformer_blocks.0.ff.net.0.proj": 8,   // first block
            "transformer_blocks.27.attn1.to_q": 8,                                           // last block
            "transformer_blocks.5.attn1.to_q": 4, "transformer_blocks.5.attn1.to_out.0": 4,  // bulk
            "transformer_blocks.5.ff.net.0.proj": 4, "transformer_blocks.5.ff.net.2": 4,
            "transformer_blocks.5.attn2.to_q": 8, "transformer_blocks.5.attn2.to_k": 8,      // cross-attention to the text
            "transformer_blocks.5.norm1.linear_1": 8, "transformer_blocks.5.norm3.linear_2": 8,  // adaLN modulation
        ]
        for comp in ["transformer_aesthetic", "transformer_turbo"] {
            let got = try widths(try shard(out.appendingPathComponent(comp)))
            for (k, v) in expectedDiT { XCTAssertEqual(got[k] ?? -99, v, "\(comp) \(k)") }
            XCTAssertEqual(got.count, expectedDiT.count, "\(comp): no other Linear")
        }
        let te = try widths(try shard(out.appendingPathComponent("text_encoder")))
        XCTAssertEqual(te["layers.0.self_attn.q_proj"] ?? -99, 8)
        XCTAssertEqual(te["layers.0.mlp.down_proj"] ?? -99, 8)
        XCTAssertEqual(te["layers.3.mlp.gate_proj"] ?? -99, 8)
        XCTAssertNil(te["embed_tokens"] ?? -99, "the embedding stays bf16 (a dense matrix)")
        // the llm_adapter is bf16 in every model
        let cond = try widths(try shard(out.appendingPathComponent("text_conditioner")))
        XCTAssertEqual(cond.values.compactMap { $0 }.count, 0)
        XCTAssertEqual(result.manifest.components["text_conditioner"]?.quantized, false)
        XCTAssertEqual(result.manifest.components["transformer_aesthetic"]?.bits, 4)
    }

    func testAnimaConverterStaysUniformAtSixAndEightBits() throws {
        for bits in [6, 8] {
            let (out, _) = try convertSyntheticAnima(bits: bits)
            for comp in ["transformer_aesthetic", "text_encoder"] {
                let got = try widths(try shard(out.appendingPathComponent(comp)))
                let quantized = got.values.compactMap { $0 }
                XCTAssertFalse(quantized.isEmpty, "\(comp) q\(bits)")
                XCTAssertTrue(quantized.allSatisfy { $0 == bits }, "\(comp) q\(bits) is uniform: \(got)")
            }
        }
    }

    func testAnimaLoaderReadsAMixedQ4ModelAndRefusesAWrongWidth() throws {
        let (out, _) = try convertSyntheticAnima(bits: 4)
        let file = try shard(out.appendingPathComponent("transformer_aesthetic"))
        let store = try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [file], bits: 4, groupSize: 64, mixedWidth8: true)
        // every Linear computes with ITS OWN stored width: against x @ dequantized(w).T at that width
        let tensors = try loadSafetensors(file)
        let x = MLXRandom.normal([3, 64]).asType(.bfloat16)
        for (prefix, width) in [("transformer_blocks.5.attn1.to_q", 4), ("transformer_blocks.5.attn2.to_k", 8), ("proj_out", 8), ("transformer_blocks.5.ff.net.2", 4)] {
            let lin = try store.takeLinear(prefix, inFeatures: 64, outFeatures: 64)
            let ref = matmul(x, dequantized(tensors[prefix + ".weight"]!, scales: tensors[prefix + ".scales"]!, biases: tensors[prefix + ".biases"]!, groupSize: 64, bits: width).transposed())
            let y = lin(x)
            eval(y, ref)
            let rel = (abs(y.asType(.float32) - ref.asType(.float32)).sum() / abs(ref.asType(.float32)).sum()).item(Float.self)
            XCTAssertLessThan(rel, 2e-2, "\(prefix) at \(width) bits")
        }
        // refused: a 6-bit Linear in a 4-bit job; the flag off keeps the old single-fact check (the first Linear decides)
        let q6 = QISQuantizationPredicate.quantizeWeight(w(), bits: 6)
        let wrong = tempDir.appendingPathComponent("wrong6.safetensors")
        try write(wrong, [("a.weight", q6.wq), ("a.scales", q6.scales), ("a.biases", q6.biases)])
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [wrong], bits: 4, groupSize: 64, mixedWidth8: true)) {
            XCTAssertTrue(($0 as? QISWeightsError)?.description.contains("a has packed") ?? false, "\($0)")
        }
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [wrong], bits: 4, groupSize: 64))
        // refused the other way round: a 4-bit Linear in an 8-bit job
        let q4 = QISQuantizationPredicate.quantizeWeight(w(), bits: 4)
        let wrong4 = tempDir.appendingPathComponent("wrong4.safetensors")
        try write(wrong4, [("a.weight", q4.wq), ("a.scales", q4.scales), ("a.biases", q4.biases)])
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [wrong4], bits: 8, groupSize: 64, mixedWidth8: true))
        // wrong group size
        XCTAssertThrowsError(try QuantizedWeightStore.loadPrequantizedShards(shardURLs: [file], bits: 4, groupSize: 32, mixedWidth8: true))
    }

    // MARK: - LTX-2.5

    private func syntheticLTXSnapshot() throws -> (root: URL, tokenizer: URL) {
        MLXRandom.seed(11)
        let root = tempDir.appendingPathComponent("ltx-src", isDirectory: true)
        let paths = LTXModelPaths(root: root, tokenizerDir: root)
        let dit = "model.diffusion_model."
        try write(paths.transformer, [
            (dit + "transformer_blocks.3.attn1.to_q.weight", w()), (dit + "transformer_blocks.3.ff.net.0.proj.weight", w()),
            (dit + "transformer_blocks.3.audio_attn1.to_v.weight", w()), (dit + "transformer_blocks.3.attn1.to_q.bias", MLXRandom.normal([64]).asType(.bfloat16)),
            (dit + "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", w()),
            (dit + "adaln_single.linear.weight", w()), (dit + "patchify_proj.weight", w(64, 128)),
        ])
        try write(paths.textEncoder, [
            ("model.embed_tokens.weight", w(16, 64)),
            ("model.layers.2.self_attn.q_proj.weight", w()), ("model.layers.2.mlp.gate_proj.weight", w()),
            ("model.layers.2.self_attn.k_proj.weight", w()), ("model.layers.2.self_attn.v_proj.weight", w()),
            ("model.layers.2.mlp.up_proj.weight", w()), ("model.layers.2.mlp.down_proj.weight", w()),
            ("model.layers.2.self_attn.o_proj.weight", w()),
        ])
        for u in [paths.videoVAE, paths.audioVAE, paths.spatialUpscaler] { try write(u, [("conv.weight", w())]) }
        let tok = tempDir.appendingPathComponent("ltx-tok", isDirectory: true)
        try FileManager.default.createDirectory(at: tok, withIntermediateDirectories: true)
        for n in ["tokenizer.json", "tokenizer_config.json"] { try "{}".write(to: tok.appendingPathComponent(n), atomically: true, encoding: .utf8) }
        return (root, tok)
    }

    func testLTXPredicateAtFourBits() {
        let p = LTXQuantPredicate.self
        let dit = "model.diffusion_model.transformer_blocks.5."
        XCTAssertEqual(p.storedBits(component: "transformer", key: dit + "attn1.to_v.weight", shape: [4096, 4096], requested: 4), 4)
        XCTAssertEqual(p.storedBits(component: "transformer", key: dit + "audio_ff.net.2.weight", shape: [2048, 8192], requested: 4), 4)
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", shape: [4096, 4096], requested: 4), "connectors stay bf16")
        for k in ["q_proj", "gate_proj"].map({ ($0 == "q_proj" ? "self_attn." : "mlp.") + $0 }) {
            XCTAssertEqual(p.storedBits(component: "text_encoder", key: "model.layers.7.\(k).weight", shape: [4096, 3840], requested: 4), 4, k)
        }
        for k in ["self_attn.k_proj", "self_attn.v_proj", "mlp.up_proj", "mlp.down_proj"] {
            XCTAssertEqual(p.storedBits(component: "text_encoder", key: "model.layers.7.\(k).weight", shape: [4096, 3840], requested: 4), 8, "\(k): the q6 table's 8-bit kinds")
        }
        XCTAssertNil(p.storedBits(component: "text_encoder", key: "model.layers.7.self_attn.o_proj.weight", shape: [3840, 4096], requested: 4))
        XCTAssertEqual(p.upgradedKinds(bits: 4), p.upgradedKinds(bits: 6))
        XCTAssertEqual(p.keptKinds(bits: 4), p.keptKinds(bits: 6))
    }

    func testLTXConverterWritesTheMixedWidthsAtFourBitsAndTheLoaderChecksThem() throws {
        let (root, tok) = try syntheticLTXSnapshot()
        let out = tempDir.appendingPathComponent("ltx-q4", isDirectory: true)
        let r = try LTXConverter.convert(ConvertOptions(root: root, tokenizerDir: tok, bits: 4, out: out))
        XCTAssertEqual(r.manifest.bits, 4)
        XCTAssertEqual(r.storedAt8Kinds, ["text_encoder:mlp.down_proj", "text_encoder:mlp.up_proj", "text_encoder:self_attn.k_proj", "text_encoder:self_attn.v_proj"])
        XCTAssertEqual(r.keepBF16Kinds, ["connectors", "text_encoder:self_attn.o_proj"])

        let dense: Int? = nil
        let dit = "model.diffusion_model."
        let gotDiT = try widths(try shard(out.appendingPathComponent("transformer")))
        XCTAssertEqual(gotDiT[dit + "transformer_blocks.3.attn1.to_q"] ?? -99, 4)
        XCTAssertEqual(gotDiT[dit + "transformer_blocks.3.ff.net.0.proj"] ?? -99, 4)
        XCTAssertEqual(gotDiT[dit + "transformer_blocks.3.audio_attn1.to_v"] ?? -99, 4, "audio attention is quantized at 4 like the rest of the DiT (its error vs bf16 is measured separately)")
        XCTAssertEqual(gotDiT[dit + "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q"] ?? -99, dense, "connectors stay bf16")
        XCTAssertEqual(gotDiT[dit + "adaln_single.linear"] ?? -99, dense)
        XCTAssertEqual(gotDiT[dit + "patchify_proj"] ?? -99, dense)
        let gotTE = try widths(try shard(out.appendingPathComponent("text_encoder")))
        let expectedTE: [String: Int?] = [
            "model.layers.2.self_attn.q_proj": 4, "model.layers.2.mlp.gate_proj": 4,
            "model.layers.2.self_attn.k_proj": 8, "model.layers.2.self_attn.v_proj": 8, "model.layers.2.mlp.up_proj": 8, "model.layers.2.mlp.down_proj": 8,
            "model.layers.2.self_attn.o_proj": dense, "model.embed_tokens": dense,
        ]
        for (k, v) in expectedTE { XCTAssertEqual(gotTE[k] ?? -99, v, k) }

        // the loader's fact check: a mixed 4/8 file is a 4-bit model; the same file is not an 8-bit model, a 6-bit one, or unquantized
        let te = try loadSafetensors(try shard(out.appendingPathComponent("text_encoder")))
        XCTAssertNoThrow(try LTXQuantFacts.verify(te, component: "text_encoder", bits: 4, groupSize: 64))
        XCTAssertThrowsError(try LTXQuantFacts.verify(te, component: "text_encoder", bits: 8, groupSize: 64), "4-bit Linears in an 8-bit job")
        XCTAssertThrowsError(try LTXQuantFacts.verify(te, component: "text_encoder", bits: 6, groupSize: 64), "4-bit Linears in a 6-bit job")
        XCTAssertThrowsError(try LTXQuantFacts.verify(te, component: "text_encoder", bits: 0, groupSize: 0))
        // a 6-bit Linear has no place in a 4-bit model
        let q6 = QISQuantizationPredicate.quantizeWeight(w(), bits: 6)
        XCTAssertThrowsError(try LTXQuantFacts.verify(["a.weight": q6.wq, "a.scales": q6.scales, "a.biases": q6.biases], component: "transformer", bits: 4, groupSize: 64)) {
            XCTAssertTrue("\($0)".contains("a has packed"), "\($0)")
        }

        // q6 and q8 are unchanged by the q4 row
        for bits in [6, 8] {
            let o = tempDir.appendingPathComponent("ltx-q\(bits)", isDirectory: true)
            _ = try LTXConverter.convert(ConvertOptions(root: root, tokenizerDir: tok, bits: bits, out: o))
            let got = try widths(try shard(o.appendingPathComponent("transformer")))
            XCTAssertEqual(got[dit + "transformer_blocks.3.attn1.to_q"] ?? -99, bits)
        }
        XCTAssertThrowsError(try LTXConverter.convert(ConvertOptions(root: root, tokenizerDir: tok, bits: 5, out: tempDir.appendingPathComponent("ltx-q5"))))
    }
}
