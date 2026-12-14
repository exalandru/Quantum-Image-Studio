import Foundation
import MLX
import MLXRandom
import XCTest
import QISTestSupport
@testable import QISEngine

/// Converter + converted-layout loader (product path). One fresh 8-bit conversion of the official snapshot per test run
/// (set `QIS_LTX25_KEEP_FIXTURE=1` to keep it), written under `$QIS_LTX25_TEST_TMP` (default `$QUANTUM_DEV_DATA/QIS/tmp`, else the system temporary directory).
final class LTXConverterTests: XCTestCase {
    /// `QIS_TEST_DEVICE=cpu` keeps the weight-free tests of this class off the GPU.
    override func invokeTest() { TestSupport.runOnConfiguredDevice { super.invokeTest() } }

    static var fixture: URL?
    static var fixtureError: String?

    static var tokenizerDir: URL { LTXTestPaths.tokenizerDir }
    static var scratchBase: URL {
        let env = ProcessInfo.processInfo.environment
        if let p = env["QIS_LTX25_TEST_TMP"] { return URL(fileURLWithPath: p, isDirectory: true) }
        if let r = env["QUANTUM_DEV_DATA"], !r.isEmpty { return URL(fileURLWithPath: RealWeights.devData("QIS/tmp"), isDirectory: true) }
        return FileManager.default.temporaryDirectory
    }

    override class func setUp() {
        TestSupport.configureMetalLib()
        guard FileManager.default.fileExists(atPath: LTXTestPaths.transformer.path), FileManager.default.fileExists(atPath: tokenizerDir.path) else {
            fixtureError = "official checkpoint or tokenizer missing"
            return
        }
        let base = scratchBase
        let out = base.appendingPathComponent("ConverterTests-\(getpid())/ltx25-q8", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            let free = (try FileManager.default.attributesOfFileSystem(forPath: base.path)[.systemFreeSize] as? Int64) ?? 0
            guard free > 100 << 30 else { fixtureError = "less than 100 GB free for the conversion fixture"; return }
            let t0 = Date()
            let r = try LTXConverter.convert(ConvertOptions(root: LTXTestPaths.ref, tokenizerDir: tokenizerDir, bits: 8, out: out))
            print("[convert] fixture q8: \(r.bytes / 1_000_000_000) GB in \(String(format: "%.0f", Date().timeIntervalSince(t0))) s")
            fixture = out
        } catch { fixtureError = "\(error)" }
    }

    override class func tearDown() {
        if let f = fixture, ProcessInfo.processInfo.environment["QIS_LTX25_KEEP_FIXTURE"] == nil {
            try? FileManager.default.removeItem(at: f.deletingLastPathComponent())
        }
    }

    func fx() throws -> URL {
        if let f = Self.fixture { return f }
        // A missing official checkpoint is the helper's skip (a failure in strict mode); a failed conversion is a plain skip.
        try RealWeights.require("ltx25", "official checkpoint (transformer)", LTXTestPaths.transformer, variable: "QIS_LTX25_REF")
        try RealWeights.require("ltx25", "tokenizer", Self.tokenizerDir, variable: "QIS_LTX25_TOKENIZER")
        try RealWeights.missing(family: "ltx25", what: "converted fixture (\(Self.fixtureError ?? "?"))", path: Self.scratchBase.path, variable: "QIS_LTX25_TEST_TMP")
    }

    func official(_ url: URL) throws -> SafetensorsReader { try SafetensorsReader(url: url) }

    /// The converted fixture opened the way the engine opens a job (file map + the width the shards were written at).
    func source() throws -> LTXSource { try LTXSource(job: JobWeights.parse(try LTXTestSupport.convertedJob(try fx()))) }

    // MARK: byte-exactness against at-load quantization

    func testConvertedTensorsEqualAtLoadQuantization() throws {
        let src = try source()
        let conv = try LTXSource.store(files: src.transformerFiles)
        let off = try official(LTXTestPaths.transformer)
        for k in ["model.diffusion_model.transformer_blocks.0.attn1.to_q", "model.diffusion_model.transformer_blocks.47.ff.net.2",
                  "model.diffusion_model.transformer_blocks.20.audio_ff.net.0.proj", "model.diffusion_model.transformer_blocks.9.video_to_audio_attn.to_v"] {
            let w = try off.readTensor(k + ".weight")
            let (wq, sc, bi) = quantized(w, groupSize: 64, bits: 8, mode: .affine)
            XCTAssertEqual(conv.tensors[k + ".weight"]?.dtype, .uint32, k)
            XCTAssertEqual(conv.tensors[k + ".scales"]?.dtype, .bfloat16, k)
            parity("converted \(k.suffix(40)) packed weight", conv.tensors[k + ".weight"]!, wq, rel: 0, abs: 0)
            parity("converted \(k.suffix(40)) scales", conv.tensors[k + ".scales"]!, sc, rel: 0, abs: 0)
            parity("converted \(k.suffix(40)) biases", conv.tensors[k + ".biases"]!, bi!, rel: 0, abs: 0)
            XCTAssertEqual(conv.tensors[k + ".weight"]!.shape, [w.dim(0), w.dim(1) * 8 / 32])
        }
        // modules that must stay exactly as they are (bf16, byte-identical to the official tensors)
        for k in ["model.diffusion_model.adaln_single.linear.weight", "model.diffusion_model.patchify_proj.weight", "model.diffusion_model.proj_out.weight",
                  "model.diffusion_model.transformer_blocks.3.scale_shift_table", "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.2.attn1.to_q.weight",
                  "model.diffusion_model.keyframes_abs_pos_embedding"] where off.tensors[k] != nil {
            let want = try off.readTensor(k)
            XCTAssertEqual(conv.tensors[k]?.dtype, want.dtype, "\(k): storage dtype of the official tensor is kept")
            if k.hasSuffix(".weight") { XCTAssertNil(conv.tensors[String(k.dropLast(".weight".count)) + ".scales"], "\(k) must not be quantized") }
            parity("kept as official \(k.suffix(40))", conv.tensors[k]!, want, rel: 0, abs: 0)
        }
        // Gemma: q_proj quantized, o_proj + embeddings + norms exact
        let te = try LTXSource.store(files: src.textEncoderFiles)
        let offTE = try official(LTXTestPaths.textEncoder)
        let q = "model.layers.3.self_attn.q_proj"
        let (wq, sc, bi) = quantized(try offTE.readTensor(q + ".weight"), groupSize: 64, bits: 8, mode: .affine)
        parity("converted gemma q_proj packed", te.tensors[q + ".weight"]!, wq, rel: 0, abs: 0)
        parity("converted gemma q_proj scales", te.tensors[q + ".scales"]!, sc, rel: 0, abs: 0)
        parity("converted gemma q_proj biases", te.tensors[q + ".biases"]!, bi!, rel: 0, abs: 0)
        for k in ["model.layers.3.self_attn.o_proj.weight", "model.embed_tokens.weight", "model.layers.3.input_layernorm.weight", "model.norm.weight",
                  "text_embedding_projection.video_aggregate_embed.weight"] {
            XCTAssertEqual(te.tensors[k]?.dtype, .bfloat16, k)
            parity("kept bf16 \(k.suffix(40))", te.tensors[k]!, try offTE.readTensor(k), rel: 0, abs: 0)
        }
        XCTAssertNil(te.tensors["vision_model.patch_dense.weight"], "the unused vision tower is dropped")
        XCTAssertEqual(te.tensors.keys.filter { $0.hasSuffix(".scales") }.count, 280 - 0, "q/k/v/gate/up/down quantized, o_proj not (the q8 table)")
    }

    func testManifestAndHashes() throws {
        let dir = try fx()
        let m = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: dir.appendingPathComponent(QISModelManifest.filename)))
        XCTAssertEqual(m.family, "ltx25"); XCTAssertEqual(m.bits, 8); XCTAssertEqual(m.groupSize, 64)
        XCTAssertEqual(m.formatVersion, QISModelManifest.currentFormatVersion)
        XCTAssertEqual(m.sourceRevision.count, 40, "source revision recorded")
        // a part shared by precisions records what IT stores (not quantized), never a sibling's bits
        for c in ["video_vae", "audio_vae", "upscaler", "tokenizer"] { XCTAssertEqual(m.components[c]?.quantized, false, c); XCTAssertNil(m.components[c]?.bits, c) }
        XCTAssertEqual(m.components["transformer"]?.bits, 8); XCTAssertEqual(m.components["text_encoder"]?.bits, 8)
        XCTAssertTrue(m.components["transformer"]!.files.count > 1, "sharded")
        // every listed file is there with its size and hash
        for (name, c) in m.components {
            for f in c.files {
                let (bytes, sha) = try sha256OfFile(at: dir.appendingPathComponent(f.path))
                XCTAssertEqual(bytes, f.bytes, "\(name): \(f.path) size"); XCTAssertEqual(sha, f.sha256, "\(name): \(f.path) sha256")
            }
        }
        // the byte-for-byte copied parts equal the official files
        for (c, off) in [("video_vae", LTXTestPaths.videoVAEConv), ("audio_vae", LTXTestPaths.audioVAE), ("upscaler", LTXTestPaths.spatialUpscaler)] {
            XCTAssertEqual(m.components[c]!.files[0].sha256, try sha256OfFile(at: off).sha256, c)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.path + ".partial"))
    }

    // MARK: converted layout loaded exactly as `--serve` does

    func testConvertedLoadDtypeAndDiTParity() throws {
        let src = try source()
        let store = try src.transformerStore(keep: {
            let k = $0.dropFirst("model.diffusion_model.".count)
            if k.hasPrefix("transformer_blocks.") { return k.hasPrefix("transformer_blocks.0.") || k.hasPrefix("transformer_blocks.47.") }
            return !k.contains("_embeddings_connector.")
        })
        let wq = try store["transformer_blocks.0.attn1.to_q.weight"]
        XCTAssertEqual(wq.dtype, .uint32); XCTAssertEqual(try store["transformer_blocks.0.attn1.to_q.scales"].dtype, .bfloat16)
        let lin = try LTXLinear(store.sub("transformer_blocks.0."), "attn1.to_q")
        XCTAssertEqual(lin.q?.bits, 8, "bit width follows from the stored shapes"); XCTAssertEqual(lin.q?.groupSize, 64)
        XCTAssertEqual(try store["scale_shift_table"].dtype, try official(LTXTestPaths.transformer).readTensor("model.diffusion_model.scale_shift_table").dtype, "tables keep their official dtype")
        let dit = try LTXDiT(store: store, computeDtype: .float32, blockIndices: [0, 47])
        let g = { (k: String) throws -> MLXArray in try LTXTestSupport.golden("dit/\(k)") }
        let vl = try g("in_video_latent"), al = try g("in_audio_latent")
        let v = LTXModality(latent: vl.transposed(0, 2, 3, 4, 1).reshaped(1, 300, 128), sigma: 0.725, timesteps: TokenTimesteps(values: MLXArray([Float(0.725)])),
                         context: try g("in_ctx_video").expandedDimensions(axis: 0), mids: LTXRoPE.videoMids(frames: 5, height: 6, width: 10, fps: 24), keyframeTokens: 60)
        let a = LTXModality(latent: al.transposed(0, 2, 1, 3).reshaped(1, 34, 128), sigma: 0.725, timesteps: TokenTimesteps(values: MLXArray([Float(0.725)])),
                         context: try g("in_ctx_audio").expandedDimensions(axis: 0), mids: LTXRoPE.audioMids(tokens: 34))
        let vel = dit.velocities(video: v, audio: a)
        parity("q8-converted DiT blocks 0+47 video velocity vs fp32 reference", vel.video[0], try g("s725_v_velocity"), rel: Self.ditVideoBound)
        parity("q8-converted DiT blocks 0+47 audio velocity vs fp32 reference", vel.audio[0], try g("s725_a_velocity"), rel: Self.ditAudioBound)
    }

    // 1.5 x the measured relL2 (rounded up): see the [parity] lines in test-converter.log
    // measured: DiT video 1.489e-2, audio 2.553e-3; gemma hidden[48] 4.601e-3; context video 1.079e-3, audio 8.149e-4
    static let ditVideoBound: Float = 2.3e-2
    static let ditAudioBound: Float = 4e-3
    static let gemmaBound: Float = 7e-3
    static let ctxVideoBound: Float = 1.7e-3
    static let ctxAudioBound: Float = 1.3e-3

    func testConvertedGemmaAndContextsParity() throws {
        let src = try source()
        for k in ["tokens/fox_ids", "text_fp32/fox_hidden_48", "text_fp32/fox_ctx_video"] { _ = try LTXTestSupport.golden(k) }
        let ids = try LTXTestSupport.golden("tokens/fox_ids").asType(.int32).reshaped(1, -1)
        let mask = try LTXTestSupport.golden("tokens/fox_mask").asType(.int32).reshaped(1, -1)
        let valid = Int(mask.sum().item(Int32.self)), t = ids.dim(1)
        let enc = try GemmaEncoder(files: src.textEncoderFiles, dtype: .bfloat16)
        let states = enc.allHiddenStates(tokenIds: ids, attentionMask: mask)
        parity("q8-converted gemma hidden[48] (valid tokens) vs fp32 reference", states[48][0, (t - valid)..., 0...], try LTXTestSupport.golden("text_fp32/fox_hidden_48")[(t - valid)..., 0...], rel: Self.gemmaBound)
        let cond = try TextConditioner(textStore: try src.textProjectionStore(), ditStore: try src.transformerStore(keep: { $0.contains("_embeddings_connector.") }), computeDtype: .float32)
        let (cv, ca) = cond.contexts(states, mask: mask)
        parity("q8-converted video context vs fp32 reference", cv[0], try LTXTestSupport.golden("text_fp32/fox_ctx_video"), rel: Self.ctxVideoBound)
        parity("q8-converted audio context vs fp32 reference", ca[0], try LTXTestSupport.golden("text_fp32/fox_ctx_audio"), rel: Self.ctxAudioBound)
    }

    // MARK: cheap unit tests (no fixture)

    func testPredicateRules() {
        let p = LTXQuantPredicate.self
        XCTAssertEqual(p.storedBits(component: "transformer", key: "model.diffusion_model.transformer_blocks.5.attn1.to_v.weight", shape: [4096, 4096], requested: 8), 8)
        XCTAssertEqual(p.storedBits(component: "transformer", key: "model.diffusion_model.transformer_blocks.5.attn1.to_v.weight", shape: [4096, 4096], requested: 6), 6)
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.adaln_single.linear.weight", shape: [36864, 4096], requested: 8))
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.patchify_proj.weight", shape: [4096, 128], requested: 8))
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", shape: [4096, 4096], requested: 8))
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.transformer_blocks.5.attn1.to_q.bias", shape: [4096], requested: 8))
        XCTAssertNil(p.storedBits(component: "transformer", key: "model.diffusion_model.transformer_blocks.5.attn1.to_q.weight", shape: [4096, 4090], requested: 8), "in % 64 != 0")
        XCTAssertEqual(p.storedBits(component: "text_encoder", key: "model.layers.7.self_attn.q_proj.weight", shape: [4096, 3840], requested: 8), 8)
        XCTAssertNil(p.storedBits(component: "text_encoder", key: "model.layers.7.self_attn.o_proj.weight", shape: [3840, 4096], requested: 8), "o_proj exceeds the bf16 distance (QUANT-TABLE.md)")
        XCTAssertEqual(p.storedBits(component: "text_encoder", key: "model.layers.7.mlp.up_proj.weight", shape: [15360, 3840], requested: 6), 8, "exceeds at q6, passes at q8: stored at 8 bits")
        XCTAssertEqual(p.storedBits(component: "text_encoder", key: "model.layers.7.mlp.gate_proj.weight", shape: [15360, 3840], requested: 6), 6)
        XCTAssertNil(p.storedBits(component: "text_encoder", key: "model.embed_tokens.weight", shape: [262144, 3840], requested: 8))
        XCTAssertNil(p.storedBits(component: "text_encoder", key: "text_embedding_projection.video_aggregate_embed.weight", shape: [4096, 188160], requested: 8))
    }

    func testSixBitIsFurtherFromTheReferenceThanEightBit() throws {
        let off = try official(try LTXTestPaths.require(LTXTestPaths.transformer))
        let w = try off.readTensor("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight")
        var err: [Int: Float] = [:]
        for bits in [8, 6] {
            let (wq, sc, bi) = quantized(w, groupSize: 64, bits: bits, mode: .affine)
            XCTAssertEqual(wq.shape, [w.dim(0), w.dim(1) * bits / 32], "packed layout at \(bits) bits")
            err[bits] = relL2(dequantized(wq, scales: sc, biases: bi, groupSize: 64, bits: bits), w)
        }
        print("[parity] weight reconstruction relL2 q8 \(err[8]!) q6 \(err[6]!)")
        XCTAssertGreaterThan(err[6]!, err[8]! * 2.5, "6-bit must be clearly further from the bf16 weight than 8-bit (measured 3.0x)")
        XCTAssertLessThan(err[8]!, 1.5e-2)  // measured 9.6e-3
    }

    func testTruncatedInputIsRefusedNamingTheFile() throws {
        let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp").appendingPathComponent("qis-ltx25-trunc-\(getpid())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let header = #"{"w":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#
        var d = Data(); var n = UInt64(header.utf8.count)
        withUnsafeBytes(of: &n) { d.append(contentsOf: $0) }
        d.append(Data(header.utf8)); d.append(Data(count: 10))  // promises 32 bytes, holds 10
        let f = dir.appendingPathComponent("truncated.safetensors")
        try d.write(to: f)
        XCTAssertThrowsError(try LTXConverter.open(f)) { e in
            XCTAssertTrue("\(e)".contains("truncated.safetensors"), "message names the file: \(e)")
        }
    }

    /// CPU, no weights: a job whose files are missing or not a quantized LTX model is refused before anything loads, naming what is wrong.
    func testJobWithMissingFilesIsRefusedNamingTheLogicalPath() throws {
        let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp").appendingPathComponent("qis-ltx25-badjob-\(getpid())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let blob = dir.appendingPathComponent("blob"); try Data("x".utf8).write(to: blob)
        let all = ["transformer/model-00001.safetensors", "text_encoder/model-00001.safetensors", "video_vae/v.safetensors", "audio_vae/a.safetensors",
                   "upscaler/u.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
        func job(_ keys: [String], bits: Int = 8, absent: String? = nil) throws -> JobWeights {
            var files: [String: String] = [:]
            for k in keys { files[k] = (k == absent ? dir.appendingPathComponent("gone") : blob).path }
            return try JobWeights.parse(["models": [["modelId": "ltx-2.5-distilled", "variant": "q\(bits)", "bits": bits, "groupSize": 64, "files": files] as [String: Any]]])
        }
        XCTAssertNoThrow(try LTXSource(job: try job(all)))
        XCTAssertEqual(try LTXSource(job: try job(all)).bits, 8)
        for k in all {
            XCTAssertThrowsError(try LTXSource(job: try job(all.filter { $0 != k }))) { e in
                XCTAssertTrue(e is QISWeightsError, "\(e)"); XCTAssertTrue("\(e)".contains(String(k.split(separator: "/")[0])), "names \(k): \(e)")
            }
        }
        XCTAssertThrowsError(try LTXSource(job: try job(all, absent: "upscaler/u.safetensors"))) { XCTAssertTrue("\($0)".contains("upscaler/"), "\($0)") }
        // transformer and text encoder must carry the same facts (one model)
        let split = try JobWeights.parse(["models": [
            ["modelId": "a", "variant": "q8", "bits": 8, "groupSize": 64, "files": all.filter { !$0.hasPrefix("text_encoder") }.reduce(into: [String: String]()) { $0[$1] = blob.path }] as [String: Any],
            ["modelId": "b", "variant": "q6", "bits": 6, "groupSize": 64, "files": ["text_encoder/model-00001.safetensors": blob.path]] as [String: Any],
        ]])
        XCTAssertThrowsError(try LTXSource(job: split)) { XCTAssertTrue("\($0)".contains("share the quantization facts"), "\($0)") }
    }

    func testConversionCancelRemovesPartialDirectory() throws {
        try RealWeights.require("ltx25", "official checkpoint (transformer)", LTXTestPaths.transformer, variable: "QIS_LTX25_REF")
        let base = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TMPDIR"] ?? "/tmp").appendingPathComponent("qis-ltx25-cancelconv-\(getpid())")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        let out = base.appendingPathComponent("out")
        XCTAssertThrowsError(try LTXConverter.convert(ConvertOptions(root: LTXTestPaths.ref, tokenizerDir: Self.tokenizerDir, bits: 8, out: out), isCancelled: { true })) { XCTAssertTrue($0 is QISCancelled) }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: base.path), [], "neither <out> nor <out>.partial is left behind")
    }

    func testPreviewMapIsFittedAndProducesRGB() throws {
        XCTAssertEqual(PreviewMapData.a.count, 3 * 128); XCTAssertEqual(PreviewMapData.b.count, 3)
        XCTAssertGreaterThan(PreviewMapData.holdoutR2, 0.95, "linear latent -> block colour map, hold-out R2 on the goldens")
        let x0 = MLXRandom.normal([1, 5 * 4 * 6, 128], key: MLXRandom.key(1))
        let r = try XCTUnwrap(PreviewMap.rgb(x0: x0, baseTokens: 120, grid: (5, 4, 6)))
        XCTAssertEqual(r.width, 6); XCTAssertEqual(r.height, 4); XCTAssertEqual(r.bytes.count, 6 * 4 * 3)
    }
}
