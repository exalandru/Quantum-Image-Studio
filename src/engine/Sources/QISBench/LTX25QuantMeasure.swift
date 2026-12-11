import Foundation
import MLX
import MLXNN
import QISEngine

/// Per-module quantization measurements behind `QUANT-TABLE.md` (dev tool, opt-in: `qis-bench ltx25 --measure-quant dit|text`).
enum LTXQuantMeasure {
    static func kind(_ name: String) -> String {
        // transformer_blocks.12.attn1.to_q -> attn1.to_q
        var parts = name.replacingOccurrences(of: "model.diffusion_model.", with: "").split(separator: ".").map(String.init)
        if parts.count > 2, parts[0] == "transformer_blocks" { parts.removeFirst(2) }
        return parts.joined(separator: ".")
    }

    final class Acc { var num: [Double] = [0, 0, 0], den = 0.0, calls = 0, worst: [Double] = [0, 0, 0], inDim = 0, outDim = 0 }

    /// DiT: one forward at the e2e_small stage-1 first call (the goldens' first call), bf16 compute; at every Linear the
    /// input activation is measured against fp32 compute: bf16 weights (the reference's own bf16 distance), q8, q6.
    static func dit(root: URL, out: String) throws {
        let paths = LTXModelPaths(root: root, tokenizerDir: root)
        let store = try LTXWeights.load(url: paths.transformer, prefix: "model.diffusion_model.", keep: { !$0.contains("_embeddings_connector.") })
        let dit = try LTXDiT(store: store, computeDtype: .bfloat16)
        let g = { (k: String) throws -> MLXArray in try LTXGoldens.load("e2e_small/\(k)") }
        let t = try LTXGoldens.load("text_bf16/fox_ctx_video").asType(.bfloat16).expandedDimensions(axis: 0)
        let ta = try LTXGoldens.load("text_bf16/fox_ctx_audio").asType(.bfloat16).expandedDimensions(axis: 0)
        let sigma = try g("s1_t0_sigma").asArray(Float.self)[0]
        let vin = try g("s1_t0_video_in").asType(.bfloat16).expandedDimensions(axis: 0)
        let ain = try g("s1_t0_audio_in").asType(.bfloat16).expandedDimensions(axis: 0)
        let (fl, h, w) = (5, 4, 6)
        let vm = LTXModality(latent: vin, sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: t,
                          mids: LTXRoPE.videoMids(frames: fl, height: h, width: w, fps: 24), keyframeTokens: h * w)
        let am = LTXModality(latent: ain, sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ta, mids: LTXRoPE.audioMids(tokens: ain.dim(1)))
        var acc: [String: Acc] = [:]
        // per name -> Linear weights are looked up in the store
        LinearRecorder.set { name, x in
            guard let wt = store.tensors["\(name).weight"], wt.ndim == 2, wt.dim(1) % 64 == 0 else { return }
            let k = kind(name)
            let a = acc[k] ?? Acc()
            acc[k] = a
            let bias = store.tensors["\(name).bias"]
            let xf = x.asType(.float32), wf = wt.asType(.float32)
            var ref = matmul(xf, wf.T)
            if let bias { ref = ref + bias.asType(.float32) }
            let xb = x.asType(.bfloat16)
            var bf = matmul(xb, wt.asType(.bfloat16).T).asType(.float32)
            if let bias { bf = bf + bias.asType(.float32) }
            var outs = [bf]
            for bits in [8, 6] {
                let (wq, sc, bi) = quantized(wt.asType(.bfloat16), groupSize: 64, bits: bits, mode: .affine)
                var y = quantizedMM(xb, wq, scales: sc, biases: bi, transpose: true, groupSize: 64, bits: bits).asType(.float32)
                if let bias { y = y + bias.asType(.float32) }
                outs.append(y)
            }
            let den = (ref * ref).sum()
            var nums = outs.map { o -> MLXArray in let d = o - ref; return (d * d).sum() }
            eval([den] + nums)
            let dd = den.item(Float.self)
            for i in 0 ..< 3 {
                let n = Double(nums[i].item(Float.self))
                a.num[i] += n
                a.worst[i] = max(a.worst[i], (n / Double(dd)).squareRoot())
            }
            a.den += Double(dd); a.calls += 1; a.inDim = wt.dim(1); a.outDim = wt.dim(0)
        }
        _ = dit.velocities(video: vm, audio: am)
        LinearRecorder.set(nil)
        var md = "| Linear kind (all 48 blocks) | in x out | calls | bf16 ref relL2 | q8 relL2 | q6 relL2 | q8 / bf16 | q6 / bf16 | worst-block q8 |\n|---|---|---|---|---|---|---|---|---|\n"
        var rows: [[String: Any]] = []
        for (k, a) in acc.sorted(by: { $0.key < $1.key }) {
            let r = a.num.map { ($0 / a.den).squareRoot() }
            md += String(format: "| %@ | %dx%d | %d | %.3e | %.3e | %.3e | %.2f | %.2f | %.3e |\n", k as NSString, a.inDim, a.outDim, a.calls, r[0], r[1], r[2], r[1] / r[0], r[2] / r[0], a.worst[1])
            rows.append(["kind": k, "calls": a.calls, "inDim": a.inDim, "outDim": a.outDim, "bf16": r[0], "q8": r[1], "q6": r[2], "worstQ8": a.worst[1], "worstQ6": a.worst[2]])
        }
        try md.write(toFile: out + ".md", atomically: true, encoding: .utf8)
        try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: out + ".json"))
        print(md)
    }


    /// DiT, model-output level: quantize ONE Linear kind (all 48 blocks) at a time, run the fp32-compute DiT at the e2e_small
    /// first call (sigma 1.0) and compare the video / audio velocity against the unquantized fp32-compute anchor. The reference
    /// bf16 distance is the shipping bf16-compute DiT against the same anchor. A kind stays bf16 when its quantization
    /// distance (pure weight effect, fp32 compute) exceeds that bf16 distance.
    static func ditModel(root: URL, out: String, only: String?) throws {
        let paths = LTXModelPaths(root: root, tokenizerDir: root)
        let store = try LTXWeights.load(url: paths.transformer, prefix: "model.diffusion_model.", keep: { !$0.contains("_embeddings_connector.") })
        let g = { (k: String) throws -> MLXArray in try LTXGoldens.load("e2e_small/\(k)") }
        let sigma = try g("s1_t0_sigma").asArray(Float.self)[0]
        let ctxV = try LTXGoldens.load("text_bf16/fox_ctx_video").expandedDimensions(axis: 0), ctxA = try LTXGoldens.load("text_bf16/fox_ctx_audio").expandedDimensions(axis: 0)
        let vin = try g("s1_t0_video_in").expandedDimensions(axis: 0), ain = try g("s1_t0_audio_in").expandedDimensions(axis: 0)
        func mods(_ dt: DType) -> (LTXModality, LTXModality) {
            (LTXModality(latent: vin.asType(dt), sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ctxV.asType(dt),
                      mids: LTXRoPE.videoMids(frames: 5, height: 4, width: 6, fps: 24), keyframeTokens: 24),
             LTXModality(latent: ain.asType(dt), sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ctxA.asType(dt),
                      mids: LTXRoPE.audioMids(tokens: ain.dim(1))))
        }
        func velocity(_ tensors: [String: MLXArray], _ dt: DType) throws -> (MLXArray, MLXArray) {
            let d = try LTXDiT(store: LTXWeights(tensors: tensors, prefix: store.prefix), computeDtype: dt)
            let (v, a) = mods(dt)
            let r = d.velocities(video: v, audio: a)
            let rv = r.video.asType(.float32), ra = r.audio.asType(.float32)
            eval(rv, ra)
            return (rv, ra)
        }
        let t0 = Date()
        let (anchorV, anchorA) = try velocity(store.tensors, .float32)
        let (bfV, bfA) = try velocity(store.tensors, .bfloat16)
        let dBfV = Double(relL2(bfV, anchorV)), dBfA = Double(relL2(bfA, anchorA))
        print(String(format: "anchor ready (%.0f s). bf16 reference distance: video %.4e audio %.4e", Date().timeIntervalSince(t0), dBfV, dBfA))
        // eligible Linear kinds (block Linears with in % 64 == 0)
        var kinds: [String: [String]] = [:]
        for (k, v) in store.tensors where k.contains("transformer_blocks.") && k.hasSuffix(".weight") && v.ndim == 2 && v.dim(1) % 64 == 0 {
            kinds[kind(String(k.dropLast(".weight".count))), default: []].append(k)
        }
        func withQuant(_ keys: [String], bits: Int) -> [String: MLXArray] {
            var t = store.tensors
            for k in keys {
                let (wq, sc, bi) = quantized(t[k]!, groupSize: 64, bits: bits, mode: .affine)
                eval(wq, sc, bi!)
                let base = String(k.dropLast(".weight".count))
                t[k] = wq; t["\(base).scales"] = sc; t["\(base).biases"] = bi!
            }
            return t
        }
        var rows: [[String: Any]] = [["kind": "bf16 compute (reference distance)", "bits": 0, "video": dBfV, "audio": dBfA]]
        let list = kinds.keys.sorted().filter { only == nil || $0.contains(only!) } + (only == nil ? ["ALL"] : [])
        for k in list {
            let keys = k == "ALL" ? kinds.values.flatMap { $0 } : kinds[k]!
            for bits in [8, 6] {
                let (v, a) = try velocity(withQuant(keys, bits: bits), .float32)
                let dv = Double(relL2(v, anchorV)), da = Double(relL2(a, anchorA))
                print(String(format: "%@ q%d: video %.4e (x%.2f) audio %.4e (x%.2f)  [%.0f s]", k as NSString, bits, dv, dv / dBfV, da, da / dBfA, Date().timeIntervalSince(t0)))
                rows.append(["kind": k, "bits": bits, "video": dv, "audio": da, "tensors": keys.count])
                Memory.clearCache()
            }
        }
        var md = "| Linear kind (48 blocks) | tensors | q8 video | q8 audio | q6 video | q6 audio | q8 video / bf16 | q6 video / bf16 | q8 audio / bf16 | q6 audio / bf16 |\n|---|---|---|---|---|---|---|---|---|---|\n"
        md += String(format: "| bf16 compute (reference distance) | | | | | | %.3e | | %.3e | |\n", dBfV, dBfA)
        for k in list {
            let r8 = rows.first { ($0["kind"] as? String) == k && ($0["bits"] as? Int) == 8 }!, r6 = rows.first { ($0["kind"] as? String) == k && ($0["bits"] as? Int) == 6 }!
            md += String(format: "| %@ | %d | %.3e | %.3e | %.3e | %.3e | %.2f | %.2f | %.2f | %.2f |\n", k as NSString, r8["tensors"] as! Int, r8["video"] as! Double, r8["audio"] as! Double,
                         r6["video"] as! Double, r6["audio"] as! Double, (r8["video"] as! Double) / dBfV, (r6["video"] as! Double) / dBfV, (r8["audio"] as! Double) / dBfA, (r6["audio"] as! Double) / dBfA)
        }
        try md.write(toFile: out + ".md", atomically: true, encoding: .utf8)
        try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: out + ".json"))
        print(md)
    }


    /// Whole converted DiT vs the bf16 DiT at the goldens' first call (e2e_small stage 1, step 0, sigma 1.0, fox contexts):
    /// velocity relL2 of the q8 / q6 converted directories against the bf16 official weights (both bf16 compute, as shipped)
    /// and against the fp32-compute anchor.
    /// Each converted variant is optional (variants are converted and published one at a time; the published reference
    /// numbers of the others live in LTX25-FOOTPRINTS.md): at least one is needed.
    static func velocityCompare(root: URL, q8: URL?, q6: URL?, q4: URL? = nil, out: String) throws {
        let variants = [("q8", q8), ("q6", q6), ("q4", q4)].compactMap { l, u in u.map { (l, $0) } }
        guard !variants.isEmpty else { throw NSError(domain: "qis-bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "velocity-compare needs --q8, --q6 or --q4"]) }
        let paths = LTXModelPaths(root: root, tokenizerDir: root)
        let g = { (k: String) throws -> MLXArray in try LTXGoldens.load("e2e_small/\(k)") }
        let sigma = try g("s1_t0_sigma").asArray(Float.self)[0]
        let ctxV = try LTXGoldens.load("text_bf16/fox_ctx_video").expandedDimensions(axis: 0), ctxA = try LTXGoldens.load("text_bf16/fox_ctx_audio").expandedDimensions(axis: 0)
        let vin = try g("s1_t0_video_in").expandedDimensions(axis: 0), ain = try g("s1_t0_audio_in").expandedDimensions(axis: 0)
        func run(_ store: LTXWeights, _ dt: DType) throws -> (MLXArray, MLXArray) {
            let d = try LTXDiT(store: store, computeDtype: dt)
            let v = LTXModality(latent: vin.asType(dt), sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ctxV.asType(dt),
                             mids: LTXRoPE.videoMids(frames: 5, height: 4, width: 6, fps: 24), keyframeTokens: 24)
            let a = LTXModality(latent: ain.asType(dt), sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ctxA.asType(dt),
                             mids: LTXRoPE.audioMids(tokens: ain.dim(1)))
            let r = d.velocities(video: v, audio: a)
            let rv = r.video.asType(.float32), ra = r.audio.asType(.float32)
            eval(rv, ra)
            return (rv, ra)
        }
        let keep: (String) -> Bool = { !$0.contains("_embeddings_connector.") }
        var rows: [(String, Double, Double, Double, Double)] = []
        let bf = try LTXWeights.load(url: paths.transformer, prefix: "model.diffusion_model.", keep: keep)
        let anchor = try run(bf, .float32), ref = try run(bf, .bfloat16)
        rows.append(("bf16 (official) vs fp32 anchor", Double(relL2(ref.0, anchor.0)), Double(relL2(ref.1, anchor.1)), 0, 0))
        for (label, dir) in variants {
            let src = try ltx25SourceFromConvertedDirectory(dir)
            let st = try src.transformerStore(keep: keep)
            let r = try run(st, .bfloat16)
            let r32 = try run(st, .float32)
            rows.append(("\(label) converted vs bf16 (both bf16 compute)", Double(relL2(r.0, ref.0)), Double(relL2(r.1, ref.1)), Double(relL2(r32.0, anchor.0)), Double(relL2(r32.1, anchor.1))))
            Memory.clearCache()
        }
        var md = "| Comparison | video velocity relL2 | audio velocity relL2 | fp32-compute converted vs fp32 anchor (video) | (audio) |\n|---|---|---|---|---|\n"
        for r in rows { md += String(format: "| %@ | %.3e | %.3e | %@ | %@ |\n", r.0 as NSString, r.1, r.2, (r.3 > 0 ? String(format: "%.3e", r.3) : "") as NSString, (r.4 > 0 ? String(format: "%.3e", r.4) : "") as NSString) }
        try md.write(toFile: out + ".md", atomically: true, encoding: .utf8)
        print(md)
    }

    /// Gemma: quantize one Linear kind across the 48 layers at a time; distance of the final video/audio contexts vs the
    /// official fp32 golden. The reference distance is the same pipeline with bf16 weights (the engine's own bf16 path).
    static func text(root: URL, out: String) throws {
        let paths = LTXModelPaths(root: root, tokenizerDir: root)
        let ids = try LTXGoldens.load("tokens/fox_ids").asType(.int32).reshaped(1, -1), mask = try LTXGoldens.load("tokens/fox_mask").asType(.int32).reshaped(1, -1)
        let wantV = try LTXGoldens.load("text_fp32/fox_ctx_video"), wantA = try LTXGoldens.load("text_fp32/fox_ctx_audio")
        let textStore = try LTXWeights.load(url: paths.textEncoder, keep: { $0.hasPrefix("text_embedding_projection.") })
        let ditStore = try LTXWeights.load(url: paths.transformer, prefix: "model.diffusion_model.", keep: { $0.contains("_embeddings_connector.") })
        let cond = try TextConditioner(textStore: textStore, ditStore: ditStore, computeDtype: .float32)
        let kinds = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        func run(_ label: String, bits: Int, pick: @escaping (String) -> Bool) throws -> (Double, Double) {
            var enc: GemmaEncoder? = try GemmaEncoder(textEncoderURL: paths.textEncoder, dtype: .bfloat16, quantizeAtLoad: { pick($0) ? bits : nil })
            let states = enc!.allHiddenStates(tokenIds: ids, attentionMask: mask)
            enc = nil
            let (v, a) = cond.contexts(states, mask: mask)
            // contexts are right-padded with registers; compare whole tensors against the fp32 golden
            let rv = Double(relL2(v[0], wantV)), ra = Double(relL2(a[0], wantA))
            print(String(format: "%@ bits %d: ctx video relL2 %.4e audio %.4e", label, bits, rv, ra))
            Memory.clearCache()
            return (rv, ra)
        }
        var rows: [[String: Any]] = []
        let base = try run("bf16 (engine path)", bits: 8, pick: { _ in false })
        rows.append(["kind": "bf16 weights (reference distance)", "q8v": base.0, "q8a": base.1, "q6v": base.0, "q6a": base.1])
        for k in kinds + ["ALL"] {
            let pick: (String) -> Bool = { key in key.hasPrefix("model.layers.") && (k == "ALL" ? kinds.contains { key.contains($0) } : key.contains(k)) }
            let r8 = try run(k, bits: 8, pick: pick), r6 = try run(k, bits: 6, pick: pick)
            rows.append(["kind": k, "q8v": r8.0, "q8a": r8.1, "q6v": r6.0, "q6a": r6.1])
        }
        // text connectors (LTXLinear-based): quantize every 2D Linear weight of both connectors, Gemma stays bf16
        for bits in [8, 6] {
            var t = ditStore.tensors
            for (k, v) in ditStore.tensors where k.hasSuffix(".weight") && v.ndim == 2 && v.dim(1) % 64 == 0 && k.contains("transformer_1d_blocks.") {
                let (wq, sc, bi) = quantized(v, groupSize: 64, bits: bits, mode: .affine)
                let base = String(k.dropLast(".weight".count))
                t[k] = wq; t["\(base).scales"] = sc; t["\(base).biases"] = bi!
            }
            let c2 = try TextConditioner(textStore: textStore, ditStore: LTXWeights(tensors: t, prefix: ditStore.prefix), computeDtype: .float32)
            var enc: GemmaEncoder? = try GemmaEncoder(textEncoderURL: paths.textEncoder, dtype: .bfloat16)
            let states = enc!.allHiddenStates(tokenIds: ids, attentionMask: mask)
            enc = nil
            let (v, a) = c2.contexts(states, mask: mask)
            let rv = Double(relL2(v[0], wantV)), ra = Double(relL2(a[0], wantA))
            print(String(format: "connectors q%d: ctx video relL2 %.4e audio %.4e", bits, rv, ra))
            if bits == 8 { rows.append(["kind": "connectors (video+audio, 8 blocks each)", "q8v": rv, "q8a": ra, "q6v": 0.0, "q6a": 0.0]) }
            else { rows[rows.count - 1]["q6v"] = rv; rows[rows.count - 1]["q6a"] = ra }
        }
        var md = "| Gemma Linear kind (48 layers) | q8 video ctx | q8 audio ctx | q6 video ctx | q6 audio ctx | q8 / bf16 (video) | q6 / bf16 (video) |\n|---|---|---|---|---|---|---|\n"
        for r in rows {
            md += String(format: "| %@ | %.3e | %.3e | %.3e | %.3e | %.2f | %.2f |\n", (r["kind"] as! String) as NSString, r["q8v"] as! Double, r["q8a"] as! Double, r["q6v"] as! Double, r["q6a"] as! Double,
                         (r["q8v"] as! Double) / base.0, (r["q6v"] as! Double) / base.0)
        }
        try md.write(toFile: out + ".md", atomically: true, encoding: .utf8)
        try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: out + ".json"))
        print(md)
    }
}
