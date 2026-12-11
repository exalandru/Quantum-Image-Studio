import Foundation
import MLX
import MLXRandom
import QISEngine

// qis-bench ltx25 / qis-bench convert ltx25: dev + publishing CLI of the LTX-2.5 family (the product path is `qis-engine --serve`).

/// Dev-CLI helper: opens the directory `qis-bench convert ltx25` wrote as a job-shaped model (the engine itself takes `weights.models[]`).
func ltx25SourceFromConvertedDirectory(_ dir: URL, extraVideoVAEs: [URL] = []) throws -> LTXSource {
    let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: dir.appendingPathComponent(QISModelManifest.filename)))
    guard record.family == QISModelFamily.ltx25.rawValue else {
        throw QISWeightsError("converted model family mismatch: expected 'ltx25', got '\(record.family)'")
    }
    let model = JobModel(modelId: record.modelId, variant: "q\(record.bits)", bits: record.bits, groupSize: record.groupSize, files: try ModelFiles(directory: dir))
    return try LTXSource(job: JobWeights(models: [model]), extraVideoVAEs: extraVideoVAEs)
}

private func ltxLog(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

/// `qis-bench convert ltx25 --root <official snapshot> [--tokenizer <dir>] --bits 8|6|4 --out <dir> [--model-id ID] [--source-revision V]`
/// (the publishing CLI; the engine does not convert LTX on the device): writes the components and `qis-model.json`.
func runConvertLTX25(_ args: [String]) throws {
    func opt(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    guard let rootPath = opt("--root") ?? ProcessInfo.processInfo.environment["QIS_LTX25_REF"], let outPath = opt("--out") else {
        fputs("Usage: qis-bench convert ltx25 --root /path/LTX-2.5 [--tokenizer /path/LTX-2.5-Diffusers/tokenizer] --bits 8|6 --out /path/dir [--model-id ID] [--source-revision V]\n", stderr)
        exit(2)
    }
    guard let bits = Int(opt("--bits") ?? "8"), QISQuantizationPredicate.supportedBits(for: .ltx25).contains(bits) else {
        fputs("Invalid --bits for ltx25 (allowed: 8, 6, 4)\n", stderr)
        exit(2)
    }
    let root = URL(fileURLWithPath: rootPath, isDirectory: true)
    let tok = URL(fileURLWithPath: opt("--tokenizer") ?? root.deletingLastPathComponent().appendingPathComponent("LTX-2.5-Diffusers/tokenizer").path, isDirectory: true)
    var o = ConvertOptions(root: root, tokenizerDir: tok, bits: bits, out: URL(fileURLWithPath: outPath, isDirectory: true))
    if let id = opt("--model-id") { o.modelId = id }
    o.sourceRevision = opt("--source-revision")
    var last = Date.distantPast
    let r = try LTXConverter.convert(o, progress: { p in
        if Date().timeIntervalSince(last) >= 2 || p.tensor == p.tensors { last = Date(); ltxLog("[convert] \(p.component) \(p.tensor)/\(p.tensors)") }
    }, log: ltxLog)
    print("qis-bench convert ltx25 (\(o.modelId), q\(bits))")
    print("  bytes:      \(r.bytes)")
    print(String(format: "  seconds:    %.1f s", r.seconds))
    print("  keep bf16:  \(r.keepBF16Kinds.joined(separator: ", "))")
    print("  at 8 bits:  \(r.storedAt8Kinds.joined(separator: ", "))")
    print("  out:        \(r.out.path)")
}

/// `qis-bench ltx25 --prompt "..." --out out.mp4 [--width 768 --height 512 --frames 121 --fps 24 --seed 42] [--first a.png --last b.png]
///  [--video-decoder diffusion|conv] [--video-vae <extra VAE file>]
///  [--converted <dir> | --root <official snapshot> [--tokenizer <dir>]]`, plus the dev measurements
/// `--measure-quant dit|dit-model|velocity-compare|text`, `--profile-decode`, `--diffvae-decode`, `--dump-preview-fit <dir>`.
func runLTX25(_ args: [String]) async throws {
    func opt(_ n: String, _ d: String? = nil) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } ?? d }
    let weightsRoot = ProcessInfo.processInfo.environment["QIS_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QIS/weights"
    let defaultRoot = ProcessInfo.processInfo.environment["QIS_LTX25_REF"] ?? weightsRoot + "/ltx25/LTX-2.5"
    let defaultTokenizer = ProcessInfo.processInfo.environment["QIS_LTX25_TOKENIZER"] ?? weightsRoot + "/ltx25/LTX-2.5-Diffusers/tokenizer"
    if let p = ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"] { GPU.metallib = URL(fileURLWithPath: p) }

    if let which = opt("--measure-quant") {
        let root = URL(fileURLWithPath: opt("--root", defaultRoot)!)
        let o = opt("--out", "/tmp/quant-\(which)")!
        switch which {
        case "velocity-compare":
            try LTXQuantMeasure.velocityCompare(root: root, q8: opt("--q8").map { URL(fileURLWithPath: $0) },
                                                q6: opt("--q6").map { URL(fileURLWithPath: $0) },
                                                q4: opt("--q4").map { URL(fileURLWithPath: $0) }, out: o)
        case "dit": try LTXQuantMeasure.dit(root: root, out: o)
        case "dit-model": try LTXQuantMeasure.ditModel(root: root, out: o, only: opt("--only"))
        default: try LTXQuantMeasure.text(root: root, out: o)
        }
        return
    }
    if args.contains("--profile-decode") {
        let vae = URL(fileURLWithPath: opt("--vae", defaultRoot + "/vae/ltx-2.5-video-vae-conv-bf16.safetensors")!)
        let w = Int(opt("--width", "768")!)!, h = Int(opt("--height", "512")!)!, f = Int(opt("--frames", "121")!)!
        if let c = opt("--compare-chunk") {
            try DecoderProfile.compare(vaeFile: vae, width: w, height: h, frames: f, newChunk: Int(c)!, log: { print($0) })
            return
        }
        if let m = opt("--micro") {  // "F,H,W,C"
            let v = m.split(separator: ",").map { Int($0)! }
            try DecoderProfile.micro(vaeFile: vae, f: v[0], h: v[1], w: v[2], c: v[3], log: { print($0) })
            return
        }
        if let c = opt("--cache-limit-mb") { Memory.cacheLimit = Int(c)! << 20 }
        try DecoderProfile.run(vaeFile: vae, width: w, height: h, frames: f, chunk: Int(opt("--chunk", "2")!)!, context: Int(opt("--context", "3")!)!, log: { print($0) })
        return
    }
    if args.contains("--diffvae-decode") {
        // qis-bench ltx25 --diffvae-decode [--which diff|conv|conv-chunked] [--width 768 --height 512 --frames 121] [--runs 2] [--vae <file>]
        //   [--budget-gb N]  (diff only) decode through `decodeTiled` under an N GB MLX budget: the plan, per-phase trace, and a
        //                    streamed decode that never holds the float32 clip (frames are counted and averaged, then dropped)
        // One untiled decode of a random bf16 latent; run each variant in its own process under `/usr/bin/time -l` for the process peak.
        let which = opt("--which", "diff")!
        let w = Int(opt("--width", "768")!)!, h = Int(opt("--height", "512")!)!, f = Int(opt("--frames", "121")!)!
        let runs = Int(opt("--runs", "2")!)!
        let defaultVAE = defaultRoot + (which == "diff" ? "/vae/ltx-2.5-video-vae-bf16.safetensors" : "/vae/ltx-2.5-video-vae-conv-bf16.safetensors")
        let vae = URL(fileURLWithPath: opt("--vae", defaultVAE)!)
        if let c = opt("--cache-limit-mb") { Memory.cacheLimit = Int(c)! << 20 } else { Memory.cacheLimit = 2 << 30 }
        let lt = (f - 1) / 8 + 1, lh = h / 32, lw = w / 32
        MLXRandom.seed(1234)
        let latent = MLXRandom.normal([1, 128, lt, lh, lw]).asType(.bfloat16)
        eval(latent)
        func timed(_ body: () -> MLXArray) -> (Double, MLXArray) {
            let t0 = Date()
            let o = body()
            eval(o)
            return (Date().timeIntervalSince(t0), o)
        }
        var run: () -> MLXArray
        var streamed = (frames: 0, sum: 0.0)
        let tl = Date()
        switch which {
        case "diff":
            let dec = try DiffusionVideoDecoder(url: vae, computeDtype: .bfloat16)
            if let gb = opt("--budget-gb") {
                let budget = Int(Double(gb)! * 1e9)
                let plan = dec.planTiling(latentShape: latent.shape, budgetBytes: budget)
                print("PLAN budget \(gb) GB: \(plan)")
                dec.trace = { print($0) }
                run = {
                    streamed = (0, 0)
                    // the noise volume of the whole clip, as the pipeline makes it (bf16, engine RNG)
                    let noise = MLXRandom.normal(dec.noiseShape(forLatentShape: latent.shape), dtype: .bfloat16, key: MLXRandom.key(99))
                    eval(noise)
                    dec.decodeTiled(latent, noise: noise, budgetBytes: budget) { part in
                        streamed.frames += part.dim(0)
                        streamed.sum += Double(part.mean().item(Float.self)) * Double(part.dim(0))
                    }
                    return MLXArray([Float(streamed.sum / Double(max(1, streamed.frames)))])
                }
            } else {
                run = { dec.decode(latent) }
            }
        case "conv", "conv-chunked":
            let store = try LTXWeights.load(url: vae)
            let dec = try VideoDecoder(vaeStore: store)
            if which == "conv" {
                run = { dec(latent) }
            } else {
                run = {
                    var parts: [MLXArray] = []
                    dec.decodeChunked(latent, chunk: 2, context: 3) { parts.append($0) }
                    return concatenated(parts, axis: 0)
                }
            }
        default:
            fputs("--which must be diff, conv or conv-chunked\n", stderr)
            exit(2)
        }
        print("DECODE \(which): latent \(latent.shape) -> \(w)x\(h)x\(f); loader ready in \(String(format: "%.2f", Date().timeIntervalSince(tl))) s")
        for r in 1 ... runs {
            GPU.resetPeakMemory()
            let (dt, out) = timed(run)
            let finite = isFinite(out).all().item(Bool.self)
            print(String(format: "DECODE %@ run %d: %.2f s wall, MLX peak %.2f GB, output %@, finite %@, mean %.4f",
                         which, r, dt, Double(Memory.peakMemory) / 1e9, streamed.frames > 0 ? "streamed \(streamed.frames) frames" : "\(out.shape)", "\(finite)", out.mean().item(Float.self)))
        }
        return
    }
    if let dumpDir = opt("--dump-preview-fit") {
        // Decodes the official pipeline's final latents (e2e_small goldens) with the parity-tested fp32 conv decoder, so
        // tools/goldens/fit_preview_map.py can fit latent -> colour. Writes <dir>/{s1,s2}_{lat,rgb}.npy
        let root = URL(fileURLWithPath: opt("--root", defaultRoot)!)
        try FileManager.default.createDirectory(atPath: dumpDir, withIntermediateDirectories: true)
        let vae = try LTXWeights.load(url: LTXModelPaths(root: root, tokenizerDir: root).videoVAE)
        let dec = try VideoDecoder(vaeStore: vae)
        for (tag, key, h, w) in [("s1", "s1_t7_video_x0", 4, 6), ("s2", "s2_t2_video_x0", 8, 12)] {
            let tokens = try LTXGoldens.load("e2e_small/\(key)").asType(.float32).expandedDimensions(axis: 0)
            let lat = LTXLatents.unpatchifyVideo(tokens, frames: 5, height: h, width: w)
            let rgb = dec(lat)
            eval(lat, rgb)
            try save(array: lat, url: URL(fileURLWithPath: "\(dumpDir)/\(tag)_lat.npy"))
            try save(array: rgb, url: URL(fileURLWithPath: "\(dumpDir)/\(tag)_rgb.npy"))
            print(tag, lat.shape, rgb.shape)
        }
        return
    }
    guard let prompt = opt("--prompt"), let out = opt("--out") else {
        fputs("usage: qis-bench ltx25 --prompt <text> --out <file.mp4> [--width --height --frames --fps --seed --first --last] [--video-decoder diffusion|conv] [--video-vae <file>] [--converted <dir> | --root --tokenizer]\n", stderr)
        exit(2)
    }
    var req = LTXGenerationRequest(prompt: prompt)
    req.width = Int(opt("--width", "768")!)!
    req.height = Int(opt("--height", "512")!)!
    req.frames = Int(opt("--frames", "121")!)!
    req.fps = Double(opt("--fps", "24")!)!
    req.seed = UInt64(opt("--seed", "42")!)!
    req.firstFrame = opt("--first").map { URL(fileURLWithPath: $0) }
    req.lastFrame = opt("--last").map { URL(fileURLWithPath: $0) }
    // --video-decoder diffusion|conv (default: diffusion when a DiffVAE file is present, else conv); --video-vae <file> adds a VAE file
    // from outside the model folder (found by header, so either kind).
    if let d = opt("--video-decoder") {
        guard let kind = LTXVideoDecoderKind(rawValue: d) else {
            fputs("--video-decoder must be diffusion or conv\n", stderr)
            exit(2)
        }
        req.videoDecoder = kind
    }
    let extraVAEs = args.indices.filter { args[$0] == "--video-vae" && $0 + 1 < args.count }.map { URL(fileURLWithPath: args[$0 + 1]) }

    let t0 = Date()
    let pipeline: LTXDistilledPipeline
    if let converted = opt("--converted") {
        pipeline = LTXDistilledPipeline(source: try ltx25SourceFromConvertedDirectory(URL(fileURLWithPath: converted, isDirectory: true), extraVideoVAEs: extraVAEs))
    } else {
        if !extraVAEs.isEmpty { fputs("--video-vae needs --converted (the official snapshot form has a fixed layout)\n", stderr); exit(2) }
        let root = URL(fileURLWithPath: opt("--root", defaultRoot)!)
        let tok = URL(fileURLWithPath: opt("--tokenizer", defaultTokenizer)!)
        pipeline = LTXDistilledPipeline(paths: LTXModelPaths(root: root, tokenizerDir: tok))
    }
    let r = try await pipeline.generate(req, log: ltxLog)
    ltxLog("[decoder] \(r.decoder.rawValue) decoded with \(r.decoderFile?.path ?? "?"): \(String(format: "%.1f", r.decodeSeconds)) s wall, MLX peak \(String(format: "%.2f", Double(r.decodePeakBytes) / 1e9)) GB")
    let tw = Date()
    let audio = r.audio!.T.asType(.float32)  // (N, 2) interleaved
    eval(audio)
    try MP4Writer.write(url: URL(fileURLWithPath: out), rgb: r.frames, frames: r.frameCount, width: r.width, height: r.height,
                        fps: Int(req.fps), audio: audio.reshaped(-1).asArray(Float.self), audioRate: r.audioRate)
    ltxLog("[stage] mp4 write: \(String(format: "%.1f", Date().timeIntervalSince(tw))) s")
    ltxLog("[total] \(String(format: "%.1f", Date().timeIntervalSince(t0))) s, final MLX peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB (since last stage reset)")
    print(out)
}
