import Foundation
import MLX
import QISEngine

// qis-bench convert wan: the streaming converter of the Wan 2.2 family (one source file per call; the caller deletes the source).

/// `qis-bench convert wan --source <file.safetensors> --component transformer|text_encoder|vae --out <component dir> [--first-shard N] [--bits 8|6|4]`
func runConvertWan(_ args: [String]) throws {
    func opt(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    if let dir = opt("--finalize") {
        guard let id = opt("--model-id"), let repo = opt("--source-repo"), let rev = opt("--source-revision") else {
            fputs("Usage: qis-bench convert wan --finalize <model dir> --model-id ID --source-repo R --source-revision V\n", stderr)
            exit(2)
        }
        let m = try WanConverter.writeManifest(modelDir: URL(fileURLWithPath: dir, isDirectory: true), modelId: id, sourceRepo: repo, sourceRevision: rev)
        print("qis-model.json: \(m.components.count) components, \(m.totalBytes) bytes")
        return
    }
    guard let src = opt("--source"), let comp = opt("--component"), let out = opt("--out") else {
        fputs("Usage: qis-bench convert wan --source <file.safetensors> --component transformer|text_encoder|vae --out <component dir> [--first-shard N] [--bits 8|6|4]\n", stderr)
        exit(2)
    }
    var o = WanConverter.Options(source: URL(fileURLWithPath: src), component: comp, outDir: URL(fileURLWithPath: out, isDirectory: true))
    o.firstShard = Int(opt("--first-shard") ?? "1") ?? 1
    o.bits = Int(opt("--bits") ?? "8") ?? 8
    let t0 = Date()
    let r = try WanConverter.convertFile(o, log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    print("source sha256 \(r.sourceSHA256)")
    print("outputs \(r.outputs.map { "\($0.path) \($0.bytes)" }.joined(separator: ", "))")
    print(String(format: "seconds %.1f", Date().timeIntervalSince(t0)))
}

/// `qis-bench wan --dir <converted model dir> --prompt "..." --out clip.mp4 --width W --height H --frames N [--steps S] [--seed N] [--guidance G]
///  [--shift S] [--image first.png] [--negative "..."]`: one clip, stage timings and the MLX peak on stderr.
func runWan(_ args: [String]) throws {
    func opt(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    guard let dir = opt("--dir"), let prompt = opt("--prompt"), let out = opt("--out"), let frames = Int(opt("--frames") ?? ""),
          (Int(opt("--width") ?? "") != nil && Int(opt("--height") ?? "") != nil) || (opt("--image") != nil && opt("--max-area") != nil) || opt("--tier") != nil else {
        fputs("Usage: qis-bench wan --dir <model dir> --prompt TEXT --out clip.mp4 --width W --height H --frames N [--steps S] [--seed N] [--guidance G] [--shift S] [--image first.png [--max-area N]] [--negative TEXT] [--ref img.png ...] [--tier 480P|540P|720P] [--guidance-image G] [--lightning] [--fp32] [--vae-fp32]\n", stderr)
        exit(2)
    }
    if let p = ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"] { GPU.metallib = URL(fileURLWithPath: p) }
    let gb = Double(ProcessInfo.processInfo.physicalMemory) / 1e9
    Memory.memoryLimit = Int(min(gb * 0.6, Double(ProcessInfo.processInfo.environment["QIS_MEM_LIMIT_GB"].flatMap(Double.init) ?? 60)) * 1e9)
    Memory.cacheLimit = 2 << 30
    let src = try WanSource(directory: URL(fileURLWithPath: dir, isDirectory: true))
    var w = Int(opt("--width") ?? "") ?? 0, h = Int(opt("--height") ?? "") ?? 0
    if let img = opt("--image"), let area = opt("--max-area").flatMap(Int.init) {     // size from the image as the official I2V does
        let still = try StillImage.load(url: URL(fileURLWithPath: img))
        if src.variant == .ti2v5B {
            let s = WanImagePrep.bestOutputSize(w: still.width, h: still.height, dw: 32, dh: 32, maxArea: area)
            (w, h) = (s.w, s.h)
        } else {
            let s = WanImagePrep.i2vSize(imageWidth: still.width, imageHeight: still.height, maxArea: area)
            (w, h) = (s.width, s.height)
        }
    }
    var req = WanGenerationRequest(prompt: prompt, width: w, height: h, frames: frames)
    req.lightning = args.contains("--lightning")
    req.negativePrompt = opt("--negative")
    req.steps = opt("--steps").flatMap(Int.init)
    req.seed = opt("--seed").flatMap(UInt64.init) ?? 42
    req.guidance = opt("--guidance").flatMap(Float.init)
    req.shift = opt("--shift").flatMap(Double.init)
    if args.contains("--fp32") { req.computeDType = .float32 }
    if args.contains("--vae-fp32") { req.vaeDType = .float32 }
    if let img = opt("--image") { req.image = try StillImage.load(url: URL(fileURLWithPath: img)) }
    // SkyReels R2V: `--ref a.png --ref b.png` (1...4); `--guidance-image G`; size from the first reference with `--tier 480P|540P|720P` when --width/--height are absent
    var refPaths: [String] = []
    for (i, a) in args.enumerated() where a == "--ref" && i + 1 < args.count { refPaths.append(args[i + 1]) }
    req.references = try refPaths.map { try StillImage.load(url: URL(fileURLWithPath: $0)) }
    req.guidanceImage = opt("--guidance-image").flatMap(Float.init)
    if w == 0 || h == 0, let tier = opt("--tier"), let first = req.references.first, let s = SkyReelsR2V.tierSize(imageWidth: first.width, imageHeight: first.height, tier: tier) {
        req.width = s.width; req.height = s.height
    }
    var hooks = WanPipelineHooks()
    let log: (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
    hooks.loading = { log("[load] \($0)") }
    hooks.loaded = { log("[loaded] \($0) \(String(format: "%.1f", $1)) s") }
    hooks.step = { log(String(format: "[step] %d/%d  %.1f s", $0, $1, $2)) }
    let t0 = Date()
    let r = try WanPipeline(source: src).generate(req, hooks: hooks, log: log)
    try MP4Writer.write(url: URL(fileURLWithPath: out), rgb: r.rgb, frames: r.frames, width: r.width, height: r.height, fps: r.fps)
    log(String(format: "[done] %@ %dx%d %d frames @ %d fps in %.1f s, MLX peak %.1f GB", src.variant.rawValue as NSString, r.width, r.height, r.frames, r.fps, Date().timeIntervalSince(t0), Double(r.peakBytes) / 1e9))
}
