import Foundation
import MLX
import QISEngine

private let defaultKrea2SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"

private let defaultIdeogram4SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--ideogram-ai--ideogram-4-fp8/snapshots/ee79a7237b519f1402ceacf952f30c8a31ec5073"

private let defaultIdeogram46SnapshotPath = "$QUANTUM_DEV_DATA/Ideogram46/Ideogram-4.6-dev"

private let defaultH3ImageSnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/8ced60068623def5b74b4d10558117cb61d6482d"

private let defaultQwen21SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3"

private let defaultFlux3SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9b5261d71645e2ec49d87d298d955238d"

private let defaultAnimaSnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--circlestone-labs--Anima/snapshots/6e0b2da2112573380abfb6a1435a60a994b254f2"

private let defaultMossSnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--OpenMOSS-Team--MOSS-Image-SFT/snapshots/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"

private let defaultEsrganPhotoDir =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus/snapshots/16c284e716eeec6a5634154c813b9148d35e8ea8"

private let defaultEsrganIllustrationDir =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--mlx-community--Real-ESRGAN-x4plus-anime-6B/snapshots/5fa0cb713afb4daa2c4146c615f10cec886a8759"

private func printUsage() {
    print(
        """
        Usage:
          qis-bench convert krea2-lora --in /path/peft.safetensors --out /path/dir [--model-id ID] [--source-repo R] [--source-revision V]
          qis-bench convert <krea2|ideogram4|ideogram46|h3image|qwen21|flux3|anima|fibo2|moss> --bits 8|6|4 --out /path/dir [--snapshot /path] [--text-encoder /path] [--companion /path]
          qis-bench krea2 --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --scheduler er_sde --out /path/x.png [--init-image /path/in.png [--strength 0.4]] [--converted /path | --original --snapshot /path] [--save-latent /path.safetensors]
          qis-bench ideogram4 --prompt-file caption.json --width 1024 --height 1024 --preset V4_DEFAULT_20 --seed 42 --out /path/x.png [--converted /path | --original --snapshot /path] [--save-latent /path.safetensors]
          qis-bench ideogram46 --prompt-file caption.json [--width 1024 --height 1024] [--preset V4_6_TURBO_12] --seed 42 --out /path/x.png --converted /path [--reference /path/ref.png ...] [--no-snapback]
          qis-bench h3image --prompt "..." --width 2048 --height 2048 --seed 42 --min-area 1024 --out /path/x.png [--converted /path | --original --snapshot /path --text-encoder /path] [--save-latent /path.safetensors]
          qis-bench qwen21 --prompt "..." [--negative-prompt "..."] --width 1024 --height 1024 --steps 40 --guidance 1.0 --seed 42 --out /path/x.png [--reference /path/ref.png ...] [--converted /path | --original --snapshot /path] [--save-latent /path.safetensors]
          qis-bench flux3 --prompt "..." --width 1024 --height 1024 --steps 16 --seed 42 --out /path/x.png [--reference /path/ref.png ...] [--converted /path | --original --snapshot /path] [--save-latent /path.safetensors]
          qis-bench anima --variant aesthetic|turbo --prompt "..." [--negative-prompt "..."] --width 1024 --height 1024 [--steps N] [--guidance G] --seed 42 --out /path/x.png [--init-image /path/in.png [--strength 0.4]] [--converted /path | --original --snapshot /path [--companion /path]] [--save-latent /path.safetensors]
          qis-bench moss --prompt "..." [--negative-prompt "..."] --width 1024 --height 1024 [--steps 50] [--guidance 3.0] --seed 42 --out /path/x.png [--converted /path | --original --snapshot /path]
          qis-bench convert ltx25 --root /path/LTX-2.5 [--tokenizer /path/LTX-2.5-Diffusers/tokenizer] --bits 8|6|4 --out /path/dir [--model-id ID] [--source-revision V]
          qis-bench ltx25 --prompt "..." --out /path/x.mp4 [--width 768 --height 512 --frames 121 --fps 24 --seed 42] [--first /path/a.png [--last /path/b.png]] [--converted /path | --root /path/LTX-2.5 [--tokenizer /path]]
          qis-bench upscale --model photo|illustration --input /path/in.png --scale 2|4 --out /path/out.png [--weights /path/dir]
        """
    )
}

private func saveLatentIfRequested(_ latent: MLXArray?, path: String?) throws {
    guard let latent, let path else { return }
    let url = URL(fileURLWithPath: path)
    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    let f32 = latent.asType(.float32)
    eval(f32)
    try save(arrays: ["latent": f32], url: url)
}

/// Dev-CLI helper: opens the directory the converter wrote (`qis-bench convert --out`) as a job-shaped model. The directory form is
/// for this bench only; the engine itself takes `weights.models[]` file maps.
private func benchStoreModel(_ path: String, _ family: QISModelFamily) throws -> QISStoreModel {
    let dir = URL(fileURLWithPath: path, isDirectory: true)
    let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: dir.appendingPathComponent(QISModelManifest.filename)))
    guard record.family == family.rawValue else {
        throw QISWeightsError("converted model family mismatch: expected '\(family.rawValue)', got '\(record.family)'")
    }
    return QISStoreModel(family: family, files: try ModelFiles(directory: dir), bits: record.bits, groupSize: record.groupSize)
}

/// `qis-bench convert krea2-lora --in <peft.safetensors> --out <dir> [--model-id ID] [--source-repo R] [--source-revision V]`
/// (plain byte work, no GPU): writes `<dir>/lora/model.safetensors` (bf16, engine module names) and `<dir>/qis-model.json`.
private func runConvertKrea2LoRA(_ args: [String]) throws {
    var inPath: String?
    var outPath: String?
    var modelId: String?
    var sourceRepo = ""
    var sourceRevision = ""
    var i = 2
    while i < args.count {
        let flag = args[i]
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--in": inPath = val
        case "--out": outPath = val
        case "--model-id": modelId = val
        case "--source-repo": sourceRepo = val
        case "--source-revision": sourceRevision = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            exit(2)
        }
        i += 2
    }
    guard let inPath, let outPath else {
        fputs("Usage: qis-bench convert krea2-lora --in /path/peft.safetensors --out /path/dir [--model-id ID] [--source-repo R] [--source-revision V]\n", stderr)
        exit(2)
    }
    let inURL = URL(fileURLWithPath: inPath)
    let id = modelId ?? "krea2-lora-" + inURL.deletingPathExtension().lastPathComponent
    let start = CFAbsoluteTimeGetCurrent()
    let result = try Krea2LoRAConverter.convert(
        input: inURL,
        out: URL(fileURLWithPath: outPath, isDirectory: true),
        modelId: id,
        sourceRepo: sourceRepo,
        sourceRevision: sourceRevision
    )
    print("qis-bench convert krea2-lora (\(id))")
    print("  modules:    \(result.modules) (rank \(result.rank), \(result.tensors) tensors)")
    print("  bytes:      \(result.bytes)")
    print("  sha256:     \(result.sha256)")
    print(String(format: "  seconds:    %.2f s", CFAbsoluteTimeGetCurrent() - start))
    print("  out:        \(result.modelURL.path)")
}

private func runConvert(_ args: [String]) throws {
    if args.count >= 2, args[1] == "krea2-lora" {
        try runConvertKrea2LoRA(args)
        return
    }
    if args.count >= 2, args[1] == "ltx25" {
        try runConvertLTX25(args)
        return
    }
    guard args.count >= 2, let family = QISModelFamily(rawValue: args[1]) else {
        fputs("Usage: qis-bench convert <krea2|ideogram4|ideogram46|h3image|qwen21|flux3|anima|fibo2|moss> --bits 8|6|4 --out /path/dir [--snapshot DIR] [--text-encoder DIR] [--companion DIR]\n", stderr)
        exit(2)
    }

    var bits = 8
    var outPath: String?
    var snapshotPath: String?
    var textEncoderPath: String?
    var companionPath: String?

    var i = 2
    while i < args.count {
        let flag = args[i]
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--bits":
            guard let b = Int(val), QISQuantizationPredicate.supportedBits(for: family).contains(b) else {
                let allowed = QISQuantizationPredicate.supportedBits(for: family).sorted(by: >).map(String.init).joined(separator: ", ")
                fputs("Invalid --bits for \(family.rawValue): \(val) (allowed: \(allowed))\n", stderr)
                exit(2)
            }
            bits = b
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
        case "--text-encoder":
            textEncoderPath = val
        case "--companion":
            companionPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            exit(2)
        }
        i += 2
    }

    guard let outPath else {
        fputs("--out is required.\n", stderr)
        exit(2)
    }

    let resolvedSnapshot: String = snapshotPath ?? {
        switch family {
        case .krea2: return ProcessInfo.processInfo.environment["QIS_KREA2_SNAPSHOT"] ?? defaultKrea2SnapshotPath
        case .ideogram4: return ProcessInfo.processInfo.environment["QIS_IDEOGRAM4_SNAPSHOT"] ?? defaultIdeogram4SnapshotPath
        case .ideogram46: return ProcessInfo.processInfo.environment["QIS_IDEOGRAM46_SNAPSHOT"] ?? defaultIdeogram46SnapshotPath
        case .h3image: return ProcessInfo.processInfo.environment["QIS_H3IMAGE_SNAPSHOT"] ?? defaultH3ImageSnapshotPath
        case .qwen21: return ProcessInfo.processInfo.environment["QIS_QWEN21_SNAPSHOT"] ?? defaultQwen21SnapshotPath
        case .flux3: return ProcessInfo.processInfo.environment["QIS_FLUX3_SNAPSHOT"] ?? defaultFlux3SnapshotPath
        case .anima: return ProcessInfo.processInfo.environment["QIS_ANIMA_SNAPSHOT"] ?? defaultAnimaSnapshotPath
        case .fibo2: return ProcessInfo.processInfo.environment["QIS_FIBO2_DEV_SNAPSHOT"] ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--briaai--Fibo-2.0-dev/snapshots/b01e5a34a0a9540c65f585c2c281535deabac16d"
        case .moss: return ProcessInfo.processInfo.environment["QIS_MOSS_SNAPSHOT"] ?? defaultMossSnapshotPath
        case .ltx25: return ProcessInfo.processInfo.environment["QIS_LTX25_REF"] ?? ""  // never reached: `convert ltx25` has its own handler
        }
    }()

    let resolvedTE: String? = textEncoderPath ?? (family == .h3image
        ? ProcessInfo.processInfo.environment["QIS_H3_TEXT_ENCODER"]
        : nil)

    let resolvedCompanion: String? = companionPath ?? (family == .anima
        ? ProcessInfo.processInfo.environment["QIS_ANIMA_COMPANION_SNAPSHOT"]
        : nil)

    let source = QISConvertSource(
        root: URL(fileURLWithPath: resolvedSnapshot, isDirectory: true),
        textEncoder: resolvedTE.map { URL(fileURLWithPath: $0, isDirectory: true) },
        companion: resolvedCompanion.map { URL(fileURLWithPath: $0, isDirectory: true) }
    )
    let outURL = URL(fileURLWithPath: outPath, isDirectory: true)
    let result = try QISModelConverter.convert(
        family: family,
        source: source,
        bits: bits,
        out: outURL
    )

    let sizeGB = Double(result.bytes) / 1e9
    print("qis-bench convert \(family.rawValue) (bits=\(bits))")
    print(String(format: "  bytes:      %.2f GB (%lld bytes)", sizeGB, result.bytes))
    print(String(format: "  seconds:    %.2f s", result.seconds))
    print(String(format: "  peakMemory: %.2f GB", result.peakMemoryGB))
    print("  out:        \(result.out.path)")
}

private func runKrea2(_ args: [String]) throws {
    var prompt: String?
    var width = 1024
    var height = 1024
    var steps = 8
    var seed: UInt64 = 42
    var scheduler: Krea2SchedulerKind = .erSDE
    var outPath: String?
    var convertedPath: String?
    var saveLatentPath: String?
    var initImagePath: String?
    var strength: Double = 0.4
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_KREA2_SNAPSHOT"] ?? defaultKrea2SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt": prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else { fputs("Invalid --steps: \(val)\n", stderr); exit(2) }
            steps = v
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--scheduler":
            guard let s = Krea2SchedulerKind(rawValue: val) else {
                fputs("Invalid --scheduler: \(val) (expected er_sde or euler)\n", stderr)
                exit(2)
            }
            scheduler = s
        case "--out": outPath = val
        case "--init-image": initImagePath = val
        case "--strength":
            guard let v = Double(val), v.isFinite, v >= 0.0, v <= 1.0 else {
                fputs("Invalid --strength: \(val) (expected 0..1)\n", stderr)
                exit(2)
            }
            strength = v
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let prompt, let outPath else {
        fputs("Both --prompt and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let pipeline: Krea2Pipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .krea2)
        pipeline = Krea2Pipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let paths = Krea2ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
        pipeline = Krea2Pipeline(paths: paths)
        mode = "bf16"
    }

    let initImage = initImagePath.map { QISInitImage(imageURL: URL(fileURLWithPath: $0), strength: strength) }
    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        steps: steps,
        seeds: [seed],
        scheduler: scheduler,
        initImage: initImage,
        progress: { _, stepIdx, latents in
            if saveLatentPath != nil && stepIdx == steps - 1 {
                finalLatent = latents
            }
        }
    ) { _, _, decoded, _ in
        try writeKrea2PNG(decoded, to: outURL)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench krea2 (\(width)x\(height), steps=\(steps), seed=\(seed), scheduler=\(scheduler.rawValue), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s [%@]", meanStep, stepList))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runIdeogram4(_ args: [String]) throws {
    var promptFile: String?
    var promptText: String?
    var width = 1024
    var height = 1024
    var preset = "V4_DEFAULT_20"
    var seed: UInt64 = 42
    var outPath: String?
    var convertedPath: String?
    var saveLatentPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_IDEOGRAM4_SNAPSHOT"] ?? defaultIdeogram4SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt-file": promptFile = val
        case "--prompt": promptText = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--preset": preset = val
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--out": outPath = val
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    let prompt: String
    if let promptFile {
        prompt = try String(contentsOfFile: promptFile, encoding: .utf8)
    } else if let promptText {
        prompt = promptText
    } else {
        fputs("Either --prompt-file or --prompt is required.\n", stderr)
        printUsage()
        exit(2)
    }

    guard let outPath else {
        fputs("--out is required.\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let pipeline: Ideogram4Pipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .ideogram4)
        pipeline = Ideogram4Pipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let paths = Ideogram4ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
        pipeline = Ideogram4Pipeline(paths: paths)
        mode = "fp8"
    }

    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        preset: preset,
        seeds: [seed],
        progress: { _, _, latents in
            if saveLatentPath != nil {
                finalLatent = latents
            }
        }
    ) { _, _, decoded, _ in
        try writeKrea2PNG(decoded, to: outURL)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench ideogram4 (\(width)x\(height), preset=\(preset), steps=\(metrics.stepSeconds.count), seed=\(seed), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s [%@]", meanStep, stepList))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runIdeogram46(_ args: [String]) throws {
    var promptFile: String?
    var promptText: String?
    var width: Int?
    var height: Int?
    var preset = "V4_6_TURBO_12"
    var seed: UInt64 = 42
    var outPath: String?
    var convertedPath: String?
    var references: [URL] = []
    var snapback = true

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--no-snapback" {
            snapback = false
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt-file": promptFile = val
        case "--prompt": promptText = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--preset": preset = val
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--out": outPath = val
        case "--converted": convertedPath = val
        case "--reference": references.append(URL(fileURLWithPath: val))
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    let prompt: String
    if let promptFile {
        prompt = try String(contentsOfFile: promptFile, encoding: .utf8)
    } else if let promptText {
        prompt = promptText
    } else {
        fputs("Either --prompt-file or --prompt is required.\n", stderr)
        printUsage()
        exit(2)
    }
    guard let outPath, let convertedPath else {
        fputs("--out and --converted are required (the engine reads the converted layout only).\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let model = try benchStoreModel(convertedPath, .ideogram46)
    let pipeline = Ideogram46Pipeline(converted: model)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        preset: preset,
        references: references,
        snapback: snapback,
        seeds: [seed]
    ) { _, _, image, _ in
        try writePNGImage(image, to: outURL)
    }
    let meanStep = metrics.stepSeconds.isEmpty ? 0.0 : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    print("qis-bench ideogram46 (preset=\(preset), steps=\(metrics.stepSeconds.count), seed=\(seed), references=\(references.count), mode=q\(try model.bits(for: .transformer)))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s", meanStep))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", Double(metrics.peakMemoryBytes) / 1e9, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runH3Image(_ args: [String]) throws {
    var prompt: String?
    var width = 2048
    var height = 2048
    var seed: UInt64 = 42
    var minArea = H3ImageConstants.defaultMinGenerationArea
    var outPath: String?
    var convertedPath: String?
    var saveLatentPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_H3IMAGE_SNAPSHOT"] ?? defaultH3ImageSnapshotPath
    var textEncoderPath: String? = ProcessInfo.processInfo.environment["QIS_H3_TEXT_ENCODER"]

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt": prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--min-area":
            guard let v = Int(val), v >= 1024 else { fputs("Invalid --min-area: \(val)\n", stderr); exit(2) }
            minArea = v
        case "--out": outPath = val
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--text-encoder": textEncoderPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let prompt, let outPath else {
        fputs("Both --prompt and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let pipeline: H3ImagePipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .h3image)
        pipeline = H3ImagePipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let teURL = textEncoderPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let paths = H3ImageModelPaths(
            snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true),
            textEncoderDirectory: teURL
        )
        pipeline = H3ImagePipeline(paths: paths, quantize8Bit: false)
        mode = "bf16"
    }

    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        minGenerationArea: minArea,
        seeds: [seed],
        progress: { _, _, latents in
            if saveLatentPath != nil {
                finalLatent = latents
            }
        }
    ) { _, _, _, imageU8, _ in
        try writeH3ImageUInt8PNG(imageU8, to: outURL, outputWidth: width, outputHeight: height)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench h3image (\(width)x\(height), canvas=\(metrics.canvasWidth)x\(metrics.canvasHeight), minArea=\(minArea), seed=\(seed), mode=\(mode))")
    print(String(format: "  textLoad:   %.3f s", metrics.textLoadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  ditLoad:    %.3f s", metrics.ditLoadSeconds))
    print(String(format: "  steps:      mean %.3f s [%@]", meanStep, stepList))
    print(String(format: "  vaeLoad:    %.3f s", metrics.vaeLoadSeconds))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runQwen21(_ args: [String]) throws {
    var prompt: String?
    var negativePrompt: String?
    var width = Qwen21Constants.defaultWidth
    var height = Qwen21Constants.defaultHeight
    var steps = Qwen21Constants.defaultSteps
    var guidance: Float = Qwen21Constants.defaultGuidance
    var seed: UInt64 = 42
    var outPath: String?
    var referencePaths: [String] = []
    var convertedPath: String?
    var saveLatentPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_QWEN21_SNAPSHOT"] ?? defaultQwen21SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt": prompt = val
        case "--negative-prompt": negativePrompt = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else { fputs("Invalid --steps: \(val)\n", stderr); exit(2) }
            steps = v
        case "--guidance":
            guard let v = Float(val), v.isFinite, v >= 0 else { fputs("Invalid --guidance: \(val)\n", stderr); exit(2) }
            guidance = v
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--out": outPath = val
        case "--reference": referencePaths.append(val)
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let prompt, let outPath else {
        fputs("Both --prompt and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let pipeline: Qwen21Pipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .qwen21)
        pipeline = Qwen21Pipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let paths = Qwen21ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
        pipeline = Qwen21Pipeline(paths: paths, quantize8Bit: false)
        mode = "bf16"
    }

    let referenceURLs = referencePaths.map { URL(fileURLWithPath: $0) }
    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        negativePrompt: negativePrompt,
        width: width,
        height: height,
        steps: steps,
        guidance: guidance,
        seeds: [seed],
        references: referenceURLs,
        progress: { _, stepIdx, latents in
            if saveLatentPath != nil && stepIdx == steps - 1 {
                finalLatent = latents
            }
        }
    ) { _, _, decoded, _ in
        try writeQwen21PNG(decoded, to: outURL)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench qwen21 (\(width)x\(height), steps=\(steps), guidance=\(guidance), seed=\(seed), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s (total %.3f s across %d steps)", meanStep, metrics.stepSeconds.reduce(0, +), metrics.stepSeconds.count))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runFlux3(_ args: [String]) throws {
    var prompt: String?
    var width = 1024
    var height = 1024
    var steps = Flux3Constants.defaultSteps
    var seed: UInt64 = 42
    var outPath: String?
    var referencePaths: [String] = []
    var convertedPath: String?
    var saveLatentPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_FLUX3_SNAPSHOT"] ?? defaultFlux3SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt": prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else { fputs("Invalid --steps: \(val)\n", stderr); exit(2) }
            steps = v
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--out": outPath = val
        case "--reference": referencePaths.append(val)
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let prompt, let outPath else {
        fputs("Both --prompt and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    Memory.peakMemory = 0
    let pipeline: Flux3Pipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .flux3)
        pipeline = Flux3Pipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let paths = Flux3ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
        pipeline = Flux3Pipeline(paths: paths, quantize8Bit: false)
        mode = "bf16"
    }

    let referenceURLs = referencePaths.map { URL(fileURLWithPath: $0) }
    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        steps: steps,
        seeds: [seed],
        references: referenceURLs,
        progress: { _, stepIdx, latents in
            if saveLatentPath != nil && stepIdx == steps - 1 {
                finalLatent = latents
            }
        }
    ) { _, _, decoded, _ in
        try writeFlux3PNG(decoded, to: outURL)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench flux3 (\(width)x\(height), steps=\(steps), seed=\(seed), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s (total %.3f s across %d steps)", meanStep, metrics.stepSeconds.reduce(0, +), metrics.stepSeconds.count))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runAnima(_ args: [String]) throws {
    var variant: AnimaVariant?
    var prompt: String?
    var negativePrompt: String?
    var width = AnimaConstants.defaultWidth
    var height = AnimaConstants.defaultHeight
    var steps: Int?
    var guidance: Float?
    var seed: UInt64 = 42
    var outPath: String?
    var convertedPath: String?
    var saveLatentPath: String?
    var initImagePath: String?
    var strength: Double = 0.4
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_ANIMA_SNAPSHOT"] ?? defaultAnimaSnapshotPath
    var companionPath: String? = ProcessInfo.processInfo.environment["QIS_ANIMA_COMPANION_SNAPSHOT"]

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" || flag == "--bf16" {
            convertedPath = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--variant":
            guard let v = AnimaVariant(rawValue: val) else {
                fputs("Invalid --variant: \(val) (expected 'aesthetic' or 'turbo')\n", stderr)
                exit(2)
            }
            variant = v
        case "--prompt": prompt = val
        case "--negative-prompt": negativePrompt = val
        case "--width":
            guard let v = Int(val), v > 0 else { fputs("Invalid --width: \(val)\n", stderr); exit(2) }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else { fputs("Invalid --height: \(val)\n", stderr); exit(2) }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else { fputs("Invalid --steps: \(val)\n", stderr); exit(2) }
            steps = v
        case "--guidance":
            guard let v = Float(val), v.isFinite, v >= 0 else { fputs("Invalid --guidance: \(val)\n", stderr); exit(2) }
            guidance = v
        case "--seed":
            guard let v = UInt64(val) else { fputs("Invalid --seed: \(val)\n", stderr); exit(2) }
            seed = v
        case "--out": outPath = val
        case "--init-image": initImagePath = val
        case "--strength":
            guard let v = Double(val), v.isFinite, v >= 0.0, v <= 1.0 else {
                fputs("Invalid --strength: \(val) (expected 0..1)\n", stderr)
                exit(2)
            }
            strength = v
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--companion": companionPath = val
        case "--save-latent": saveLatentPath = val
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let variant, let prompt, let outPath else {
        fputs("--variant, --prompt, and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    let resolvedSteps = steps ?? variant.defaultSteps
    let resolvedGuidance = guidance ?? variant.defaultGuidance

    Memory.peakMemory = 0
    let pipeline: AnimaPipeline
    let mode: String
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .anima)
        pipeline = AnimaPipeline(converted: model)
        mode = "q\(try model.bits(for: .transformer))"
    } else {
        let compURL = companionPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let paths = AnimaModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true), companionRoot: compURL)
        pipeline = AnimaPipeline(paths: paths, quantizeBits: nil)
        mode = "bf16"
    }

    let initImage = initImagePath.map { QISInitImage(imageURL: URL(fileURLWithPath: $0), strength: strength) }
    var finalLatent: MLXArray?
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        variant: variant,
        prompt: prompt,
        negativePrompt: negativePrompt,
        width: width,
        height: height,
        steps: resolvedSteps,
        guidance: resolvedGuidance,
        seeds: [seed],
        initImage: initImage,
        progress: { _, stepIdx, latents in
            if saveLatentPath != nil && stepIdx == resolvedSteps - 1 {
                finalLatent = latents
            }
        }
    ) { _, _, decoded, _ in
        try writeKrea2PNG(decoded, to: outURL)
    }
    try saveLatentIfRequested(finalLatent, path: saveLatentPath)

    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench anima (\(variant.rawValue), \(width)x\(height), steps=\(resolvedSteps), guidance=\(resolvedGuidance), seed=\(seed), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s (total %.3f s across %d steps)", meanStep, metrics.stepSeconds.reduce(0, +), metrics.stepSeconds.count))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runUpscale(_ args: [String]) throws {
    var model: UpscalerModel = .photo
    var inputPath: String?
    var outPath: String?
    var weightsPath: String?
    var scale = 4

    var i = 1
    while i < args.count {
        let flag = args[i]
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--model":
            guard let m = UpscalerModel(rawValue: val) else {
                fputs("Invalid --model: \(val) (expected photo or illustration)\n", stderr)
                exit(2)
            }
            model = m
        case "--input": inputPath = val
        case "--out": outPath = val
        case "--weights": weightsPath = val
        case "--scale":
            guard let s = Int(val), UpscalerSpec.supportedScales.contains(s) else {
                fputs("Invalid --scale: \(val) (expected 2 or 4)\n", stderr)
                exit(2)
            }
            scale = s
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            printUsage()
            exit(2)
        }
        i += 2
    }

    guard let inputPath, let outPath else {
        fputs("Both --input and --out are required.\n", stderr)
        printUsage()
        exit(2)
    }

    let resolvedWeights: String = weightsPath ?? {
        switch model {
        case .photo:
            return ProcessInfo.processInfo.environment["QIS_ESRGAN_PHOTO_DIR"] ?? defaultEsrganPhotoDir
        case .illustration:
            return ProcessInfo.processInfo.environment["QIS_ESRGAN_ILLUSTRATION_DIR"] ?? defaultEsrganIllustrationDir
        }
    }()

    Memory.peakMemory = 0
    let loadStart = CFAbsoluteTimeGetCurrent()
    let net = try RRDBNet.load(
        spec: model.spec,
        directoryOrFile: URL(fileURLWithPath: resolvedWeights, isDirectory: true)
    )
    let loadSeconds = CFAbsoluteTimeGetCurrent() - loadStart

    let metrics = try UpscalePipeline.upscalePNG(
        model: net,
        spec: model.spec,
        inputURL: URL(fileURLWithPath: inputPath),
        outputURL: URL(fileURLWithPath: outPath),
        scale: scale,
        loadSeconds: loadSeconds
    )

    let peakGB = Double(metrics.peakMemoryBytes) / 1e9
    print("qis-bench upscale (\(model.rawValue), \(metrics.inputWidth)x\(metrics.inputHeight) -> \(metrics.outputWidth)x\(metrics.outputHeight), scale=x\(scale), tiles=\(metrics.tiles))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  upscale:    %.3f s", metrics.upscaleSeconds))
    print(String(format: "  resample:   %.3f s", metrics.resampleSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds + metrics.loadSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outPath)")
}

private func runMoss(_ args: [String]) throws {
    var prompt: String?
    var negativePrompt = ""
    var width = 1024
    var height = 1024
    var steps = MossConstants.defaultSteps
    var guidance: Float = MossConstants.defaultGuidance
    var seed: UInt64 = 42
    var outPath: String?
    var convertedPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_MOSS_SNAPSHOT"] ?? defaultMossSnapshotPath
    var originalMode = false
    var quantizeBits: Int? = 8

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--original" {
            originalMode = true
            quantizeBits = nil
            i += 1
            continue
        }
        guard i + 1 < args.count else {
            fputs("Missing value for \(flag)\n", stderr)
            exit(2)
        }
        let val = args[i + 1]
        switch flag {
        case "--prompt": prompt = val
        case "--negative-prompt": negativePrompt = val
        case "--width": width = Int(val) ?? width
        case "--height": height = Int(val) ?? height
        case "--steps": steps = Int(val) ?? steps
        case "--guidance": guidance = Float(val) ?? guidance
        case "--seed": seed = UInt64(val) ?? seed
        case "--out": outPath = val
        case "--converted": convertedPath = val
        case "--snapshot": snapshotPath = val
        case "--bits": quantizeBits = Int(val)
        default:
            fputs("Unknown option: \(flag)\n", stderr)
            exit(2)
        }
        i += 2
    }

    guard let prompt, let outPath else {
        fputs("Both --prompt and --out are required.\n", stderr)
        exit(2)
    }

    let pipeline: MossPipeline
    if let convertedPath {
        let model = try benchStoreModel(convertedPath, .moss)
        pipeline = MossPipeline(converted: model)
    } else {
        let paths = MossModelPaths(root: URL(fileURLWithPath: snapshotPath, isDirectory: true))
        pipeline = MossPipeline(paths: paths, quantizeBits: originalMode ? nil : quantizeBits)
    }

    let metrics = try pipeline.generate(
        prompt: prompt,
        negativePrompt: negativePrompt,
        width: width,
        height: height,
        steps: steps,
        guidance: guidance,
        seeds: [seed]
    ) { _, _, decoded, _ in
        try writeFlux3PNG(decoded, to: URL(fileURLWithPath: outPath))
    }

    let avgStep = metrics.stepSeconds.isEmpty ? 0 : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9
    print("qis-bench moss (\(width)x\(height), steps=\(steps), guidance=\(guidance), seed=\(seed))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  per-step:   %.3f s (total %.3f s)", avgStep, metrics.stepSeconds.reduce(0, +)))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outPath)")
}

private func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let command = args.first else {
        printUsage()
        exit(0)
    }
    switch command {
    case "convert": try runConvert(args)
    case "krea2": try runKrea2(args)
    case "ideogram4": try runIdeogram4(args)
    case "ideogram46": try runIdeogram46(args)
    case "h3image": try runH3Image(args)
    case "qwen21": try runQwen21(args)
    case "flux3": try runFlux3(args)
    case "anima": try runAnima(args)
    case "moss": try runMoss(args)
    case "upscale": try runUpscale(args)
    case "na3d-spike": runNA3DSpike(args)
    case "ltx25":
        let done = DispatchSemaphore(value: 0)
        var failure: Error?
        Task { do { try await runLTX25(args) } catch { failure = error }; done.signal() }
        done.wait()
        if let failure { throw failure }
    default:
        printUsage()
        exit(2)
    }
}

do {
    try run()
} catch {
    fputs("qis-bench error: \(error)\n", stderr)
    exit(1)
}
