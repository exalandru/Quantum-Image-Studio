import Foundation
import MLX
import QISEngine

private let defaultKrea2SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"

private let defaultIdeogram4SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--ideogram-ai--ideogram-4-fp8/snapshots/ee79a7237b519f1402ceacf952f30c8a31ec5073"

private let defaultH3ImageSnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/8ced60068623def5b74b4d10558117cb61d6482d"

private let defaultQwen21SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3"

private let defaultFlux3SnapshotPath =
    "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9b5261d71645e2ec49d87d298d955238d"

private func printUsage() {
    print(
        """
        Usage:
          qis-bench krea2 --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --scheduler er_sde --out /path/x.png [--snapshot /path/to/snapshot]
          qis-bench ideogram4 --prompt-file caption.json --width 1024 --height 1024 --preset V4_DEFAULT_20 --seed 42 --out /path/x.png [--snapshot /path/to/snapshot]
          qis-bench h3image --prompt "..." --width 1024 --height 1024 --seed 42 --min-area 1024 --out /path/x.png [--bf16] [--snapshot /path/to/snapshot] [--text-encoder /path/to/text_encoder]
          qis-bench qwen21 --prompt "..." [--negative-prompt "..."] --width 2048 --height 2048 --steps 40 --guidance 1.0 --seed 42 --out /path/x.png [--bf16] [--snapshot /path/to/snapshot]
          qis-bench flux3 --prompt "..." --width 1024 --height 1024 --steps 16 --seed 42 --out /path/x.png [--bf16] [--snapshot /path/to/snapshot]
        """
    )
}

private func runKrea2(_ args: [String]) throws {
    var prompt: String?
    var width = 1024
    var height = 1024
    var steps = 8
    var seed: UInt64 = 42
    var scheduler: Krea2SchedulerKind = .erSDE
    var outPath: String?
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_KREA2_SNAPSHOT"] ?? defaultKrea2SnapshotPath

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
        case "--prompt":
            prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --width: \(val)\n", stderr)
                exit(2)
            }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --height: \(val)\n", stderr)
                exit(2)
            }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --steps: \(val)\n", stderr)
                exit(2)
            }
            steps = v
        case "--seed":
            guard let v = UInt64(val) else {
                fputs("Invalid --seed: \(val)\n", stderr)
                exit(2)
            }
            seed = v
        case "--scheduler":
            guard let s = Krea2SchedulerKind(rawValue: val) else {
                fputs("Invalid --scheduler: \(val) (expected er_sde or euler)\n", stderr)
                exit(2)
            }
            scheduler = s
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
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
    let paths = Krea2ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
    let pipeline = Krea2Pipeline(paths: paths)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        steps: steps,
        seeds: [seed],
        scheduler: scheduler
    ) { _, _, decoded, _ in
        try writeKrea2PNG(decoded, to: outURL)
    }

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench krea2 (\(width)x\(height), steps=\(steps), seed=\(seed), scheduler=\(scheduler.rawValue))")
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
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_IDEOGRAM4_SNAPSHOT"] ?? defaultIdeogram4SnapshotPath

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
        case "--prompt-file":
            promptFile = val
        case "--prompt":
            promptText = val
        case "--width":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --width: \(val)\n", stderr)
                exit(2)
            }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --height: \(val)\n", stderr)
                exit(2)
            }
            height = v
        case "--preset":
            preset = val
        case "--seed":
            guard let v = UInt64(val) else {
                fputs("Invalid --seed: \(val)\n", stderr)
                exit(2)
            }
            seed = v
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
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
    let paths = Ideogram4ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
    let pipeline = Ideogram4Pipeline(paths: paths)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        preset: preset,
        seeds: [seed]
    ) { _, _, decoded, _ in
        try writeKrea2PNG(decoded, to: outURL)
    }

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9

    print("qis-bench ideogram4 (\(width)x\(height), preset=\(preset), steps=\(metrics.stepSeconds.count), seed=\(seed))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s [%@]", meanStep, stepList))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func runH3Image(_ args: [String]) throws {
    var prompt: String?
    var width = 1024
    var height = 1024
    var seed: UInt64 = 42
    var minArea = H3ImageConstants.defaultMinGenerationArea
    var outPath: String?
    var useBF16 = false
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_H3IMAGE_SNAPSHOT"] ?? defaultH3ImageSnapshotPath
    // Dev default: the QuantumFilmMaker copy of H3's conditioner on this machine (same files as the repo's).
    var textEncoderPath: String? = ProcessInfo.processInfo.environment["QIS_H3IMAGE_TEXT_ENCODER"]
        ?? "$QUANTUM_DEV_DATA/Projects/QuantumFilmMaker/.models/h3/release/FL2VA/text_encoder"

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--bf16" {
            useBF16 = true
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
        case "--prompt":
            prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --width: \(val)\n", stderr)
                exit(2)
            }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --height: \(val)\n", stderr)
                exit(2)
            }
            height = v
        case "--seed":
            guard let v = UInt64(val) else {
                fputs("Invalid --seed: \(val)\n", stderr)
                exit(2)
            }
            seed = v
        case "--min-area":
            guard let v = Int(val), v >= 1024 else {
                fputs("Invalid --min-area: \(val)\n", stderr)
                exit(2)
            }
            minArea = v
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
        case "--text-encoder":
            textEncoderPath = val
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
    let teURL = textEncoderPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
    let paths = H3ImageModelPaths(
        snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true),
        textEncoderDirectory: teURL
    )
    let pipeline = H3ImagePipeline(paths: paths, quantize8Bit: !useBF16)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        minGenerationArea: minArea,
        seeds: [seed]
    ) { _, _, _, imageU8, _ in
        try writeH3ImageUInt8PNG(imageU8, to: outURL, outputWidth: width, outputHeight: height)
    }

    let stepList = metrics.stepSeconds.enumerated()
        .map { String(format: "s%d=%.3fs", $0.offset, $0.element) }
        .joined(separator: " ")
    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9
    let mode = useBF16 ? "bf16" : "q8"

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
    var useBF16 = false
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_QWEN21_SNAPSHOT"] ?? defaultQwen21SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--bf16" {
            useBF16 = true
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
        case "--prompt":
            prompt = val
        case "--negative-prompt":
            negativePrompt = val
        case "--width":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --width: \(val)\n", stderr)
                exit(2)
            }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --height: \(val)\n", stderr)
                exit(2)
            }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --steps: \(val)\n", stderr)
                exit(2)
            }
            steps = v
        case "--guidance":
            guard let v = Float(val), v.isFinite, v >= 0 else {
                fputs("Invalid --guidance: \(val)\n", stderr)
                exit(2)
            }
            guidance = v
        case "--seed":
            guard let v = UInt64(val) else {
                fputs("Invalid --seed: \(val)\n", stderr)
                exit(2)
            }
            seed = v
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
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
    let paths = Qwen21ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
    let pipeline = Qwen21Pipeline(paths: paths, quantize8Bit: !useBF16)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        negativePrompt: negativePrompt,
        width: width,
        height: height,
        steps: steps,
        guidance: guidance,
        seeds: [seed]
    ) { _, _, decoded, _ in
        try writeQwen21PNG(decoded, to: outURL)
    }

    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9
    let mode = useBF16 ? "bf16" : "q8"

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
    var useBF16 = false
    var snapshotPath = ProcessInfo.processInfo.environment["QIS_FLUX3_SNAPSHOT"] ?? defaultFlux3SnapshotPath

    var i = 1
    while i < args.count {
        let flag = args[i]
        if flag == "--bf16" {
            useBF16 = true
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
        case "--prompt":
            prompt = val
        case "--width":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --width: \(val)\n", stderr)
                exit(2)
            }
            width = v
        case "--height":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --height: \(val)\n", stderr)
                exit(2)
            }
            height = v
        case "--steps":
            guard let v = Int(val), v > 0 else {
                fputs("Invalid --steps: \(val)\n", stderr)
                exit(2)
            }
            steps = v
        case "--seed":
            guard let v = UInt64(val) else {
                fputs("Invalid --seed: \(val)\n", stderr)
                exit(2)
            }
            seed = v
        case "--out":
            outPath = val
        case "--snapshot":
            snapshotPath = val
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
    let paths = Flux3ModelPaths(snapshotRoot: URL(fileURLWithPath: snapshotPath, isDirectory: true))
    let pipeline = Flux3Pipeline(paths: paths, quantize8Bit: !useBF16)
    let outURL = URL(fileURLWithPath: outPath)
    let metrics = try pipeline.generate(
        prompt: prompt,
        width: width,
        height: height,
        steps: steps,
        seeds: [seed]
    ) { _, _, decoded, _ in
        try writeFlux3PNG(decoded, to: outURL)
    }

    let meanStep = metrics.stepSeconds.isEmpty
        ? 0.0
        : metrics.stepSeconds.reduce(0, +) / Double(metrics.stepSeconds.count)
    let peakGB = Double(metrics.peakMemoryBytes) / 1e9
    let mode = useBF16 ? "bf16" : "q8"

    print("qis-bench flux3 (\(width)x\(height), steps=\(steps), seed=\(seed), mode=\(mode))")
    print(String(format: "  load:       %.3f s", metrics.loadSeconds))
    print(String(format: "  encode:     %.3f s", metrics.encodeSeconds))
    print(String(format: "  steps:      mean %.3f s (total %.3f s across %d steps)", meanStep, metrics.stepSeconds.reduce(0, +), metrics.stepSeconds.count))
    print(String(format: "  decode:     %.3f s", metrics.decodeSeconds))
    print(String(format: "  total:      %.3f s", metrics.totalSeconds))
    print(String(format: "  peakMemory: %.2f GB (%lld bytes)", peakGB, Int64(metrics.peakMemoryBytes)))
    print("  out:        \(outURL.path)")
}

private func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let command = args.first else {
        printUsage()
        exit(0)
    }
    switch command {
    case "krea2":
        try runKrea2(args)
    case "ideogram4":
        try runIdeogram4(args)
    case "h3image":
        try runH3Image(args)
    case "qwen21":
        try runQwen21(args)
    case "flux3":
        try runFlux3(args)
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
