import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Filesystem locations for a local Krea 2 Turbo HuggingFace snapshot.
public struct Krea2ModelPaths: Sendable {
    public let transformerURL: URL
    public let textEncoderURL: URL
    public let tokenizerDirectory: URL
    public let vaeURL: URL

    public init(snapshotRoot: URL) {
        self.transformerURL = snapshotRoot.appendingPathComponent("turbo.safetensors")
        self.textEncoderURL = snapshotRoot.appendingPathComponent("text_encoder/model.safetensors")
        self.tokenizerDirectory = snapshotRoot.appendingPathComponent("tokenizer", isDirectory: true)
        self.vaeURL = snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}

/// Timing and peak-memory telemetry from a Krea 2 generation run.
public struct Krea2GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

public enum Krea2ImageIOError: Error, CustomStringConvertible {
    case invalidShape([Int])
    case cgImageCreationFailed
    case pngDestinationFailed(URL)
    case pngFinalizeFailed(URL)

    public var description: String {
        switch self {
        case .invalidShape(let shape):
            return "expected decoded image shape (1, 3, 1, H, W) or (1, 3, H, W), got \(shape)"
        case .cgImageCreationFailed:
            return "failed to construct CGImage from decoded RGB buffer"
        case .pngDestinationFailed(let url):
            return "failed to open PNG destination at \(url.path)"
        case .pngFinalizeFailed(let url):
            return "failed to finalize PNG write at \(url.path)"
        }
    }
}

/// Writes a decoded Krea 2 image tensor `(1, 3, 1, H, W)` (or `(1, 3, H, W)`) in `[-1, 1]` to a PNG file
/// via CoreGraphics + ImageIO, matching `krea2_capture.py`'s `to_png`.
public func writeKrea2PNG(_ decoded: MLXArray, to url: URL) throws {
    let chw: MLXArray
    if decoded.ndim == 5, decoded.dim(0) == 1, decoded.dim(1) == 3, decoded.dim(2) == 1 {
        chw = decoded[0, 0..., 0, 0..., 0...]
    } else if decoded.ndim == 4, decoded.dim(0) == 1, decoded.dim(1) == 3 {
        chw = decoded[0]
    } else {
        throw Krea2ImageIOError.invalidShape(decoded.shape)
    }

    let height = chw.dim(1)
    let width = chw.dim(2)
    let hwc = chw.asType(.float32).transposed(1, 2, 0)
    let scaled = clip((hwc + Float(1.0)) / Float(2.0), min: Float(0.0), max: Float(1.0)) * Float(255.0)
    let u8 = round(scaled).asType(.uint8)
    eval(u8)

    let bytes = u8.asArray(UInt8.self)
    let data = Data(bytes)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw Krea2ImageIOError.cgImageCreationFailed
    }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
    guard let cgImage = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 24,
        bytesPerRow: width * 3,
        space: colorSpace,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw Krea2ImageIOError.cgImageCreationFailed
    }

    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw Krea2ImageIOError.pngDestinationFailed(url)
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw Krea2ImageIOError.pngFinalizeFailed(url)
    }
}

/// End-to-end Krea 2 text-to-image pipeline.
///
/// Memory lifecycle: loads `Krea2TextConditioner` (bf16), `Krea2Transformer` (bf16), and
/// `QwenImageVAE` (float32) lazily on first use and keeps them resident across requests.
public final class Krea2Pipeline {
    private enum Source {
        case original(Krea2ModelPaths)
        case converted(QISStoreModel)
    }

    private let source: Source
    private var conditioner: Krea2TextConditioner?
    private var transformer: Krea2Transformer?
    private var vae: QwenImageVAE?
    /// Loaded LoRA adapters by modelId. They live and die with the base (this pipeline); a job with another LoRA set swaps only these.
    private var loraCache: [String: Krea2LoRAAdapter] = [:]

    public init(
        paths: Krea2ModelPaths,
        conditioner: Krea2TextConditioner? = nil,
        transformer: Krea2Transformer? = nil,
        vae: QwenImageVAE? = nil
    ) {
        self.source = .original(paths)
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        conditioner: Krea2TextConditioner? = nil,
        transformer: Krea2Transformer? = nil,
        vae: QwenImageVAE? = nil
    ) {
        self.source = .converted(converted)
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    /// Encodes `prompt` once and runs denoise + decode for each seed in `seeds`, invoking `onImage`
    /// as soon as each decoded image `(1, 3, 1, H, W)` in `[-1, 1]` is ready.
    /// `progress` is invoked after each denoise step with `(imageIndex, scheduleStepIndex, currentLatents)`.
    @discardableResult
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = 8,
        seeds: [UInt64],
        scheduler: Krea2SchedulerKind = .erSDE,
        initImage: QISInitImage? = nil,
        loras: [Krea2LoRASpec] = [],
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> Krea2GenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        guard !seeds.isEmpty else {
            return Krea2GenerationMetrics(
                loadSeconds: 0,
                encodeSeconds: 0,
                stepSeconds: [],
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory
            )
        }

        // 0. LoRAs: read and check the files before any base weight is loaded (a bad LoRA fails the job early, as `weights`).
        let activeLoRAs = try resolveLoRAs(loras)

        // 1. Load bf16 text conditioner, encode prompt once, then release and clear cache before denoising.
        if shouldCancel?() == true { throw QISCancelled() }
        let embeds: MLXArray
        let encodeSeconds: Double
        do {
            defer {
                conditioner = nil
                Memory.clearCache()
            }
            let activeConditioner: Krea2TextConditioner
            if let existing = conditioner {
                activeConditioner = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let teLoadStart = CFAbsoluteTimeGetCurrent()
                let loaded: Krea2TextConditioner
                switch source {
                case .original(let paths):
                    loaded = try Krea2TextConditioner(
                        tokenizerDirectory: paths.tokenizerDirectory,
                        textEncoderSafetensors: paths.textEncoderURL
                    )
                case .converted(let model):
                    loaded = try Krea2TextConditioner(
                        tokenizer: try model.tokenizer(),
                        prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
                        bits: try model.bits(for: .textEncoder),
                        groupSize: try model.groupSize(for: .textEncoder)
                    )
                }
                let dt = CFAbsoluteTimeGetCurrent() - teLoadStart
                loadSeconds += dt
                activeConditioner = loaded
                onEvent?(.loaded(component: .textEncoder, seconds: dt))
            }

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.encode))
            let encStart = CFAbsoluteTimeGetCurrent()
            let encoded = activeConditioner.encodePrompt(prompt)
            eval(encoded)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
            embeds = encoded
        }

        // 2. Ensure transformer is loaded.
        if shouldCancel?() == true { throw QISCancelled() }
        let activeTransformer: Krea2Transformer
        if let existing = transformer {
            activeTransformer = existing
        } else {
            onEvent?(.loading(component: .transformer))
            let trLoadStart = CFAbsoluteTimeGetCurrent()
            let loaded: Krea2Transformer
            switch source {
            case .original(let paths):
                loaded = try Krea2Transformer(safetensors: paths.transformerURL)
            case .converted(let model):
                loaded = try Krea2Transformer(
                    prequantizedShards: try model.safetensorsURLs(for: .transformer),
                    bits: try model.bits(for: .transformer),
                    groupSize: try model.groupSize(for: .transformer)
                )
            }
            let dt = CFAbsoluteTimeGetCurrent() - trLoadStart
            loadSeconds += dt
            transformer = loaded
            activeTransformer = loaded
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        try activeTransformer.setLoRAs(activeLoRAs)

        func ensureVAE() throws -> QwenImageVAE {
            if let existing = vae {
                return existing
            }
            onEvent?(.loading(component: .vae))
            let vaeLoadStart = CFAbsoluteTimeGetCurrent()
            let vaeURL: URL
            switch source {
            case .original(let paths):
                vaeURL = paths.vaeURL
            case .converted(let model):
                vaeURL = try model.safetensorsURLs(for: .vae)[0]
            }
            let loaded = try QwenImageVAE(safetensors: vaeURL)
            let dt = CFAbsoluteTimeGetCurrent() - vaeLoadStart
            loadSeconds += dt
            vae = loaded
            onEvent?(.loaded(component: .vae, seconds: dt))
            return loaded
        }

        let startStep = initImage.map { QISImg2Img.startStepIndex(steps: steps, strength: $0.strength) } ?? 0
        let actualSteps = max(0, steps - startStep)

        // Encode init image once across all seeds when img2img is active (strength > 0).
        let cleanLatents: MLXArray?
        if let initImage, startStep > 0 {
            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE()
            let encoded = try QISImg2Img.encodeCleanLatents(
                vae: activeVAE,
                imageURL: initImage.imageURL,
                width: width,
                height: height
            )
            eval(encoded)
            Memory.clearCache()
            cleanLatents = encoded
        } else {
            cleanLatents = nil
        }

        let sigmas = Krea2FlowScheduler.sigmas(steps: steps, width: width, height: height)
        eval(sigmas)
        stepSeconds.reserveCapacity(actualSteps * seeds.count)

        // 3. Denoise + decode per seed, invoking `onImage` as soon as each image is decoded.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let denoiseStart = CFAbsoluteTimeGetCurrent()
            onEvent?(.stage(.denoise))
            var latents = Krea2FlowScheduler.createNoise(seed: seed, height: height, width: width)
            if let cleanLatents {
                latents = QISImg2Img.addNoiseByInterpolation(
                    clean: cleanLatents,
                    noise: latents,
                    sigma: sigmas[startStep]
                )
            }
            eval(latents)

            let stepper = Krea2FlowScheduler.makeStepper(scheduler, sigmas: sigmas, seed: seed)

            for i in startStep ..< steps {
                if shouldCancel?() == true { throw QISCancelled() }
                let stepStart = CFAbsoluteTimeGetCurrent()
                let ts = sigmas[i].reshaped(1)
                let v = activeTransformer(hiddenStates: latents, timestep: ts, context: embeds)
                let denoised = latents - sigmas[i] * v
                latents = stepper.step(index: i, x: latents, v: v, denoised: denoised)
                eval(latents)
                let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                stepSeconds.append(stepDt)
                let stepNumber = i - startStep + 1
                onEvent?(.step(image: imageIndex, step: stepNumber, steps: actualSteps, seconds: stepDt))
                onPreview?(imageIndex, stepNumber, actualSteps, denoised)
                progress?(imageIndex, i, latents)
            }
            let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart

            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE()

            if shouldCancel?() == true { throw QISCancelled() }
            Memory.clearCache()
            onEvent?(.stage(.decode))
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let decoded = activeVAE.decode(latents)
            eval(decoded)
            let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
            totalDecodeSeconds += decodeSeconds

            try onImage(imageIndex, seed, decoded, denoiseSeconds + decodeSeconds)
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return Krea2GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }

    /// Modelids of the resident adapters (sorted).
    var loadedLoRAIds: [String] { loraCache.keys.sorted() }

    /// Loads the adapters `specs` name (reusing the ones already resident for the same files), drops the others, and returns them
    /// with their weights, in job order.
    func resolveLoRAs(_ specs: [Krea2LoRASpec]) throws -> [(adapter: Krea2LoRAAdapter, weight: Float)] {
        var seen = Set<String>()
        for spec in specs where !seen.insert(spec.modelId).inserted {
            throw QISWeightsError("lora \(spec.modelId) is listed twice")
        }
        var next: [String: Krea2LoRAAdapter] = [:]
        var out: [(adapter: Krea2LoRAAdapter, weight: Float)] = []
        for spec in specs {
            let adapter: Krea2LoRAAdapter
            if let cached = loraCache[spec.modelId], cached.signature == spec.files.signature {
                adapter = cached
            } else {
                adapter = try Krea2LoRAAdapter.load(modelId: spec.modelId, files: spec.files)
            }
            next[spec.modelId] = adapter
            out.append((adapter, spec.weight))
        }
        loraCache = next
        return out
    }
}
