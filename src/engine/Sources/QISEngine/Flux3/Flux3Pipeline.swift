import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Timing and peak-memory telemetry from a FLUX 3 Image Klein generation run.
public struct Flux3GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

/// Writes a decoded RGB tensor `(1, 3, H, W)` in `[-1, 1]` to a PNG file matching mflux's
/// `ImageUtil.to_pil`: `clip((x / 2 + 0.5), 0, 1)` in stream dtype, then `(arr * 255).rounded()` -> uint8.
public func writeFlux3PNG(_ decoded: MLXArray, to url: URL) throws {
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
    let denorm = clip(chw / Float(2.0) + Float(0.5), min: Float(0.0), max: Float(1.0))
    let hwc = denorm.transposed(1, 2, 0).asType(.float32)
    let u8 = MLX.round(hwc * Float(255.0)).asType(.uint8)
    eval(u8)

    let rgbBytes = u8.asArray(UInt8.self)
    var rgbaBytes = [UInt8](repeating: 255, count: width * height * 4)
    for px in 0 ..< (width * height) {
        rgbaBytes[px * 4 + 0] = rgbBytes[px * 3 + 0]
        rgbaBytes[px * 4 + 1] = rgbBytes[px * 3 + 1]
        rgbaBytes[px * 4 + 2] = rgbBytes[px * 3 + 2]
    }

    let data = Data(rgbaBytes)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw Krea2ImageIOError.cgImageCreationFailed
    }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
    guard let cgImage = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: width * 4,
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

/// End-to-end FLUX 3 Image Klein (distilled) text-to-image pipeline.
///
/// Production loading quantizes the transformer to MLX affine 8-bit (group 64) at load
/// (`quantize8Bit: true`), matching mflux `Flux3Klein(quantize=8)`. Pass `quantize8Bit: false`
/// for unquantized bf16 parity testing.
public final class Flux3Pipeline {
    private enum Source {
        case original(Flux3ModelPaths, quantize8Bit: Bool)
        case converted(QISStoreModel)
    }

    private let source: Source
    public let quantize8Bit: Bool
    private var conditioner: Flux3Conditioner?
    private var transformer: Flux3Transformer?
    private var vae: Flux2VAE?

    public init(
        paths: Flux3ModelPaths,
        quantize8Bit: Bool = false,
        conditioner: Flux3Conditioner? = nil,
        transformer: Flux3Transformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .original(paths, quantize8Bit: quantize8Bit)
        self.quantize8Bit = quantize8Bit
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        conditioner: Flux3Conditioner? = nil,
        transformer: Flux3Transformer? = nil,
        vae: Flux2VAE? = nil
    ) {
        self.source = .converted(converted)
        self.quantize8Bit = true
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    /// Generates one image per seed, encoding the prompt once and keeping components resident.
    @discardableResult
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = Flux3Constants.defaultSteps,
        seeds: [UInt64],
        references: [URL] = [],
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (
            _ index: Int,
            _ seed: UInt64,
            _ decoded: MLXArray,
            _ imageSeconds: Double
        ) throws -> Void
    ) throws -> Flux3GenerationMetrics {
        let (h, w) = try Flux3LatentCreator.latentShape(height: height, width: width)
        precondition(steps >= 1, "steps must be >= 1, got \(steps)")
        precondition(!seeds.isEmpty, "seeds must be non-empty")
        if references.count > Flux3Constants.maxReferenceImages {
            throw Flux3ReferenceError.tooManyReferences(
                count: references.count,
                max: Flux3Constants.maxReferenceImages
            )
        }

        let checkCancel: () throws -> Void = {
            if shouldCancel?() == true {
                throw QISCancelled()
            }
        }

        let tTotalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0

        try checkCancel()
        let encoded: Flux3EncodedPrompt
        let encodeSeconds: Double
        do {
            defer {
                conditioner = nil
                Memory.clearCache()
            }
            let cond: Flux3Conditioner
            if let existing = conditioner {
                cond = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let t0 = CFAbsoluteTimeGetCurrent()
                switch source {
                case .original(let paths, _):
                    cond = try Flux3Conditioner(textEncoderDirectory: paths.textEncoderDirectory)
                case .converted(let model):
                    cond = try Flux3Conditioner(
                        tokenizer: try model.tokenizer(),
                        prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
                        bits: try model.bits(for: .textEncoder),
                        groupSize: try model.groupSize(for: .textEncoder)
                    )
                }
                let dt = CFAbsoluteTimeGetCurrent() - t0
                loadSeconds += dt
                onEvent?(.loaded(component: .textEncoder, seconds: dt))
            }

            try checkCancel()
            onEvent?(.stage(.encode))
            let tEncodeStart = CFAbsoluteTimeGetCurrent()
            let enc = cond.encodePrompt(prompt)
            eval(enc.textTokens, enc.textIds)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - tEncodeStart
            encoded = enc
        }

        try checkCancel()
        let tr: Flux3Transformer
        if let existing = transformer {
            tr = existing
        } else {
            onEvent?(.loading(component: .transformer))
            let t0 = CFAbsoluteTimeGetCurrent()
            switch source {
            case .original(let paths, let quantize8Bit):
                tr = try Flux3Transformer(
                    directory: paths.transformerDirectory,
                    quantize8Bit: quantize8Bit
                )
            case .converted(let model):
                tr = try Flux3Transformer(
                    prequantizedShards: try model.safetensorsURLs(for: .transformer),
                    bits: try model.bits(for: .transformer),
                    groupSize: try model.groupSize(for: .transformer)
                )
            }
            let dt = CFAbsoluteTimeGetCurrent() - t0
            loadSeconds += dt
            transformer = tr
            onEvent?(.loaded(component: .transformer, seconds: dt))
        }

        try checkCancel()
        let loadedVAE: Flux2VAE
        if let existing = vae {
            loadedVAE = existing
        } else {
            onEvent?(.loading(component: .vae))
            let t0 = CFAbsoluteTimeGetCurrent()
            let vaeURL: URL
            switch source {
            case .original(let paths, _):
                vaeURL = paths.vaeURL
            case .converted(let model):
                vaeURL = try model.safetensorsURLs(for: .vae)[0]
            }
            loadedVAE = try Flux2VAE(safetensors: vaeURL)
            let dt = CFAbsoluteTimeGetCurrent() - t0
            loadSeconds += dt
            vae = loadedVAE
            onEvent?(.loaded(component: .vae, seconds: dt))
        }

        let latentIds = Flux3LatentCreator.prepareIds(h: h, w: w)
        eval(latentIds)

        let condTokens: MLXArray?
        let condIds: MLXArray?
        if !references.isEmpty {
            try checkCancel()
            let prepared = try Flux3ReferenceImages.prepare(urls: references, cropToFit: false)
            let (ct, ci) = try Flux3ReferenceImages.encodeReferences(vae: loadedVAE, references: prepared.images)
            eval(ct, ci)
            condTokens = ct
            condIds = ci
        } else {
            condTokens = nil
            condIds = nil
        }

        var allStepSeconds: [Double] = []
        allStepSeconds.reserveCapacity(steps * seeds.count)
        var totalDecodeSeconds = 0.0

        for (imageIndex, seed) in seeds.enumerated() {
            try checkCancel()
            let tImageStart = CFAbsoluteTimeGetCurrent()

            let scheduler = Flux3FlowMapScheduler(numInferenceSteps: steps)
            var latents = try Flux3LatentCreator.createNoise(seed: seed, height: height, width: width)
            eval(latents, scheduler.timesteps)

            onEvent?(.stage(.denoise))
            for step in 0 ..< steps {
                try checkCancel()
                let tStepStart = CFAbsoluteTimeGetCurrent()
                let velocity = tr(
                    hiddenStates: latents,
                    imgIds: latentIds,
                    encoderHiddenStates: encoded.textTokens,
                    txtIds: encoded.textIds,
                    timestep: scheduler.timesteps[step ..< (step + 1)],
                    targetTimestep: scheduler.timesteps[(step + 1) ..< (step + 2)],
                    condHiddenStates: condTokens,
                    condIds: condIds
                )
                let prevLatents = latents
                latents = scheduler.step(latents: prevLatents, velocity: velocity, step: step)
                eval(latents)
                let stepDt = CFAbsoluteTimeGetCurrent() - tStepStart
                allStepSeconds.append(stepDt)
                onEvent?(.step(image: imageIndex, step: step + 1, steps: steps, seconds: stepDt))
                if let onPreview {
                    let x0 = prevLatents - scheduler.timesteps[step] * velocity
                    let unpackedX0 = Flux3LatentCreator.unpatchifyLatents(
                        try Flux3LatentCreator.unpackLatents(x0, height: height, width: width)
                    )
                    onPreview(imageIndex, step + 1, steps, unpackedX0)
                }
                progress?(imageIndex, step, latents)
            }

            try checkCancel()
            Memory.clearCache()
            onEvent?(.stage(.decode))
            let tDecodeStart = CFAbsoluteTimeGetCurrent()
            let decoded = try Flux3LatentCreator.decodeTokens(vae: loadedVAE, tokens: latents, h: h, w: w)
            eval(decoded)
            let decodeDt = CFAbsoluteTimeGetCurrent() - tDecodeStart
            totalDecodeSeconds += decodeDt

            let imageSeconds = CFAbsoluteTimeGetCurrent() - tImageStart
            try onImage(imageIndex, seed, decoded, imageSeconds)
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - tTotalStart
        return Flux3GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: allStepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }
}
