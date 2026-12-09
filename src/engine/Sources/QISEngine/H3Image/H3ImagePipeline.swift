import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Timing and peak-memory telemetry from a MiniMax-H3-Image generation run.
public struct H3ImageGenerationMetrics: Sendable {
    public let textLoadSeconds: Double
    public let encodeSeconds: Double
    public let ditLoadSeconds: Double
    public let stepSeconds: [Double]
    public let vaeLoadSeconds: Double
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
    public let canvasWidth: Int
    public let canvasHeight: Int
}

public enum H3ImageIOError: Error, CustomStringConvertible {
    case invalidShape([Int])
    case cgImageCreationFailed
    case pngDestinationFailed(URL)
    case pngFinalizeFailed(URL)

    public var description: String {
        switch self {
        case .invalidShape(let shape):
            return "expected image shape (1, 3, H, W) or (H, W, 3), got \(shape)"
        case .cgImageCreationFailed:
            return "failed to construct CGImage from RGB buffer"
        case .pngDestinationFailed(let url):
            return "failed to open PNG destination at \(url.path)"
        case .pngFinalizeFailed(let url):
            return "failed to finalize PNG write at \(url.path)"
        }
    }
}

/// Converts ImageNet-normalized VAE output `(1, 3, H, W)` float32 to uint8 RGB `(H, W, 3)`,
/// matching `MiniMaxH3ImageDecodeStep` in `diffusers/modular_pipelines/minimax_h3_image/decoders.py`:
/// `((image * pixel_std + pixel_mean).clamp(0, 1) * 255).clamp(0, 255).to(uint8)` (truncation).
public func h3ImageDecodedToUInt8(_ decoded: MLXArray) -> MLXArray {
    let mean = MLXArray([H3ImageConstants.pixelMean.0, H3ImageConstants.pixelMean.1, H3ImageConstants.pixelMean.2])
        .reshaped(1, 3, 1, 1)
    let std = MLXArray([H3ImageConstants.pixelStd.0, H3ImageConstants.pixelStd.1, H3ImageConstants.pixelStd.2])
        .reshaped(1, 3, 1, 1)
    let rgb = clip(decoded.asType(.float32) * std + mean, min: Float(0.0), max: Float(1.0))
    let hwc = rgb[0].transposed(1, 2, 0)  // [H, W, 3]
    return clip(hwc * Float(255.0), min: Float(0.0), max: Float(255.0)).asType(.uint8)
}

/// Writes an `(H, W, 3)` uint8 RGB `MLXArray` to a PNG file, optionally resizing to `(outputWidth, outputHeight)`
/// when the generation canvas was upscaled above the requested output dimensions.
public func writeH3ImageUInt8PNG(
    _ imageU8: MLXArray,
    to url: URL,
    outputWidth: Int? = nil,
    outputHeight: Int? = nil
) throws {
    guard imageU8.ndim == 3, imageU8.dim(2) == 3 else {
        throw H3ImageIOError.invalidShape(imageU8.shape)
    }
    let srcH = imageU8.dim(0)
    let srcW = imageU8.dim(1)
    let u8 = imageU8.asType(.uint8)
    eval(u8)

    let bytes = u8.asArray(UInt8.self)
    let data = Data(bytes)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw H3ImageIOError.cgImageCreationFailed
    }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
    guard var cgImage = CGImage(
        width: srcW,
        height: srcH,
        bitsPerComponent: 8,
        bitsPerPixel: 24,
        bytesPerRow: srcW * 3,
        space: colorSpace,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: true,
        intent: .defaultIntent
    ) else {
        throw H3ImageIOError.cgImageCreationFailed
    }

    let dstW = outputWidth ?? srcW
    let dstH = outputHeight ?? srcH
    if dstW != srcW || dstH != srcH {
        let rgbaInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        guard let ctx = CGContext(
            data: nil,
            width: dstW,
            height: dstH,
            bitsPerComponent: 8,
            bytesPerRow: dstW * 4,
            space: colorSpace,
            bitmapInfo: rgbaInfo.rawValue
        ) else {
            throw H3ImageIOError.cgImageCreationFailed
        }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: dstW, height: dstH))
        guard let resized = ctx.makeImage() else {
            throw H3ImageIOError.cgImageCreationFailed
        }
        cgImage = resized
    }

    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw H3ImageIOError.pngDestinationFailed(url)
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw H3ImageIOError.pngFinalizeFailed(url)
    }
}

/// End-to-end MiniMax-H3-Image text-to-image pipeline.
///
/// Memory lifecycle (96 GB unified memory constraint):
/// 1. Load Qwen3-VL 32B conditioner truncated to layers 0..50 (~48 GB bf16), encode the prompt,
///    evaluate `promptEmbeds`, release the conditioner, and call `Memory.clearCache()`.
/// 2. Load the 33B DiT shard by shard, quantizing block linears to MLX affine 8-bit group 64 as
///    they arrive (~35 GB resident), run the 6-step PDD denoising loop, then release or retain DiT.
/// 3. Load the 2D ViT VAE (~2.3 GB), denormalize latents, and decode tiled to ImageNet-normalized RGB.
public final class H3ImagePipeline {
    private enum Source {
        case original(H3ImageModelPaths, quantize8Bit: Bool)
        case converted(QISStoreModel)
    }

    private let source: Source
    private var vae: H3ImageVAE?

    public init(paths: H3ImageModelPaths, quantize8Bit: Bool = false, vae: H3ImageVAE? = nil) {
        self.source = .original(paths, quantize8Bit: quantize8Bit)
        self.vae = vae
    }

    public init(converted: QISStoreModel, vae: H3ImageVAE? = nil) {
        self.source = .converted(converted)
        self.vae = vae
    }

    /// Encodes `prompt` once (releasing the conditioner before loading the DiT), loads the DiT once,
    /// and runs denoise + VAE decode for each seed in `seeds`, invoking `onImage` as soon as each
    /// ImageNet-normalized decoded tensor `(1, 3, canvasH, canvasW)` float32 and uint8 RGB
    /// `(canvasH, canvasW, 3)` is ready.
    /// `progress` is invoked after each denoise step with `(imageIndex, stepIndex, currentPackedLatents)`.
    @discardableResult
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        minGenerationArea: Int = H3ImageConstants.defaultMinGenerationArea,
        seeds: [UInt64],
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ imageU8: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> H3ImageGenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        let (canvasH, canvasW) = H3ImageLayout.canvasSize(
            height: height,
            width: width,
            minGenerationArea: minGenerationArea
        )

        guard !seeds.isEmpty else {
            return H3ImageGenerationMetrics(
                textLoadSeconds: 0,
                encodeSeconds: 0,
                ditLoadSeconds: 0,
                stepSeconds: [],
                vaeLoadSeconds: 0,
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory,
                canvasWidth: canvasW,
                canvasHeight: canvasH
            )
        }

        // 1. Text conditioner (~48 GB bf16) -> encode once -> release + clearCache before DiT loads.
        if shouldCancel?() == true { throw QISCancelled() }
        var textLoadSeconds = 0.0
        var encodeSeconds = 0.0
        let promptEmbeds: MLXArray
        do {
            defer { Memory.clearCache() }
            promptEmbeds = try {
                onEvent?(.loading(component: .textEncoder))
                let t0 = CFAbsoluteTimeGetCurrent()
                let conditioner: H3ImageConditioner
                switch source {
                case .original(let paths, _):
                    conditioner = try H3ImageConditioner(
                        tokenizerDirectory: paths.tokenizerDirectory,
                        textEncoderDirectory: paths.textEncoderDirectory
                    )
                case .converted(let model):
                    conditioner = try H3ImageConditioner(
                        tokenizer: try model.tokenizer(),
                        prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
                        bits: try model.bits(for: .textEncoder),
                        groupSize: try model.groupSize(for: .textEncoder)
                    )
                }
                textLoadSeconds = CFAbsoluteTimeGetCurrent() - t0
                onEvent?(.loaded(component: .textEncoder, seconds: textLoadSeconds))

                if shouldCancel?() == true { throw QISCancelled() }
                onEvent?(.stage(.encode))
                let t1 = CFAbsoluteTimeGetCurrent()
                let embeds = conditioner.encodePrompt(prompt)
                eval(embeds)
                encodeSeconds = CFAbsoluteTimeGetCurrent() - t1
                return embeds
            }()
        }

        let numTextTokens = promptEmbeds.dim(1)
        let layout = H3ImageLayout.buildText2Image(
            numTextTokens: numTextTokens,
            height: height,
            width: width,
            minGenerationArea: minGenerationArea
        )
        let scheduler = H3ImageScheduler()

        var ditLoadSeconds = 0.0
        var vaeLoadSeconds = 0.0
        var totalDecodeSeconds = 0.0
        var stepSeconds: [Double] = []
        stepSeconds.reserveCapacity(scheduler.numSteps * seeds.count)

        // 2. Load DiT once (q8 shard-by-shard ~35 GB), loop seeds (denoise + VAE decode + onImage),
        //    then release DiT and clear cache.
        do {
            defer { Memory.clearCache() }
            try {
                if shouldCancel?() == true { throw QISCancelled() }
                onEvent?(.loading(component: .transformer))
                let t0 = CFAbsoluteTimeGetCurrent()
                let transformer: H3ImageTransformer
                switch source {
                case .original(let paths, let quantize8Bit):
                    transformer = try H3ImageTransformer(
                        directory: paths.transformerDirectory,
                        quantize8Bit: quantize8Bit
                    )
                case .converted(let model):
                    transformer = try H3ImageTransformer(
                        prequantizedShards: try model.safetensorsURLs(for: .transformer),
                        bits: try model.bits(for: .transformer),
                        groupSize: try model.groupSize(for: .transformer)
                    )
                }
                ditLoadSeconds = CFAbsoluteTimeGetCurrent() - t0
                onEvent?(.loaded(component: .transformer, seconds: ditLoadSeconds))

                for (imageIndex, seed) in seeds.enumerated() {
                    if shouldCancel?() == true { throw QISCancelled() }
                    let denoiseStart = CFAbsoluteTimeGetCurrent()
                    onEvent?(.stage(.denoise))
                    var latents = H3ImageLayout.createNoise(
                        seed: seed,
                        latentHeight: layout.latentHeight,
                        latentWidth: layout.latentWidth
                    )
                    eval(latents)

                    for stepIdx in 0 ..< scheduler.numSteps {
                        if shouldCancel?() == true { throw QISCancelled() }
                        let s0 = CFAbsoluteTimeGetCurrent()
                        let ts = MLXArray([scheduler.timesteps[stepIdx]])
                        let velocity = transformer(
                            hiddenStates: latents,
                            encoderHiddenStates: promptEmbeds,
                            timestep: ts,
                            timestepIndices: layout.timestepIndices,
                            tokenTags: layout.tokenTags,
                            positionIds: layout.positionIds,
                            imageIndices: layout.imageIndices,
                            textIndices: layout.textIndices,
                            pddStepIndex: stepIdx
                        )
                        let prevLatents = latents
                        latents = scheduler.step(modelOutput: velocity, stepIndex: stepIdx, sample: prevLatents)
                        eval(latents)
                        let stepDt = CFAbsoluteTimeGetCurrent() - s0
                        stepSeconds.append(stepDt)
                        onEvent?(.step(image: imageIndex, step: stepIdx + 1, steps: scheduler.numSteps, seconds: stepDt))
                        if let onPreview {
                            let x0 = prevLatents.asType(.float32) + MLXArray(scheduler.sigmas[stepIdx], dtype: .float32) * velocity.asType(.float32)
                            let unpackedX0 = H3ImageLayout.unpatchifyLatents(
                                x0,
                                latentHeight: layout.latentHeight,
                                latentWidth: layout.latentWidth
                            )
                            onPreview(imageIndex, stepIdx + 1, scheduler.numSteps, unpackedX0)
                        }
                        progress?(imageIndex, stepIdx, latents)
                    }
                    let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart

                    if shouldCancel?() == true { throw QISCancelled() }
                    let unpacked = H3ImageLayout.unpatchifyLatents(
                        latents,
                        latentHeight: layout.latentHeight,
                        latentWidth: layout.latentWidth
                    )

                    let activeVAE: H3ImageVAE
                    if let existing = vae {
                        activeVAE = existing
                    } else {
                        onEvent?(.loading(component: .vae))
                        let vaeLoadStart = CFAbsoluteTimeGetCurrent()
                        let vaeURL: URL
                        switch source {
                        case .original(let paths, _):
                            vaeURL = paths.vaeURL
                        case .converted(let model):
                            vaeURL = try model.safetensorsURLs(for: .vae)[0]
                        }
                        let loaded = try H3ImageVAE(safetensors: vaeURL)
                        let dt = CFAbsoluteTimeGetCurrent() - vaeLoadStart
                        vaeLoadSeconds += dt
                        vae = loaded
                        activeVAE = loaded
                        onEvent?(.loaded(component: .vae, seconds: dt))
                    }

                    if shouldCancel?() == true { throw QISCancelled() }
                    Memory.clearCache()
                    onEvent?(.stage(.decode))
                    let decodeStart = CFAbsoluteTimeGetCurrent()
                    let denormLatents = activeVAE.denormalizeLatents(unpacked)
                    let decoded = activeVAE.decode(denormLatents)
                    let imageU8 = h3ImageDecodedToUInt8(decoded)
                    eval(decoded, imageU8)
                    let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
                    totalDecodeSeconds += decodeSeconds

                    try onImage(imageIndex, seed, decoded, imageU8, denoiseSeconds + decodeSeconds)
                }
            }()
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return H3ImageGenerationMetrics(
            textLoadSeconds: textLoadSeconds,
            encodeSeconds: encodeSeconds,
            ditLoadSeconds: ditLoadSeconds,
            stepSeconds: stepSeconds,
            vaeLoadSeconds: vaeLoadSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory,
            canvasWidth: layout.canvasWidth,
            canvasHeight: layout.canvasHeight
        )
    }
}
