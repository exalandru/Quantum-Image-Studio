import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Timing and peak-memory telemetry from a Qwen-Image 2.1 generation run.
public struct Qwen21GenerationMetrics: Sendable {
    public let loadSeconds: Double
    public let encodeSeconds: Double
    public let stepSeconds: [Double]
    public let decodeSeconds: Double
    public let totalSeconds: Double
    public let peakMemoryBytes: Int
}

public enum Qwen21ImageIOError: Error, CustomStringConvertible {
    case invalidShape([Int])
    case cgImageCreationFailed
    case pngDestinationFailed(URL)
    case pngFinalizeFailed(URL)

    public var description: String {
        switch self {
        case .invalidShape(let shape):
            return "expected decoded RGBA image shape (1, 4, 1, H, W) or (1, 4, H, W), got \(shape)"
        case .cgImageCreationFailed:
            return "failed to construct CGImage from decoded RGBA buffer"
        case .pngDestinationFailed(let url):
            return "failed to open PNG destination at \(url.path)"
        case .pngFinalizeFailed(let url):
            return "failed to finalize PNG write at \(url.path)"
        }
    }
}

/// Writes a decoded Qwen-Image 2.1 RGBA tensor `(1, 4, 1, H, W)` or `(1, 4, H, W)` in `[-1, 1]`
/// to a PNG file via CoreGraphics + ImageIO, matching `Qwen21.generate_image`:
/// `mx.clip((decoded[0] + 1.0) * 127.5, 0, 255).astype(mx.uint8)`.
public func writeQwen21PNG(_ decoded: MLXArray, to url: URL) throws {
    let chw: MLXArray
    if decoded.ndim == 5, decoded.dim(0) == 1, decoded.dim(1) == 4, decoded.dim(2) == 1 {
        chw = decoded[0, 0..., 0, 0..., 0...]
    } else if decoded.ndim == 4, decoded.dim(0) == 1, decoded.dim(1) == 4 {
        chw = decoded[0]
    } else {
        throw Qwen21ImageIOError.invalidShape(decoded.shape)
    }

    let height = chw.dim(1)
    let width = chw.dim(2)
    let hwc = chw.asType(.float32).transposed(1, 2, 0)
    let scaled = clip((hwc + Float(1.0)) * Float(127.5), min: Float(0.0), max: Float(255.0))
    let u8 = scaled.asType(.uint8)
    eval(u8)

    let bytes = u8.asArray(UInt8.self)
    let data = Data(bytes)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw Qwen21ImageIOError.cgImageCreationFailed
    }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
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
        throw Qwen21ImageIOError.cgImageCreationFailed
    }

    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw Qwen21ImageIOError.pngDestinationFailed(url)
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw Qwen21ImageIOError.pngFinalizeFailed(url)
    }
}

/// End-to-end Qwen-Image 2.1 text-to-image pipeline.
///
/// Production loading quantizes the transformer to MLX affine 8-bit (group 64) at load
/// (`quantize8Bit: true`), matching QDS's `Qwen21(quantize=8)`. Pass `quantize8Bit: false`
/// for unquantized bf16 parity testing.
public final class Qwen21Pipeline {
    private enum Source {
        case original(Qwen21ModelPaths, quantize8Bit: Bool)
        case converted(QISStoreModel)
    }

    private let source: Source
    public let quantize8Bit: Bool
    private var conditioner: Qwen21Conditioner?
    private var transformer: Qwen21Transformer?
    private var vae: QwenImage21VAE?

    public init(
        paths: Qwen21ModelPaths,
        quantize8Bit: Bool = false,
        conditioner: Qwen21Conditioner? = nil,
        transformer: Qwen21Transformer? = nil,
        vae: QwenImage21VAE? = nil
    ) {
        self.source = .original(paths, quantize8Bit: quantize8Bit)
        self.quantize8Bit = quantize8Bit
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    public init(
        converted: QISStoreModel,
        conditioner: Qwen21Conditioner? = nil,
        transformer: Qwen21Transformer? = nil,
        vae: QwenImage21VAE? = nil
    ) {
        self.source = .converted(converted)
        self.quantize8Bit = true
        self.conditioner = conditioner
        self.transformer = transformer
        self.vae = vae
    }

    /// Encodes `prompt` (and `negativePrompt` when true CFG is active) once and runs denoise + decode
    /// for each seed in `seeds`, invoking `onImage` as soon as each decoded RGBA image `(1, 4, H, W)`
    /// in `[-1, 1]` is ready.
    /// `progress` is invoked after each denoise step with `(imageIndex, stepIndex, currentLatents)`.
    @discardableResult
    public func generate(
        prompt: String,
        negativePrompt: String? = nil,
        width: Int = Qwen21Constants.defaultWidth,
        height: Int = Qwen21Constants.defaultHeight,
        steps: Int = Qwen21Constants.defaultSteps,
        guidance: Float = Qwen21Constants.defaultGuidance,
        seeds: [UInt64],
        references: [URL] = [],
        outputResolution: Int = Qwen21Constants.defaultOutputResolution,
        useKVCache: Bool = true,
        progress: ((Int, Int, MLXArray) -> Void)? = nil,
        onPreview: ((_ imageIndex: Int, _ step: Int, _ steps: Int, _ unpackedX0: MLXArray) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onEvent: ((QISPipelineEvent) -> Void)? = nil,
        onImage: (_ imageIndex: Int, _ seed: UInt64, _ decoded: MLXArray, _ seconds: Double) throws -> Void
    ) throws -> Qwen21GenerationMetrics {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0
        var stepSeconds: [Double] = []
        var totalDecodeSeconds = 0.0

        try Qwen21LatentCreator.validateDimensions(width: width, height: height)
        if references.count > Qwen21Constants.maxReferenceImages {
            throw Qwen21ReferenceError.tooManyReferences(
                count: references.count,
                max: Qwen21Constants.maxReferenceImages
            )
        }

        guard !seeds.isEmpty else {
            return Qwen21GenerationMetrics(
                loadSeconds: 0,
                encodeSeconds: 0,
                stepSeconds: [],
                decodeSeconds: 0,
                totalSeconds: 0,
                peakMemoryBytes: Memory.peakMemory
            )
        }

        let preparedRefs: Qwen21PreparedReferences? = references.isEmpty
            ? nil
            : try Qwen21ReferenceImages.prepare(urls: references, outputResolution: outputResolution)

        // 1. Load conditioner, encode prompt (and negative prompt if true CFG) once, then release
        //    and clear cache before loading/running the transformer.
        if shouldCancel?() == true { throw QISCancelled() }
        let doTrueCFG = guidance > 1.0 && !(negativePrompt?.isEmpty ?? true)
        let latentH = height / Qwen21Constants.vaeScaleFactor
        let latentW = width / Qwen21Constants.vaeScaleFactor
        let imageSeqLen = latentH * latentW
        let targetSlots = Array(repeating: true, count: imageSeqLen / 4)

        let posEncoded: Qwen21EncodedPrompt
        let posPadMask: [Bool]
        var negEncoded: Qwen21EncodedPrompt?
        var negPadMask: [Bool]?
        let encodeSeconds: Double
        do {
            defer {
                conditioner = nil
                Memory.clearCache()
            }
            let activeConditioner: Qwen21Conditioner
            if let existing = conditioner {
                activeConditioner = existing
            } else {
                onEvent?(.loading(component: .textEncoder))
                let teLoadStart = CFAbsoluteTimeGetCurrent()
                let loaded: Qwen21Conditioner
                switch source {
                case .original(let paths, _):
                    loaded = try Qwen21Conditioner(
                        processorDirectory: paths.processorDirectory,
                        textEncoderDirectory: paths.textEncoderDirectory
                    )
                case .converted(let model):
                    loaded = try Qwen21Conditioner(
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
            let visionImgs = preparedRefs?.visionRGBImages ?? []
            let pos = activeConditioner.encodePrompt(prompt, images: visionImgs)
            posPadMask = pos.imagePadMask + targetSlots
            eval(pos.promptEmbeds)
            posEncoded = pos

            if doTrueCFG, let negativePrompt {
                let neg = activeConditioner.encodePrompt(negativePrompt, images: visionImgs)
                eval(neg.promptEmbeds)
                negEncoded = neg
                negPadMask = neg.imagePadMask + targetSlots
            }
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
        }

        // 1b. If references are provided, ensure VAE is loaded and encode reference images once.
        let inputImagesLatents: MLXArray?
        if let preparedRefs, !preparedRefs.vaeRGBAImages.isEmpty {
            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE(loadSeconds: &loadSeconds, onEvent: onEvent)
            var vaeLatentList: [MLXArray] = []
            vaeLatentList.reserveCapacity(preparedRefs.vaeRGBAImages.count)
            for ref in preparedRefs.vaeRGBAImages {
                let arr = Qwen21ReferenceImages.vaeInputArray(width: ref.width, height: ref.height, rgba: ref.rgba)
                var clean = activeVAE.encode(arr)
                if clean.ndim == 5 {
                    clean = clean.squeezed(axis: 2)
                }
                vaeLatentList.append(Qwen21LatentCreator.packLatents(clean))
            }
            let combined = vaeLatentList.count == 1 ? vaeLatentList[0] : concatenated(vaeLatentList, axis: 1)
            eval(combined)
            inputImagesLatents = combined
            Memory.clearCache()
        } else {
            inputImagesLatents = nil
        }

        // 2. Ensure transformer is loaded.
        if shouldCancel?() == true { throw QISCancelled() }
        let activeTransformer: Qwen21Transformer
        if let existing = transformer {
            activeTransformer = existing
        } else {
            onEvent?(.loading(component: .transformer))
            let trLoadStart = CFAbsoluteTimeGetCurrent()
            let loaded: Qwen21Transformer
            switch source {
            case .original(let paths, let quantize8Bit):
                loaded = try Qwen21Transformer(
                    directory: paths.transformerDirectory,
                    quantize8Bit: quantize8Bit
                )
            case .converted(let model):
                loaded = try Qwen21Transformer(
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

        let scheduler = Qwen21FlowMatchScheduler(
            numInferenceSteps: steps,
            imageSeqLen: imageSeqLen
        )
        let refShapes: [(t: Int, h: Int, w: Int)] = (preparedRefs?.sizes ?? []).map {
            (t: 1, h: $0.height / Qwen21Constants.vaeScaleFactor, w: $0.width / Qwen21Constants.vaeScaleFactor)
        }
        let imgShapes: [(t: Int, h: Int, w: Int)] = refShapes + [(t: 1, h: latentH, w: latentW)]
        let cacheEnabled = useKVCache && activeTransformer.config.causalCondition
        stepSeconds.reserveCapacity(steps * seeds.count)

        // 3. Denoise + decode per seed.
        for (imageIndex, seed) in seeds.enumerated() {
            if shouldCancel?() == true { throw QISCancelled() }
            let denoiseStart = CFAbsoluteTimeGetCurrent()
            onEvent?(.stage(.denoise))

            var latents = Qwen21LatentCreator.createNoise(seed: seed, height: height, width: width)
            eval(latents)

            do {
                let condCache = cacheEnabled ? activeTransformer.makeKVCache() : nil
                let negCache = (cacheEnabled && doTrueCFG) ? activeTransformer.makeKVCache() : nil

                for i in 0 ..< steps {
                    if shouldCancel?() == true { throw QISCancelled() }
                    let stepStart = CFAbsoluteTimeGetCurrent()
                    let kvMode: Qwen21KVCacheMode? = cacheEnabled ? (i == 0 ? .extract : .cached) : nil
                    let ts = MLXArray([Float(scheduler.timesteps[i] / 1000.0)]).asType(latents.dtype)
                    let latentInput: MLXArray
                    if let refLatents = inputImagesLatents {
                        latentInput = concatenated([refLatents, latents], axis: 1)
                    } else {
                        latentInput = latents
                    }

                    let rawPred = activeTransformer(
                        hiddenStates: latentInput,
                        encoderHiddenStates: posEncoded.promptEmbeds,
                        timestep: ts,
                        imgShapes: imgShapes,
                        imgMask: posPadMask,
                        kvCache: condCache,
                        kvCacheMode: kvMode
                    )
                    let predStart = rawPred.dim(1) - imageSeqLen
                    var noisePred = rawPred[0..., predStart..., 0...]

                    if doTrueCFG, let negEncoded, let negPadMask {
                        let rawNeg = activeTransformer(
                            hiddenStates: latentInput,
                            encoderHiddenStates: negEncoded.promptEmbeds,
                            timestep: ts,
                            imgShapes: imgShapes,
                            imgMask: negPadMask,
                            kvCache: negCache,
                            kvCacheMode: kvMode
                        )
                        let negStart = rawNeg.dim(1) - imageSeqLen
                        let negNoisePred = rawNeg[0..., negStart..., 0...]
                        noisePred = negNoisePred + guidance * (noisePred - negNoisePred)
                    }

                    let prevLatents = latents
                    latents = scheduler.step(noise: noisePred, timestepIndex: i, latents: prevLatents)
                    eval(latents)

                    let stepDt = CFAbsoluteTimeGetCurrent() - stepStart
                    stepSeconds.append(stepDt)
                    onEvent?(.step(image: imageIndex, step: i + 1, steps: steps, seconds: stepDt))
                    if let onPreview {
                        let x0 = prevLatents - Float(scheduler.sigmas[i]) * noisePred
                        let unpackedX0 = Qwen21LatentCreator.unpackLatents(x0, height: height, width: width)
                        onPreview(imageIndex, i + 1, steps, unpackedX0)
                    }
                    progress?(imageIndex, i, latents)
                }
            }
            let denoiseSeconds = CFAbsoluteTimeGetCurrent() - denoiseStart
            Memory.clearCache()

            if shouldCancel?() == true { throw QISCancelled() }
            let activeVAE = try ensureVAE(loadSeconds: &loadSeconds, onEvent: onEvent)

            if shouldCancel?() == true { throw QISCancelled() }
            onEvent?(.stage(.decode))
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let unpacked = Qwen21LatentCreator.unpackLatents(latents, height: height, width: width)
            var decoded = activeVAE.decode(unpacked)
            if decoded.ndim == 5 {
                decoded = decoded.squeezed(axis: 2)
            }
            eval(decoded)
            let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart
            totalDecodeSeconds += decodeSeconds

            try onImage(imageIndex, seed, decoded, denoiseSeconds + decodeSeconds)
        }

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return Qwen21GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: totalDecodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
    }

    private func ensureVAE(
        loadSeconds: inout Double,
        onEvent: ((QISPipelineEvent) -> Void)?
    ) throws -> QwenImage21VAE {
        if let existing = vae {
            return existing
        }
        onEvent?(.loading(component: .vae))
        let vaeLoadStart = CFAbsoluteTimeGetCurrent()
        let vaeURL: URL
        switch source {
        case .original(let paths, _):
            vaeURL = paths.vaeURL
        case .converted(let model):
            vaeURL = try model.safetensorsURLs(for: .vae)[0]
        }
        let loaded = try QwenImage21VAE(safetensors: vaeURL)
        let dt = CFAbsoluteTimeGetCurrent() - vaeLoadStart
        loadSeconds += dt
        vae = loaded
        onEvent?(.loaded(component: .vae, seconds: dt))
        return loaded
    }
}
