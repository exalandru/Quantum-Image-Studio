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
/// Memory lifecycle: encodes the prompt with `Krea2TextConditioner` (bf16), evaluates the prompt
/// embeddings, and releases the text encoder + clears the Metal cache before loading/running
/// the 26 GB bf16 `Krea2Transformer` (mflux keeps both resident at ~42 GB peak).
public final class Krea2Pipeline {
    private let paths: Krea2ModelPaths
    private var transformer: Krea2Transformer?
    private var vae: QwenImageVAE?

    public init(paths: Krea2ModelPaths, transformer: Krea2Transformer? = nil, vae: QwenImageVAE? = nil) {
        self.paths = paths
        self.transformer = transformer
        self.vae = vae
    }

    /// Generates a decoded image `(1, 3, 1, H, W)` in `[-1, 1]`.
    /// `progress` is invoked after each denoise step with `(stepIndex, currentLatents)`.
    public func generate(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = 8,
        seed: UInt64 = 42,
        scheduler: Krea2SchedulerKind = .erSDE,
        progress: ((Int, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        try generateWithMetrics(
            prompt: prompt,
            width: width,
            height: height,
            steps: steps,
            seed: seed,
            scheduler: scheduler,
            progress: progress
        ).decoded
    }

    /// Same as `generate(...)`, also returning timing and `MLX.GPU.peakMemory` metrics.
    public func generateWithMetrics(
        prompt: String,
        width: Int = 1024,
        height: Int = 1024,
        steps: Int = 8,
        seed: UInt64 = 42,
        scheduler: Krea2SchedulerKind = .erSDE,
        progress: ((Int, MLXArray) -> Void)? = nil
    ) throws -> (decoded: MLXArray, metrics: Krea2GenerationMetrics) {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var loadSeconds = 0.0

        // 1. Encode prompt with bf16 text encoder, then release it before the transformer runs.
        let embeds: MLXArray
        let encodeSeconds: Double
        do {
            let teLoadStart = CFAbsoluteTimeGetCurrent()
            let conditioner = try Krea2TextConditioner(
                tokenizerDirectory: paths.tokenizerDirectory,
                textEncoderSafetensors: paths.textEncoderURL
            )
            loadSeconds += CFAbsoluteTimeGetCurrent() - teLoadStart

            let encStart = CFAbsoluteTimeGetCurrent()
            embeds = conditioner.encodePrompt(prompt)
            eval(embeds)
            encodeSeconds = CFAbsoluteTimeGetCurrent() - encStart
        }
        // `conditioner` is now deallocated; flush Metal cache before loading/running transformer.
        Memory.clearCache()

        // 2. Ensure transformer (bf16) is loaded.
        let activeTransformer: Krea2Transformer
        if let existing = transformer {
            activeTransformer = existing
        } else {
            let trLoadStart = CFAbsoluteTimeGetCurrent()
            let loaded = try Krea2Transformer(safetensors: paths.transformerURL)
            loadSeconds += CFAbsoluteTimeGetCurrent() - trLoadStart
            transformer = loaded
            activeTransformer = loaded
        }

        // 3. Denoise loop (uncompiled, matching krea2_capture.py goldens).
        let sigmas = Krea2FlowScheduler.sigmas(steps: steps, width: width, height: height)
        var latents = Krea2FlowScheduler.createNoise(seed: seed, height: height, width: width)
        eval(sigmas, latents)

        let stepper = Krea2FlowScheduler.makeStepper(scheduler, sigmas: sigmas, seed: seed)
        var stepSeconds: [Double] = []
        stepSeconds.reserveCapacity(steps)

        for i in 0 ..< steps {
            let stepStart = CFAbsoluteTimeGetCurrent()
            let ts = sigmas[i].reshaped(1)
            let v = activeTransformer(hiddenStates: latents, timestep: ts, context: embeds)
            let denoised = latents - sigmas[i] * v
            latents = stepper.step(index: i, x: latents, v: v, denoised: denoised)
            eval(latents)
            stepSeconds.append(CFAbsoluteTimeGetCurrent() - stepStart)
            progress?(i, latents)
        }

        // 4. Decode latents with VAE (float32).
        let activeVAE: QwenImageVAE
        if let existing = vae {
            activeVAE = existing
        } else {
            let vaeLoadStart = CFAbsoluteTimeGetCurrent()
            let loaded = try QwenImageVAE(safetensors: paths.vaeURL)
            loadSeconds += CFAbsoluteTimeGetCurrent() - vaeLoadStart
            vae = loaded
            activeVAE = loaded
        }

        let decodeStart = CFAbsoluteTimeGetCurrent()
        let decoded = activeVAE.decode(latents)
        eval(decoded)
        let decodeSeconds = CFAbsoluteTimeGetCurrent() - decodeStart

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        let metrics = Krea2GenerationMetrics(
            loadSeconds: loadSeconds,
            encodeSeconds: encodeSeconds,
            stepSeconds: stepSeconds,
            decodeSeconds: decodeSeconds,
            totalSeconds: totalSeconds,
            peakMemoryBytes: Memory.peakMemory
        )
        return (decoded, metrics)
    }
}
