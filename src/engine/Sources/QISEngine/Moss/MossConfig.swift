import Foundation

/// Constants and architecture parameters for MOSS-Image-SFT (`OpenMOSS-Team/MOSS-Image-SFT`).
public enum MossConstants {
    public static let defaultSteps: Int = 50
    public static let minSteps: Int = 1
    public static let maxSteps: Int = 218
    public static let defaultGuidance: Float = 3.0
    public static let defaultUncondSkipLayers: Set<Int> = [22]

    public static let latentChannels: Int = 128
    public static let spatialScale: Int = 16
    public static let minImageDimension: Int = 16
    public static let maxImageDimension: Int = 8192

    public static let textMaxLength: Int = 4096

    // MOSS-Image uses FLUX.2 VAE with the small decoder (`vae/config.json decoder_block_out_channels`).
    public static let vaeDecoderBlockOutChannels: [Int] = [96, 192, 384, 384]

    // Transformer architecture (`transformer/config.json`)
    public static let dim: Int = 3072
    public static let ffnDim: Int = 8192
    public static let numHeads: Int = 24
    public static let numLayers: Int = 42
    public static let textDim: Int = 4096
    public static let freqDim: Int = 256
    public static let ropeBase: Double = 10_000.0
    public static let numTextBlocks: Int = 2
}

/// Directory layout for a raw `OpenMOSS-Team/MOSS-Image-SFT` HuggingFace snapshot.
public struct MossModelPaths: Sendable {
    public let root: URL

    public init(root: URL) {
        self.root = root
    }

    public var transformerDirectory: URL {
        root.appendingPathComponent("transformer", isDirectory: true)
    }

    public var textEncoderDirectory: URL {
        root.appendingPathComponent("text_encoder", isDirectory: true)
    }

    public var tokenizerDirectory: URL {
        root.appendingPathComponent("tokenizer", isDirectory: true)
    }

    public var vaeFile: URL {
        root.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}
