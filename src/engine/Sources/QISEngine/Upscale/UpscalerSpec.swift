import Foundation

/// Supported Real-ESRGAN upscaler models in the Swift engine.
public enum UpscalerModel: String, CaseIterable, Sendable, Equatable {
    case photo = "photo"
    case illustration = "illustration"

    public var spec: UpscalerSpec {
        switch self {
        case .photo: return .photo
        case .illustration: return .illustration
        }
    }
}

/// Architecture and tiling specification for a Real-ESRGAN checkpoint,
/// mirroring `src/server/qds/upscale/catalogue.py`.
public struct UpscalerSpec: Sendable, Equatable {
    /// Upper bound on an upscaler checkpoint's weights in MB (keeps the second resident slot safe).
    public static let maxWeightsMB: Double = 200.0

    /// Maximum rendered pixels (`inputW * nativeScale * inputH * nativeScale`) permitted.
    /// Measured on what the network renders (always x4), not the final output size after x2 downsampling.
    public static let maxRenderPixels: Int64 = 8192 * 8192

    /// Supported output scale factors.
    public static let supportedScales: Set<Int> = [2, 4]

    public let model: UpscalerModel
    public let key: String
    public let displayName: String
    public let repo: String
    public let filename: String
    public let numBlock: Int
    public let numFeat: Int
    public let numGrowCh: Int
    public let nativeScale: Int
    public let tile: Int
    public let tilePad: Int
    public let tensorCount: Int
    public let sizeMB: Double

    public init(
        model: UpscalerModel,
        key: String,
        displayName: String,
        repo: String,
        filename: String = "model.safetensors",
        numBlock: Int,
        numFeat: Int = 64,
        numGrowCh: Int = 32,
        nativeScale: Int = 4,
        tile: Int = 192,
        tilePad: Int = 10,
        tensorCount: Int,
        sizeMB: Double
    ) {
        precondition(
            tensorCount == numBlock * 30 + 12,
            "Upscaler \(key) declares \(tensorCount) tensors but \(numBlock) blocks imply \(numBlock * 30 + 12)"
        )
        precondition(
            sizeMB <= Self.maxWeightsMB,
            "Upscaler \(key) weighs \(sizeMB) MB, over the \(Self.maxWeightsMB) MB bound"
        )
        self.model = model
        self.key = key
        self.displayName = displayName
        self.repo = repo
        self.filename = filename
        self.numBlock = numBlock
        self.numFeat = numFeat
        self.numGrowCh = numGrowCh
        self.nativeScale = nativeScale
        self.tile = tile
        self.tilePad = tilePad
        self.tensorCount = tensorCount
        self.sizeMB = sizeMB
    }

    public static let photo = UpscalerSpec(
        model: .photo,
        key: "realesrgan-x4plus",
        displayName: "Real-ESRGAN x4 (photo)",
        repo: "mlx-community/Real-ESRGAN-x4plus",
        filename: "model.safetensors",
        numBlock: 23,
        numFeat: 64,
        numGrowCh: 32,
        nativeScale: 4,
        tile: 192,
        tilePad: 10,
        tensorCount: 702,
        sizeMB: 33.5
    )

    public static let illustration = UpscalerSpec(
        model: .illustration,
        key: "realesrgan-x4plus-anime",
        displayName: "Real-ESRGAN x4 (illustration)",
        repo: "mlx-community/Real-ESRGAN-x4plus-anime-6B",
        filename: "model.safetensors",
        numBlock: 6,
        numFeat: 64,
        numGrowCh: 32,
        nativeScale: 4,
        tile: 192,
        tilePad: 10,
        tensorCount: 192,
        sizeMB: 9.0
    )

    /// Exact set of tensor names this checkpoint must contain, matching `catalogue.tensor_names`.
    public func expectedTensorNames() -> Set<String> {
        var names = Set<String>()
        names.reserveCapacity(tensorCount)
        for stem in ["conv_first", "conv_body", "conv_up1", "conv_up2", "conv_hr", "conv_last"] {
            names.insert("\(stem).weight")
            names.insert("\(stem).bias")
        }
        for block in 0 ..< numBlock {
            for rdb in 1 ... 3 {
                for conv in 1 ... 5 {
                    let stem = "body.\(block).rdb\(rdb).conv\(conv)"
                    names.insert("\(stem).weight")
                    names.insert("\(stem).bias")
                }
            }
        }
        return names
    }

    /// Enforces `MAX_RENDER_PIXELS` on what the network renders (`width * nativeScale * height * nativeScale`).
    public func validateInputSize(width: Int, height: Int) throws {
        guard width > 0, height > 0 else {
            throw UpscaleError.invalidDimensions(
                width: width,
                height: height,
                maxRenderPixels: Self.maxRenderPixels
            )
        }
        let renderW = Int64(width) * Int64(nativeScale)
        let renderH = Int64(height) * Int64(nativeScale)
        let (renderPixels, overflow) = renderW.multipliedReportingOverflow(by: renderH)
        if overflow || renderPixels > Self.maxRenderPixels {
            throw UpscaleError.invalidDimensions(
                width: width,
                height: height,
                maxRenderPixels: Self.maxRenderPixels
            )
        }
    }

    /// The logical path of the weights in a store job (`weights.models[].files`); the product path asks the job's file map for it and
    /// never looks at a directory or a file name.
    public static let storeLogicalPath = "model/model.safetensors"

    /// Parity / bench forms only: resolves `model.safetensors` inside a weights directory (or accepts a direct `.safetensors` file).
    /// The engine's product path does not use it.
    public func weightsFileURL(in directoryOrFile: URL) -> URL {
        if directoryOrFile.pathExtension == "safetensors" {
            return directoryOrFile
        }
        return directoryOrFile.appendingPathComponent(filename)
    }
}

public enum UpscaleError: Error, CustomStringConvertible, Equatable {
    case invalidModel(String)
    case invalidScale(Int)
    case invalidDimensions(width: Int, height: Int, maxRenderPixels: Int64)
    case weightsFileMissing(String)
    case tensorMismatch(specKey: String, expectedCount: Int, missing: [String], unexpected: [String])
    case shapeMismatch(key: String, expected: [Int], got: [Int])
    case nonFiniteOutput(tile: Int, tiles: Int)
    case imageReadFailed(String)
    case imageWriteFailed(String)
    case invalidImageShape([Int])

    public var description: String {
        switch self {
        case .invalidModel(let raw):
            return "unknown upscaler model '\(raw)' (expected 'photo' or 'illustration')"
        case .invalidScale(let s):
            return "invalid upscale factor \(s) (expected 2 or 4)"
        case .invalidDimensions(let w, let h, let maxPx):
            return "input image \(w)x\(h) exceeds max render budget of \(maxPx) pixels (at x4 native scale)"
        case .weightsFileMissing(let path):
            return "upscaler weights file not found: \(path)"
        case .tensorMismatch(let key, let expected, let missing, let unexpected):
            var detail = "\(missing.count) missing, \(unexpected.count) unexpected"
            if let first = missing.first {
                detail += "; first missing: \(first)"
            }
            if let first = unexpected.first {
                detail += "; first unexpected: \(first)"
            }
            return "upscaler checkpoint does not hold the \(expected) tensors required by '\(key)': \(detail)"
        case .shapeMismatch(let key, let expected, let got):
            return "upscaler tensor '\(key)' has shape \(got), expected \(expected) (NHWC)"
        case .nonFiniteOutput(let tile, let tiles):
            return "upscaler produced non-finite values on tile \(tile)/\(tiles)"
        case .imageReadFailed(let msg):
            return "failed to read input PNG: \(msg)"
        case .imageWriteFailed(let msg):
            return "failed to write output PNG: \(msg)"
        case .invalidImageShape(let shape):
            return "expected RGB image, got shape \(shape)"
        }
    }
}
