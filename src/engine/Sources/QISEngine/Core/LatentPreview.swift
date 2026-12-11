import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Linear latent-to-RGB projection (`rgb = W * latent + b`, `W: 3xC`, `b: 3`, output in `[0, 1]`).
///
/// Fitted by least squares against decoded reference goldens average-pooled to latent resolution
/// via `tools/goldens/fit_latent_rgb.py`.
public struct LatentRGBMap: Sendable {
    public let channels: Int
    /// Row-major `3 x C` weights (`[r_0..r_{C-1}, g_0..g_{C-1}, b_0..b_{C-1}]`).
    public let weights: [Float]
    /// RGB bias `[r, g, b]`.
    public let bias: [Float]
    /// Least-squares fit RMSE on the reference goldens (in `[0, 1]` RGB).
    public let fitRMSE: Float
    /// Least-squares fit MAE on the reference goldens (in `[0, 1]` RGB).
    public let fitMAE: Float
    /// Coefficient of determination R^2 on the reference goldens.
    public let fitR2: Float

    public init(channels: Int, weights: [Float], bias: [Float], fitRMSE: Float, fitMAE: Float, fitR2: Float) {
        precondition(weights.count == 3 * channels)
        precondition(bias.count == 3)
        self.channels = channels
        self.weights = weights
        self.bias = bias
        self.fitRMSE = fitRMSE
        self.fitMAE = fitMAE
        self.fitR2 = fitR2
    }
}

public enum LatentPreviewError: Error, CustomStringConvertible {
    case invalidLatentShape([Int], expectedChannels: Int)
    case cgImageCreationFailed
    case jpegDestinationFailed(URL)
    case jpegFinalizeFailed(URL)

    public var description: String {
        switch self {
        case .invalidLatentShape(let shape, let expected):
            return "expected unpacked latent [1, \(expected), H, W] (or 5D), got \(shape)"
        case .cgImageCreationFailed:
            return "failed to construct CGImage for latent preview"
        case .jpegDestinationFailed(let url):
            return "failed to open JPEG destination at \(url.path)"
        case .jpegFinalizeFailed(let url):
            return "failed to finalize JPEG write at \(url.path)"
        }
    }
}

/// Fast VAE-free latent-to-JPEG preview renderer for live denoising progress.
public enum LatentPreview {
    public static let defaultJPEGQuality: Double = 0.80

    public static func rgbMap(for family: QISModelFamily) -> LatentRGBMap {
        switch family {
        case .krea2: return krea2
        // Fitted on Ideogram 4 outputs (same VAE latent statistics); not refitted on 4.6 outputs (refit with `fit_latent_rgb.py` on 4.6 goldens).
        case .ideogram46: return ideogram46
        case .h3image: return h3image
        case .qwen21: return qwen21
        case .flux3: return flux3
        case .anima: return anima
        case .fibo2, .moss: return flux3
        // Never asked for: LTX previews are projected from the 128-channel video latent by `PreviewMap` (`LTX25/Pipeline`), not by this map.
        case .ltx25: return flux3
        // Never asked for until Wan previews exist (phase 4 of the Wan port: a fitted 16/48-channel map); the video families never reach this map.
        case .wan22: return flux3
        }
    }

    /// Projects an unpacked clean-latent prediction `[1, C, H, W]` (or `[1, C, 1, H, W]`) to
    /// `[H, W, 3]` float32 RGB in `[0, 1]` using the family's fitted linear map.
    public static func projectToRGBFloat(_ unpackedLatents: MLXArray, family: QISModelFamily) throws -> MLXArray {
        let map = rgbMap(for: family)
        let chw: MLXArray
        if unpackedLatents.ndim == 5, unpackedLatents.dim(0) == 1, unpackedLatents.dim(1) == map.channels, unpackedLatents.dim(2) == 1 {
            chw = unpackedLatents[0, 0..., 0, 0..., 0...]
        } else if unpackedLatents.ndim == 4, unpackedLatents.dim(0) == 1, unpackedLatents.dim(1) == map.channels {
            chw = unpackedLatents[0]
        } else {
            throw LatentPreviewError.invalidLatentShape(unpackedLatents.shape, expectedChannels: map.channels)
        }
        let h = chw.dim(1)
        let w = chw.dim(2)
        let hwc = chw.asType(.float32).transposed(1, 2, 0).reshaped(h * w, map.channels)
        let wT = MLXArray(map.weights, [3, map.channels]).transposed(1, 0)
        let bias = MLXArray(map.bias, [1, 3])
        let rgb = clip(matmul(hwc, wT) + bias, min: Float(0.0), max: Float(1.0))
        return rgb.reshaped(h, w, 3)
    }

    /// Projects an unpacked latent to latent-resolution RGB and writes a small JPEG.
    public static func writeJPEG(
        _ unpackedLatents: MLXArray,
        family: QISModelFamily,
        to url: URL,
        quality: Double = defaultJPEGQuality
    ) throws {
        let rgb = try projectToRGBFloat(unpackedLatents, family: family)
        let height = rgb.dim(0)
        let width = rgb.dim(1)
        let u8 = MLX.round(rgb * Float(255.0)).asType(.uint8)
        eval(u8)

        let bytes = u8.asArray(UInt8.self)
        let data = Data(bytes)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw LatentPreviewError.cgImageCreationFailed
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
            throw LatentPreviewError.cgImageCreationFailed
        }

        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(
            url as CFURL,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            throw LatentPreviewError.jpegDestinationFailed(url)
        }
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: quality,
        ]
        CGImageDestinationAddImage(dest, cgImage, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            throw LatentPreviewError.jpegFinalizeFailed(url)
        }
    }

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/krea2 (N=9472, C=16): RMSE=0.0834 (21.3/255), MAE=0.0590 (15.0/255), R^2=0.8793
    public static let krea2 = LatentRGBMap(
        channels: 16,
        weights: [
            // R
            0.022556, 0.014009, 0.149255, 0.085805, 0.020751, 0.049204, -0.088062, -0.020850,
            -0.058969, -0.055274, -0.014334, -0.013340, -0.063734, 0.013869, 0.080177, 0.054194,
            // G
            0.007517, -0.046688, 0.084002, 0.109551, 0.006583, -0.015659, -0.111550, 0.027307,
            -0.058734, 0.050647, 0.064844, -0.005008, 0.033848, -0.029519, -0.001279, 0.010950,
            // B
            0.134898, 0.005902, 0.051224, 0.079005, -0.020820, -0.031935, -0.089918, 0.053827,
            -0.106569, 0.036772, 0.051217, 0.016007, 0.046539, 0.002809, 0.104705, 0.050369,
        ],
        bias: [0.384986, 0.418726, 0.301091],
        fitRMSE: 0.083448,
        fitMAE: 0.058979,
        fitR2: 0.879306
    )

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/ideogram4 (N=4096, C=32): RMSE=0.0773 (19.7/255), MAE=0.0568 (14.5/255), R^2=0.8787
    public static let ideogram46 = LatentRGBMap(
        channels: 32,
        weights: [
            // R
            0.012754, -0.000724, -0.019166, 0.057186, -0.006418, 0.003074, 0.003734, -0.021730,
            -0.090380, -0.016724, -0.011667, 0.036000, 0.009829, 0.003493, -0.012540, -0.021064,
            -0.001259, 0.004880, -0.004048, 0.009344, -0.006317, -0.003188, -0.006819, -0.007784,
            0.000563, 0.002296, 0.000265, 0.002022, -0.000414, -0.016209, -0.005182, -0.000054,
            // G
            0.005620, -0.011821, 0.000559, 0.059446, -0.006051, 0.007048, 0.042120, -0.003273,
            -0.059893, 0.002188, 0.014161, 0.004107, 0.009105, 0.007838, 0.002454, -0.001741,
            0.008254, -0.010035, -0.003890, -0.024948, -0.006003, -0.003130, 0.018828, -0.003154,
            0.008376, 0.019207, -0.000918, -0.002561, 0.001000, -0.003982, 0.009074, -0.002729,
            // B
            0.014381, -0.000682, 0.002976, 0.066165, -0.000949, 0.003542, -0.010643, -0.013329,
            -0.046418, -0.005746, 0.001310, -0.031803, 0.017049, -0.002297, -0.009819, -0.002439,
            0.001837, -0.001194, 0.004972, -0.002144, -0.000698, -0.006731, 0.017222, 0.000300,
            -0.001028, 0.020369, 0.007517, -0.002573, 0.003460, 0.001431, 0.006659, -0.005915,
        ],
        bias: [0.543709, 0.311676, 0.445037],
        fitRMSE: 0.077256,
        fitMAE: 0.056783,
        fitR2: 0.878689
    )

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/h3image (N=4096, C=24): RMSE=0.0362 (9.2/255), MAE=0.0265 (6.8/255), R^2=0.9736
    public static let h3image = LatentRGBMap(
        channels: 24,
        weights: [
            // R
            0.102433, -0.104406, 0.289245, 0.044374, -0.013675, -0.012477, -0.009762, -0.008752,
            0.016192, 0.124459, -0.003430, -0.016762, 0.013149, -0.012007, -0.036176, 0.025090,
            -0.002402, -0.013758, 0.010947, 0.044819, 0.001222, 0.001458, 0.009742, -0.005165,
            // G
            -0.046191, 0.010187, 0.203596, 0.034997, 0.128947, 0.048756, -0.004301, 0.011962,
            0.013826, 0.050757, -0.002703, -0.019911, 0.000168, 0.015259, -0.005139, 0.001337,
            0.003535, -0.009623, -0.004460, 0.012301, 0.008013, -0.028618, -0.004710, -0.004600,
            // B
            -0.034013, -0.044683, 0.128404, -0.171221, -0.081197, -0.062861, -0.010248, -0.019923,
            0.011327, 0.074481, 0.029936, 0.015470, 0.019183, -0.006703, 0.002014, -0.004313,
            -0.009647, 0.010538, 0.006545, 0.025919, 0.002056, -0.001171, 0.005925, -0.001532,
        ],
        bias: [0.521444, 0.598047, 0.466390],
        fitRMSE: 0.036215,
        fitMAE: 0.026542,
        fitR2: 0.973633
    )

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/qwen21 (N=2368, C=64): RMSE=0.0600 (15.3/255), MAE=0.0359 (9.1/255), R^2=0.9360
    public static let qwen21 = LatentRGBMap(
        channels: 64,
        weights: [
            // R
            -0.017048, 0.014515, 0.044130, 0.035293, 0.007554, 0.006266, -0.007040, 0.013763,
            0.032372, -0.051307, 0.018116, -0.011638, 0.000396, -0.030570, -0.026470, 0.006053,
            0.001723, 0.001487, 0.005041, 0.020323, 0.001525, -0.006027, 0.005919, 0.001393,
            -0.061702, -0.028928, 0.005828, -0.011391, -0.003351, -0.016728, 0.012379, 0.004826,
            -0.007900, -0.015205, 0.049015, 0.026261, 0.002706, 0.010191, -0.011404, 0.016143,
            0.010425, 0.048060, -0.006449, 0.006003, 0.006286, 0.001549, 0.023930, -0.059230,
            0.023303, 0.039143, 0.019376, 0.017726, -0.007808, 0.033390, 0.011175, -0.005460,
            0.020819, -0.007420, -0.008410, 0.009662, -0.002740, -0.021302, 0.007615, 0.025213,
            // G
            0.006604, 0.002342, 0.003847, 0.023899, -0.003902, 0.000170, 0.000961, 0.005643,
            0.004110, -0.002440, -0.003186, 0.004365, -0.001021, -0.004617, -0.004855, 0.006483,
            0.001746, 0.001464, 0.004260, 0.010372, 0.006231, -0.001759, -0.007587, 0.009213,
            -0.001586, 0.005470, 0.007352, -0.003150, 0.003733, -0.005043, -0.005296, -0.000495,
            -0.006642, 0.006580, 0.008110, 0.001086, -0.000411, -0.004452, -0.003193, 0.004538,
            0.002357, 0.004349, 0.003688, 0.005961, 0.001936, 0.001193, 0.004800, -0.005874,
            -0.004237, 0.008820, -0.002926, -0.006263, -0.017603, -0.005044, 0.003522, 0.008012,
            0.001368, 0.000116, -0.001203, 0.000580, 0.004702, -0.003384, 0.000800, 0.005971,
            // B
            -0.008907, -0.002982, 0.019786, 0.031391, 0.011274, -0.003509, 0.005757, -0.007251,
            0.019399, 0.019716, -0.007281, -0.003202, 0.017749, -0.008585, 0.004453, 0.033270,
            0.014110, -0.001224, 0.003885, 0.008129, 0.025626, 0.005962, 0.019606, 0.020677,
            0.007540, 0.044929, 0.029206, -0.036096, 0.020378, -0.021151, 0.003040, 0.001028,
            -0.008222, 0.000949, 0.051108, 0.009146, -0.027620, 0.008914, 0.005285, 0.009041,
            0.000681, 0.017869, 0.011355, 0.025708, 0.002677, -0.000677, -0.044004, -0.045391,
            0.016925, 0.061241, -0.007992, -0.002062, -0.023175, -0.036354, -0.006991, -0.012870,
            0.022066, -0.022271, -0.008210, 0.004306, 0.004205, -0.004017, -0.001639, 0.006915,
        ],
        bias: [0.594274, 0.247702, 0.756488],
        fitRMSE: 0.060027,
        fitMAE: 0.035880,
        fitR2: 0.935968
    )

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/flux3 (N=5376, C=32): RMSE=0.0896 (22.9/255), MAE=0.0666 (17.0/255), R^2=0.8465
    public static let flux3 = LatentRGBMap(
        channels: 32,
        weights: [
            // R
            0.010581, -0.011323, -0.019663, 0.038511, -0.009352, 0.005854, 0.036627, 0.010305,
            -0.101088, -0.021768, -0.002161, 0.042370, 0.026802, -0.026127, 0.011041, -0.024338,
            0.000612, 0.016724, -0.007634, -0.024133, 0.008656, -0.006109, -0.003691, -0.001856,
            -0.006963, 0.001349, 0.012987, 0.009862, -0.014521, -0.023162, -0.007403, 0.005316,
            // G
            0.014675, -0.013517, -0.020422, 0.037402, -0.012096, 0.007463, 0.050210, 0.012076,
            -0.108248, -0.022649, -0.002906, 0.035726, 0.031258, -0.028748, 0.016237, -0.022545,
            -0.000350, 0.018553, -0.007641, -0.027843, 0.008218, -0.007265, -0.004330, -0.002842,
            -0.005117, 0.004774, 0.014640, 0.014300, -0.017516, -0.023466, -0.010680, 0.006097,
            // B
            -0.025877, 0.013544, 0.030296, 0.063711, 0.017037, -0.003658, -0.045021, -0.013413,
            0.009743, 0.000689, 0.009102, -0.014583, -0.033497, 0.016158, -0.034278, -0.010601,
            0.011863, -0.010414, -0.004299, 0.013837, 0.009080, 0.007439, 0.000306, 0.002967,
            0.002816, -0.025759, -0.010159, -0.033536, 0.010624, 0.012934, 0.020486, -0.017126,
        ],
        bias: [0.523086, 0.507477, 0.314173],
        fitRMSE: 0.089621,
        fitMAE: 0.066612,
        fitR2: 0.846452
    )

    // Fitted on $QUANTUM_DEV_DATA/QIS/goldens/anima (N=8192, C=16): RMSE=0.0578 (14.7/255), MAE=0.0409 (10.4/255), R^2=0.9447
    public static let anima = LatentRGBMap(
        channels: 16,
        weights: [
            // R
            0.024305, -0.000534, 0.207702, 0.167702, -0.008901, 0.054105, -0.133881, 0.048664,
            -0.050258, -0.056206, -0.158518, -0.011123, -0.073155, 0.025531, 0.054119, -0.004135,
            // G
            -0.101798, -0.004062, 0.127576, 0.199550, 0.003095, -0.054731, -0.105767, 0.075984,
            -0.086469, 0.039105, 0.117614, -0.003036, 0.005222, -0.033616, 0.041020, -0.078829,
            // B
            0.124518, 0.029162, 0.144410, 0.093772, -0.010356, -0.071850, -0.083834, 0.097673,
            -0.102699, 0.084047, -0.000587, 0.001245, 0.040741, 0.008082, 0.149262, -0.020789,
        ],
        bias: [0.474792, 0.512162, 0.335885],
        fitRMSE: 0.057821,
        fitMAE: 0.040864,
        fitR2: 0.944726
    )

}
