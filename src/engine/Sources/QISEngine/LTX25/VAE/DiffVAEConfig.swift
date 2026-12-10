import Foundation
import MLX

/// Hyper-parameters of the LTX-2.5 diffusion video decoder (`NADiffusionDecoder`), read from the weights file's header
/// (`__metadata__.config`, section `vae`). The shipped numbers are NOT hard-coded: the official code's defaults differ from the
/// file (`stage_channels`, `stage5_kernel`, steps, output type), the file wins.
struct DiffVAEConfig {
    enum OutputType: String { case x0, v }

    var inChannels = 128, outChannels = 3, patchSize = 4, headDim = 64
    var stageChannels: [Int] = []
    var stageDepths: [Int] = []
    var stageKernels: [[Int]] = []
    /// per hop between det stages: (stride (t,h,w), channel reduction factor)
    var upsamples: [(stride: [Int], reduction: Int)] = []
    var stage5Kernel: [Int] = []
    var steps = 1
    var timestepScale: Float = 1
    var outputType = OutputType.x0
    /// `t_embedder` width: not in the header config (class default 384 in the official code); `DiffusionVideoDecoder` reads it
    /// from the `t_embedder.mlp.0.weight` shape and overwrites this value.
    var tEmbDim = 384

    /// `metadata` = the safetensors `__metadata__` dictionary.
    init(metadata: [String: String]) throws {
        guard let json = metadata["config"], let root = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any],
            let vae = root["vae"] as? [String: Any]
        else { throw LTXError.message("DiffVAE: header __metadata__.config has no `vae` section") }
        guard (vae["_class_name"] as? String) == "CausalDiffusionVAE" else {
            throw LTXError.message("DiffVAE: vae._class_name is \(vae["_class_name"] ?? "missing"), expected CausalDiffusionVAE")
        }
        guard let d = vae["decoder"] as? [String: Any] else { throw LTXError.message("DiffVAE: header config has no vae.decoder") }
        func ints(_ key: String) throws -> [Int] {
            guard let a = d[key] as? [Int] else { throw LTXError.message("DiffVAE: vae.decoder.\(key) missing or not an int list") }
            return a
        }
        func intsList(_ key: String) throws -> [[Int]] {
            guard let a = d[key] as? [[Int]] else { throw LTXError.message("DiffVAE: vae.decoder.\(key) missing or not a list of int lists") }
            return a
        }
        inChannels = d["in_channels"] as? Int ?? 128
        outChannels = d["out_channels"] as? Int ?? 3
        patchSize = d["patch_size"] as? Int ?? 4
        headDim = d["head_dim"] as? Int ?? 64
        stageChannels = try ints("stage_channels")
        stageDepths = try ints("stage_depths")
        stageKernels = try intsList("stage_kernels")
        stage5Kernel = try ints("stage5_kernel")
        steps = d["default_num_inference_steps"] as? Int ?? 2
        timestepScale = Float(d["timestep_scale_multiplier"] as? Double ?? 1)
        guard let ups = d["upsamples"] as? [[Any]] else { throw LTXError.message("DiffVAE: vae.decoder.upsamples missing") }
        for u in ups {
            guard u.count == 2, let s = u[0] as? [Int], s.count == 3, let r = u[1] as? Int else {
                throw LTXError.message("DiffVAE: vae.decoder.upsamples entry is not [[t,h,w], reduction]")
            }
            upsamples.append((s, r))
        }
        let out = (vae["model_output_type"] as? String) ?? "v"
        guard let t = OutputType(rawValue: out) else { throw LTXError.message("DiffVAE: unsupported model_output_type \(out)") }
        outputType = t
        let n = stageChannels.count
        guard n >= 2, stageDepths.count == n, stageKernels.count == n, upsamples.count == n - 1,
            stageKernels.allSatisfy({ $0.count == 3 }), stage5Kernel.count == 3,
            stageChannels.allSatisfy({ $0 % headDim == 0 }), headDim % 8 == 0, steps >= 1
        else { throw LTXError.message("DiffVAE: inconsistent vae.decoder section (stage lists / head_dim / steps)") }
    }

    var detStageCount: Int { stageChannels.count - 1 }
    var stage5Channels: Int { stageChannels[stageChannels.count - 1] }
    var noisedPixelChannels: Int { outChannels * patchSize * patchSize }

    /// Split of `head_dim` over the (T, H, W) RoPE axes (official `default_rope_dim_split`; head_dim 64 -> 16/24/24).
    var ropeSplit: [Int] {
        var dT = (headDim / 4) / 2 * 2
        var dHW = (headDim - dT) / 2
        if dHW % 2 != 0 { dT -= 2; dHW = (headDim - dT) / 2 }
        return [dT, dHW, dHW]
    }

    /// Latent-to-pixel factors: time = product of temporal strides; space = product of spatial strides x patch size.
    var timeScale: Int { upsamples.reduce(1) { $0 * $1.stride[0] } }
    var spaceScale: (h: Int, w: Int) {
        (upsamples.reduce(1) { $0 * $1.stride[1] } * patchSize, upsamples.reduce(1) { $0 * $1.stride[2] } * patchSize)
    }

    /// NATTEN last-frame workaround: latent frames replicated at the end for stages 1-4.
    var ghostLatentFrames: Int { (stageKernels[0][0] / 2) * 2 }

    /// Smallest latent grid for which every stage's neighborhood attention sees dims >= kernel (official
    /// `all_stages_min_tile_size`).
    var minLatentShape: [Int] {
        var cumulative = [[1, 1, 1]]
        for u in upsamples { let c = cumulative.last!; cumulative.append([c[0] * u.stride[0], c[1] * u.stride[1], c[2] * u.stride[2]]) }
        var mins = [1, 1, 1]
        for i in 0 ..< upsamples.count { for a in 0 ..< 3 { mins[a] = max(mins[a], (stageKernels[i][a] + cumulative[i][a] - 1) / cumulative[i][a]) } }
        let last = cumulative[upsamples.count]
        for a in 0 ..< 3 { mins[a] = max(mins[a], (stage5Kernel[a] + last[a] - 1) / last[a]) }
        return mins
    }

    /// Reads the `t_embedder` width from the weights, then checks every expected tensor: the error names the missing key (or
    /// the key with the wrong shape).
    mutating func resolveAndValidate(shapes: [String: [Int]]) throws {
        guard let tw = shapes["decoder.t_embedder.mlp.0.weight"] else { throw LTXError.missingWeight("decoder.t_embedder.mlp.0.weight") }
        tEmbDim = tw[0]
        for (key, shape) in expectedTensors() {
            guard let got = shapes[key] else { throw LTXError.missingWeight(key) }
            guard got == shape else { throw LTXError.message("DiffVAE: \(key) has shape \(got), expected \(shape)") }
        }
    }

    /// Every tensor of the decoder (key relative to the file root) with its expected shape.
    func expectedTensors() -> [(key: String, shape: [Int])] {
        var r: [(String, [Int])] = []
        func rms(_ k: String, _ c: Int) { r.append(("\(k).weight", [c])) }
        func lin(_ k: String, _ o: Int, _ i: Int, bias: Bool = true) {
            r.append(("\(k).weight", [o, i]))
            if bias { r.append(("\(k).bias", [o])) }
        }
        func attn(_ k: String, _ c: Int) {
            lin("\(k).qkv", 3 * c, c)
            lin("\(k).proj", c, c)
            rms("\(k).q_norm", headDim)
            rms("\(k).k_norm", headDim)
        }
        func mlp(_ k: String, _ c: Int) {
            let h = (4 * c + 15) / 16 * 16
            lin("\(k).w_gate", h, c, bias: false)
            lin("\(k).w_up", h, c, bias: false)
            lin("\(k).w_down", c, h, bias: false)
        }
        r.append(("per_channel_statistics.mean-of-means", [inChannels]))
        r.append(("per_channel_statistics.std-of-means", [inChannels]))
        lin("decoder.conv_in", stageChannels[0], inChannels)
        for s in 0 ..< detStageCount {
            let c = stageChannels[s]
            for b in 0 ..< stageDepths[s] {
                let p = "decoder.det_stages.\(s).\(b)"
                rms("\(p).norm1", c); attn("\(p).attn", c); rms("\(p).norm2", c); mlp("\(p).mlp", c)
            }
            let (st, red) = upsamples[s]
            lin("decoder.upsamples.\(s).proj", st[0] * st[1] * st[2] * c / red, c)
        }
        let c5 = stage5Channels
        lin("decoder.t_embedder.mlp.0", tEmbDim, 256)
        lin("decoder.t_embedder.mlp.2", tEmbDim, tEmbDim)
        lin("decoder.shared_adaln.proj", 7 * c5, tEmbDim)
        lin("decoder.conv_in_x_t", c5, noisedPixelChannels)
        for b in 0 ..< stageDepths[stageDepths.count - 1] {
            let p = "decoder.diff_blocks.\(b)"
            lin("\(p).context_proj", c5, c5)
            r.append(("\(p).scale_shift_table", [7, c5]))
            rms("\(p).norm1", c5); attn("\(p).attn", c5); rms("\(p).norm2", c5); mlp("\(p).mlp", c5)
        }
        rms("decoder.norm_out", c5)
        lin("decoder.conv_out", noisedPixelChannels, c5)
        return r
    }
}
