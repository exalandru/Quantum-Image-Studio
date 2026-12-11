import Foundation
import MLX

/// Lightning (lightx2v `Wan2.2-Distill-Loras`) applied to one expert, at runtime and with exactly the semantics of the lightx2v merge
/// (`W' = W + up @ down`, `diff` / `diff_b` / `diff_m` are additive deltas of weights, biases and modulation; strength 1): the low-rank pairs stay
/// separate (`WanLinear.loras`, never fused into the q8 weights), the additive deltas are folded into the small unquantized tensors they name.
/// A key that matches nothing in the base is an error (a LoRA for another model), never skipped, with one named exception: the low-noise I2V file
/// descends from the Wan 2.1 I2V LoRA and carries tensors for the CLIP image branch (`k_img`, `v_img`, `norm_k_img`, `img_emb.*`), which the
/// Wan 2.2 I2V-A14B model does not have (it conditions through the 20 extra input channels); lightx2v ignores them the same way.
public enum WanLoRA {
    static func isWan21ImageBranch(_ key: String) -> Bool {
        key.hasPrefix("img_emb.") || key.contains(".k_img.") || key.contains(".v_img.") || key.contains(".norm_k_img.")
    }

    /// `base` plus the LoRA tensors: `<module>.lora_down.weight` / `.lora_up.weight` are added as they are (without the `diffusion_model.` prefix),
    /// `<x>.diff` -> `<x>.weight`, `<x>.diff_b` -> `<x>.bias`, `<x>.diff_m` -> `<x>.modulation` get the delta added in float32 (stored dtype kept).
    public static func merged(base: LTXWeights, lora: LTXWeights) throws -> LTXWeights {
        var all = base.tensors
        for (rawKey, value) in lora.tensors {
            let key = rawKey.hasPrefix("diffusion_model.") ? String(rawKey.dropFirst("diffusion_model.".count)) : rawKey
            if isWan21ImageBranch(key) { continue }
            if key.hasSuffix(".lora_down.weight") || key.hasSuffix(".lora_up.weight") {
                let module = key.replacingOccurrences(of: ".lora_down.weight", with: "").replacingOccurrences(of: ".lora_up.weight", with: "")
                guard all["\(module).weight"] != nil else { throw WanError.message("LoRA key \(rawKey): the base has no module \(module)") }
                all[key] = value
                continue
            }
            let target: String
            if key.hasSuffix(".diff_b") { target = String(key.dropLast(7)) + ".bias" }
            else if key.hasSuffix(".diff_m") { target = String(key.dropLast(7)) + ".modulation" }
            else if key.hasSuffix(".diff") { target = String(key.dropLast(5)) + ".weight" }
            else { throw WanError.message("LoRA key \(rawKey) is neither a low-rank pair nor a diff") }
            guard let b = all[target] else { throw WanError.message("LoRA key \(rawKey): the base has no tensor \(target)") }
            guard all[String(target.dropLast(7)) + ".scales"] == nil || !target.hasSuffix(".weight") else {
                throw WanError.message("LoRA key \(rawKey): the target \(target) is quantized, an additive delta cannot be folded")
            }
            guard b.shape == value.shape else { throw WanError.message("LoRA key \(rawKey): shape \(value.shape) against \(target) \(b.shape)") }
            all[target] = (b.asType(.float32) + value.asType(.float32)).asType(b.dtype)
        }
        return LTXWeights(tensors: all)
    }
}
