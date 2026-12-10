import Foundation
import MLX

/// Shipped sigma schedules of the LTX-2.5 distilled pipeline (`ltx_pipelines/utils/constants.py`).
public enum DistilledSchedule {
    /// Stage 1 (half resolution): 8 steps.
    public static let stage1: [Float] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
    /// Stage 2 (after the x2 latent upscale): 3 steps.
    public static let stage2: [Float] = [0.909375, 0.725, 0.421875, 0.0]
    /// Ancestral-noise seed offsets of `LTXDistilledPipeline` (added to the pipeline seed).
    public static let stage1NoiseSeedOffset = 10000
    public static let stage2NoiseSeedOffset = 20000
}

/// Latent state of one modality inside a denoising loop (patchified tokens, (1, N, C)).
public struct LatentState {
    public var latent: MLXArray
    /// Per-token denoise mask (1, N, 1) float32 and the clean latent; nil = every token is denoised (text-to-video).
    public var denoiseMask: MLXArray?
    public var clean: MLXArray?
    public init(latent: MLXArray, denoiseMask: MLXArray? = nil, clean: MLXArray? = nil) {
        self.latent = latent
        self.denoiseMask = denoiseMask
        self.clean = clean
    }
}

public enum LTXSampler {
    /// `torch.lerp(start, end, weight)` with a scalar weight (two-branch formula, as in ATen).
    public static func lerp(_ start: MLXArray, _ end: MLXArray, _ w: Float) -> MLXArray {
        w < 0.5 ? start + w * (end - start) : end - (end - start) * (1 - w)
    }

    /// `GaussianNoiser`: `lerp(latent, noise, scale)` then `lerp(clean, ., mask)`, rounded to the latent dtype.
    public static func addNoise(_ state: LatentState, noise: MLXArray, scale: Float) -> LatentState {
        let dt = state.latent.dtype
        var x = lerp(state.latent.asType(.float32), noise.asType(.float32), scale)
        if let mask = state.denoiseMask, let clean = state.clean {
            x = clean.asType(.float32) + mask * (x - clean.asType(.float32))  // lerp with a tensor weight
        }
        return LatentState(latent: x.asType(dt), denoiseMask: state.denoiseMask, clean: state.clean)
    }

    /// `post_process_latent`: blend the denoised prediction with the clean latent by the mask.
    public static func postProcess(_ denoised: MLXArray, _ state: LatentState) -> MLXArray {
        guard let mask = state.denoiseMask, let clean = state.clean else { return denoised }
        return (denoised * mask + clean.asType(.float32) * (1 - mask)).asType(denoised.dtype)
    }

    /// One `EulerAncestralDiffusionStep.step` (eta = 1, s_noise = 1 as shipped): fp32 math, result in `sample`'s dtype.
    /// The scalar chain mirrors the reference operation by operation (fp32 scalars, no fused multiply-add).
    public static func eulerAncestralStep(
        sample: MLXArray, denoised: MLXArray, sigma: Float, sigmaNext: Float, noise: MLXArray, eta: Float = 1,
        sNoise: Float = 1, conditioning: LatentState? = nil
    ) -> MLXArray {
        if sigmaNext == 0 { return denoised.asType(sample.dtype) }
        let x = sample.asType(.float32), d = denoised.asType(.float32)
        let downstepRatio: Float = 1.0 + (sigmaNext / sigma - 1.0) * eta
        let sigmaDown: Float = sigmaNext * downstepRatio
        let sigmaDownRatio: Float = sigmaDown / sigma
        var xNext = sigmaDownRatio * x + (1.0 - sigmaDownRatio) * d
        if eta > 0 {
            let alphaNext: Float = 1.0 - sigmaNext
            let alphaDown: Float = 1.0 - sigmaDown
            // reference: (sigma_next**2 - sigma_down**2 * alpha_next**2 / alpha_down**2).clamp(min=0) ** 0.5
            let a2: Float = (sigmaDown * sigmaDown) * (alphaNext * alphaNext) / (alphaDown * alphaDown)
            let renoise: Float = max(sigmaNext * sigmaNext - a2, 0).squareRoot()
            xNext = (alphaNext / alphaDown) * xNext + noise.asType(.float32) * sNoise * renoise
            // `post_process_latent` on the fp32 step result: conditioned tokens (mask < 1) keep their clean latent
            if let c = conditioning, let mask = c.denoiseMask, let clean = c.clean {
                xNext = xNext * mask + clean.asType(.float32) * (1 - mask)
            }
        }
        return xNext.asType(sample.dtype)
    }
}
