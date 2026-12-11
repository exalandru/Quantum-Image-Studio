import Foundation
import MLX

/// `FlowUniPCMultistepScheduler` (`wan/utils/fm_solvers_unipc.py`), the Wan sampler: solver order 2, `bh2`, flow prediction, x0 parametrisation,
/// `lower_order_final`, corrector on every step after the first, final sigma 0, no thresholding. Coefficients are scalar host math in Double from
/// the official float32 sigma table; the sample updates are float32 tensor ops. The timesteps handed to the model are the official int64 truncations.
public final class FlowUniPC {
    public let timesteps: [Int]
    public let sigmas: [Float]          // steps + 1, last is 0
    public let solverOrder = 2
    private var stepIndex = 0
    private var lowerOrderNums = 0
    private var modelOutputs: [MLXArray] = []   // converted (x0) outputs, oldest first, at most `solverOrder`
    private var lastSample: MLXArray?
    private var thisOrder = 1

    /// `shift`: the model's `sample_shift` (TI2V 5, T2V-A14B 12, I2V-A14B 5; Lightning 4-step uses the official shift of the base model).
    public init(steps: Int, shift: Double) {
        // __init__: alphas = linspace(1, 1/1000, 1000)[::-1]; sigmas = 1 - alphas -> sigma_max = 0.999, sigma_min = 0
        let sigmaMax = 1.0 - 1.0 / 1000.0, sigmaMin = 0.0
        var sig = [Double](repeating: 0, count: steps)
        for i in 0..<steps { sig[i] = sigmaMax + (sigmaMin - sigmaMax) * Double(i) / Double(steps) }   // linspace(max, min, steps + 1)[:-1]
        sig = sig.map { shift * $0 / (1 + (shift - 1) * $0) }
        timesteps = sig.map { Int($0 * 1000) }                                     // int64 truncation
        sigmas = sig.map { Float($0) } + [0]
    }

    public var count: Int { timesteps.count }

    private func lambda(_ sigma: Float) -> Double {
        let s = Double(sigma)
        return log(1 - s) - log(s)
    }

    /// One step: `modelOutput` is the (guided) velocity prediction for `sample` at `timesteps[stepIndex]`. Returns the sample of the next step.
    public func step(modelOutput: MLXArray, sample: MLXArray) -> MLXArray {
        let i = stepIndex
        // convert_model_output (predict_x0, flow): x0 = sample - sigma * model_output
        let x0 = sample - sigmas[i] * modelOutput
        var sample = sample
        if i > 0, let last = lastSample {
            sample = corrector(modelT: x0, lastSample: last, thisSample: sample, order: thisOrder)
        }
        if modelOutputs.count == solverOrder { modelOutputs.removeFirst() }
        modelOutputs.append(x0)
        let order = min(solverOrder, timesteps.count - i)   // lower_order_final
        thisOrder = min(order, lowerOrderNums + 1)
        lastSample = sample
        let next = predictor(sample: sample, order: thisOrder)
        if lowerOrderNums < solverOrder { lowerOrderNums += 1 }
        stepIndex += 1
        return next
    }

    /// bh2 coefficients for step size `h` (`hh = -h`): (h_phi_1, B_h, b1, b2)
    private func coefficients(h: Double) -> (hphi1: Double, bh: Double, b1: Double, b2: Double) {
        let hh = -h
        let hphi1 = expm1(hh)
        var hphik = hphi1 / hh - 1
        let bh = expm1(hh)
        var fact = 1.0
        let b1 = hphik * fact / bh
        fact *= 2
        hphik = hphik / hh - 1 / fact
        let b2 = hphik * fact / bh
        return (hphi1, bh, b1, b2)
    }

    private func predictor(sample x: MLXArray, order: Int) -> MLXArray {
        let i = stepIndex
        let sigmaT = Double(sigmas[i + 1]), sigmaS0 = Double(sigmas[i])
        let alphaT = 1 - sigmaT
        let h = (log(alphaT) - log(sigmaT)) - lambda(sigmas[i])
        let c = coefficients(h: h)
        let m0 = modelOutputs[modelOutputs.count - 1]
        var xt = Float(sigmaT / sigmaS0) * x - Float(alphaT * c.hphi1) * m0
        if order >= 2 {
            let rk = (lambda(sigmas[i - 1]) - lambda(sigmas[i])) / h
            let d1 = (modelOutputs[modelOutputs.count - 2] - m0) / Float(rk)
            xt = xt - Float(alphaT * c.bh * 0.5) * d1       // rhos_p = [0.5]
        }
        return xt
    }

    private func corrector(modelT: MLXArray, lastSample x: MLXArray, thisSample: MLXArray, order: Int) -> MLXArray {
        let i = stepIndex
        let sigmaT = Double(sigmas[i]), sigmaS0 = Double(sigmas[i - 1])
        let alphaT = 1 - sigmaT
        let h = (log(alphaT) - log(sigmaT)) - lambda(sigmas[i - 1])
        let c = coefficients(h: h)
        let m0 = modelOutputs[modelOutputs.count - 1]
        let d1t = modelT - m0
        var xt = Float(sigmaT / sigmaS0) * x - Float(alphaT * c.hphi1) * m0
        if order == 1 {
            return xt - Float(alphaT * c.bh * 0.5) * d1t        // rhos_c = [0.5]
        }
        let rk = (lambda(sigmas[i - 2]) - lambda(sigmas[i - 1])) / h
        let d1 = (modelOutputs[modelOutputs.count - 2] - m0) / Float(rk)
        // R = [[1, 1], [rk, 1]], b = [b1, b2]
        let rho0 = (c.b1 - c.b2) / (1 - rk), rho1 = c.b1 - rho0
        xt = xt - Float(alphaT * c.bh) * (Float(rho0) * d1 + Float(rho1) * d1t)
        return xt
    }
}
