import Foundation
import MLX

// MARK: - Krea 2 LoRA (runtime low-rank path, never merged)
//
// A LoRA is applied beside the (possibly q8/q6/q4) base Linear: `y = base(x) + Σᵢ sᵢ · (x·Aᵢᵀ)·Bᵢᵀ`, with A `[r, in]` and B `[out, r]`
// stored bf16 and the low-rank product computed in bf16. Several LoRAs stack. No adapter attached = no extra work.
//
// Store form of one LoRA (what the publisher stages): a model with one component `lora/` holding `lora/model.safetensors`, bf16, whose
// keys are the ENGINE module names (`blocks.3.attn.wq.lora_A.weight`, `blocks.3.attn.wq.lora_B.weight`). The PEFT/diffusers names are
// mapped once, at conversion time (`Krea2LoRAConverter`); the engine never maps diffusers names while generating. Everything the engine
// needs per LoRA (id, weight, files) comes in the job; there is no sidecar.

/// One LoRA of a `generate` job, as the pipeline takes it.
public struct Krea2LoRASpec: Equatable, Sendable {
    public let modelId: String
    /// Scale `s` of `s · B·A·x`; the file carries no alpha, so the scale is exactly this.
    public let weight: Float
    public let files: ModelFiles

    public init(modelId: String, weight: Float, files: ModelFiles) {
        self.modelId = modelId
        self.weight = weight
        self.files = files
    }

    /// Logical path of the LoRA tensors inside a LoRA store model.
    public static let weightsLogicalPath = "lora/model.safetensors"
}

/// A module's `A`/`B` factors (bf16).
public struct Krea2LoRAFactors {
    /// `[r, in]`
    public let a: MLXArray
    /// `[out, r]`
    public let b: MLXArray

    public var rank: Int { a.dim(0) }
}

/// Factors + scale as attached to one `Krea2Linear`.
struct Krea2LoRABinding {
    let factors: Krea2LoRAFactors
    let scale: Float

    /// `scale · (x·Aᵀ)·Bᵀ`, computed in the factors' dtype and returned in `dtype`.
    func delta(_ x: MLXArray, like dtype: DType) -> MLXArray {
        let xin = x.dtype == factors.a.dtype ? x : x.asType(factors.a.dtype)
        let low = matmul(xin, factors.a.transposed())
        let out = matmul(low, factors.b.transposed()) * scale
        return out.dtype == dtype ? out : out.asType(dtype)
    }
}

/// The Linear modules of the Krea 2 transformer a LoRA can target, by ENGINE name, with their `[out, in]`, and the PEFT/diffusers →
/// engine name mapping used by the converter.
public enum Krea2LoRAModules {
    public struct Dims: Equatable, Sendable {
        public let out: Int
        public let `in`: Int
    }

    /// Every Linear of the transformer (264 for `.krea2`): `first`, `last.linear`, `tmlp.0/2`, `tproj.1`, `txtmlp.1/3`,
    /// `txtfusion.projector`, 8 per text-fusion block (2 layerwise + 2 refiner) and 8 per transformer block.
    public static func table(config: Krea2TransformerConfig = .krea2) -> [String: Dims] {
        var t: [String: Dims] = [:]
        let f = config.features
        t["first"] = Dims(out: f, in: config.channels * config.patch * config.patch)
        t["last.linear"] = Dims(out: config.patch * config.patch * config.channels, in: f)
        t["tmlp.0"] = Dims(out: f, in: config.tdim)
        t["tmlp.2"] = Dims(out: f, in: f)
        t["tproj.1"] = Dims(out: f * 6, in: f)
        t["txtmlp.1"] = Dims(out: f, in: config.txtdim)
        t["txtmlp.3"] = Dims(out: f, in: f)
        t["txtfusion.projector"] = Dims(out: 1, in: config.txtlayers)

        func block(_ prefix: String, features: Int, heads: Int, kvheads: Int) {
            let headDim = features / heads
            let mlp = Krea2SwiGLU.mlpDim(features: features, multiplier: config.multiplier)
            t["\(prefix).attn.wq"] = Dims(out: headDim * heads, in: features)
            t["\(prefix).attn.wk"] = Dims(out: headDim * kvheads, in: features)
            t["\(prefix).attn.wv"] = Dims(out: headDim * kvheads, in: features)
            t["\(prefix).attn.gate"] = Dims(out: features, in: features)
            t["\(prefix).attn.wo"] = Dims(out: features, in: features)
            t["\(prefix).mlp.gate"] = Dims(out: mlp, in: features)
            t["\(prefix).mlp.up"] = Dims(out: mlp, in: features)
            t["\(prefix).mlp.down"] = Dims(out: features, in: mlp)
        }
        for i in 0 ..< config.layers {
            block("blocks.\(i)", features: f, heads: config.heads, kvheads: config.kvheads)
        }
        for i in 0 ..< textFusionBlocksPerList {
            block("txtfusion.layerwise_blocks.\(i)", features: config.txtdim, heads: config.txtheads, kvheads: config.txtkvheads)
            block("txtfusion.refiner_blocks.\(i)", features: config.txtdim, heads: config.txtheads, kvheads: config.txtkvheads)
        }
        return t
    }

    /// The engine builds two layerwise and two refiner text-fusion blocks.
    static let textFusionBlocksPerList = 2

    /// The engine module for a PEFT module path (diffusers `Krea2Transformer2DModel` names, without the leading `transformer.` and
    /// without the `.lora_A.weight` / `.lora_B.weight` suffix), or nil when the path is not a Linear of the Krea 2 transformer.
    public static func engineName(forPEFTModule module: String) -> String? {
        let fixed: [String: String] = [
            "img_in": "first",
            "final_layer.linear": "last.linear",
            "time_embed.linear_1": "tmlp.0",
            "time_embed.linear_2": "tmlp.2",
            "time_mod_proj": "tproj.1",
            "txt_in.linear_1": "txtmlp.1",
            "txt_in.linear_2": "txtmlp.3",
            "text_fusion.projector": "txtfusion.projector",
        ]
        if let name = fixed[module] { return name }

        let parts = module.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        // transformer_blocks.<i>.<sub...>
        if parts.count >= 3, parts[0] == "transformer_blocks", let index = Int(parts[1]), index >= 0,
           let sub = engineSubmodule(Array(parts.dropFirst(2))) {
            return "blocks.\(index).\(sub)"
        }
        return textFusionName(parts)
    }

    private static func textFusionName(_ parts: [String]) -> String? {
        // text_fusion.(layerwise_blocks|refiner_blocks).<i>.<sub...>
        guard parts.count >= 5, parts[0] == "text_fusion",
              parts[1] == "layerwise_blocks" || parts[1] == "refiner_blocks",
              let index = Int(parts[2]), index >= 0,
              let sub = engineSubmodule(Array(parts.dropFirst(3)))
        else { return nil }
        return "txtfusion.\(parts[1]).\(index).\(sub)"
    }

    private static func engineSubmodule(_ parts: [String]) -> String? {
        switch parts.joined(separator: ".") {
        case "attn.to_q": return "attn.wq"
        case "attn.to_k": return "attn.wk"
        case "attn.to_v": return "attn.wv"
        case "attn.to_gate": return "attn.gate"
        case "attn.to_out.0": return "attn.wo"
        case "ff.gate": return "mlp.gate"
        case "ff.up": return "mlp.up"
        case "ff.down": return "mlp.down"
        default: return nil
        }
    }

    /// Splits `<module>.lora_A.weight` / `<module>.lora_B.weight` (ENGINE form). Nil for any other key.
    static func splitEngineKey(_ key: String) -> (module: String, isA: Bool)? {
        if key.hasSuffix(".lora_A.weight") { return (String(key.dropLast(".lora_A.weight".count)), true) }
        if key.hasSuffix(".lora_B.weight") { return (String(key.dropLast(".lora_B.weight".count)), false) }
        return nil
    }
}

/// A loaded LoRA: `engine module name -> factors` (bf16), validated against the Krea 2 module table.
public final class Krea2LoRAAdapter {
    public let modelId: String
    /// Identity of the files it was loaded from (`ModelFiles.signature`); the pipeline reloads when it changes.
    public let signature: String
    public let modules: [String: Krea2LoRAFactors]

    init(modelId: String, signature: String, modules: [String: Krea2LoRAFactors]) {
        self.modelId = modelId
        self.signature = signature
        self.modules = modules
    }

    /// Reads `lora/model.safetensors` of `files`. Header first: an unknown key or a shape that does not fit the module is a
    /// `QISWeightsError` naming the key, before any tensor byte is read. Tensors are cast to bf16.
    public static func load(
        modelId: String,
        files: ModelFiles,
        config: Krea2TransformerConfig = .krea2
    ) throws -> Krea2LoRAAdapter {
        let url = try files.url(Krea2LoRASpec.weightsLogicalPath)
        let reader: SafetensorsReader
        do {
            reader = try SafetensorsReader(url: url)
        } catch {
            throw QISWeightsError("lora \(modelId): \(Krea2LoRASpec.weightsLogicalPath) is not a readable safetensors file (\(error))")
        }
        let table = Krea2LoRAModules.table(config: config)
        let plan = try validate(modelId: modelId, tensors: reader.tensors.values.map { ($0.name, $0.dtype, $0.shape) }, table: table)

        var modules: [String: Krea2LoRAFactors] = [:]
        modules.reserveCapacity(plan.count)
        for module in plan.sorted() {
            let a = try reader.readTensor("\(module).lora_A.weight")
            let b = try reader.readTensor("\(module).lora_B.weight")
            modules[module] = Krea2LoRAFactors(
                a: a.dtype == .bfloat16 ? a : a.asType(.bfloat16),
                b: b.dtype == .bfloat16 ? b : b.asType(.bfloat16)
            )
        }
        return Krea2LoRAAdapter(modelId: modelId, signature: files.signature, modules: modules)
    }

    /// Header-level validation shared by `load` and the tests. Returns the module names (each with both factors).
    static func validate(
        modelId: String,
        tensors: [(name: String, dtype: SafetensorsDType, shape: [Int])],
        table: [String: Krea2LoRAModules.Dims]
    ) throws -> Set<String> {
        func bad(_ message: String) -> QISWeightsError { QISWeightsError("lora \(modelId): \(message)") }
        let floatTypes: Set<SafetensorsDType> = [.bf16, .f16, .f32]
        var shapes: [String: (a: [Int]?, b: [Int]?)] = [:]
        for t in tensors.sorted(by: { $0.name < $1.name }) {
            guard let (module, isA) = Krea2LoRAModules.splitEngineKey(t.name), let dims = table[module] else {
                throw bad("unknown module key \(t.name) (not a Linear of the Krea 2 transformer)")
            }
            guard floatTypes.contains(t.dtype) else { throw bad("\(t.name) has dtype \(t.dtype.rawValue), expected BF16 (or F16/F32)") }
            guard t.shape.count == 2, t.shape[0] >= 1, t.shape[1] >= 1 else {
                throw bad("shape mismatch for \(t.name): expected a 2D factor, got \(t.shape)")
            }
            if isA {
                guard t.shape[1] == dims.in else { throw bad("shape mismatch for \(t.name): expected [r, \(dims.in)], got \(t.shape)") }
                shapes[module, default: (nil, nil)].a = t.shape
            } else {
                guard t.shape[0] == dims.out else { throw bad("shape mismatch for \(t.name): expected [\(dims.out), r], got \(t.shape)") }
                shapes[module, default: (nil, nil)].b = t.shape
            }
        }
        for (module, s) in shapes {
            guard let a = s.a else { throw bad("\(module).lora_A.weight is missing (only lora_B is present)") }
            guard let b = s.b else { throw bad("\(module).lora_B.weight is missing (only lora_A is present)") }
            guard a[0] == b[1] else { throw bad("shape mismatch for \(module): rank of lora_A \(a) and lora_B \(b) differ") }
        }
        guard !shapes.isEmpty else { throw bad("the file holds no LoRA tensors") }
        return Set(shapes.keys)
    }
}
