import Foundation
import MLX
import MLXNN

/// Per-stage trace outputs from `Qwen21Transformer.forwardWithTrace` for parity testing.
public struct Qwen21TransformerTrace {
    public let imgIn: MLXArray
    public let txtIn: MLXArray
    public let jointIn: MLXArray
    public let cos: MLXArray
    public let sin: MLXArray
    public let temb: MLXArray
    public let modulation: MLXArray
    public let blocks: [Int: MLXArray]
    public let normOut: MLXArray
    public let out: MLXArray
}

/// Native MLX-Swift port of `Qwen21Transformer` (`src/server/qds/qwen21/transformer.py`).
///
/// Supports two loading modes:
/// - **Production 8-bit (`quantize8Bit: true`)**: loads sharded safetensors shard-by-shard,
///   quantizing every linear weight whose last dimension is divisible by 64 (`weight.shape[-1] % 64 == 0`,
///   matching `Qwen21WeightDefinition.quantization_predicate`) to MLX affine 8-bit group 64.
/// - **Unquantized bf16 (`quantize8Bit: false`)**: keeps all weights in bfloat16 for golden parity tests.
public final class Qwen21Transformer {
    public let config: Qwen21TransformerConfig
    public let quantize8Bit: Bool
    public let consumedKeyCount: Int
    public let totalCheckpointKeyCount: Int

    private let posEmbed: Qwen21Rope
    private let timeTextEmbed: Qwen21TimestepProjEmbeddings
    private let txtIn: Qwen21TextProjection
    private let imgIn: Qwen21Linear
    private let modulationLinear: Qwen21Linear
    private let blocks: [Qwen21TransformerBlock]
    private let normOut: Qwen21AdaLayerNormContinuous
    private let projOut: Qwen21Linear

    private static let quantGroupSize = 64
    private static let quantBits = 8

    public init(
        directory: URL,
        config: Qwen21TransformerConfig = .default,
        quantize8Bit: Bool = true
    ) throws {
        self.config = config
        self.quantize8Bit = quantize8Bit

        let shardURLs = try Self.resolveShardURLs(directory: directory)
        var dense: [String: MLXArray] = [:]
        var quant: [String: (wq: MLXArray, scales: MLXArray, biases: MLXArray?)] = [:]
        var totalKeys = 0

        for shardURL in shardURLs {
            let shardTensors = try loadArrays(url: shardURL)
            for (key, tensor) in shardTensors {
                totalKeys += 1
                let bf16 = tensor.dtype == .bfloat16 ? tensor : tensor.asType(.bfloat16)
                if quantize8Bit && Self.shouldQuantizeWeight(key: key, shape: bf16.shape) {
                    let (wq, scales, qBiases) = quantized(
                        bf16,
                        groupSize: Self.quantGroupSize,
                        bits: Self.quantBits,
                        mode: .affine
                    )
                    eval(wq, scales)
                    if let qBiases { eval(qBiases) }
                    quant[key] = (wq, scales, qBiases)
                } else {
                    eval(bf16)
                    dense[key] = bf16
                }
            }
            Memory.clearCache()
        }

        self.totalCheckpointKeyCount = totalKeys

        var usedKeys = Set<String>()
        func takeDense(_ key: String, shape: [Int]) throws -> MLXArray {
            guard let t = dense[key] else { throw WeightError.missing(key) }
            if t.shape != shape {
                throw WeightError.shape(key: key, expected: shape, got: t.shape)
            }
            usedKeys.insert(key)
            return t
        }

        func takeLinear(_ prefix: String, inFeatures: Int, outFeatures: Int) throws -> Qwen21Linear {
            let wKey = "\(prefix).weight"
            if let q = quant[wKey] {
                usedKeys.insert(wKey)
                return Qwen21Linear(
                    wq: q.wq,
                    scales: q.scales,
                    biases: q.biases,
                    groupSize: Self.quantGroupSize,
                    bits: Self.quantBits
                )
            }
            let w = try takeDense(wKey, shape: [outFeatures, inFeatures])
            return Qwen21Linear(weight: w)
        }

        let innerDim = config.innerDim
        let patchArea = config.patchSize * config.patchSize

        self.posEmbed = Qwen21Rope(theta: config.ropeTheta, axesDim: config.axesDimsRope)
        self.timeTextEmbed = Qwen21TimestepProjEmbeddings(
            linear1: try takeLinear(
                "time_text_embed.timestep_embedder.linear_1",
                inFeatures: Qwen21TimestepProjEmbeddings.timeProjDim,
                outFeatures: innerDim
            ),
            linear2: try takeLinear(
                "time_text_embed.timestep_embedder.linear_2",
                inFeatures: innerDim,
                outFeatures: innerDim
            )
        )
        self.txtIn = Qwen21TextProjection(
            textNorm: Qwen21ZeroCenterRMSNorm(
                weight: try takeDense("txt_in.text_norm.weight", shape: [config.contextInDim]),
                eps: config.eps
            ),
            inLayer: try takeLinear("txt_in.in_layer", inFeatures: config.contextInDim, outFeatures: innerDim),
            outLayer: try takeLinear("txt_in.out_layer", inFeatures: innerDim, outFeatures: innerDim)
        )
        self.imgIn = try takeLinear(
            "img_in",
            inFeatures: config.inChannels * patchArea,
            outFeatures: innerDim
        )
        self.modulationLinear = try takeLinear(
            "modulation.1",
            inFeatures: innerDim,
            outFeatures: 4 * innerDim
        )

        var loadedBlocks: [Qwen21TransformerBlock] = []
        loadedBlocks.reserveCapacity(config.numLayers)
        let mlpHidden = innerDim * config.mlpRatio
        for i in 0 ..< config.numLayers {
            let p = "transformer_blocks.\(i)"
            let attn = Qwen21Attention(
                heads: config.numAttentionHeads,
                dimHead: config.attentionHeadDim,
                toQ: try takeLinear("\(p).attn.to_q", inFeatures: innerDim, outFeatures: innerDim),
                toK: try takeLinear("\(p).attn.to_k", inFeatures: innerDim, outFeatures: innerDim),
                toV: try takeLinear("\(p).attn.to_v", inFeatures: innerDim, outFeatures: innerDim),
                toOut: try takeLinear("\(p).attn.to_out.0", inFeatures: innerDim, outFeatures: innerDim),
                normQ: Qwen21RMSNorm(
                    weight: try takeDense("\(p).attn.norm_q.weight", shape: [config.attentionHeadDim]),
                    eps: config.eps
                ),
                normK: Qwen21RMSNorm(
                    weight: try takeDense("\(p).attn.norm_k.weight", shape: [config.attentionHeadDim]),
                    eps: config.eps
                )
            )
            let mlp = Qwen21SwiGLUFeedForward(
                proj: try takeLinear("\(p).img_mlp.proj", inFeatures: innerDim, outFeatures: mlpHidden),
                out: try takeLinear("\(p).img_mlp.out", inFeatures: mlpHidden, outFeatures: innerDim),
                gateLayer: try takeLinear("\(p).img_mlp.gate_layer", inFeatures: innerDim, outFeatures: mlpHidden)
            )
            loadedBlocks.append(Qwen21TransformerBlock(eps: config.eps, attn: attn, imgMLP: mlp))
        }
        self.blocks = loadedBlocks

        self.normOut = Qwen21AdaLayerNormContinuous(
            linear: try takeLinear("norm_out.linear", inFeatures: innerDim, outFeatures: innerDim),
            eps: config.eps
        )
        self.projOut = try takeLinear(
            "proj_out",
            inFeatures: innerDim,
            outFeatures: patchArea * config.outChannels
        )

        let allLoadedKeys = Set(dense.keys).union(quant.keys)
        let unused = allLoadedKeys.subtracting(usedKeys).sorted()
        if !unused.isEmpty {
            throw WeightError.unused(unused)
        }
        self.consumedKeyCount = usedKeys.count
    }

    public func makeKVCache() -> Qwen21KVCache {
        Qwen21KVCache(numLayers: config.numLayers)
    }

    /// Standard forward pass matching `Qwen21Transformer.__call__`.
    public func callAsFunction(
        hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        timestep: MLXArray,
        imgShapes: [(t: Int, h: Int, w: Int)],
        imgMask: [Bool],
        kvCache: Qwen21KVCache? = nil,
        kvCacheMode: Qwen21KVCacheMode? = nil
    ) -> MLXArray {
        forwardWithTrace(
            hiddenStates: hiddenStates,
            encoderHiddenStates: encoderHiddenStates,
            timestep: timestep,
            imgShapes: imgShapes,
            imgMask: imgMask,
            kvCache: kvCache,
            kvCacheMode: kvCacheMode,
            recordBlocks: []
        ).out
    }

    /// Forward pass returning per-stage intermediates for parity tests.
    public func forwardWithTrace(
        hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        timestep: MLXArray,
        imgShapes: [(t: Int, h: Int, w: Int)],
        imgMask: [Bool],
        kvCache: Qwen21KVCache? = nil,
        kvCacheMode: Qwen21KVCacheMode? = nil,
        recordBlocks: Set<Int>
    ) -> Qwen21TransformerTrace {
        let hImg = imgIn(hiddenStates)
        let hTxt = txtIn(encoderHiddenStates)

        // Expand imgMask (each true slot represents 4 image tokens, each false slot represents 1 text token).
        var imagePadMask: [Bool] = []
        imagePadMask.reserveCapacity(imgMask.reduce(0) { $0 + ($1 ? 4 : 1) })
        for m in imgMask {
            if m {
                imagePadMask.append(true)
                imagePadMask.append(true)
                imagePadMask.append(true)
                imagePadMask.append(true)
            } else {
                imagePadMask.append(false)
            }
        }

        // Build unified joint sequence by interleaving contiguous text runs (from hTxt) and image runs (from hImg).
        // Shape-general: supports 0 or more condition images interspersed with text tokens before the target image.
        var chunks: [MLXArray] = []
        var imgOffset = 0
        var idx = 0
        while idx < imgMask.count {
            let isImg = imgMask[idx]
            var end = idx + 1
            while end < imgMask.count && imgMask[end] == isImg {
                end += 1
            }
            let runLen = end - idx
            if isImg {
                let tokenCount = runLen * 4
                chunks.append(hImg[0..., imgOffset ..< (imgOffset + tokenCount), 0...])
                imgOffset += tokenCount
            } else {
                chunks.append(hTxt[0..., idx ..< end, 0...])
            }
            idx = end
        }
        let jointIn = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 1)

        let (cosFull, sinFull) = posEmbed(imgShapes: imgShapes, imagePadMask: imagePadMask)

        let seqLen = imagePadMask.count
        var imgPositions: [Int] = []
        imgPositions.reserveCapacity(imgOffset)
        for (i, v) in imagePadMask.enumerated() where v {
            imgPositions.append(i)
        }

        let blockLengths = imgShapes.map { $0.t * $0.h * $0.w }
        var imageIds = Array(repeating: Int32(-1), count: seqLen)
        var posCursor = 0
        for (bIdx, bLen) in blockLengths.enumerated() {
            for _ in 0 ..< bLen {
                imageIds[imgPositions[posCursor]] = Int32(bIdx)
                posCursor += 1
            }
        }

        let targetCount = blockLengths.last ?? 0
        var targetMaskHost = Array(repeating: false, count: seqLen)
        for p in imgPositions.suffix(targetCount) {
            targetMaskHost[p] = true
        }
        let targetTokenMaskArr = MLXArray(targetMaskHost)
        let prefixLen = seqLen - targetCount

        let timestepInp: MLXArray
        var modulationMask: MLXArray?
        if config.causalCondition {
            timestepInp = concatenated([timestep, MLXArray.zeros([1], dtype: timestep.dtype)], axis: 0)
            modulationMask = targetTokenMaskArr
        } else {
            timestepInp = timestep
            modulationMask = nil
        }

        let temb = timeTextEmbed(timestepInp, dtype: hImg.dtype)
        let modulation = modulationLinear(silu(temb))

        var joint = jointIn
        var cosActive = cosFull
        var sinActive = sinFull
        let attnMask: MLXArray?

        if kvCacheMode == .cached {
            joint = joint[0..., prefixLen..., 0...]
            cosActive = cosFull[prefixLen..., 0...]
            sinActive = sinFull[prefixLen..., 0...]
            if let m = modulationMask {
                modulationMask = m[prefixLen...]
            }
            attnMask = nil
        } else {
            let qIdx = MLXArray(Int32(0) ..< Int32(seqLen)).expandedDimensions(axis: 1)
            let kvIdx = MLXArray(Int32(0) ..< Int32(seqLen)).expandedDimensions(axis: 0)
            let imageIdsArr = MLXArray(imageIds)
            let qImg = imageIdsArr.expandedDimensions(axis: 1)
            let kvImg = imageIdsArr.expandedDimensions(axis: 0)
            let sameBlock = (qImg .== kvImg) .&& (qImg .>= Int32(0))
            let causal = qIdx .>= kvIdx
            let allowed = causal .|| sameBlock
            attnMask = allowed.expandedDimensions(axes: [0, 1])
        }

        var recorded: [Int: MLXArray] = [:]
        for (i, block) in blocks.enumerated() {
            joint = block(
                joint,
                modulation: modulation,
                cos: cosActive,
                sin: sinActive,
                targetTokenMask: modulationMask,
                mask: attnMask,
                kvCache: kvCache,
                layerIndex: i,
                kvCacheMode: kvCacheMode,
                prefixLen: prefixLen
            )
            if recordBlocks.contains(i) {
                eval(joint)
                recorded[i] = joint
            }
        }

        let normed = normOut(joint, temb: temb, targetTokenMask: modulationMask)
        let out = projOut(normed)
        return Qwen21TransformerTrace(
            imgIn: hImg,
            txtIn: hTxt,
            jointIn: jointIn,
            cos: cosFull,
            sin: sinFull,
            temb: temb,
            modulation: modulation,
            blocks: recorded,
            normOut: normed,
            out: out
        )
    }

    /// Matches `Qwen21WeightDefinition.quantization_predicate`: linear weights (`ndim == 2`)
    /// whose last dimension is divisible by 64.
    private static func shouldQuantizeWeight(key: String, shape: [Int]) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2 else { return false }
        return shape[1] % quantGroupSize == 0
    }

    private static func resolveShardURLs(directory: URL) throws -> [URL] {
        let indexURL = directory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            struct ShardIndex: Decodable {
                let weight_map: [String: String]
            }
            let data = try Data(contentsOf: indexURL)
            let map = try JSONDecoder().decode(ShardIndex.self, from: data).weight_map
            return Set(map.values).sorted().map { directory.appendingPathComponent($0) }
        }
        let singleURL = directory.appendingPathComponent("diffusion_pytorch_model.safetensors")
        return [singleURL]
    }
}
