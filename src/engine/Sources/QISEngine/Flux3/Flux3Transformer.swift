import Foundation
import MLX

/// Per-stage trace outputs from `Flux3Transformer.forwardWithTrace` for parity testing.
public struct Flux3TransformerTrace {
    public let vecImage: MLXArray
    public let vecContext: MLXArray
    public let earlyImageMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let earlyImageCondMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let earlyTxtMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let singleImageMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let singleImageCondMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let singleTxtMod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    public let imgIn: MLXArray
    public let condIn: MLXArray?
    public let txtIn: MLXArray
    public let imgCos: MLXArray
    public let imgSin: MLXArray
    public let condCos: MLXArray?
    public let condSin: MLXArray?
    public let txtCos: MLXArray
    public let txtSin: MLXArray
    public let modeImgBlocks: [Int: MLXArray]
    public let modeCondBlocks: [Int: MLXArray]
    public let modeTxtBlocks: [Int: MLXArray]
    public let singleCos: MLXArray
    public let singleSin: MLXArray
    public let singleBlocks: [Int: MLXArray]
    public let normOut: MLXArray
    public let out: MLXArray
}

/// Native MLX-Swift port of `Flux3Transformer` (`mflux/models/flux3/model/flux3_transformer/flux3_transformer.py`).
///
/// Supports two loading modes via the shared `QuantizedWeightStore`:
/// - **Production 8-bit (`quantize8Bit: true`)**: loads sharded safetensors shard-by-shard,
///   quantizing every 2D linear weight whose input dimension is divisible by 64 to MLX affine
///   8-bit (group 64), matching `Flux3KleinWeightDefinition.quantization_predicate`.
/// - **Unquantized bf16 (`quantize8Bit: false`)**: keeps all weights in bfloat16 for golden parity tests.
///
/// Shape-general across `[image, optional image_cond, txt]` streams so edit / reference-image
/// conditioning can plug directly into `condHiddenStates` / `condIds` later.
public final class Flux3Transformer {
    public let config: Flux3TransformerConfig
    public let quantize8Bit: Bool
    public let consumedKeyCount: Int
    public let totalCheckpointKeyCount: Int

    private let posEmbed: Flux3PosEmbed
    private let timestepEmbedder: Flux3TimestepEmbedder
    private let targetTimestepEmbedder: Flux3TimestepEmbedder?

    private let earlyModImage: Flux3Modulation
    private let earlyModImageCond: Flux3Modulation
    private let earlyModTxt: Flux3Modulation
    private let singleModImage: Flux3Modulation
    private let singleModImageCond: Flux3Modulation
    private let singleModTxt: Flux3Modulation

    private let xEmbedderImage: QuantizedLinear
    private let xEmbedderImageCond: QuantizedLinear
    private let contextEmbedder: QuantizedLinear

    private let imageModeBlocks: [Flux3Block]
    private let imageCondModeBlocks: [Flux3Block]
    private let txtModeBlocks: [Flux3Block]
    private let singleBlocks: [Flux3Block]

    private let normOut: Flux3AdaLayerNormContinuous
    private let projOut: QuantizedLinear

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Flux3TransformerConfig = .default
    ) throws {
        let weightStore = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 }
        )
        try self.init(weightStore: weightStore, config: config, quantize8Bit: true)
    }

    public convenience init(
        directory: URL,
        config: Flux3TransformerConfig = .default,
        quantize8Bit: Bool = false,
        bits: Int = QuantizedWeightStore.defaultBits
    ) throws {
        let shardURLs = try QuantizedWeightStore.resolveShardURLs(directory: directory)
        let weightStore = try QuantizedWeightStore.loadShards(
            shardURLs: shardURLs,
            quantize8Bit: quantize8Bit,
            bits: bits,
            shouldQuantize: { key, shape in
                QuantizedWeightStore.defaultLinearPredicate(key: key, shape: shape)
            }
        )
        try self.init(weightStore: weightStore, config: config, quantize8Bit: quantize8Bit)
    }

    public init(
        weightStore: QuantizedWeightStore,
        config: Flux3TransformerConfig = .default,
        quantize8Bit: Bool = true
    ) throws {
        precondition(config.flowMap, "Only distilled flow-map FLUX 3 Image Klein is supported")
        self.config = config
        self.quantize8Bit = quantize8Bit
        self.totalCheckpointKeyCount = weightStore.totalLoadedKeys

        let innerDim = config.innerDim
        let mlpHidden = config.mlpHiddenDim

        func takeBlock(_ prefix: String) throws -> Flux3Block {
            let attn = Flux3Attention(
                heads: config.numAttentionHeads,
                dimHead: config.attentionHeadDim,
                eps: config.eps,
                toQ: try weightStore.takeLinear("\(prefix).attn.to_q", inFeatures: innerDim, outFeatures: innerDim),
                toK: try weightStore.takeLinear("\(prefix).attn.to_k", inFeatures: innerDim, outFeatures: innerDim),
                toV: try weightStore.takeLinear("\(prefix).attn.to_v", inFeatures: innerDim, outFeatures: innerDim),
                normQWeight: try weightStore.takeDense("\(prefix).attn.norm_q.weight", shape: [config.attentionHeadDim]),
                normKWeight: try weightStore.takeDense("\(prefix).attn.norm_k.weight", shape: [config.attentionHeadDim]),
                toOut: try weightStore.takeLinear("\(prefix).attn.to_out.0", inFeatures: innerDim, outFeatures: innerDim)
            )
            let ff = Flux3FeedForward(
                linearIn: try weightStore.takeLinear("\(prefix).ff.linear_in", inFeatures: innerDim, outFeatures: mlpHidden * 2),
                linearOut: try weightStore.takeLinear("\(prefix).ff.linear_out", inFeatures: mlpHidden, outFeatures: innerDim)
            )
            return Flux3Block(eps: config.eps, attn: attn, ff: ff)
        }

        func takeMod(_ prefix: String) throws -> Flux3Modulation {
            Flux3Modulation(
                linear: try weightStore.takeLinear("\(prefix).linear", inFeatures: innerDim, outFeatures: innerDim * 3)
            )
        }

        self.posEmbed = Flux3PosEmbed(theta: config.ropeTheta, axesDim: config.axesDimsRope)
        self.timestepEmbedder = Flux3TimestepEmbedder(
            inChannels: config.timestepChannels,
            linear1: try weightStore.takeLinear("timestep_embedder.linear_1", inFeatures: config.timestepChannels, outFeatures: innerDim),
            linear2: try weightStore.takeLinear("timestep_embedder.linear_2", inFeatures: innerDim, outFeatures: innerDim)
        )
        self.targetTimestepEmbedder = Flux3TimestepEmbedder(
            inChannels: config.timestepChannels,
            linear1: try weightStore.takeLinear("target_timestep_embedder.linear_1", inFeatures: config.timestepChannels, outFeatures: innerDim),
            linear2: try weightStore.takeLinear("target_timestep_embedder.linear_2", inFeatures: innerDim, outFeatures: innerDim)
        )

        self.earlyModImage = try takeMod("early_stream_modulations.image")
        self.earlyModImageCond = try takeMod("early_stream_modulations.image_cond")
        self.earlyModTxt = try takeMod("early_stream_modulations.txt")
        self.singleModImage = try takeMod("single_stream_modulations.image")
        self.singleModImageCond = try takeMod("single_stream_modulations.image_cond")
        self.singleModTxt = try takeMod("single_stream_modulations.txt")

        self.xEmbedderImage = try weightStore.takeLinear("x_embedders.image", inFeatures: config.inChannels, outFeatures: innerDim)
        self.xEmbedderImageCond = try weightStore.takeLinear("x_embedders.image_cond", inFeatures: config.condInChannels, outFeatures: innerDim)
        self.contextEmbedder = try weightStore.takeLinear("context_embedder", inFeatures: config.jointAttentionDim, outFeatures: innerDim)

        var imgBlocks: [Flux3Block] = []
        var condBlocks: [Flux3Block] = []
        var txtBlocks: [Flux3Block] = []
        imgBlocks.reserveCapacity(config.numLayers)
        condBlocks.reserveCapacity(config.numLayers)
        txtBlocks.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            imgBlocks.append(try takeBlock("mode_blocks.image.\(i)"))
            condBlocks.append(try takeBlock("mode_blocks.image_cond.\(i)"))
            txtBlocks.append(try takeBlock("txt_mode_blocks.\(i)"))
        }
        self.imageModeBlocks = imgBlocks
        self.imageCondModeBlocks = condBlocks
        self.txtModeBlocks = txtBlocks

        var sBlocks: [Flux3Block] = []
        sBlocks.reserveCapacity(config.numSingleLayers)
        for i in 0 ..< config.numSingleLayers {
            sBlocks.append(try takeBlock("single_transformer_blocks.\(i)"))
        }
        self.singleBlocks = sBlocks

        self.normOut = Flux3AdaLayerNormContinuous(
            linear: try weightStore.takeLinear("norm_out.linear", inFeatures: innerDim, outFeatures: innerDim * 2),
            eps: config.eps
        )
        self.projOut = try weightStore.takeLinear("proj_out", inFeatures: innerDim, outFeatures: config.inChannels)

        self.consumedKeyCount = try weightStore.finish()
    }

    public func callAsFunction(
        hiddenStates: MLXArray,
        imgIds: MLXArray,
        encoderHiddenStates: MLXArray,
        txtIds: MLXArray,
        timestep: MLXArray,
        targetTimestep: MLXArray,
        condHiddenStates: MLXArray? = nil,
        condIds: MLXArray? = nil
    ) -> MLXArray {
        forwardWithTrace(
            hiddenStates: hiddenStates,
            imgIds: imgIds,
            encoderHiddenStates: encoderHiddenStates,
            txtIds: txtIds,
            timestep: timestep,
            targetTimestep: targetTimestep,
            condHiddenStates: condHiddenStates,
            condIds: condIds,
            recordEarlyBlocks: [],
            recordSingleBlocks: []
        ).out
    }

    public func forwardWithTrace(
        hiddenStates: MLXArray,
        imgIds: MLXArray,
        encoderHiddenStates: MLXArray,
        txtIds: MLXArray,
        timestep: MLXArray,
        targetTimestep: MLXArray,
        condHiddenStates: MLXArray? = nil,
        condIds: MLXArray? = nil,
        recordEarlyBlocks: Set<Int>,
        recordSingleBlocks: Set<Int>
    ) -> Flux3TransformerTrace {
        let numImage = hiddenStates.dim(1)
        let hasCond = condHiddenStates != nil && condHiddenStates!.dim(1) > 0

        var vecImage = timestepEmbedder(timestep)
        var vecContext = timestepEmbedder(MLXArray.zeros(like: timestep))
        if let targetEmbedder = targetTimestepEmbedder {
            let target = targetEmbedder(targetTimestep)
            vecImage = vecImage + target
            vecContext = vecContext + target
        }

        let earlyImg = earlyModImage(vecImage)
        let earlyCond = earlyModImageCond(vecContext)
        let earlyTxt = earlyModTxt(vecContext)
        let singleImg = singleModImage(vecImage)
        let singleCond = singleModImageCond(vecContext)
        let singleTxt = singleModTxt(vecContext)

        var imgStream = xEmbedderImage(hiddenStates.asType(.bfloat16))
        let imgIn = imgStream
        var condStream: MLXArray? = nil
        if hasCond, let condH = condHiddenStates {
            condStream = xEmbedderImageCond(condH.asType(.bfloat16))
        }
        let condIn = condStream
        var txtStream = contextEmbedder(encoderHiddenStates.asType(.bfloat16))
        let txtIn = txtStream

        let imgRotary = posEmbed(imgIds)
        let condRotary = (hasCond && condIds != nil) ? posEmbed(condIds!) : nil
        let txtRotary = posEmbed(txtIds)

        var recordedModeImg: [Int: MLXArray] = [:]
        var recordedModeCond: [Int: MLXArray] = [:]
        var recordedModeTxt: [Int: MLXArray] = [:]
        for d in 0 ..< config.numLayers {
            imgStream = imageModeBlocks[d](imgStream, rotaryEmb: imgRotary, mod: earlyImg)
            if hasCond, let cs = condStream, let cr = condRotary {
                condStream = imageCondModeBlocks[d](cs, rotaryEmb: cr, mod: earlyCond)
            }
            txtStream = txtModeBlocks[d](txtStream, rotaryEmb: txtRotary, mod: earlyTxt)
            if recordEarlyBlocks.contains(d) {
                eval(imgStream, txtStream)
                recordedModeImg[d] = imgStream
                recordedModeTxt[d] = txtStream
                if let cs = condStream {
                    eval(cs)
                    recordedModeCond[d] = cs
                }
            }
        }

        // Concatenate active streams in canonical order: [image, (image_cond), txt]
        var streamList: [MLXArray] = [imgStream]
        var idList: [MLXArray] = [imgIds]
        var modList: [(shift: MLXArray, scale: MLXArray, gate: MLXArray)] = [singleImg]
        if hasCond, let cs = condStream, let cIds = condIds {
            streamList.append(cs)
            idList.append(cIds)
            modList.append(singleCond)
        }
        streamList.append(txtStream)
        idList.append(txtIds)
        modList.append(singleTxt)

        var x = concatenated(streamList, axis: 1)
        let singleRotary = posEmbed(concatenated(idList, axis: 0))

        let batch = x.dim(0)
        let hiddenDim = x.dim(2)
        let shiftParts = zip(streamList, modList).map { s, m in
            broadcast(m.shift, to: [batch, s.dim(1), hiddenDim])
        }
        let scaleParts = zip(streamList, modList).map { s, m in
            broadcast(m.scale, to: [batch, s.dim(1), hiddenDim])
        }
        let gateParts = zip(streamList, modList).map { s, m in
            broadcast(m.gate, to: [batch, s.dim(1), hiddenDim])
        }
        let singleMod = (
            shift: concatenated(shiftParts, axis: 1),
            scale: concatenated(scaleParts, axis: 1),
            gate: concatenated(gateParts, axis: 1)
        )

        var recordedSingle: [Int: MLXArray] = [:]
        for (i, block) in singleBlocks.enumerated() {
            x = block(x, rotaryEmb: singleRotary, mod: singleMod)
            if recordSingleBlocks.contains(i) {
                eval(x)
                recordedSingle[i] = x
            }
        }

        let normed = normOut(x[0..., 0 ..< numImage, 0...], conditioning: vecImage)
        let out = projOut(normed)
        return Flux3TransformerTrace(
            vecImage: vecImage,
            vecContext: vecContext,
            earlyImageMod: earlyImg,
            earlyImageCondMod: earlyCond,
            earlyTxtMod: earlyTxt,
            singleImageMod: singleImg,
            singleImageCondMod: singleCond,
            singleTxtMod: singleTxt,
            imgIn: imgIn,
            condIn: condIn,
            txtIn: txtIn,
            imgCos: imgRotary.cos,
            imgSin: imgRotary.sin,
            condCos: condRotary?.cos,
            condSin: condRotary?.sin,
            txtCos: txtRotary.cos,
            txtSin: txtRotary.sin,
            modeImgBlocks: recordedModeImg,
            modeCondBlocks: recordedModeCond,
            modeTxtBlocks: recordedModeTxt,
            singleCos: singleRotary.cos,
            singleSin: singleRotary.sin,
            singleBlocks: recordedSingle,
            normOut: normed,
            out: out
        )
    }
}
