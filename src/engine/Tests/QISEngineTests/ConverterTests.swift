import Foundation
import MLX
import XCTest
@testable import QISEngine

final class ConverterTests: XCTestCase {
    private var tempDir: URL!

    override func invokeTest() {
        TestSupport.runOnConfiguredDevice { super.invokeTest() }
    }

    override func setUpWithError() throws {
        TestSupport.configureMetalLib()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-converter-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    /// Writes a safetensors file with explicit dtype control (including `F8_E4M3`).
    private func writeSyntheticSafetensors(
        to url: URL,
        entries: [(name: String, dtype: SafetensorsDType, array: MLXArray)]
    ) throws {
        let planned = entries.map {
            PlannedOutputTensor(name: $0.name, dtype: $0.dtype, shape: $0.array.shape)
        }
        // For F8_E4M3, SafetensorsSingleShardWriter expects dtype matching array.dtype;
        // build the header directly so we can write F8_E4M3 raw bytes cleanly.
        var headerDict: [String: Any] = [:]
        var offset: Int64 = 0
        for p in planned {
            let end = offset + p.byteCount
            headerDict[p.name] = [
                "dtype": p.dtype.rawValue,
                "shape": p.shape,
                "data_offsets": [offset, end],
            ] as [String: Any]
            offset = end
        }
        var headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        let rem = headerJSON.count % 8
        if rem != 0 {
            headerJSON.append(contentsOf: repeatElement(UInt8(0x20), count: 8 - rem))
        }
        var fileData = Data()
        var lenLE = UInt64(headerJSON.count).littleEndian
        fileData.append(Data(bytes: &lenLE, count: 8))
        fileData.append(headerJSON)
        for (_, _, arr) in entries {
            eval(arr)
            fileData.append(arr.asData(access: .copy).data)
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fileData.write(to: url)
    }

    func testSyntheticSafetensorsRoundTripAllBits() throws {
        MLXRandom.seed(1234)
        let wq = MLXRandom.normal([128, 256]).asType(.bfloat16)
        let wo = MLXRandom.normal([64, 128]).asType(.float32)  // f32 input -> quantized
        let woBias = MLXRandom.normal([64]).asType(.bfloat16)
        let oddProj = MLXRandom.normal([1, 12]).asType(.bfloat16)  // odd dim (12 % 64 != 0)
        let firstW = MLXRandom.normal([128, 64]).asType(.bfloat16) // excluded by krea2 predicate
        let normScale = MLXRandom.normal([128]).asType(.bfloat16)

        let srcURL = tempDir.appendingPathComponent("src.safetensors")
        try writeSyntheticSafetensors(to: srcURL, entries: [
            ("blocks.0.attn.wq.weight", .bf16, wq),
            ("blocks.0.attn.wo.weight", .f32, wo),
            ("blocks.0.attn.wo.bias", .bf16, woBias),
            ("txtfusion.projector.weight", .bf16, oddProj),
            ("first.weight", .bf16, firstW),
            ("blocks.0.prenorm.scale", .bf16, normScale),
        ])

        let x256 = MLXRandom.normal([2, 256]).asType(.bfloat16)
        let x128 = MLXRandom.normal([2, 128]).asType(.bfloat16)
        eval(wq, wo, woBias, oddProj, firstW, normScale, x256, x128)

        for bits in [8, 6, 4] {
            let outDir = tempDir.appendingPathComponent("out-q\(bits)", isDirectory: true)
            var bytesWritten: Int64 = 0
            var progressCount = 0
            let manifest = try QISModelConverter.convertSafetensorsComponent(
                componentName: "transformer",
                inputShardURLs: [srcURL],
                outputDirectory: outDir,
                relativeDirectoryPrefix: "transformer",
                baseFilename: "diffusion_pytorch_model",
                bits: bits,
                groupSize: 64,
                maxShardBytes: 20_000, // Force multi-shard output for 8, 6, and 4 bits
                shouldQuantize: { key, shape in
                    QISQuantizationPredicate.shouldQuantize(
                        family: .krea2,
                        component: .transformer,
                        key: key,
                        shape: shape,
                        groupSize: 64
                    )
                },
                bytesWrittenSoFar: &bytesWritten,
                onProgress: { prog in
                    progressCount += 1
                    XCTAssertEqual(prog.component, "transformer")
                    XCTAssertEqual(prog.tensors, 6)
                    XCTAssertLessThanOrEqual(prog.tensor, prog.tensors)
                }
            )
            XCTAssertEqual(progressCount, 6)
            XCTAssertTrue(manifest.quantized)
            XCTAssertEqual(manifest.bits, bits)

            let shardFiles = manifest.files.filter { $0.path.hasSuffix(".safetensors") }
            XCTAssertGreaterThan(shardFiles.count, 1, "expected multi-shard split for bits=\(bits)")

            // Verify every file's SHA-256 and byte count on disk matches manifest.
            for f in manifest.files {
                let filename = URL(fileURLWithPath: f.path).lastPathComponent
                let diskURL = outDir.appendingPathComponent(filename)
                let (diskBytes, diskSHA) = try sha256OfFile(at: diskURL)
                XCTAssertEqual(diskBytes, f.bytes, "byte count mismatch for \(f.path)")
                XCTAssertEqual(diskSHA, f.sha256, "SHA-256 mismatch for \(f.path)")
            }

            // Reload via QuantizedWeightStore.loadPrequantizedShards and compare bit-for-bit.
            let shardURLs = try QuantizedWeightStore.resolveShardURLs(directory: outDir)
            let store = try QuantizedWeightStore.loadPrequantizedShards(
                shardURLs: shardURLs,
                bits: bits,
                groupSize: 64
            )

            let loadedWQ = try store.takeLinear("blocks.0.attn.wq", inFeatures: 256, outFeatures: 128)
            let loadedWO = try store.takeLinear("blocks.0.attn.wo", inFeatures: 128, outFeatures: 64, hasBias: true)
            let loadedOdd = try store.takeDense("txtfusion.projector.weight", shape: [1, 12])
            let loadedFirst = try store.takeDense("first.weight", shape: [128, 64])
            let loadedNorm = try store.takeDense("blocks.0.prenorm.scale", shape: [128])
            _ = try store.finish()

            // Reference using QISQuantizationPredicate.quantizeWeight directly.
            let (refWQ, refWQS, refWQB) = QISQuantizationPredicate.quantizeWeight(wq, bits: bits, groupSize: 64)
            let refWQLinear = QuantizedLinear(wq: refWQ, scales: refWQS, qBiases: refWQB, groupSize: 64, bits: bits)
            let (refWO, refWOS, refWOB) = QISQuantizationPredicate.quantizeWeight(wo, bits: bits, groupSize: 64)
            let refWOLinear = QuantizedLinear(wq: refWO, scales: refWOS, qBiases: refWOB, linearBias: woBias, groupSize: 64, bits: bits)

            let yWQ = loadedWQ(x256)
            let yWQRef = refWQLinear(x256)
            let yWO = loadedWO(x128)
            let yWORef = refWOLinear(x128)
            eval(yWQ, yWQRef, yWO, yWORef, loadedOdd, loadedFirst, loadedNorm)

            XCTAssertEqual(relL2(yWQ, yWQRef), 0.0, "wq not bit-identical at bits=\(bits)")
            XCTAssertEqual(relL2(yWO, yWORef), 0.0, "wo not bit-identical at bits=\(bits)")
            XCTAssertEqual(relL2(loadedOdd, oddProj), 0.0)
            XCTAssertEqual(relL2(loadedFirst, firstW), 0.0)
            XCTAssertEqual(relL2(loadedNorm, normScale), 0.0)
        }
    }

    func testSyntheticFP8RoundTrip() throws {
        MLXRandom.seed(5678)
        let qkvFP8 = MLXRandom.randInt(low: 0, high: 120, [128, 256]).asType(.uint8)
        let qkvScale = MLXArray.ones([128], dtype: .float32) * Float(0.25)
        let inProjFP8 = MLXRandom.randInt(low: 0, high: 120, [64, 128]).asType(.uint8)
        let inProjScale = MLXArray.ones([64], dtype: .float32) * Float(0.5)
        let embedInd = MLXRandom.normal([2, 128]).asType(.bfloat16)

        let srcURL = tempDir.appendingPathComponent("fp8.safetensors")
        try writeSyntheticSafetensors(to: srcURL, entries: [
            ("layers.0.attention.qkv.weight", .f8E4M3, qkvFP8),
            ("layers.0.attention.qkv.weight_scale", .f32, qkvScale),
            ("input_proj.weight", .f8E4M3, inProjFP8),
            ("input_proj.weight_scale", .f32, inProjScale),
            ("embed_image_indicator.weight", .bf16, embedInd),
        ])

        let outDir = tempDir.appendingPathComponent("fp8-out-q8", isDirectory: true)
        var bytesWritten: Int64 = 0
        _ = try QISModelConverter.convertSafetensorsComponent(
            componentName: "transformer",
            inputShardURLs: [srcURL],
            outputDirectory: outDir,
            relativeDirectoryPrefix: "transformer",
            baseFilename: "diffusion_pytorch_model",
            bits: 8,
            groupSize: 64,
            isFP8Source: true,
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(
                    family: .ideogram4,
                    component: .transformer,
                    key: key,
                    shape: shape,
                    groupSize: 64
                )
            },
            denseTargetDType: { key, orig in
                QISQuantizationPredicate.denseTargetDType(
                    family: .ideogram4,
                    component: .transformer,
                    key: key,
                    originalDType: orig
                )
            },
            bytesWrittenSoFar: &bytesWritten
        )

        let shardURLs = try QuantizedWeightStore.resolveShardURLs(directory: outDir)
        let store = try QuantizedWeightStore.loadPrequantizedShards(shardURLs: shardURLs, bits: 8, groupSize: 64)
        let loadedQKV = try store.takeLinear("layers.0.attention.qkv", inFeatures: 256, outFeatures: 128)
        let loadedInProj = try store.takeLinear("input_proj", inFeatures: 128, outFeatures: 64)
        let loadedEmbed = try store.takeDense("embed_image_indicator.weight", shape: [2, 128])
        // Confirms `.weight_scale` keys were consumed and not emitted.
        _ = try store.finish()

        let x256 = MLXRandom.normal([2, 256]).asType(.bfloat16)
        let x128 = MLXRandom.normal([2, 128]).asType(.bfloat16)
        let deqQKV = QISQuantizationPredicate.dequantizeFP8(weight: qkvFP8, weightScale: qkvScale)
        let (rq, rs, rb) = QISQuantizationPredicate.quantizeWeight(deqQKV, bits: 8, groupSize: 64)
        let refQKV = QuantizedLinear(wq: rq, scales: rs, qBiases: rb, groupSize: 64, bits: 8)
        let deqInProj = QISQuantizationPredicate.dequantizeFP8(weight: inProjFP8, weightScale: inProjScale)
        let refInProj = QuantizedLinear(weight: deqInProj)

        let y1 = loadedQKV(x256)
        let y1Ref = refQKV(x256)
        let y2 = loadedInProj(x128)
        let y2Ref = refInProj(x128)
        eval(y1, y1Ref, y2, y2Ref, loadedEmbed)

        XCTAssertEqual(relL2(y1, y1Ref), 0.0)
        XCTAssertEqual(relL2(y2, y2Ref), 0.0)
        XCTAssertEqual(relL2(loadedEmbed, embedInd), 0.0)
    }

    func testCancelMidWayLeavesNothing() throws {
        // Create a tiny synthetic krea2 snapshot layout.
        let snap = tempDir.appendingPathComponent("synth-krea2", isDirectory: true)
        let w = MLXRandom.normal([64, 128]).asType(.bfloat16)
        let emb = MLXRandom.normal([16, 64]).asType(.bfloat16)
        try writeSyntheticSafetensors(to: snap.appendingPathComponent("text_encoder/model.safetensors"), entries: [
            ("embed_tokens.weight", .bf16, emb),
            ("layers.0.self_attn.q_proj.weight", .bf16, w),
            ("layers.0.self_attn.k_proj.weight", .bf16, w),
            ("layers.0.self_attn.v_proj.weight", .bf16, w),
        ])
        try writeSyntheticSafetensors(to: snap.appendingPathComponent("turbo.safetensors"), entries: [
            ("blocks.0.attn.wq.weight", .bf16, w),
        ])
        try writeSyntheticSafetensors(to: snap.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"), entries: [
            ("conv.weight", .bf16, w),
        ])
        let tokDir = snap.appendingPathComponent("tokenizer", isDirectory: true)
        try FileManager.default.createDirectory(at: tokDir, withIntermediateDirectories: true)
        try "{}".write(to: tokDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: tokDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)

        let outDir = tempDir.appendingPathComponent("cancelled-out", isDirectory: true)
        let partialDir = URL(fileURLWithPath: outDir.path + ".partial", isDirectory: true)

        var seenTensors = 0
        XCTAssertThrowsError(
            try QISModelConverter.convert(
                family: .krea2,
                source: QISConvertSource(root: snap),
                bits: 8,
                out: outDir,
                shouldCancel: { seenTensors >= 2 },
                onProgress: { _ in seenTensors += 1 }
            )
        ) { error in
            XCTAssertTrue(error is QISCancelled, "expected QISCancelled, got \(error)")
        }

        XCTAssertFalse(FileManager.default.fileExists(atPath: outDir.path), "output dir must not exist after cancel")
        XCTAssertFalse(FileManager.default.fileExists(atPath: partialDir.path), "partial dir must be removed after cancel")
    }

    func testPeakMemoryBoundStreaming() throws {
        // 8 tensors × [1024, 4096] bf16 = 8 MB each (64 MB total).
        let rows = 1024
        let cols = 4096
        let tensorBytes = rows * cols * 2
        let srcURL = tempDir.appendingPathComponent("mem-src.safetensors")
        var entries: [(String, SafetensorsDType, MLXArray)] = []
        for i in 0 ..< 8 {
            let t = MLXRandom.normal([rows, cols]).asType(.bfloat16)
            eval(t)
            entries.append(("blocks.\(i).attn.wq.weight", .bf16, t))
        }
        try writeSyntheticSafetensors(to: srcURL, entries: entries)
        entries.removeAll()
        Memory.clearCache()

        Memory.peakMemory = 0
        var bytesWritten: Int64 = 0
        let outDir = tempDir.appendingPathComponent("mem-out", isDirectory: true)
        _ = try QISModelConverter.convertSafetensorsComponent(
            componentName: "transformer",
            inputShardURLs: [srcURL],
            outputDirectory: outDir,
            relativeDirectoryPrefix: "transformer",
            baseFilename: "diffusion_pytorch_model",
            bits: 8,
            groupSize: 64,
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(family: .krea2, component: .transformer, key: key, shape: shape)
            },
            bytesWrittenSoFar: &bytesWritten
        )

        let peak = Memory.peakMemory
        let maxAllowed = 4_000_000_000 + tensorBytes
        XCTAssertLessThan(peak, maxAllowed, "streaming conversion peak \(peak) exceeded bound \(maxAllowed)")
        // Tighter sanity check for this 64 MB synthetic fixture (< 256 MB).
        XCTAssertLessThan(peak, 256_000_000, "streaming conversion peak \(peak) unexpectedly high for 8 MB tensors")
    }

    /// Verifies that Krea 2 loaded from a converted q8 directory is bit-identical to at-load q8
    /// quantization using `QISQuantizationPredicate.quantizeWeight` at 512x512.
    func testBitIdenticalConvertedVsAtLoadKrea2At512() throws {
        // The dev scratch conversion, or the one the installed app made in the user's models folder.
        let convertedDir = ["$QUANTUM_DEV_DATA/QIS/converted/krea2/q8", "$QUANTUM_DEV_DATA/QIS/models/krea-2-turbo/q8"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
            .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("qis-model.json").path) }
            ?? URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/krea2/q8", isDirectory: true)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: convertedDir.appendingPathComponent(QISModelManifest.filename).path),
            "Converted Krea 2 q8 not present at \(convertedDir.path)"
        )
        let snap = TestPaths.snapshotRoot
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: snap.appendingPathComponent("turbo.safetensors").path),
            "Original Krea 2 snapshot missing"
        )

        let prompt = "a red ceramic mug on a wooden table, studio lighting"
        let seed: UInt64 = 42
        let steps = 4

        // 1. Run converted q8 pipeline.
        let model = try ConvertedOutput(directory: convertedDir).model(.krea2)
        let convPipeline = Krea2Pipeline(converted: model)
        var convDecoded: MLXArray?
        try convPipeline.generate(prompt: prompt, width: 512, height: 512, steps: steps, seeds: [seed]) { _, _, decoded, _ in
            convDecoded = decoded
            eval(decoded)
        }
        let yConv = try XCTUnwrap(convDecoded)
        Memory.clearCache()

        // 2. Run at-load q8 pipeline (reusing QISQuantizationPredicate.quantizeWeight).
        let paths = Krea2ModelPaths(snapshotRoot: snap)
        let teStore = try QuantizedWeightStore.loadShards(
            shardURLs: [paths.textEncoderURL],
            quantize8Bit: true,
            groupSize: 64,
            bits: 8,
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(family: .krea2, component: .textEncoder, key: key, shape: shape)
            }
        )
        let te = try Qwen3TextEncoder(quantizedStore: teStore, config: .krea2)
        try teStore.finish()
        let cond = try Krea2TextConditioner(tokenizerDirectory: paths.tokenizerDirectory, encoder: te)

        let trStore = try QuantizedWeightStore.loadShards(
            shardURLs: [paths.transformerURL],
            quantize8Bit: true,
            groupSize: 64,
            bits: 8,
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(family: .krea2, component: .transformer, key: key, shape: shape)
            }
        )
        let tr = try Krea2Transformer(quantizedStore: trStore)
        try trStore.finish()

        let atLoadPipeline = Krea2Pipeline(paths: paths, conditioner: cond, transformer: tr)
        var atLoadDecoded: MLXArray?
        try atLoadPipeline.generate(prompt: prompt, width: 512, height: 512, steps: steps, seeds: [seed]) { _, _, decoded, _ in
            atLoadDecoded = decoded
            eval(decoded)
        }
        let yAtLoad = try XCTUnwrap(atLoadDecoded)

        let rel = relL2(yConv, yAtLoad)
        let maxAbs = maxAbs(yConv, yAtLoad)
        print("[parity] Krea 2 512x512 converted q8 vs at-load q8: relL2=\(rel) maxAbs=\(maxAbs)")
        XCTAssertEqual(rel, 0.0, "Krea 2 converted q8 must be bit-identical to at-load q8")
        XCTAssertEqual(maxAbs, 0.0, "Krea 2 converted q8 must be bit-identical to at-load q8")
    }

    /// Verifies that Qwen-Image 2.1 loaded from a converted q8 directory is bit-identical to at-load q8
    /// quantization using `QISQuantizationPredicate.quantizeWeight` at 512x512.
    func testBitIdenticalConvertedVsAtLoadQwen21At512() throws {
        let convertedDir = ["$QUANTUM_DEV_DATA/QIS/converted/qwen21/q8", "$QUANTUM_DEV_DATA/QIS/models/qwen-image-2.1/q8"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
            .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("qis-model.json").path) }
            ?? URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/qwen21/q8", isDirectory: true)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: convertedDir.appendingPathComponent(QISModelManifest.filename).path),
            "Converted Qwen 2.1 q8 not present at \(convertedDir.path)"
        )
        let paths = try TestPaths.requireQwen21Paths()

        let prompt = "a red ceramic mug on a wooden table, studio lighting"
        let seed: UInt64 = 42
        let steps = 4

        // 1. Run converted q8 pipeline.
        let model = try ConvertedOutput(directory: convertedDir).model(.qwen21)
        let convPipeline = Qwen21Pipeline(converted: model)
        var convDecoded: MLXArray?
        try convPipeline.generate(prompt: prompt, width: 512, height: 512, steps: steps, guidance: 1.0, seeds: [seed]) { _, _, decoded, _ in
            convDecoded = decoded
            eval(decoded)
        }
        let yConv = try XCTUnwrap(convDecoded)
        Memory.clearCache()

        // 2. Run at-load q8 pipeline (reusing QISQuantizationPredicate.quantizeWeight).
        let teShards = try QuantizedWeightStore.resolveShardURLs(
            directory: paths.textEncoderDirectory,
            indexFilename: "model.safetensors.index.json",
            singleFilename: "model.safetensors"
        )
        let tePrefix = "model.language_model."
        let teStore = try QuantizedWeightStore.loadShards(
            shardURLs: teShards,
            quantize8Bit: true,
            groupSize: 64,
            bits: 8,
            isKeyNeeded: { Qwen3TextEncoder.isNeededKey($0, prefix: tePrefix, config: .qwen21) },
            shouldQuantize: { key, shape in
                QISQuantizationPredicate.shouldQuantize(family: .qwen21, component: .textEncoder, key: key, shape: shape)
            }
        )
        let te = try Qwen3TextEncoder(quantizedStore: teStore, config: .qwen21)
        try teStore.finish()
        let cond = try Qwen21Conditioner(processorDirectory: paths.processorDirectory, encoder: te)

        let tr = try Qwen21Transformer(directory: paths.transformerDirectory, quantize8Bit: true, bits: 8)
        let atLoadPipeline = Qwen21Pipeline(paths: paths, quantize8Bit: true, conditioner: cond, transformer: tr)
        var atLoadDecoded: MLXArray?
        try atLoadPipeline.generate(prompt: prompt, width: 512, height: 512, steps: steps, guidance: 1.0, seeds: [seed]) { _, _, decoded, _ in
            atLoadDecoded = decoded
            eval(decoded)
        }
        let yAtLoad = try XCTUnwrap(atLoadDecoded)

        let rel = relL2(yConv, yAtLoad)
        let maxAbs = maxAbs(yConv, yAtLoad)
        print("[parity] Qwen 2.1 512x512 converted q8 vs at-load q8: relL2=\(rel) maxAbs=\(maxAbs)")
        XCTAssertEqual(rel, 0.0, "Qwen 2.1 converted q8 must be bit-identical to at-load q8")
        XCTAssertEqual(maxAbs, 0.0, "Qwen 2.1 converted q8 must be bit-identical to at-load q8")
    }
}
