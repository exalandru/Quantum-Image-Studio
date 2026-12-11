import Foundation
import MLX
import MLXRandom
import XCTest
import QISTestSupport
@testable import QISEngine

/// Wan converter widths: q8, q6, q4 from one synthetic DiT source (same tensors quantized at every width, same predicate), no weights needed.
final class WanConverterBitsTests: XCTestCase {
    override func invokeTest() { TestSupport.runOnConfiguredDevice { super.invokeTest() } }
    override class func setUp() { TestSupport.configureMetalLib() }

    func makeSource(_ dir: URL) throws -> (URL, [String: MLXArray]) {
        MLXRandom.seed(7)
        let t: [String: MLXArray] = [
            "blocks.0.self_attn.q.weight": MLXRandom.normal([128, 192]).asType(.bfloat16),
            "blocks.0.ffn.2.weight": MLXRandom.normal([96, 256]).asType(.bfloat16),
            "text_embedding.0.weight": MLXRandom.normal([128, 64]).asType(.bfloat16),
            "blocks.0.self_attn.norm_q.weight": MLXRandom.normal([192]).asType(.bfloat16),
            "blocks.0.modulation": MLXRandom.normal([1, 6, 128]),
            "head.head.weight": MLXRandom.normal([64, 128]).asType(.bfloat16),
            "time_embedding.0.weight": MLXRandom.normal([128, 64]),
        ]
        for k in t.keys { eval(t[k]!) }
        let planned = try t.keys.sorted().map { try PlannedOutputTensor(name: $0, dtype: SafetensorsDType.from(mlxDType: t[$0]!.dtype), shape: t[$0]!.shape) }
        let url = dir.appendingPathComponent("src.safetensors")
        let w = try SafetensorsSingleShardWriter(url: url, plannedTensors: planned)
        for p in planned { try w.append(name: p.name, array: t[p.name]!) }
        _ = try w.finalize()
        return (url, t)
    }

    func testWidthsAndExclusions() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("wan-bits-\(getpid())", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let (src, t) = try makeSource(tmp)
        var errs: [Int: Float] = [:]
        for bits in [8, 6, 4] {
            let out = tmp.appendingPathComponent("q\(bits)/transformer", isDirectory: true)
            var o = WanConverter.Options(source: src, component: "transformer", outDir: out)
            o.bits = bits
            let r = try WanConverter.convertFile(o)
            XCTAssertEqual(r.quantized, 3, "q\(bits): the two block Linears and text_embedding.0")
            let shard = try SafetensorsReader(url: out.appendingPathComponent("model-00001.safetensors"))
            XCTAssertEqual(shard.metadata["qis_bits"], "\(bits)")
            XCTAssertEqual(shard.metadata["qis_group_size"], "64")
            for (k, inDim, outDim) in [("blocks.0.self_attn.q", 192, 128), ("blocks.0.ffn.2", 256, 96), ("text_embedding.0", 64, 128)] {
                XCTAssertEqual(shard.tensors[k + ".weight"]?.shape, [outDim, inDim * bits / 32], "q\(bits) \(k) packed shape")
                XCTAssertEqual(shard.tensors[k + ".scales"]?.shape, [outDim, inDim / 64])
                XCTAssertEqual(shard.tensors[k + ".biases"]?.shape, [outDim, inDim / 64])
            }
            // untouched tensors are byte-equal to the source at every width
            for k in ["head.head.weight", "time_embedding.0.weight", "blocks.0.modulation", "blocks.0.self_attn.norm_q.weight"] {
                let got = try shard.readTensor(k)
                XCTAssertEqual(got.dtype, t[k]!.dtype, k)
                XCTAssertTrue(allClose(got, t[k]!, rtol: 0, atol: 0).item(Bool.self), "\(k) changed at q\(bits)")
            }
            // the engine's width rule (WanLinear): bits = packedCols * 32 / (scaleCols * 64); dequantized error shrinks with width
            let w = try shard.readTensor("blocks.0.self_attn.q.weight"), sc = try shard.readTensor("blocks.0.self_attn.q.scales"), bi = try shard.readTensor("blocks.0.self_attn.q.biases")
            XCTAssertEqual(w.dim(1) * 32 / (sc.dim(1) * 64), bits)
            let d = dequantized(w, scales: sc, biases: bi, groupSize: 64, bits: bits).asType(.float32)
            errs[bits] = abs(d - t["blocks.0.self_attn.q.weight"]!.asType(.float32)).mean().item(Float.self)
            // manifest: model + component widths come from the shards
            try FileManager.default.createDirectory(at: out.deletingLastPathComponent().appendingPathComponent("vae"), withIntermediateDirectories: true)
            let vz = MLXArray.zeros([4, 4], dtype: .float32); eval(vz)
            let vw = try SafetensorsSingleShardWriter(url: out.deletingLastPathComponent().appendingPathComponent("vae/v.safetensors"),
                                                      plannedTensors: [try PlannedOutputTensor(name: "z", dtype: .f32, shape: [4, 4])])
            try vw.append(name: "z", array: vz); _ = try vw.finalize()
            let m = try WanConverter.writeManifest(modelDir: out.deletingLastPathComponent(), modelId: "wan-test-q\(bits)", sourceRepo: "x/y", sourceRevision: "r")
            XCTAssertEqual(m.bits, bits)
            XCTAssertEqual(m.components["transformer"]?.bits, bits)
            XCTAssertNil(m.components["vae"]?.bits)
        }
        XCTAssertLessThan(errs[8]!, errs[6]!)
        XCTAssertLessThan(errs[6]!, errs[4]!)
    }

    func testRefusesOtherWidths() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("wan-bits2-\(getpid())", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let (src, _) = try makeSource(tmp)
        for bits in [2, 3, 5, 16] {
            var o = WanConverter.Options(source: src, component: "transformer", outDir: tmp.appendingPathComponent("o\(bits)"))
            o.bits = bits
            XCTAssertThrowsError(try WanConverter.convertFile(o), "q\(bits)")
        }
    }
}
