import MLX
import XCTest
@testable import QISEngine

/// umT5-XXL encoder against the official code (`wan/modules/t5.py`, fp32 CPU). Tolerances come from the measured fp32-vs-fp64 sensitivity of
/// the OFFICIAL encoder on the same inputs (final output relL2 3.8e-6 / 3.9e-6, max abs 5.6e-6 / 7.2e-6, `capture-t5.log`): a port in fp32 may not
/// be farther from the official fp32 than a few times what fp32 itself is from the exact result.
final class WanUMT5ParityTests: WanTestCase {
    static let relBound: Float = 2.0e-5

    private func ids(_ name: String) throws -> [Int32] {
        let ids = try WanTestSupport.golden("t5", "\(name)_ids").asType(.int32).reshaped(-1)
        let mask = try WanTestSupport.golden("t5", "\(name)_mask").asType(.int32).reshaped(-1)
        let n = Int(mask.sum().item(Int32.self))
        return ids[0..<n].asArray(Int32.self)
    }

    func testBucketTableMatchesOfficial() throws {
        let want = try WanTestSupport.golden("t5", "bucket512").asType(.int32)
        let got = MLXArray(UMT5Encoder.bucketTable(512, buckets: 32, maxDist: 128), [512, 512])
        XCTAssertEqual((got .!= want).sum().item(Int.self), 0)
    }

    /// Dense bf16 weights, fp32 compute, first 12 layers (22 GB for 24): the math of the port without any quantization.
    func testDenseFP32First12LayersMatchOfficialOnShippedWeights() throws {
        let url = try WanTestPaths.require(WanTestPaths.umt5Original, "umT5 bf16 safetensors (tools/goldens/wan_pth_to_safetensors.py)")
        var cfg = UMT5Config.xxl
        cfg.layers = 12
        let w = try LTXWeights.load(url: url, keep: { k in !k.hasPrefix("blocks.") || (Int(k.split(separator: ".")[1]).map { $0 < 12 } ?? false) })
        let enc = try UMT5Encoder(weights: w, config: cfg, dtype: .float32)
        for name in ["fox", "neg"] {
            let tokens = try ids(name)
            let (_, taps) = enc.encode(tokens, taps: [0, 11])
            let n = tokens.count
            parity("dense hidden0 \(name)", taps[0]!, try WanTestSupport.golden("t5", "\(name)_hidden0_f32")[0..<n], rel: Self.relBound)
            parity("dense hidden11 \(name)", taps[11]!, try WanTestSupport.golden("t5", "\(name)_hidden11_f32")[0..<n], rel: Self.relBound)
        }
    }

    /// The converted q8 files, fp32 compute, against the exact twin (official fp32 on the dequantized q8 bytes). Full 24 layers.
    func testQ8Fp32MatchesExactTwin() throws {
        let dir = try WanTestPaths.require(WanTestPaths.umt5Q8Dir, "converted umT5 q8")
        _ = try WanTestSupport.golden("t5_twin", "fox_out_f32")
        let enc = try UMT5Encoder(weights: try LTXWeights.load(files: try WanTestPaths.shards(dir)), dtype: .float32)
        for name in ["fox", "neg"] {
            let tokens = try ids(name)
            XCTAssertEqual(tokens.count, Int(try WanTestSupport.golden("t5_twin", "\(name)_mask").sum().item(Int32.self)))
            let (out, taps) = enc.encode(tokens, taps: [0, 11])
            let n = tokens.count
            parity("twin hidden0 \(name)", taps[0]!, try WanTestSupport.golden("t5_twin", "\(name)_hidden0_f32")[0..<n], rel: Self.relBound)
            parity("twin hidden11 \(name)", taps[11]!, try WanTestSupport.golden("t5_twin", "\(name)_hidden11_f32")[0..<n], rel: Self.relBound)
            let twin = try WanTestSupport.golden("t5_twin", "\(name)_out_f32")
            parity("twin output \(name)", out, twin, rel: Self.relBound)
            // information, not an assertion: the q8 quantization error against the shipped-weights fp32 output
            let orig = try WanTestSupport.golden("t5", "\(name)_out_f32")
            print(String(format: "[info] q8 vs bf16 original output %@: relL2 %.3e", name, relL2(twin, orig)))
            // production dtype against the twin
            let bf = try UMT5Encoder(weights: try LTXWeights.load(files: try WanTestPaths.shards(dir)), dtype: .bfloat16)
            let (ob, _) = bf.encode(tokens)
            print(String(format: "[info] bf16 compute vs twin %@: relL2 %.3e", name, relL2(ob.asType(.float32), twin)))
        }
    }
}
