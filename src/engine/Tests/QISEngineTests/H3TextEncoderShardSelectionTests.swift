import Foundation
import XCTest
@testable import QISEngine

final class H3TextEncoderShardSelectionTests: XCTestCase {
    /// Layer L is in shard L/5+1 (capped at 13); layer 63, final norm, lm_head and the vision tower are in shard 14.
    func testH3KeepsOnlyShardsHoldingLayers0To50() throws {
        func shard(_ n: Int) -> String { String(format: "model-%05d-of-00014.safetensors", n) }
        var map: [String: String] = ["model.language_model.embed_tokens.weight": shard(1)]
        for layer in 0..<64 {
            map["model.language_model.layers.\(layer).self_attn.q_proj.weight"] = shard(layer == 63 ? 14 : min(13, layer / 5 + 1))
        }
        map["model.language_model.norm.weight"] = shard(14)
        map["lm_head.weight"] = shard(14)
        map["model.visual.blocks.0.attn.proj.weight"] = shard(14)

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("h3-shards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let index = dir.appendingPathComponent("model.safetensors.index.json")
        try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: index)

        let needed = try XCTUnwrap(Qwen3TextEncoder.neededShardNames(indexURL: index, config: .h3Image))
        XCTAssertEqual(needed, (1...11).map(shard))
        XCTAssertNil(Qwen3TextEncoder.neededShardNames(indexURL: dir.appendingPathComponent("missing.json"), config: .h3Image))
    }
}
