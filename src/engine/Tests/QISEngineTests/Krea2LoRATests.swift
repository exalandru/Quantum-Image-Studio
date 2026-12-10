import CryptoKit
import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Krea 2 LoRA: adapter math, key mapping, converter, loading, residency. Everything is synthetic, tiny and runs on the CPU device
/// (no weights, no GPU, no render).
final class Krea2LoRATests: XCTestCase {
    private var tempDir: URL!

    override func invokeTest() {
        Device.withDefaultDevice(.cpu) { super.invokeTest() }
    }

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-lora-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
    }

    // MARK: helpers

    private func bf16(_ values: [Float], _ shape: [Int]) -> MLXArray {
        MLXArray(values, shape).asType(.bfloat16)
    }

    private func floats(_ a: MLXArray) -> [Float] {
        a.asType(.float32).asArray(Float.self)
    }

    private func bits(_ a: MLXArray) -> [UInt32] {
        floats(a).map(\.bitPattern)
    }

    /// `x [n, k] · wᵀ` for row-major `w [m, k]` in plain Double.
    private func matmulT(_ x: [Double], _ n: Int, _ k: Int, _ w: [Double], _ m: Int) -> [Double] {
        var out = [Double](repeating: 0, count: n * m)
        for i in 0 ..< n { for j in 0 ..< m { for t in 0 ..< k { out[i * m + j] += x[i * k + t] * w[j * k + t] } } }
        return out
    }

    private func adapterBinding(a: [Float], b: [Float], r: Int, inF: Int, outF: Int, scale: Float) -> Krea2LoRABinding {
        Krea2LoRABinding(factors: Krea2LoRAFactors(a: bf16(a, [r, inF]), b: bf16(b, [outF, r])), scale: scale)
    }

    // MARK: adapter math

    func testDenseAdapterMatchesHandComputed() {
        // W [3,4], x [2,4], A [2,4] (r = 2), B [3,2], scale 0.5; every value and partial sum is exact in bf16.
        let w: [Float] = [1, 0, -1, 2, 0, 1, 1, 0, 2, -1, 0, 1]
        let x: [Float] = [1, 2, 3, 4, -1, 0, 2, 1]
        let a: [Float] = [1, 0, 1, 0, 0, 1, 0, -1]
        let b: [Float] = [1, 2, -1, 0, 0, 3]
        let lin = Krea2Linear(weight: bf16(w, [3, 4]))
        let plain = floats(lin(bf16(x, [2, 4])))
        lin.setAdapters([adapterBinding(a: a, b: b, r: 2, inF: 4, outF: 3, scale: 0.5)])

        let base = matmulT(x.map(Double.init), 2, 4, w.map(Double.init), 3)
        let low = matmulT(x.map(Double.init), 2, 4, a.map(Double.init), 2)
        let delta = matmulT(low, 2, 2, b.map(Double.init), 3).map { $0 * 0.5 }
        let expected = zip(base, delta).map { Float($0 + $1) }
        XCTAssertEqual(plain, base.map(Float.init), "the plain path is untouched")
        XCTAssertEqual(floats(lin(bf16(x, [2, 4]))), expected)
        XCTAssertNotEqual(expected, plain, "the adapter changes the output")
    }

    func testDenseAdapterWithBiasKeepsTheBias() {
        let w: [Float] = [1, 2, 3, 4]
        let bias: [Float] = [10, 20]
        let lin = Krea2Linear(weight: bf16(w, [2, 2]), bias: bf16(bias, [2]))
        lin.setAdapters([adapterBinding(a: [1, 1], b: [1, 2], r: 1, inF: 2, outF: 2, scale: 2)])
        // x = [1, 1]: base = [3 + 10, 7 + 20]; A·x = 2; B·2 = [2, 4]; × 2 = [4, 8]
        XCTAssertEqual(floats(lin(bf16([1, 1], [1, 2]))), [17, 35])
    }

    func testTwoStackedAdaptersAddUp() {
        let w: [Float] = [1, 0, 0, 1, 1, 1]  // [3, 2]
        let lin = Krea2Linear(weight: bf16(w, [3, 2]))
        let first = adapterBinding(a: [1, 0], b: [1, 0, 2], r: 1, inF: 2, outF: 3, scale: 1)
        let second = adapterBinding(a: [0, 1, 1, 1], b: [1, 0, 0, 1, 1, 1], r: 2, inF: 2, outF: 3, scale: 0.5)
        let x = bf16([2, 3], [1, 2])
        let base = [2.0, 3.0, 5.0]
        // first: A·x = 2 -> B = [2, 0, 4] × 1; second: A·x = [3, 5] -> B·[3,5] = [3, 5, 8] × 0.5
        let expected = [base[0] + 2 + 1.5, base[1] + 0 + 2.5, base[2] + 4 + 4].map(Float.init)
        lin.setAdapters([first, second])
        XCTAssertEqual(floats(lin(x)), expected)
        // Order does not matter for the sum, and removing them restores the base exactly.
        lin.setAdapters([second, first])
        XCTAssertEqual(floats(lin(x)), expected)
        lin.setAdapters([])
        XCTAssertEqual(floats(lin(x)), base.map(Float.init))
    }

    func testQuantizedBaseKeepsQuantizedWeightAndAddsTheLowRankPath() throws {
        MLXRandom.seed(11)
        let inF = 64, outF = 8, n = 3, r = 2
        let weight = (MLXRandom.normal([outF, inF]) * 0.5).asType(.bfloat16)
        let q = QISQuantizationPredicate.quantizeWeight(weight, bits: 8, groupSize: 64)
        let lin = Krea2Linear(quantized: QuantizedLinear(wq: q.wq, scales: q.scales, qBiases: q.biases, groupSize: 64, bits: 8, dtype: .bfloat16))
        // Small integer x / A / B so the low-rank part is exact in bf16.
        let xv = (0 ..< n * inF).map { Float(($0 * 7) % 5 - 2) }
        let av = (0 ..< r * inF).map { Float(($0 * 3) % 3 - 1) }
        let bv = (0 ..< outF * r).map { Float(($0 * 5) % 4 - 1) }
        let x = bf16(xv, [n, inF])
        let base = floats(lin(x))
        lin.setAdapters([adapterBinding(a: av, b: bv, r: r, inF: inF, outF: outF, scale: 0.5)])
        let got = floats(lin(x))

        let low = matmulT(xv.map(Double.init), n, inF, av.map(Double.init), r)
        let delta = matmulT(low, n, r, bv.map(Double.init), outF).map { $0 * 0.5 }
        for i in 0 ..< n * outF {
            let expected = Double(base[i]) + delta[i]
            // The sum is rounded to bf16 once: within half a bf16 ulp (2^-8 relative) of the exact sum.
            XCTAssertEqual(Double(got[i]), expected, accuracy: max(abs(expected), abs(delta[i]), abs(Double(base[i])), 1) * 0.005, "element \(i)")
        }
        XCTAssertNotEqual(got, base)
        // The quantized storage is untouched: dropping the adapter gives the same bits as before.
        lin.setAdapters([])
        XCTAssertEqual(floats(lin(x)), base)
    }

    // MARK: tiny transformer

    private static let tiny = Krea2TransformerConfig(
        features: 32, tdim: 16, txtdim: 32, heads: 2, kvheads: 1, multiplier: 1, layers: 2, patch: 2, channels: 4,
        theta: 1000, txtlayers: 3, txtheads: 2, txtkvheads: 2
    )

    /// Every tensor the (dense) transformer takes, random, for `config`. `store.finish()` proves the list is complete.
    private func tinyStore(_ c: Krea2TransformerConfig) -> WeightStore {
        var t: [String: MLXArray] = [:]
        func rnd(_ shape: [Int]) -> MLXArray { MLXRandom.normal(shape) * 0.1 }
        func block(_ p: String, dim: Int, heads: Int, kv: Int, mod: Bool) {
            let hd = dim / heads
            let mlp = Krea2SwiGLU.mlpDim(features: dim, multiplier: c.multiplier)
            if mod { t["\(p).mod.lin"] = rnd([6 * dim]) }
            t["\(p).prenorm.scale"] = rnd([dim]); t["\(p).postnorm.scale"] = rnd([dim])
            t["\(p).attn.wq.weight"] = rnd([hd * heads, dim]); t["\(p).attn.wk.weight"] = rnd([hd * kv, dim])
            t["\(p).attn.wv.weight"] = rnd([hd * kv, dim]); t["\(p).attn.gate.weight"] = rnd([dim, dim])
            t["\(p).attn.qknorm.qnorm.scale"] = rnd([hd]); t["\(p).attn.qknorm.knorm.scale"] = rnd([hd])
            t["\(p).attn.wo.weight"] = rnd([dim, dim])
            t["\(p).mlp.gate.weight"] = rnd([mlp, dim]); t["\(p).mlp.up.weight"] = rnd([mlp, dim]); t["\(p).mlp.down.weight"] = rnd([dim, mlp])
        }
        let f = c.features
        t["first.weight"] = rnd([f, c.channels * c.patch * c.patch]); t["first.bias"] = rnd([f])
        for i in 0 ..< c.layers { block("blocks.\(i)", dim: f, heads: c.heads, kv: c.kvheads, mod: true) }
        t["tmlp.0.weight"] = rnd([f, c.tdim]); t["tmlp.0.bias"] = rnd([f]); t["tmlp.2.weight"] = rnd([f, f]); t["tmlp.2.bias"] = rnd([f])
        t["tproj.1.weight"] = rnd([6 * f, f]); t["tproj.1.bias"] = rnd([6 * f])
        for i in 0 ..< 2 {
            block("txtfusion.layerwise_blocks.\(i)", dim: c.txtdim, heads: c.txtheads, kv: c.txtkvheads, mod: false)
            block("txtfusion.refiner_blocks.\(i)", dim: c.txtdim, heads: c.txtheads, kv: c.txtkvheads, mod: false)
        }
        t["txtfusion.projector.weight"] = rnd([1, c.txtlayers])
        t["txtmlp.0.scale"] = rnd([c.txtdim]); t["txtmlp.1.weight"] = rnd([f, c.txtdim]); t["txtmlp.1.bias"] = rnd([f])
        t["txtmlp.3.weight"] = rnd([f, f]); t["txtmlp.3.bias"] = rnd([f])
        t["last.norm.scale"] = rnd([f]); t["last.linear.weight"] = rnd([c.patch * c.patch * c.channels, f])
        t["last.linear.bias"] = rnd([c.patch * c.patch * c.channels]); t["last.modulation.lin"] = rnd([2, f])
        return WeightStore(tensors: t)
    }

    private func tinyTransformer() throws -> Krea2Transformer {
        MLXRandom.seed(3)
        let store = tinyStore(Self.tiny)
        let model = try Krea2Transformer(store: store, config: Self.tiny)
        try store.finish()
        return model
    }

    private func tinyForward(_ model: Krea2Transformer) -> MLXArray {
        MLXRandom.seed(99)
        let c = Self.tiny
        let latents = MLXRandom.normal([1, c.channels, 4, 4])
        let context = MLXRandom.normal([1, 3, c.txtlayers * c.txtdim])
        let out = model(hiddenStates: latents, timestep: MLXArray([0.5 as Float]), context: context)
        eval(out)
        return out
    }

    private func randomAdapter(id: String, modules: Set<String>, table: [String: Krea2LoRAModules.Dims], rank: Int = 2) -> Krea2LoRAAdapter {
        var out: [String: Krea2LoRAFactors] = [:]
        for m in modules {
            let d = table[m]!
            out[m] = Krea2LoRAFactors(
                a: (MLXRandom.normal([rank, d.in]) * 0.2).asType(.bfloat16),
                b: (MLXRandom.normal([d.out, rank]) * 0.2).asType(.bfloat16)
            )
        }
        return Krea2LoRAAdapter(modelId: id, signature: id, modules: out)
    }

    func testModuleTableMatchesTheRealModulesOfATinyTransformer() throws {
        let model = try tinyTransformer()
        let real = model.loraModules()
        let table = Krea2LoRAModules.table(config: Self.tiny)
        XCTAssertEqual(Set(real.keys), Set(table.keys))
        for (name, dims) in table {
            let got = try XCTUnwrap(real[name]?.dims, name)
            XCTAssertEqual(got.out, dims.out, name)
            XCTAssertEqual(got.in, dims.in, name)
        }
        // 8 fixed + 8 per transformer block + 8 per text-fusion block (2 layerwise + 2 refiner).
        XCTAssertEqual(table.count, 8 + 8 * Self.tiny.layers + 8 * 4)
        XCTAssertEqual(Krea2LoRAModules.table().count, 264)
    }

    func testWeightZeroEqualsNoAdapterBitForBitAndRemovingRestores() throws {
        let model = try tinyTransformer()
        let table = Krea2LoRAModules.table(config: Self.tiny)
        let reference = bits(tinyForward(model))

        MLXRandom.seed(5)
        let lora = randomAdapter(id: "a", modules: Set(table.keys), table: table)
        try model.setLoRAs([(lora, 0)])
        XCTAssertEqual(bits(tinyForward(model)), reference, "weight 0 is the base, bit for bit")
        XCTAssertTrue(model.loraModules().values.allSatisfy { $0.adapters.isEmpty }, "a weight-0 LoRA is not even attached")

        try model.setLoRAs([(lora, 1)])
        XCTAssertNotEqual(bits(tinyForward(model)), reference, "weight 1 changes the output")
        XCTAssertEqual(model.loraModules().values.filter { !$0.adapters.isEmpty }.count, table.count)

        try model.setLoRAs([(lora, 1), (lora, 0.5)])
        XCTAssertEqual(model.loraModules()["blocks.0.attn.wq"]?.adapters.count, 2, "LoRAs stack")

        try model.setLoRAs([])
        XCTAssertEqual(bits(tinyForward(model)), reference, "no adapter again: the original bits")
    }

    func testAdapterOnlyOnSomeModulesAndForeignModulesAreRefused() throws {
        let model = try tinyTransformer()
        let table = Krea2LoRAModules.table(config: Self.tiny)
        MLXRandom.seed(6)
        let part = randomAdapter(id: "part", modules: ["first", "blocks.1.mlp.down", "txtfusion.refiner_blocks.1.attn.wk"], table: table)
        try model.setLoRAs([(part, 1)])
        XCTAssertEqual(model.loraModules().values.filter { !$0.adapters.isEmpty }.count, 3)

        // A module this transformer does not have (a 28-block LoRA on the 2-block tiny model).
        let foreign = Krea2LoRAAdapter(modelId: "foreign", signature: "f", modules: [
            "blocks.5.attn.wq": Krea2LoRAFactors(a: bf16([1, 1], [1, 2]), b: bf16([1, 1], [2, 1])),
        ])
        XCTAssertThrowsError(try model.setLoRAs([(foreign, 1)])) {
            XCTAssertTrue($0 is QISWeightsError)
            XCTAssertTrue("\($0)".contains("blocks.5.attn.wq"), "\($0)")
        }
        // A shape that does not fit the module.
        let wrong = Krea2LoRAAdapter(modelId: "wrong", signature: "w", modules: [
            "first": Krea2LoRAFactors(a: bf16([1, 1, 1], [1, 3]), b: bf16([1, 1], [2, 1])),
        ])
        XCTAssertThrowsError(try model.setLoRAs([(wrong, 1)])) {
            XCTAssertTrue("\($0)".contains("first") && "\($0)".contains("shape mismatch"), "\($0)")
        }
        // A refused set leaves the previous one in place (nothing half applied).
        XCTAssertEqual(model.loraModules().values.filter { !$0.adapters.isEmpty }.count, 3)
    }

    // MARK: key mapping

    /// The diffusers/PEFT names of every Linear, written out independently of the production mapping.
    private func syntheticPEFTModules() -> [(peft: String, engine: String)] {
        var out: [(String, String)] = [
            ("img_in", "first"), ("final_layer.linear", "last.linear"),
            ("time_embed.linear_1", "tmlp.0"), ("time_embed.linear_2", "tmlp.2"), ("time_mod_proj", "tproj.1"),
            ("txt_in.linear_1", "txtmlp.1"), ("txt_in.linear_2", "txtmlp.3"), ("text_fusion.projector", "txtfusion.projector"),
        ]
        let attn = [("to_q", "wq"), ("to_k", "wk"), ("to_v", "wv"), ("to_gate", "gate"), ("to_out.0", "wo")]
        let ff = ["gate", "up", "down"]
        for i in 0 ..< 28 {
            for (p, e) in attn { out.append(("transformer_blocks.\(i).attn.\(p)", "blocks.\(i).attn.\(e)")) }
            for n in ff { out.append(("transformer_blocks.\(i).ff.\(n)", "blocks.\(i).mlp.\(n)")) }
        }
        for list in ["layerwise_blocks", "refiner_blocks"] {
            for i in 0 ..< 2 {
                for (p, e) in attn { out.append(("text_fusion.\(list).\(i).attn.\(p)", "txtfusion.\(list).\(i).attn.\(e)")) }
                for n in ff { out.append(("text_fusion.\(list).\(i).ff.\(n)", "txtfusion.\(list).\(i).mlp.\(n)")) }
            }
        }
        return out
    }

    func testKeyMappingCoversEveryPatternAndTheWholeEngineTable() throws {
        let modules = syntheticPEFTModules()
        XCTAssertEqual(modules.count, 264)
        var names: [String] = []
        for m in modules {
            names.append("transformer.\(m.peft).lora_A.weight")
            names.append("transformer.\(m.peft).lora_B.weight")
        }
        let mapped = try Krea2LoRAConverter.mapKeys(names)
        XCTAssertEqual(mapped.count, 528)
        let expectedByPEFT = Dictionary(uniqueKeysWithValues: modules.map { ($0.peft, $0.engine) })
        for m in mapped { XCTAssertEqual(m.engine, expectedByPEFT[m.peft], m.key) }
        // The set of engine modules is exactly the engine's table: nothing missing, nothing extra.
        XCTAssertEqual(Set(mapped.map { $0.engine }), Set(Krea2LoRAModules.table().keys))
        // Spot checks of the awkward patterns.
        func engine(_ peft: String) -> String? { Krea2LoRAModules.engineName(forPEFTModule: peft) }
        XCTAssertEqual(engine("transformer_blocks.27.attn.to_out.0"), "blocks.27.attn.wo")
        XCTAssertEqual(engine("text_fusion.refiner_blocks.1.ff.down"), "txtfusion.refiner_blocks.1.mlp.down")
        XCTAssertEqual(engine("time_mod_proj"), "tproj.1")
        // Not Linears of the transformer.
        for notAModule in ["transformer_blocks.0.attn.norm_q", "transformer_blocks.0.attn.to_out.1", "transformer_blocks.0.norm1",
                           "text_fusion.layerwise_blocks.0.attn", "time_embed.linear_3", "scale_shift_table", "", "transformer_blocks.x.attn.to_q"] {
            XCTAssertNil(engine(notAModule), notAModule)
        }
    }

    func testUnmappedKeysAreAllListed() {
        let names = [
            "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
            "transformer.transformer_blocks.0.attn.norm_q.lora_A.weight",  // no engine Linear
            "transformer.vae.conv.lora_A.weight",                            // unknown module
            "transformer_blocks.0.attn.to_k.lora_A.weight",                  // no `transformer.` prefix
            "transformer.transformer_blocks.0.attn.to_q.alpha",              // not lora_A / lora_B
        ]
        XCTAssertThrowsError(try Krea2LoRAConverter.mapKeys(names)) { error in
            let message = "\(error)"
            XCTAssertTrue(error is QISWeightsError)
            for bad in names.dropFirst() { XCTAssertTrue(message.contains(bad), "\(bad) missing from: \(message)") }
            XCTAssertFalse(message.contains("transformer.transformer_blocks.0.attn.to_q.lora_A.weight"))
        }
    }

    // MARK: converter

    private func writeFloatFile(_ url: URL, _ entries: [(String, MLXArray)], dtype: SafetensorsDType = .f32) throws {
        try writeSyntheticSafetensors(to: url, entries: entries.map { (name: $0.0, dtype: dtype, array: $0.1) })
    }

    private func readHeader(_ url: URL) throws -> [String: SafetensorsTensorInfo] {
        try SafetensorsReader(url: url).tensors
    }

    func testConverterOnASyntheticPEFTFile() throws {
        MLXRandom.seed(21)
        let c = Self.tiny
        let f = c.features
        // A mix of values with exact and inexact bf16 images, a denormal, a huge value and a tie.
        var special: [Float] = [1, -2, 0.1, Float(bitPattern: 0x0000_6A3D) /* denormal */, 3.4e38, 1.00390625 /* exact tie between two bf16 */, 0, -0.0, 65504]
        special += (0 ..< 64).map { _ in Float.random(in: -3 ... 3) }
        func padded(_ n: Int) -> MLXArray { MLXArray(Array((special + special + special + special).prefix(n))) }
        let aQ = padded(4 * f).reshaped(4, f)           // blocks.1.attn.wq  A  [4, 32]
        let bQ = padded(f * 4).reshaped(f, 4)           // B [32, 4]
        let aProj = padded(2 * 3).reshaped(2, 3)        // projector A [2, txtlayers]
        let bProj = padded(2).reshaped(1, 2)            // projector B [1, 2]
        let input = tempDir.appendingPathComponent("peft/lora.safetensors")
        try writeFloatFile(input, [
            ("transformer.transformer_blocks.1.attn.to_q.lora_A.weight", aQ),
            ("transformer.transformer_blocks.1.attn.to_q.lora_B.weight", bQ),
            ("transformer.text_fusion.projector.lora_A.weight", aProj),
            ("transformer.text_fusion.projector.lora_B.weight", bProj),
        ])

        let out = tempDir.appendingPathComponent("out", isDirectory: true)
        let result = try Krea2LoRAConverter.convert(input: input, out: out, modelId: "krea2-lora-test", sourceRepo: "krea/test", config: c)
        XCTAssertEqual(result.modules, 2)
        XCTAssertEqual(result.tensors, 4)
        XCTAssertEqual(result.rank, 4, "the largest rank (blocks.1.attn.wq has 4, the projector 2)")
        XCTAssertEqual(result.modelURL.path, out.appendingPathComponent("lora/model.safetensors").path)

        // Names (engine form), dtype bf16, shapes.
        let header = try readHeader(result.modelURL)
        XCTAssertEqual(Set(header.keys), [
            "blocks.1.attn.wq.lora_A.weight", "blocks.1.attn.wq.lora_B.weight",
            "txtfusion.projector.lora_A.weight", "txtfusion.projector.lora_B.weight",
        ])
        XCTAssertEqual(header.values.map(\.dtype), Array(repeating: .bf16, count: 4))
        XCTAssertEqual(header["blocks.1.attn.wq.lora_A.weight"]?.shape, [4, f])
        XCTAssertEqual(header["blocks.1.attn.wq.lora_B.weight"]?.shape, [f, 4])
        XCTAssertEqual(header["txtfusion.projector.lora_A.weight"]?.shape, [2, 3])
        XCTAssertEqual(header["txtfusion.projector.lora_B.weight"]?.shape, [1, 2])

        // Values: bit-identical to MLX's own F32 -> bf16 cast (round to nearest even).
        let reader = try SafetensorsReader(url: result.modelURL)
        for (key, source) in [("blocks.1.attn.wq.lora_A.weight", aQ), ("blocks.1.attn.wq.lora_B.weight", bQ),
                              ("txtfusion.projector.lora_A.weight", aProj), ("txtfusion.projector.lora_B.weight", bProj)] {
            let got = try reader.readTensor(key)
            XCTAssertEqual(got.dtype, .bfloat16)
            XCTAssertEqual(bits(got), bits(source.asType(.bfloat16)), key)
        }

        // The record: bytes and sha256 of the file, written next to the component.
        let digest = try sha256OfFile(at: result.modelURL)
        XCTAssertEqual(result.bytes, digest.bytes)
        XCTAssertEqual(result.sha256, digest.sha256)
        let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: out.appendingPathComponent(QISModelManifest.filename)))
        XCTAssertEqual(record.modelId, "krea2-lora-test")
        XCTAssertEqual(record.family, "krea2")
        XCTAssertEqual(record.bits, 0)
        let file = try XCTUnwrap(record.components["lora"]?.files.first)
        XCTAssertEqual(file.path, "lora/model.safetensors")
        XCTAssertEqual(file.bytes, digest.bytes)
        XCTAssertEqual(file.sha256, digest.sha256)
        XCTAssertEqual(record.components.keys.sorted(), ["lora"])
        XCTAssertEqual(result.mapping.map { $0.engine }, ["blocks.1.attn.wq", "txtfusion.projector"])
        XCTAssertEqual(result.mapping.map { $0.peft }, ["transformer_blocks.1.attn.to_q", "text_fusion.projector"])
    }

    func testBFloat16ByBytesMatchesMLXOnRandomAndEdgeValues() throws {
        MLXRandom.seed(8)
        var values = (MLXRandom.normal([4096]) * 10).asArray(Float.self)
        values += [0, -0.0, 1, 1.00390625, 1.01171875, 3.4028235e38, -3.4028235e38, Float(bitPattern: 1), 1e-38, .infinity, -.infinity]
        let src = MLXArray(values)
        XCTAssertEqual(bits(try Krea2LoRAConverter.toBFloat16(src)), bits(src.asType(.bfloat16)))
        let half = src.asType(.float16)
        XCTAssertEqual(bits(try Krea2LoRAConverter.toBFloat16(half)), bits(half.asType(.bfloat16)))
        let nan = try Krea2LoRAConverter.toBFloat16(MLXArray([Float.nan, 1]))
        XCTAssertTrue(floats(nan)[0].isNaN)
        XCTAssertThrowsError(try Krea2LoRAConverter.toBFloat16(MLXArray([1, 2] as [Int32])))
    }

    func testConverterRefusesWhatTheEngineCannotUse() throws {
        let c = Self.tiny
        let f = c.features
        func convert(_ entries: [(String, MLXArray)]) throws -> Krea2LoRAConverter.Result {
            let input = tempDir.appendingPathComponent("in-\(UUID().uuidString).safetensors")
            try writeFloatFile(input, entries)
            return try Krea2LoRAConverter.convert(input: input, out: tempDir.appendingPathComponent("o-\(UUID().uuidString)"), modelId: "m", config: c)
        }
        let a = MLXArray.ones([2, f]), b = MLXArray.ones([f, 2])
        // Missing B.
        XCTAssertThrowsError(try convert([("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", a)])) {
            XCTAssertTrue("\($0)".contains("blocks.0.attn.wq.lora_B.weight"), "\($0)")
        }
        // Wrong input width (a 32-wide module given a 33-wide A).
        XCTAssertThrowsError(try convert([
            ("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", MLXArray.ones([2, f + 1])),
            ("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", b),
        ])) { XCTAssertTrue("\($0)".contains("shape mismatch") && "\($0)".contains("blocks.0.attn.wq.lora_A.weight"), "\($0)") }
        // Rank disagreement between A and B.
        XCTAssertThrowsError(try convert([
            ("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", a),
            ("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", MLXArray.ones([f, 3])),
        ])) { XCTAssertTrue("\($0)".contains("rank"), "\($0)") }
        // A block the model does not have (index 2 of a 2-block config).
        XCTAssertThrowsError(try convert([
            ("transformer.transformer_blocks.2.attn.to_q.lora_A.weight", a),
            ("transformer.transformer_blocks.2.attn.to_q.lora_B.weight", b),
        ])) { XCTAssertTrue("\($0)".contains("blocks.2.attn.wq"), "\($0)") }
        // No engine counterpart at all.
        XCTAssertThrowsError(try convert([("transformer.transformer_blocks.0.norm1.lora_A.weight", a)])) {
            XCTAssertTrue("\($0)".contains("transformer.transformer_blocks.0.norm1.lora_A.weight"), "\($0)")
        }
        // Unsupported dtype (integers).
        let input = tempDir.appendingPathComponent("ints.safetensors")
        try writeSyntheticSafetensors(to: input, entries: [
            (name: "transformer.transformer_blocks.0.attn.to_q.lora_A.weight", dtype: .i32, array: MLXArray.zeros([2, f], dtype: .int32)),
            (name: "transformer.transformer_blocks.0.attn.to_q.lora_B.weight", dtype: .i32, array: MLXArray.zeros([f, 2], dtype: .int32)),
        ])
        XCTAssertThrowsError(try Krea2LoRAConverter.convert(input: input, out: tempDir.appendingPathComponent("o-ints"), modelId: "m", config: c))
    }

    // MARK: loading from a job's file map

    /// An engine-form LoRA file for the REAL config (a few small modules), stored under a hash-like name with no extension.
    private func engineLoRAFile(_ name: String, modules: [(String, Int, Int, Int)], dtype: SafetensorsDType = .bf16) throws -> URL {
        var entries: [(name: String, dtype: SafetensorsDType, array: MLXArray)] = []
        for (m, inF, outF, r) in modules {
            let a = MLXArray.ones([r, inF], dtype: .float32) * 0.5
            let b = MLXArray.ones([outF, r], dtype: .float32) * 0.25
            entries.append((name: "\(m).lora_A.weight", dtype: dtype, array: a.asType(dtype.mlxDType)))
            entries.append((name: "\(m).lora_B.weight", dtype: dtype, array: b.asType(dtype.mlxDType)))
        }
        let url = tempDir.appendingPathComponent("blobs/\(name)")
        try writeSyntheticSafetensors(to: url, entries: entries)
        return url
    }

    func testLoadFromAnExtensionlessBlobByLogicalPath() throws {
        let blob = try engineLoRAFile("9f86d081884c7d65", modules: [("first", 64, 6144, 2), ("txtfusion.projector", 12, 1, 3)])
        let files = ModelFiles(["lora/model.safetensors": blob])
        let adapter = try Krea2LoRAAdapter.load(modelId: "x", files: files)
        XCTAssertEqual(Set(adapter.modules.keys), ["first", "txtfusion.projector"])
        XCTAssertEqual(adapter.modules["first"]?.a.shape, [2, 64])
        XCTAssertEqual(adapter.modules["first"]?.b.shape, [6144, 2])
        XCTAssertEqual(adapter.modules["txtfusion.projector"]?.rank, 3)
        XCTAssertEqual(adapter.modules["first"]?.a.dtype, .bfloat16)
        XCTAssertEqual(floats(try XCTUnwrap(adapter.modules["txtfusion.projector"]).b), [0.25, 0.25, 0.25])
        XCTAssertEqual(adapter.signature, files.signature)

        // F32 files are accepted and cast to bf16.
        let f32 = try engineLoRAFile("f32blob", modules: [("first", 64, 6144, 1)], dtype: .f32)
        let casted = try Krea2LoRAAdapter.load(modelId: "x", files: ModelFiles(["lora/model.safetensors": f32]))
        XCTAssertEqual(casted.modules["first"]?.a.dtype, .bfloat16)
    }

    func testLoadErrorsNameTheKeyOrTheLogicalPath() throws {
        func load(_ url: URL?) throws -> Krea2LoRAAdapter {
            try Krea2LoRAAdapter.load(modelId: "lora-x", files: ModelFiles(url.map { ["lora/model.safetensors": $0] } ?? ["lora/other": tempDir]))
        }
        // The logical path the engine asks for is not in the job.
        XCTAssertThrowsError(try load(nil)) {
            XCTAssertTrue($0 is QISWeightsError)
            XCTAssertTrue("\($0)".contains("lora/model.safetensors"), "\($0)")
        }
        // In the job but not on disk.
        XCTAssertThrowsError(try load(tempDir.appendingPathComponent("gone"))) { XCTAssertTrue("\($0)".contains("lora/model.safetensors"), "\($0)") }

        // Unknown module key.
        let unknown = try engineLoRAFile("unknown", modules: [("first", 64, 6144, 2), ("blocks.0.norm1", 8, 8, 1)])
        XCTAssertThrowsError(try load(unknown)) {
            XCTAssertTrue($0 is QISWeightsError)
            let m = "\($0)"
            XCTAssertTrue(m.contains("blocks.0.norm1.lora_A.weight") && m.contains("lora-x") && m.contains("unknown"), m)
        }
        // A PEFT-named file (diffusers names) is not the store form: refused, never mapped at run time.
        let peft = tempDir.appendingPathComponent("blobs/peft")
        try writeSyntheticSafetensors(to: peft, entries: [
            (name: "transformer.img_in.lora_A.weight", dtype: .f32, array: MLXArray.ones([2, 64])),
            (name: "transformer.img_in.lora_B.weight", dtype: .f32, array: MLXArray.ones([6144, 2])),
        ])
        XCTAssertThrowsError(try load(peft)) { XCTAssertTrue("\($0)".contains("transformer.img_in.lora_A.weight"), "\($0)") }

        // Shape mismatch: `first` takes 64 inputs and 6144 outputs.
        let wrongIn = try engineLoRAFile("wrongin", modules: [("first", 65, 6144, 2)])
        XCTAssertThrowsError(try load(wrongIn)) {
            XCTAssertTrue("\($0)".contains("shape mismatch") && "\($0)".contains("first.lora_A.weight"), "\($0)")
        }
        let wrongOut = try engineLoRAFile("wrongout", modules: [("first", 64, 6145, 2)])
        XCTAssertThrowsError(try load(wrongOut)) { XCTAssertTrue("\($0)".contains("first.lora_B.weight"), "\($0)") }

        // Only half of a module.
        let half = tempDir.appendingPathComponent("blobs/half")
        try writeSyntheticSafetensors(to: half, entries: [(name: "first.lora_A.weight", dtype: .bf16, array: MLXArray.ones([2, 64]).asType(.bfloat16))])
        XCTAssertThrowsError(try load(half)) { XCTAssertTrue("\($0)".contains("first.lora_B.weight"), "\($0)") }

        // Not a safetensors file.
        let junk = tempDir.appendingPathComponent("blobs/junk")
        try Data("not safetensors".utf8).write(to: junk)
        XCTAssertThrowsError(try load(junk)) { XCTAssertTrue($0 is QISWeightsError, "\($0)") }
    }

    // MARK: residency in the pipeline

    func testPipelineKeepsAdaptersByModelIdAndSwapsOnlyAdapters() throws {
        let pipeline = Krea2Pipeline(paths: Krea2ModelPaths(snapshotRoot: tempDir))
        func spec(_ id: String, _ blob: String, _ weight: Float, modules: [(String, Int, Int, Int)] = [("first", 64, 6144, 1)]) throws -> Krea2LoRASpec {
            Krea2LoRASpec(modelId: id, weight: weight, files: ModelFiles(["lora/model.safetensors": try engineLoRAFile(blob, modules: modules)]))
        }
        let a = try spec("a", "blob-a", 1), b = try spec("b", "blob-b", 0.5, modules: [("last.linear", 6144, 64, 1)])

        let first = try pipeline.resolveLoRAs([a, b])
        XCTAssertEqual(first.map { $0.adapter.modelId }, ["a", "b"])
        XCTAssertEqual(first.map { $0.weight }, [1, 0.5])

        // Same files, another weight: the very same adapter objects, nothing reloaded.
        let a2 = Krea2LoRASpec(modelId: "a", weight: 0.25, files: a.files)
        let second = try pipeline.resolveLoRAs([a2])
        XCTAssertTrue(second[0].adapter === first[0].adapter)
        XCTAssertEqual(second[0].weight, 0.25)
        XCTAssertEqual(pipeline.loadedLoRAIds, ["a"], "b is no longer named: dropped")

        // Re-adding b loads it again (a new object); a stays.
        let third = try pipeline.resolveLoRAs([a2, b])
        XCTAssertTrue(third[0].adapter === first[0].adapter)
        XCTAssertFalse(third[1].adapter === first[1].adapter)

        // Same id, other files: reloaded.
        let changed = try spec("a", "blob-a2", 1)
        XCTAssertFalse(try pipeline.resolveLoRAs([changed])[0].adapter === first[0].adapter)

        // No LoRA in the job: all dropped.
        XCTAssertTrue(try pipeline.resolveLoRAs([]).isEmpty)
        XCTAssertEqual(pipeline.loadedLoRAIds, [])

        // A failing LoRA leaves the resident set as it was; the same id twice is refused.
        _ = try pipeline.resolveLoRAs([a])
        let bad = Krea2LoRASpec(modelId: "bad", weight: 1, files: ModelFiles(["lora/model.safetensors": tempDir.appendingPathComponent("nope")]))
        XCTAssertThrowsError(try pipeline.resolveLoRAs([a, bad]))
        XCTAssertEqual(pipeline.loadedLoRAIds, ["a"])
        XCTAssertThrowsError(try pipeline.resolveLoRAs([a, a])) { XCTAssertTrue("\($0)".contains("listed twice"), "\($0)") }
    }

    // MARK: sources

    func testNoLoadArraysInTheLoRASources() throws {
        let krea2 = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/QISEngine/Krea2", isDirectory: true)
        var scanned = 0
        for name in ["Krea2LoRA.swift", "Krea2LoRAConverter.swift", "Krea2Pipeline.swift", "Krea2Transformer.swift", "Krea2TransformerLayers.swift"] {
            let text = try String(contentsOf: krea2.appendingPathComponent(name), encoding: .utf8)
            scanned += 1
            for line in text.split(separator: "\n") {
                let code = line.range(of: "//").map { String(line[line.startIndex ..< $0.lowerBound]) } ?? String(line)
                XCTAssertFalse(code.contains("loadArrays(") || code.contains("loadArraysAndMetadata("), "\(name): \(line)")
            }
        }
        XCTAssertEqual(scanned, 5)
    }
}
