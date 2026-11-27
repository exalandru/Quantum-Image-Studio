import Foundation
import MLX
import XCTest
@testable import QISEngine

final class UpscaleParityTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    // MARK: - Stage-by-stage untiled parity (64x48 crop, both checkpoints)

    func testStageByStageParityBothCheckpoints() throws {
        for model in UpscalerModel.allCases {
            let weightsDir = try TestPaths.requireEsrganDir(for: model)
            let golden = try TestPaths.loadGolden("esrgan/stages_\(model.rawValue)_64x48.safetensors")

            let net = try RRDBNet.load(spec: model.spec, directoryOrFile: weightsDir)
            let inputF32 = try XCTUnwrap(golden["input"])
            let input = inputF32.asType(net.dtype)
            let stages = net.forwardWithStages(input)

            let checks: [(String, MLXArray)] = [
                ("conv_first", stages.convFirst),
                ("block_0", stages.block0),
                ("block_last", stages.blockLast),
                ("conv_body", stages.convBody),
                ("up1", stages.up1),
                ("up2", stages.up2),
                ("hr", stages.hr),
                ("last", stages.last),
            ]

            for (name, actual) in checks {
                let expected = try XCTUnwrap(golden[name], "missing golden tensor \(name)")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print("[esrgan.\(model.rawValue).\(name)] relL2=\(r) maxAbs=\(m)")
                XCTAssertLessThan(r, 1e-5, "\(model.rawValue).\(name) relL2 exceeded 1e-5")
            }

            // Also verify callAsFunction matches forwardWithStages.last bit-identically.
            let direct = net(input)
            XCTAssertEqual(maxAbs(direct, stages.last), 0.0, "\(model.rawValue) direct vs staged mismatch")
        }
    }

    // MARK: - Full tiled PNG parity (1024x576 -> x4 and x2, both checkpoints)

    func testTiledPNGParityBothCheckpointsAndScales() throws {
        let sourceURL = Goldens.url(for: "esrgan/source_1024x576.png")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: sourceURL.path),
            "ESRGAN golden source missing: \(sourceURL.path)"
        )

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-esrgan-parity-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        for model in UpscalerModel.allCases {
            let weightsDir = try TestPaths.requireEsrganDir(for: model)
            let net = try RRDBNet.load(spec: model.spec, directoryOrFile: weightsDir)

            for scale in [4, 2] {
                let goldenURL = Goldens.url(for: "esrgan/tiled_\(model.rawValue)_x\(scale).png")
                try XCTSkipUnless(
                    FileManager.default.fileExists(atPath: goldenURL.path),
                    "ESRGAN golden PNG missing: \(goldenURL.path)"
                )

                let outURL = tmpDir.appendingPathComponent("out_\(model.rawValue)_x\(scale).png")
                var tileEvents: [(Int, Int)] = []
                let metrics = try UpscalePipeline.upscalePNG(
                    model: net,
                    spec: model.spec,
                    inputURL: sourceURL,
                    outputURL: outURL,
                    scale: scale,
                    onTile: { done, total in tileEvents.append((done, total)) }
                )

                XCTAssertEqual(metrics.tiles, 18) // ceil(1024/192)=6 x ceil(576/192)=3
                XCTAssertEqual(tileEvents.count, 18)
                XCTAssertEqual(tileEvents.first?.0, 1)
                XCTAssertEqual(tileEvents.last?.0, 18)

                let actual = try readPNGImage(from: outURL)
                let expected = try readPNGImage(from: goldenURL)
                XCTAssertEqual(actual.width, expected.width)
                XCTAssertEqual(actual.height, expected.height)
                XCTAssertEqual(actual.rgb.count, expected.rgb.count)

                var maxDiff = 0
                var sumDiff: Int64 = 0
                var diffCount = 0
                for i in 0 ..< actual.rgb.count {
                    let d = abs(Int(actual.rgb[i]) - Int(expected.rgb[i]))
                    if d > 0 { diffCount += 1 }
                    if d > maxDiff { maxDiff = d }
                    sumDiff += Int64(d)
                }
                let meanDiff = Double(sumDiff) / Double(actual.rgb.count)
                print("[esrgan.tiled.\(model.rawValue).x\(scale)] size=\(actual.width)x\(actual.height) maxAbsU8=\(maxDiff) meanAbsU8=\(String(format: "%.6f", meanDiff)) nonzero=\(diffCount)/\(actual.rgb.count)")
                XCTAssertLessThanOrEqual(maxDiff, 1, "\(model.rawValue) x\(scale) max |Δ| exceeded 1")
            }
        }
    }

    // MARK: - Tile geometry table & tiling exactness

    func testTileGeometryTable() throws {
        struct Case {
            let width: Int
            let height: Int
            let tile: Int
            let expectedCount: Int
            let label: String
        }

        let cases: [Case] = [
            Case(width: 384, height: 384, tile: 192, expectedCount: 4, label: "exact multiple of 192"),
            Case(width: 1024, height: 576, tile: 192, expectedCount: 18, label: "1024x576 (non-multiple x, exact y)"),
            Case(width: 1920, height: 1072, tile: 192, expectedCount: 60, label: "1920x1072 (exact x, non-multiple y)"),
            Case(width: 200, height: 193, tile: 192, expectedCount: 4, label: "thin 8px / 1px edge tiles"),
            Case(width: 100, height: 80, tile: 192, expectedCount: 1, label: "smaller than one tile"),
            Case(width: 1, height: 1, tile: 192, expectedCount: 1, label: "1x1 single pixel tile"),
            Case(width: 500, height: 300, tile: 0, expectedCount: 1, label: "tile=0 single-tile fallback"),
        ]

        for c in cases {
            let tiles = tileGrid(width: c.width, height: c.height, tile: c.tile)
            XCTAssertEqual(tiles.count, c.expectedCount, "tile count mismatch for \(c.label)")

            var covered = [Int](repeating: 0, count: c.width * c.height)
            for t in tiles {
                XCTAssertGreaterThanOrEqual(t.x0, 0, c.label)
                XCTAssertGreaterThanOrEqual(t.y0, 0, c.label)
                XCTAssertLessThanOrEqual(t.x1, c.width, c.label)
                XCTAssertLessThanOrEqual(t.y1, c.height, c.label)
                XCTAssertLessThan(t.x0, t.x1, c.label)
                XCTAssertLessThan(t.y0, t.y1, c.label)
                for y in t.y0 ..< t.y1 {
                    for x in t.x0 ..< t.x1 {
                        covered[y * c.width + x] += 1
                    }
                }
            }
            XCTAssertTrue(covered.allSatisfy { $0 == 1 }, "every pixel must be covered exactly once for \(c.label)")
        }
    }

    func testTilingExactnessWithFullReceptiveFieldAndCounterTest() throws {
        // Toy 1-block RRDBNet (receptive radius = 1 + 15*1 + 1 = 17) in float32.
        let toySpec = UpscalerSpec(
            model: .illustration,
            key: "toy-1block",
            displayName: "Toy 1-block",
            repo: "local/toy",
            numBlock: 1,
            numFeat: 6,
            numGrowCh: 4,
            nativeScale: 4,
            tile: 16,
            tilePad: 17,
            tensorCount: 42,
            sizeMB: 0.1
        )
        let tensors = makeSyntheticStateDict(spec: toySpec, dtype: .float32, seed: 7)
        let net = try RRDBNet.load(spec: toySpec, tensors: tensors)

        // Deterministic synthetic RGB image (40x44: partial last tile on both axes).
        let w = 44
        let h = 40
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0 ..< rgb.count {
            rgb[i] = UInt8((i * 37 + 13) & 0xFF)
        }

        let untiled = try UpscalePipeline.upscaleRGB(model: net, rgb: rgb, width: w, height: h, tile: 0, tilePad: 0)
        let tiledFullPad = try UpscalePipeline.upscaleRGB(model: net, rgb: rgb, width: w, height: h, tile: 16, tilePad: 17)
        XCTAssertEqual(tiledFullPad, untiled, "tiled with full receptive-field pad must match untiled bit-for-bit")

        // Counter-test: tilePad=0 must NOT match untiled.
        let tiledNoPad = try UpscalePipeline.upscaleRGB(model: net, rgb: rgb, width: w, height: h, tile: 16, tilePad: 0)
        var maxDiff = 0
        for i in 0 ..< untiled.count {
            maxDiff = max(maxDiff, abs(Int(tiledNoPad[i]) - Int(untiled[i])))
        }
        XCTAssertGreaterThanOrEqual(maxDiff, 1, "unpadded tiling should differ from untiled")
    }

    // MARK: - Tensor-name, layout, and input-size guards

    func testTensorNameLayoutAndSizeGuards() throws {
        let spec = UpscalerSpec.illustration
        let valid = makeSyntheticStateDict(spec: spec, dtype: .float16, seed: 1)

        // Valid loads cleanly.
        _ = try RRDBNet.load(spec: spec, tensors: valid)

        // 1. Missing tensor refused.
        var missing = valid
        missing.removeValue(forKey: "body.3.rdb2.conv4.weight")
        XCTAssertThrowsError(try RRDBNet.load(spec: spec, tensors: missing)) { err in
            guard case UpscaleError.tensorMismatch(_, _, let m, let u) = err else {
                return XCTFail("expected tensorMismatch, got \(err)")
            }
            XCTAssertEqual(m, ["body.3.rdb2.conv4.weight"])
            XCTAssertTrue(u.isEmpty)
        }

        // 2. Extra tensor refused.
        var extra = valid
        extra["conv_extra.weight"] = MLXArray.zeros([1, 1, 1, 1], type: Float16.self)
        XCTAssertThrowsError(try RRDBNet.load(spec: spec, tensors: extra)) { err in
            guard case UpscaleError.tensorMismatch(_, _, let m, let u) = err else {
                return XCTFail("expected tensorMismatch, got \(err)")
            }
            XCTAssertTrue(m.isEmpty)
            XCTAssertEqual(u, ["conv_extra.weight"])
        }

        // 3. Wrong block count (photo 23-block loaded as illustration 6-block) refused.
        let photoDict = makeSyntheticStateDict(spec: .photo, dtype: .float16, seed: 2)
        XCTAssertThrowsError(try RRDBNet.load(spec: .illustration, tensors: photoDict)) { err in
            guard case UpscaleError.tensorMismatch = err else {
                return XCTFail("expected tensorMismatch, got \(err)")
            }
        }

        // 4. NCHW layout refused (conv_last.weight [3, 64, 3, 3] instead of [3, 3, 3, 64]).
        var nchw = valid
        nchw["conv_last.weight"] = nchw["conv_last.weight"]!.transposed(0, 3, 1, 2)
        XCTAssertThrowsError(try RRDBNet.load(spec: spec, tensors: nchw)) { err in
            guard case UpscaleError.shapeMismatch(let key, let expected, let got) = err else {
                return XCTFail("expected shapeMismatch, got \(err)")
            }
            XCTAssertEqual(key, "conv_last.weight")
            XCTAssertEqual(expected, [3, 3, 3, 64])
            XCTAssertEqual(got, [3, 64, 3, 3])
        }

        // 5. MAX_RENDER_PIXELS guard (8192*8192 at native x4 -> 2048x2048 OK, 2049x2048 refused).
        XCTAssertNoThrow(try spec.validateInputSize(width: 2048, height: 2048))
        XCTAssertThrowsError(try spec.validateInputSize(width: 2049, height: 2048)) { err in
            guard case UpscaleError.invalidDimensions = err else {
                return XCTFail("expected invalidDimensions, got \(err)")
            }
        }
        XCTAssertThrowsError(try spec.validateInputSize(width: 0, height: 512))
    }

    // MARK: - Cooperative cancellation between tiles

    func testCancellationBetweenTiles() throws {
        let toySpec = UpscalerSpec(
            model: .illustration,
            key: "toy-cancel",
            displayName: "Toy cancel",
            repo: "local/toy",
            numBlock: 1,
            numFeat: 6,
            numGrowCh: 4,
            nativeScale: 4,
            tile: 16,
            tilePad: 2,
            tensorCount: 42,
            sizeMB: 0.1
        )
        let net = try RRDBNet.load(spec: toySpec, tensors: makeSyntheticStateDict(spec: toySpec, dtype: .float32, seed: 3))
        let rgb = [UInt8](repeating: 128, count: 44 * 40 * 3) // 9 tiles at tile=16
        var completed = 0

        XCTAssertThrowsError(
            try UpscalePipeline.upscaleRGB(
                model: net,
                rgb: rgb,
                width: 44,
                height: 40,
                tile: 16,
                tilePad: 2,
                shouldCancel: { completed >= 2 },
                onTile: { done, _ in completed = done }
            )
        ) { err in
            XCTAssertTrue(err is QISCancelled, "expected QISCancelled, got \(err)")
        }
        XCTAssertEqual(completed, 2)
    }

    // MARK: - Helper

    private func makeSyntheticStateDict(spec: UpscalerSpec, dtype: DType, seed: UInt64) -> [String: MLXArray] {
        MLXRandom.seed(seed)
        let nf = spec.numFeat
        let ng = spec.numGrowCh
        var dict: [String: MLXArray] = [:]

        func addConv(_ prefix: String, inC: Int, outC: Int) {
            dict["\(prefix).weight"] = (MLXRandom.normal([outC, 3, 3, inC]) * Float(0.05)).asType(dtype)
            dict["\(prefix).bias"] = MLXArray.zeros([outC]).asType(dtype)
        }

        addConv("conv_first", inC: 3, outC: nf)
        for b in 0 ..< spec.numBlock {
            for rdb in 1 ... 3 {
                let p = "body.\(b).rdb\(rdb)"
                addConv("\(p).conv1", inC: nf, outC: ng)
                addConv("\(p).conv2", inC: nf + ng, outC: ng)
                addConv("\(p).conv3", inC: nf + 2 * ng, outC: ng)
                addConv("\(p).conv4", inC: nf + 3 * ng, outC: ng)
                addConv("\(p).conv5", inC: nf + 4 * ng, outC: nf)
            }
        }
        addConv("conv_body", inC: nf, outC: nf)
        addConv("conv_up1", inC: nf, outC: nf)
        addConv("conv_up2", inC: nf, outC: nf)
        addConv("conv_hr", inC: nf, outC: nf)
        addConv("conv_last", inC: nf, outC: 3)
        eval(Array(dict.values))
        return dict
    }
}
