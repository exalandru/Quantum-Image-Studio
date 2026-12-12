import CryptoKit
import Foundation
import QuantumModels
import QuantumStore
import XCTest
@testable import QISCore

/// A sample `weights` value for request-building tests (one tiny model, logical path → absolute path).
enum TestWeights {
    static func sample(_ modelId: String = "krea-2-turbo") -> EngineWeights {
        EngineWeights(models: [EngineModelWeights(
            modelId: modelId, variant: "q8", bits: 8, groupSize: 64,
            files: ["transformer/diffusion_pytorch_model.safetensors": "/store/blobs/aa"])])
    }
}

extension ModelEntry {
    /// The entry as if runnable: FLUX is `planned` in the product, and the request builder refuses it.
    var runnableCopy: ModelEntry { var m = self; m.status = .available; return m }
}

/// A temp store root, an in-memory catalogue with every model QIS lists in `quantum-requirements.json` (tiny files laid out
/// as the published models are), and a `ModelSource` on them. Never the network, never the user's store.
@MainActor
final class TestStoreEnv {
    let root: URL
    let store: ModelStore
    let transport: MemoryTransport
    let catalogue: MemoryCatalogue
    let source: ModelSource

    static let bundle = "com.exalandru.qis"

    /// Deterministic bytes that differ per tag.
    nonisolated static func data(_ tag: String, _ count: Int = 2048) -> Data {
        var d = Data(); var i = 0
        while d.count < count { d.append(contentsOf: SHA256.hash(data: Data("\(tag)#\(i)".utf8))); i += 1 }
        return d.prefix(count)
    }

    private static func license(_ id: String) -> License {
        License(id: id, name: id, acceptance: .none, contentFilter: .none)
    }

    /// The files of one image model: the layout the engine reads (PROTOCOL.md "Logical paths each family reads").
    private static func imageFiles(_ id: String, extra: [(String, String)] = []) -> [MemoryCatalogue.File] {
        var specs: [(String, String)] = [
            ("text_encoder", "text_encoder/model.safetensors"),
            ("tokenizer", "tokenizer/tokenizer.json"),
            ("tokenizer", "tokenizer/tokenizer_config.json"),
            ("transformer", "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"),
            ("transformer", "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"),
            ("vae", "vae/diffusion_pytorch_model.safetensors"),
        ]
        specs += extra.map { ($0.0, $0.1) }
        var files = specs.map { MemoryCatalogue.File(remote: "\(id)/\($0.1)", logical: $0.1, component: $0.0, data: data("\(id):\($0.1)")) }
        files.append(MemoryCatalogue.File(remote: "\(id)/LICENSE", logical: "LICENSE", component: nil, data: data("\(id):LICENSE")))
        return files
    }

    /// Tiny stand-ins for Anima's upstream files: the real paths and repos, small bytes, their real SHA-256 (so the download is
    /// checked exactly as the pinned one is). Served by the in-memory transport at the real URLs; nothing leaves the machine.
    static let animaSource: UpstreamSource = {
        let main = "up/anima", base = "up/anima-base", rev = String(repeating: "a", count: 40), baseRev = String(repeating: "b", count: 40)
        func f(_ repo: String, _ r: String, _ path: String, _ size: Int) -> UpstreamFile {
            let d = data("upstream:\(path)", size)
            return UpstreamFile(repo: repo, revision: r, path: path, bytes: Int64(d.count), sha256: SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined())
        }
        return UpstreamSource(
            repo: main, revision: rev, pageURL: URL(string: "https://example.test/anima")!,
            files: [
                f(main, rev, "LICENSE.md", 700),
                f(main, rev, "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors", 96 * 1024),
                f(main, rev, "split_files/diffusion_models/anima-turbo-v1.0.safetensors", 96 * 1024),
                f(main, rev, "split_files/text_encoders/qwen_3_06b_base.safetensors", 48 * 1024),
                f(base, baseRev, "vae/config.json", 300),
                f(base, baseRev, "vae/diffusion_pytorch_model.safetensors", 24 * 1024),
                f(base, baseRev, "tokenizer/tokenizer.json", 8 * 1024),
                f(base, baseRev, "tokenizer/tokenizer_config.json", 200),
                f(base, baseRev, "tokenizer/chat_template.jinja", 200),
                f(base, baseRev, "t5_tokenizer/tokenizer.json", 4 * 1024),
                f(base, baseRev, "t5_tokenizer/tokenizer_config.json", 200),
            ],
            licensePath: "LICENSE.md", companions: [(base, baseRev)])
    }()

    /// Tiny stand-ins for H3-Image's upstream files (two of its twelve shards; the real paths, repo and sizes' shape).
    static let h3Source: UpstreamSource = {
        let repo = "up/h3", rev = String(repeating: "c", count: 40)
        func f(_ path: String, _ size: Int) -> UpstreamFile {
            let d = data("upstream:\(path)", size)
            return UpstreamFile(repo: repo, revision: rev, path: path, bytes: Int64(d.count), sha256: SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined())
        }
        return UpstreamSource(
            repo: repo, revision: rev, pageURL: URL(string: "https://example.test/h3")!,
            files: [
                f("LICENSE", 900),
                f("transformer_diffusers/diffusion_pytorch_model-00001-of-00002.safetensors", 48 * 1024),
                f("transformer_diffusers/diffusion_pytorch_model-00002-of-00002.safetensors", 48 * 1024),
                f("vae_diffusers/config.json", 300),
                f("vae_diffusers/diffusion_pytorch_model.safetensors", 24 * 1024),
                f("tokenizer/tokenizer.json", 8 * 1024),
                f("tokenizer/tokenizer_config.json", 200),
                f("tokenizer/vocab.json", 4 * 1024),
                f("tokenizer/merges.txt", 4 * 1024),
            ],
            licensePath: "LICENSE")
    }()

    /// The bytes served for an upstream file of `animaSource` / `h3Source`.
    static func upstreamData(_ file: UpstreamFile) -> Data { data("upstream:\(file.path)", Int(file.bytes)) }

    /// The published Qwen3-VL-32B text encoder (catalogue release 2) in q8, q6 and q4, laid out as the published one is: its
    /// `text_encoder/` component and its own `tokenizer/` (which H3-Image must not take, A1d).
    static func addEncoder(to cat: MemoryCatalogue) throws {
        let id = "qwen3-vl-32b-text-encoder"
        var variants: [MemoryCatalogue.VariantSpec] = []
        for v in [Variant.q8, .q6, .q4] {
            let specs: [(String, String)] = [
                ("text_encoder", "text_encoder/config.json"), ("text_encoder", "text_encoder/model-00001-of-00002.safetensors"),
                ("text_encoder", "text_encoder/model.safetensors.index.json"),
                ("tokenizer", "tokenizer/merges.txt"), ("tokenizer", "tokenizer/tokenizer.json"),
                ("tokenizer", "tokenizer/tokenizer_config.json"), ("tokenizer", "tokenizer/vocab.json"),
            ]
            let files = specs.map { MemoryCatalogue.File(remote: "\(id)/\(v.rawValue)/\($0.1)", logical: $0.1, component: $0.0, data: data("\(id)/\(v.rawValue):\($0.1)")) }
            variants.append(MemoryCatalogue.VariantSpec(variant: v, files: files))
        }
        _ = try cat.add(modelId: id, displayName: "Qwen3-VL-32B Text Encoder", license: License(id: "apache-2.0", name: "Apache License 2.0", acceptance: .none, contentFilter: .none), release: 2, variants: variants)
    }

    /// The one `krea-2-styles` model (native): `lora/<style>.safetensors` ×9, as QuantumPublish's `krea-lora` publishes it.
    static func addKreaStyles(to cat: MemoryCatalogue) throws {
        let id = KreaStyleCatalogue.storeModelId
        let files = KreaStyleCatalogue.bundled.styles.map { style in
            MemoryCatalogue.File(remote: "\(id)/\(style.file)", logical: style.file, component: "lora", data: data("\(id):\(style.file)", 4096))
        }
        try cat.add(modelId: id, displayName: "Krea 2 Styles", license: License(id: "krea-2-community", name: "Krea 2 Community License", acceptance: .none, contentFilter: .none), release: 1, variants: [.init(variant: .native, files: files)])
    }

    /// The published LTX-2.5 distilled model (q8), laid out as PROTOCOL.md lists its logical paths. Only when asked: until it is
    /// published, the catalogue the app sees does not list it.
    static func addLTX(to cat: MemoryCatalogue) throws {
        let id = VideoCatalogue.ltx25StoreModelID
        let specs: [(String, String)] = [
            ("transformer", "transformer/model-00001.safetensors"),
            ("text_encoder", "text_encoder/model-00001.safetensors"),
            ("video_vae", "video_vae/ltx-2.5-video-vae-conv-bf16.safetensors"),
            ("video_vae", "video_vae/ltx-2.5-video-vae-bf16.safetensors"),
            ("audio_vae", "audio_vae/ltx-2.5-audio-vae-bf16.safetensors"),
            ("upscaler", "upscaler/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
            ("tokenizer", "tokenizer/tokenizer.json"),
            ("tokenizer", "tokenizer/tokenizer_config.json"),
        ]
        let files = specs.map { MemoryCatalogue.File(remote: "\(id)/q8/\($0.1)", logical: $0.1, component: $0.0, data: data("\(id):\($0.1)")) }
        try cat.add(modelId: id, displayName: "LTX-2.5", license: license("ltx-2.5"), release: 2, variants: [.init(variant: .q8, files: files)])
    }

    /// The published Wan 2.2 models (q8): TI2V-5B (`transformer/`) and I2V-A14B (two experts and the Lightning LoRAs), as PROTOCOL.md lists them.
    static func addWan(to cat: MemoryCatalogue) throws {
        func files(_ id: String, _ specs: [(String, String)]) -> [MemoryCatalogue.File] {
            specs.map { MemoryCatalogue.File(remote: "\(id)/q8/\($0.1)", logical: $0.1, component: $0.0, data: data("\(id):\($0.1)")) }
        }
        let common: [(String, String)] = [("text_encoder", "text_encoder/model-00001.safetensors"), ("tokenizer", "tokenizer/tokenizer.json"), ("tokenizer", "tokenizer/tokenizer_config.json")]
        try cat.add(modelId: VideoCatalogue.wanTI2VStoreModelID, displayName: "Wan 2.2 TI2V-5B", license: license("apache-2.0"), release: 2, variants: [.init(variant: .q8, files: files(
            VideoCatalogue.wanTI2VStoreModelID, common + [("transformer", "transformer/model-00001.safetensors"), ("vae", "vae/Wan2.2_VAE.safetensors")]))])
        try cat.add(modelId: VideoCatalogue.wanI2VStoreModelID, displayName: "Wan 2.2 I2V-A14B", license: license("apache-2.0"), release: 2, variants: [.init(variant: .q8, files: files(
            VideoCatalogue.wanI2VStoreModelID, common + [("transformer_high_noise", "transformer_high_noise/model-00001.safetensors"), ("transformer_low_noise", "transformer_low_noise/model-00001.safetensors"),
                                                         ("lora_high_noise", "lora_high_noise/model.safetensors"), ("lora_low_noise", "lora_low_noise/model.safetensors"), ("vae", "vae/Wan2.1_VAE.safetensors")]))])
        try cat.add(modelId: VideoCatalogue.skyreelsR2VStoreModelID, displayName: "SkyReels V3 R2V", license: license("skywork-community"), release: 2, variants: [.init(variant: .q8, files: files(
            VideoCatalogue.skyreelsR2VStoreModelID, common + [("transformer", "transformer/model-00001.safetensors"), ("vae", "vae/Wan2.1_VAE.safetensors")]))])
    }

    static func make(freeBytes: Int64 = 1 << 40, includeLTX: Bool = false, includeWan: Bool = false, includeContentFilter: Bool = false) async throws -> TestStoreEnv {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-store-\(UUID().uuidString)", isDirectory: true)
        let transport = MemoryTransport()
        let cat = MemoryCatalogue(transport: transport)
        func image(_ id: String, _ name: String, release: Int = 1, extra: [(String, String)] = []) throws {
            try cat.add(modelId: id, displayName: name, license: license("lic-\(id)"), release: release,
                        variants: [.init(variant: .q8, files: imageFiles(id, extra: extra))])
        }
        try image("krea-2-turbo", "Krea 2 Turbo")
        try image("qwen-image-2.1", "Qwen-Image 2.1")
        try image("ideogram-4.6-dev", "Ideogram 4.6 Dev", release: 2)
        try image("fibo-2-dev", "Fibo 2.0 Dev")
        try image("fibo-2-edit-turbo", "Fibo 2.0 Edit Turbo")
        try image("moss-image-sft", "MOSS-Image SFT", release: 2)
        try cat.add(modelId: "stylus-4b", displayName: "Stylus 4B", license: license("apache-2.0"), release: 1, variants: [.init(variant: .q8, files: [
            .init(remote: "stylus/model/config.json", logical: "model/config.json", component: "model", data: data("stylus-4b:model/config.json")),
            .init(remote: "stylus/model/model.safetensors", logical: "model/model.safetensors", component: "model", data: data("stylus-4b:model/model.safetensors")),
            .init(remote: "stylus/model/stylus.json", logical: "model/stylus.json", component: "model", data: data("stylus-4b:model/stylus.json")),
            .init(remote: "stylus/tokenizer/tokenizer.json", logical: "tokenizer/tokenizer.json", component: "tokenizer", data: data("stylus-4b:tokenizer/tokenizer.json")),
            .init(remote: "stylus/tokenizer/tokenizer_config.json", logical: "tokenizer/tokenizer_config.json", component: "tokenizer", data: data("stylus-4b:tokenizer/tokenizer_config.json")),
        ])])
        try addEncoder(to: cat)
        try addKreaStyles(to: cat)
        if includeLTX { try addLTX(to: cat) }
        if includeWan { try addWan(to: cat) }
        if includeContentFilter {
            // ADR 0008: the classifier, kind safety, one native variant (tiny stand-in bytes: the fake engine never loads it).
            try cat.add(modelId: ContentFilterPolicy.storeModelID, displayName: "Content Filter (Freepik)", license: license("mit"), release: 1,
                        variants: [.init(variant: .native, files: [
                            .init(remote: "content-filter-freepik/model.safetensors", logical: "model.safetensors", component: "model",
                                  data: data("content-filter-freepik:model.safetensors")),
                        ])])
        }
        try cat.publish()
        for file in animaSource.files { transport.register(try file.url().absoluteString, upstreamData(file)) }
        for file in h3Source.files { transport.register(try file.url().absoluteString, upstreamData(file)) }
        let store = ModelStore(layout: StoreLayout(root: root), bundleId: bundle)
        let source = ModelSource(store: store, transport: transport, animaSource: animaSource, h3Source: h3Source, physicalMemoryGB: 96, freeSpace: { _ in freeBytes })
        let env = TestStoreEnv(root: root, store: store, transport: transport, catalogue: cat, source: source)
        try await store.open()
        await source.refreshCatalogue()
        return env
    }

    private init(root: URL, store: ModelStore, transport: MemoryTransport, catalogue: MemoryCatalogue, source: ModelSource) {
        self.root = root; self.store = store; self.transport = transport; self.catalogue = catalogue; self.source = source
    }

    /// Installs the Models row holding `modelId` through the sheet's own controller (`select`, `get`), as the user does.
    func install(_ modelId: String, _ variant: Variant? = nil, file: StaticString = #filePath, line: UInt = #line) async throws {
        let models = source.models
        let row = try XCTUnwrap(models.rows.first { $0.modelIds.contains(modelId) }, "no Models row for \(modelId)", file: file, line: line)
        models.select(row.id, variant ?? row.variants.first ?? .native)
        models.get(row.id)
        await models.waitForInstall()
        await source.reload()
        XCTAssertNotNil(source.models.row(row.id)?.installedVariant, "\(modelId) did not install: \(String(describing: source.models.activities[row.id]))", file: file, line: line)
    }

    /// Every file the model's manifest lists is under the store root.
    func cleanUp() { try? FileManager.default.removeItem(at: root) }
}

extension GenerationQueue {
    /// A queue as the tests written before ADR 0008 built it: the content filter bypassed (the Debug-only switch, set on the queue
    /// itself so the suite does not depend on the environment). The filter has its own tests (`ContentFilterTests`).
    static func unfiltered(store: Store, engine: EngineHost, models: ModelSource, paths: Paths? = nil) -> GenerationQueue {
        let q = GenerationQueue(store: store, engine: engine, models: models, paths: paths)
        q.contentFilterBypass = true
        return q
    }
}
