import Foundation
import QuantumStore

// MARK: - The one file that names Hugging Face (plan D12, brief A1c)
//
// The model store installs published models; the models QIS converts itself (Anima, H3-Image) are the only thing the app
// downloads. Every upstream pin lives here, in this one file: repo, commit, path, size and sha256 of each file (from the
// Hugging Face API, `?blobs=true`; the small files that are not LFS objects were hashed once from their pinned bytes).
// The grep gate in `StoreJobTests` allows `huggingface.co` in this file only.

/// One pinned upstream file.
public struct UpstreamFile: Sendable, Hashable {
    public let repo: String
    public let revision: String
    /// Path in the upstream repo; also the key the engine's `convert` reads (`weights.files`).
    public let path: String
    public let bytes: Int64
    public let sha256: String

    public init(repo: String, revision: String, path: String, bytes: Int64, sha256: String) {
        self.repo = repo; self.revision = revision; self.path = path; self.bytes = bytes; self.sha256 = sha256
    }

    /// `https://huggingface.co/<repo>/resolve/<revision>/<path>` (built by QuantumStore's `HuggingFaceURL`).
    public func url() throws -> URL { try HuggingFaceURL.resolve(repo: repo, revision: revision, path: path) }
}

/// The upstream files of one converted model.
public struct UpstreamSource: Sendable, Hashable {
    /// The main upstream repo (first entry of the manifest's `provenance.sources`).
    public let repo: String
    public let revision: String
    /// The model page, shown with the licence step.
    public let pageURL: URL
    /// The files that go to the converter, then the licence file.
    public let files: [UpstreamFile]
    /// Path of the licence text among `files` (becomes the manifest's top-level `LICENSE`); not sent to the engine.
    public let licensePath: String
    /// The other repos the files come from, named in the NOTICE.
    public let companions: [(repo: String, revision: String)]

    public init(repo: String, revision: String, pageURL: URL, files: [UpstreamFile], licensePath: String,
                companions: [(repo: String, revision: String)] = []) {
        self.repo = repo; self.revision = revision; self.pageURL = pageURL; self.files = files
        self.licensePath = licensePath; self.companions = companions
    }

    public static func == (a: UpstreamSource, b: UpstreamSource) -> Bool { a.repo == b.repo && a.revision == b.revision && a.files == b.files }
    public func hash(into h: inout Hasher) { h.combine(repo); h.combine(revision); h.combine(files) }

    /// The manifest's `provenance.sources`: the main repo, then every companion repo, each at its pinned revision.
    public var provenanceSources: [ProvenanceSource] {
        [ProvenanceSource(repo: repo, revision: revision, role: "model")]
            + companions.map { ProvenanceSource(repo: $0.repo, revision: $0.revision, role: "companion") }
    }

    /// What `install` downloads.
    public var downloadBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    /// What the converter reads (everything but the licence text).
    public var engineFiles: [UpstreamFile] { files.filter { $0.path != licensePath } }

    private static let h3Repo = "MiniMaxAI/MiniMax-H3-Image"
    private static let h3Revision = "8ced60068623def5b74b4d10558117cb61d6482d"

    private static func h3(_ path: String, _ bytes: Int64, _ sha256: String) -> UpstreamFile {
        UpstreamFile(repo: h3Repo, revision: h3Revision, path: path, bytes: bytes, sha256: sha256)
    }

    /// H3-Image: the transformer (12 shards), the VAE and the tokenizer from `MiniMaxAI/MiniMax-H3-Image`, plus its licence.
    /// The text encoder is not here: it is the published `qwen3-vl-32b-text-encoder` (a `from` component, A1d). The tokenizer is
    /// H3's own (its `tokenizer_config.json` differs from the published encoder's, A1c STOP). Three of its four files are
    /// byte-identical to `Qwen/Qwen3-VL-32B-Instruct` (equal git blob ids, not downloaded again: sha256 from the published encoder
    /// manifest); `tokenizer_config.json`, `vae_diffusers/config.json` and the licence were hashed from their fetched bytes.
    /// Shards 66 289 430 576 B + VAE 2 336 973 400 B.
    public static let h3Image = UpstreamSource(
        repo: h3Repo, revision: h3Revision,
        pageURL: URL(string: "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image")!,
        files: [
            h3("LICENSE", 18_208, "0ec3bb5e6d9e885fa2aaf15e84689e50fd51f42b53fa24d3a64ed9d8c76d423b"),
            h3("transformer_diffusers/diffusion_pytorch_model-00001-of-00012.safetensors", 5_436_941_096, "acb9c4df2881b529aeb18ef2c13be62a19bf20792ef067f637ae5bcac17a6766"),
            h3("transformer_diffusers/diffusion_pytorch_model-00002-of-00012.safetensors", 5_841_279_952, "20600886fede3ee00b82b8f7f344528a4e774a8c16271e8ec5b63de9408ba3bc"),
            h3("transformer_diffusers/diffusion_pytorch_model-00003-of-00012.safetensors", 5_472_841_128, "883a6641265a84a047b1489812e1596aa3e8ab58e14473613a806dafe129ff20"),
            h3("transformer_diffusers/diffusion_pytorch_model-00004-of-00012.safetensors", 5_472_883_512, "472b99ea4f2ff9438458c51ca90ba971056a35035bb50eaade8b5ecc502d87a8"),
            h3("transformer_diffusers/diffusion_pytorch_model-00005-of-00012.safetensors", 5_839_161_384, "bb4f48e6bb159cbf38852c95ee062688c0c6de2e72f873d545d6b5430dc5cef8"),
            h3("transformer_diffusers/diffusion_pytorch_model-00006-of-00012.safetensors", 5_472_862_856, "f347869ee1f1f9ba2649f8eae5833cdecae4c683b8ef11ffa4d9315eeae2b1ad"),
            h3("transformer_diffusers/diffusion_pytorch_model-00007-of-00012.safetensors", 5_472_861_800, "b7c12409e0f6a7f308491e780fb116dca104549ae1f9b823de0391d4850fa273"),
            h3("transformer_diffusers/diffusion_pytorch_model-00008-of-00012.safetensors", 5_839_161_384, "00b658c99072db8c72e423a4484646d3f9d8d32d6a6ebf143fd4ea0d281dc0e2"),
            h3("transformer_diffusers/diffusion_pytorch_model-00009-of-00012.safetensors", 5_472_862_856, "4193119f57bd7467c32e834f632efc515535110fc39abc23ee10a98129eabd64"),
            h3("transformer_diffusers/diffusion_pytorch_model-00010-of-00012.safetensors", 5_472_861_800, "6935231d3ed470c99409912b6ef1c8986eb69ed8a1b61c0da7e198649841bd00"),
            h3("transformer_diffusers/diffusion_pytorch_model-00011-of-00012.safetensors", 5_839_161_384, "5f9927066a8adadfb6f50d73e0c3c96080d1be5f8fdba052ed29351c9d88cbde"),
            h3("transformer_diffusers/diffusion_pytorch_model-00012-of-00012.safetensors", 4_656_551_424, "aa9e750dadffb82781d2b239869f85950b42c9d1322b402025541686f1c2a729"),
            h3("vae_diffusers/config.json", 1_975, "6d809326cc9a46763e810777d71d2fdddbd5df820d5644e8fe778ea97d9913a4"),
            h3("vae_diffusers/diffusion_pytorch_model.safetensors", 2_336_973_400, "5bb2809698c3989033f719ece2243f277fefedef1dd9a1d05f3d4136b2f93b35"),
            h3("tokenizer/tokenizer.json", 7_032_403, "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
            h3("tokenizer/tokenizer_config.json", 11_003, "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"),
            h3("tokenizer/vocab.json", 2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
            h3("tokenizer/merges.txt", 1_671_839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
        ],
        licensePath: "LICENSE")

    private static let animaRepo = "circlestone-labs/Anima"
    private static let animaRevision = "6e0b2da2112573380abfb6a1435a60a994b254f2"
    private static let animaBaseRepo = "circlestone-labs/Anima-Base-v1.0-Diffusers"
    private static let animaBaseRevision = "073c3a9db359c31ad0e8aa268d15775473c2176c"

    private static func anima(_ path: String, _ bytes: Int64, _ sha256: String) -> UpstreamFile {
        UpstreamFile(repo: animaRepo, revision: animaRevision, path: path, bytes: bytes, sha256: sha256)
    }
    private static func animaBase(_ path: String, _ bytes: Int64, _ sha256: String) -> UpstreamFile {
        UpstreamFile(repo: animaBaseRepo, revision: animaBaseRevision, path: path, bytes: bytes, sha256: sha256)
    }

    /// Anima: both DiTs, the Qwen3-0.6B text encoder and the licence from `circlestone-labs/Anima`; VAE and tokenizers from the
    /// `Anima-Base-v1.0-Diffusers` companion. 9 824 274 666 bytes in all.
    public static let anima = UpstreamSource(
        repo: animaRepo, revision: animaRevision,
        pageURL: URL(string: "https://huggingface.co/circlestone-labs/Anima")!,
        files: [
            anima("LICENSE.md", 18259, "761ed5af40f4be63701fdd6a52336c23778961a4fb4e3cd20e4259a501e4e7f8"),
            anima("split_files/diffusion_models/anima-aesthetic-v1.1.safetensors", 4_182_230_656,
                  "3c1868387a3a1ff504bbb87c33678321965ead381fcf87afbd0264daa600c082"),
            anima("split_files/diffusion_models/anima-turbo-v1.0.safetensors", 4_182_230_656,
                  "c0b905034510750a505d21aa96c81718f4ffcc500777318421f58a88636e2174"),
            anima("split_files/text_encoders/qwen_3_06b_base.safetensors", 1_192_135_096,
                  "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
            animaBase("vae/config.json", 753, "f9917414da358ab86f0f5b53975015d74fa4fc2973a7dc6a5b1bea5cf2592798"),
            animaBase("vae/diffusion_pytorch_model.safetensors", 253_806_966,
                      "0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344"),
            animaBase("tokenizer/tokenizer.json", 11_422_924, "476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09"),
            animaBase("tokenizer/tokenizer_config.json", 421, "6b589ccd67dac34cfd9e274864e34c819309cec98d99bb76aa1e13faf217d03e"),
            animaBase("tokenizer/chat_template.jinja", 2427, "44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5"),
            animaBase("t5_tokenizer/tokenizer.json", 2_424_069, "2432e8aa83414a69884a5cbd54a68f528c042d1f30780affbefcbb85091f022e"),
            animaBase("t5_tokenizer/tokenizer_config.json", 2439, "3b5e68830ffc0f92ddf95b0e3994991c27926e38ead3575a9a5c0e0d6e90140d"),
        ],
        licensePath: "LICENSE.md",
        companions: [(animaBaseRepo, animaBaseRevision)])
}

public enum UpstreamDownloadError: Error, Equatable, LocalizedError {
    case unexpectedStart(path: String)
    case tooLong(path: String, expected: Int64)
    case mismatch(path: String, expected: String, got: String)
    case sizeMismatch(path: String, expected: Int64, got: Int64)

    public var errorDescription: String? {
        switch self {
        case .unexpectedStart(let p): return "\(p): the server did not start at the beginning of the file."
        case .tooLong(let p, let n): return "\(p): the download is longer than the pinned \(n) bytes."
        case .sizeMismatch(let p, let e, let g): return "\(p): downloaded \(g) bytes, the pinned file has \(e)."
        case .mismatch(let p, _, _): return "\(p): the download does not match its pinned SHA-256; nothing was kept."
        }
    }
}

/// Downloads pinned upstream files into the store's tmp through writers of the conversion context.
public enum UpstreamDownloader {
    /// Streams `file` into `writer`, checking the pinned size while it arrives and the pinned SHA-256 at the end.
    /// A mismatch throws and leaves the writer's file to the context's clean-up. Honours task cancellation per chunk.
    public static func download(
        _ file: UpstreamFile, with transport: any BlobTransport, into writer: HashingWriter,
        onBytes: @Sendable (Int64) -> Void
    ) async throws -> VerifiedFile {
        let response = try await transport.fetch(try file.url(), from: 0)
        guard response.startOffset == 0 else { throw UpstreamDownloadError.unexpectedStart(path: file.path) }
        for try await chunk in response.body {
            try Task.checkCancellation()
            try writer.append(chunk)
            guard writer.bytesWritten <= file.bytes else { throw UpstreamDownloadError.tooLong(path: file.path, expected: file.bytes) }
            onBytes(Int64(chunk.count))
        }
        try Task.checkCancellation()
        let done = try writer.finish()
        guard done.bytes == file.bytes else {
            throw UpstreamDownloadError.sizeMismatch(path: file.path, expected: file.bytes, got: done.bytes)
        }
        guard done.sha256 == file.sha256 else {
            throw UpstreamDownloadError.mismatch(path: file.path, expected: file.sha256, got: done.sha256)
        }
        return done
    }
}
