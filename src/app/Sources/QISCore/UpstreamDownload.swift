import Foundation
import QuantumStore

// MARK: - The one file that names Hugging Face (plan D12, brief A1c)
//
// The model store installs published models; the models QIS converts itself (Anima, later H3-Image) are the only thing the app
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
    /// The repo the manifest's provenance names (`sourceRepo` / `sourceRevision`).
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

    /// What `install` downloads.
    public var downloadBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    /// What the converter reads (everything but the licence text).
    public var engineFiles: [UpstreamFile] { files.filter { $0.path != licensePath } }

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
