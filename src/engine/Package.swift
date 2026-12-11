// swift-tools-version: 6.0
//
// QISEngine — MLX Swift image engine for Quantum Image Studio.
// Ground truth: mflux 0.19 (Python MLX); LTX-2.5 (`LTX25/`): Lightricks LTX-2 (PyTorch) at c3a7efb.
import PackageDescription

let package = Package(
    name: "QISEngine",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "QISEngine", targets: ["QISEngine"]),
        .executable(name: "qis-bench", targets: ["QISBench"]),
        .executable(name: "qis-engine", targets: ["QISEngineServer"]),
        .executable(name: "qis-rewrite", targets: ["QISRewrite"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
        // The rewriter logic the engine shares with Quantum Music Composer (Foundation only).
        .package(path: "../../../QuantumKit"),
        // The image content classifier (ADR 0008): the engine scores outputs where the pixels are, with the MLX it already holds.
        .package(path: "../../../QuantumKit/ContentFilter"),
    ],
    targets: [
        .target(
            name: "QISEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "QuantumRewriting", package: "QuantumKit"),
                .product(name: "QuantumContentFilter", package: "ContentFilter"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QISBench",
            dependencies: [
                "QISEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QISEngineServer",
            dependencies: [
                "QISEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QISRewrite",
            dependencies: [
                "QISEngine",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "QuantumRewriting", package: "QuantumKit"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // Test-only: the real-weight data layout, the shared-store reader and the skip/strict helper (not a product).
        .target(name: "QISTestSupport", path: "Tests/QISTestSupport"),
        .testTarget(
            name: "QISEngineTests",
            dependencies: [
                "QISEngine",
                "QISTestSupport",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "QuantumRewriting", package: "QuantumKit"),
                .product(name: "QuantumContentFilter", package: "ContentFilter"),
            ],
            exclude: ["Fixtures"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "QISEngineServerTests",
            dependencies: [
                "QISEngine",
                "QISTestSupport",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
