// swift-tools-version: 6.0
import PackageDescription

let swift5: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let package = Package(
    name: "QIS",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "QISCore", targets: ["QISCore"]),
        .library(name: "QISUI", targets: ["QISUI"]),
        .executable(name: "QIS", targets: ["QIS"]),
        .executable(name: "qis-verify", targets: ["QISVerify"]),
    ],
    dependencies: [
        // The shared model store client and the in-app Models sheet (AppModels, ModelsSheet); QIS is an app of the suite. Consumed by path in development.
        .package(path: "../../../QuantumKit"),
    ],
    targets: [
        .target(
            name: "QISCore",
            dependencies: [
                .product(name: "QuantumStore", package: "QuantumKit"),
                .product(name: "QuantumModels", package: "QuantumKit"),
                .product(name: "QuantumRewriting", package: "QuantumKit"),
                .product(name: "QuantumSafety", package: "QuantumKit"),
            ],
            path: "Sources/QISCore",
            resources: [
                .process("Resources"),
            ],
            swiftSettings: swift5
        ),
        .target(
            name: "QISUI",
            dependencies: [
                "QISCore",
                .product(name: "QuantumStore", package: "QuantumKit"),
                .product(name: "QuantumModels", package: "QuantumKit"),
                .product(name: "QuantumUI", package: "QuantumKit"),
                .product(name: "QuantumUpdates", package: "QuantumKit"),
                .product(name: "QuantumSafety", package: "QuantumKit"),
            ],
            path: "Sources/QISUI",
            swiftSettings: swift5
        ),
        .executableTarget(
            name: "QIS",
            dependencies: ["QISCore", "QISUI"],
            path: "Sources/QIS",
            swiftSettings: swift5
        ),
        .executableTarget(
            name: "QISVerify",
            dependencies: ["QISCore", "QISUI"],
            path: "Sources/QISVerify",
            swiftSettings: swift5
        ),
        .executableTarget(
            name: "FakeQISEngine",
            path: "Tests/FakeQISEngine",
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QISCoreTests",
            dependencies: [
                "QISCore", "QISUI", "FakeQISEngine",
                .product(name: "QuantumStore", package: "QuantumKit"),
                .product(name: "QuantumModels", package: "QuantumKit"),
                .product(name: "QuantumSafety", package: "QuantumKit"),
            ],
            path: "Tests/QISCoreTests",
            swiftSettings: swift5
        ),
    ]
)
