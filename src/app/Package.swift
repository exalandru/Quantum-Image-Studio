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
    targets: [
        .target(
            name: "QISCore",
            path: "Sources/QISCore",
            resources: [
                .process("Resources"),
            ],
            swiftSettings: swift5
        ),
        .target(
            name: "QISUI",
            dependencies: ["QISCore"],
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
            dependencies: ["QISCore", "QISUI", "FakeQISEngine"],
            path: "Tests/QISCoreTests",
            swiftSettings: swift5
        ),
    ]
)
