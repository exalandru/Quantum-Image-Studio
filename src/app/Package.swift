// swift-tools-version: 6.0
import PackageDescription

let swift5: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let package = Package(
    name: "QIS",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "QISCore", targets: ["QISCore"]),
        .executable(name: "QIS", targets: ["QIS"]),
    ],
    targets: [
        .target(
            name: "QISCore",
            path: "Sources/QISCore",
            swiftSettings: swift5
        ),
        .executableTarget(
            name: "QIS",
            dependencies: ["QISCore"],
            path: "Sources/QIS",
            swiftSettings: swift5
        ),
        .executableTarget(
            name: "FakeQISEngine",
            path: "Tests/FakeQISEngine",
            swiftSettings: swift5
        ),
        .testTarget(
            name: "QISCoreTests",
            dependencies: ["QISCore", "FakeQISEngine"],
            path: "Tests/QISCoreTests",
            swiftSettings: swift5
        ),
    ]
)
