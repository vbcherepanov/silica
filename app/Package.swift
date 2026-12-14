// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Silica",
    defaultLocalization: "en",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "SilicaApp", targets: ["SilicaApp"]),
        .library(name: "SilicaKit", targets: ["SilicaKit"]),
    ],
    targets: [
        .target(name: "SilicaKit", resources: [.process("Resources")]),
        .executableTarget(name: "SilicaApp", dependencies: ["SilicaKit"]),
        .target(name: "SilicaTestSupport", dependencies: ["SilicaKit"]),
        .executableTarget(name: "FakeAdminServer", dependencies: ["SilicaTestSupport", "SilicaKit"]),
        .testTarget(name: "SilicaKitTests", dependencies: ["SilicaKit", "SilicaTestSupport"]),
    ]
)
