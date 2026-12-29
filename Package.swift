// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "CertMath",
    products: [
        .library(name: "CertMath", targets: ["CertMath"]),
    ],
    targets: [
        .target(
            name: "CertMath",
            path: "generated",
            exclude: [
                "certmath.wgsl",
                "certmath.metal",
                "certmath.h",
                "certmath.rs",
                "certify.html",
            ],
            sources: ["CertMath.swift"]
        ),
        .testTarget(
            name: "CertMathTests",
            dependencies: ["CertMath"],
            path: "Tests/CertMathTests"
        ),
    ]
)
