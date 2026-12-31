import CertMath
import Foundation
import XCTest

final class CertMathTests: XCTestCase {
    func testSpecialValuesAndWrappers() {
        XCTAssertEqual(CertMath.expBits(0), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.exp(0.0), 1.0)
        XCTAssertEqual(CertMath.exp2Bits(Float(-149.0).bitPattern), 1)
        XCTAssertEqual(CertMath.exp2Bits(Float(-150.0).bitPattern), 0)
        XCTAssertEqual(CertMath.logBits(Float(1.0).bitPattern), 0)
        XCTAssertEqual(CertMath.sinBits(0x8000_0000), 0x8000_0000)
        XCTAssertEqual(CertMath.cosBits(0), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.tanhBits(Float(45.0).bitPattern), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.tanhBits(0x3000_0000), 0x3000_0000)
        XCTAssertEqual(CertMath.sqrtBits(Float(9.0).bitPattern), Float(3.0).bitPattern)
        XCTAssertEqual(CertMath.cbrtBits(Float(-27.0).bitPattern), Float(-3.0).bitPattern)
        XCTAssertEqual(CertMath.srgbEncodeBits(0x3B4D_2E1B), 0x3D25_AED5)
        XCTAssertEqual(CertMath.srgbEncodeBits(0x3B4D_2E1C), 0x3D25_AECE)
        XCTAssertEqual(CertMath.lambertW0Bits(0xBEBC_5AB1), 0xBF7F_EA0B)
        XCTAssertEqual(CertMath.lambertW0Bits(0xBEBC_5AB2), 0x7FC0_0000)
        XCTAssertEqual(CertMath.besselJ0Bits(0x7F7F_FFFF), 0x1E3F_4FEA)
        XCTAssertEqual(CertMath.ndtriBits(Float(0.5).bitPattern), 0)
    }

    static let functions: [(String, @Sendable (UInt32) -> UInt32)] = [
        ("exp", CertMath.expBits), ("exp2", CertMath.exp2Bits), ("exp10", CertMath.exp10Bits),
        ("expm1", CertMath.expm1Bits), ("log", CertMath.logBits), ("log2", CertMath.log2Bits),
        ("log10", CertMath.log10Bits), ("log1p", CertMath.log1pBits), ("sin", CertMath.sinBits),
        ("cos", CertMath.cosBits), ("tan", CertMath.tanBits), ("sinpi", CertMath.sinpiBits),
        ("cospi", CertMath.cospiBits), ("asin", CertMath.asinBits), ("acos", CertMath.acosBits),
        ("atan", CertMath.atanBits), ("sinh", CertMath.sinhBits), ("cosh", CertMath.coshBits),
        ("tanh", CertMath.tanhBits), ("asinh", CertMath.asinhBits), ("acosh", CertMath.acoshBits),
        ("atanh", CertMath.atanhBits), ("sqrt", CertMath.sqrtBits), ("rsqrt", CertMath.rsqrtBits),
        ("cbrt", CertMath.cbrtBits), ("srgb_encode", CertMath.srgbEncodeBits),
        ("srgb_decode", CertMath.srgbDecodeBits), ("erf", CertMath.erfBits), ("erfc", CertMath.erfcBits),
        ("erfinv", CertMath.erfinvBits), ("ndtri", CertMath.ndtriBits), ("sigmoid", CertMath.sigmoidBits),
        ("silu", CertMath.siluBits), ("gelu", CertMath.geluBits), ("softplus", CertMath.softplusBits),
        ("lgamma", CertMath.lgammaBits), ("digamma", CertMath.digammaBits),
        ("lambert_w0", CertMath.lambertW0Bits), ("bessel_i0", CertMath.besselI0Bits),
        ("bessel_j0", CertMath.besselJ0Bits),
    ]

    func testUnqualifiedNamesAndAllFloatWrappers() {
        XCTAssertEqual(expBits(0), Float(1).bitPattern)
        XCTAssertEqual(lambertW0Bits(0), 0)
        let wrappers: [(Float) -> Float] = [
            CertMath.exp, CertMath.exp2, CertMath.exp10, CertMath.expm1, CertMath.log, CertMath.log2,
            CertMath.log10, CertMath.log1p, CertMath.sin, CertMath.cos, CertMath.tan, CertMath.sinpi,
            CertMath.cospi, CertMath.asin, CertMath.acos, CertMath.atan, CertMath.sinh, CertMath.cosh,
            CertMath.tanh, CertMath.asinh, CertMath.acosh, CertMath.atanh, CertMath.sqrt, CertMath.rsqrt,
            CertMath.cbrt, CertMath.srgbEncode, CertMath.srgbDecode, CertMath.erf, CertMath.erfc,
            CertMath.erfinv, CertMath.ndtri, CertMath.sigmoid, CertMath.silu, CertMath.gelu,
            CertMath.softplus, CertMath.lgamma, CertMath.digamma, CertMath.lambertW0, CertMath.besselI0,
            CertMath.besselJ0,
        ]
        XCTAssertEqual(wrappers.count, Self.functions.count)
        for (wrapper, (name, bits)) in zip(wrappers, Self.functions) {
            XCTAssertEqual(wrapper(0.75).bitPattern, bits(Float(0.75).bitPattern), name)
        }
    }

    func testCanonicalNaN() {
        XCTAssertEqual(Self.functions.count, 40)
        for (name, f) in Self.functions {
            for nan: UInt32 in [0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001] {
                XCTAssertEqual(f(nan), 0x7FC0_0000, name)
            }
        }
    }

    /// The vectors every port is checked against.
    func testSharedConformanceVectors() throws {
        struct File: Decodable { let schema: String; let vectors: [String: String] }
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("evidence/conformance_vectors.json"))
        let file = try JSONDecoder().decode(File.self, from: data)
        XCTAssertEqual(file.schema, "certmath.conformance.v1")
        XCTAssertEqual(Set(file.vectors.keys), Set(Self.functions.map(\.0)))
        let hexDigits = CharacterSet(charactersIn: "0123456789abcdef")
        for (name, f) in Self.functions {
            let pairs = try XCTUnwrap(file.vectors[name]).split(separator: " ", omittingEmptySubsequences: false)
            XCTAssertGreaterThanOrEqual(pairs.count, 26, name)
            for pair in pairs {
                let parts = pair.split(separator: ":", omittingEmptySubsequences: false)
                XCTAssertEqual(parts.count, 2, "\(name): malformed pair \(pair)")
                guard parts.count == 2 else { continue }
                let xStr = String(parts[0])
                let yStr = String(parts[1])
                XCTAssertEqual(xStr.count, 8, "\(name): invalid x token \(xStr)")
                XCTAssertEqual(yStr.count, 8, "\(name): invalid y token \(yStr)")
                XCTAssertTrue(xStr.unicodeScalars.allSatisfy { hexDigits.contains($0) }, "\(name): non-hex x \(xStr)")
                XCTAssertTrue(yStr.unicodeScalars.allSatisfy { hexDigits.contains($0) }, "\(name): non-hex y \(yStr)")
                let x = try XCTUnwrap(UInt32(xStr, radix: 16), "\(name): \(xStr)")
                let y = try XCTUnwrap(UInt32(yStr, radix: 16), "\(name): \(yStr)")
                XCTAssertEqual(f(x), y, "\(name)(0x\(xStr))")
            }
        }
    }
}
