import XCTest
import CertMath

final class CertMathTests: XCTestCase {
    func testSpecialValuesAndWrappers() {
        XCTAssertEqual(CertMath.exp_bits(0), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.exp(0.0), 1.0)
        XCTAssertEqual(CertMath.exp2_bits(Float(-149.0).bitPattern), 1)
        XCTAssertEqual(CertMath.exp2_bits(Float(-150.0).bitPattern), 0)
        XCTAssertEqual(CertMath.log_bits(Float(1.0).bitPattern), 0)
        XCTAssertEqual(CertMath.sin_bits(0x8000_0000), 0x8000_0000)
        XCTAssertEqual(CertMath.cos_bits(0), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.tanh_bits(Float(45.0).bitPattern), Float(1.0).bitPattern)
        XCTAssertEqual(CertMath.tanh_bits(0x3000_0000), 0x3000_0000)
        XCTAssertEqual(CertMath.sqrt_bits(Float(9.0).bitPattern), Float(3.0).bitPattern)
        XCTAssertEqual(CertMath.cbrt_bits(Float(-27.0).bitPattern), Float(-3.0).bitPattern)
        XCTAssertEqual(CertMath.srgb_encode_bits(0x3B4D_2E1B), 0x3D25_AED5)
        XCTAssertEqual(CertMath.srgb_encode_bits(0x3B4D_2E1C), 0x3D25_AECE)
        XCTAssertEqual(CertMath.lambert_w0_bits(0xBEBC_5AB1), 0xBF7F_EA0B)
        XCTAssertEqual(CertMath.lambert_w0_bits(0xBEBC_5AB2), 0x7FC0_0000)
        XCTAssertEqual(CertMath.bessel_j0_bits(0x7F7F_FFFF), 0x1E3F_4FEA)
        XCTAssertEqual(CertMath.ndtri_bits(Float(0.5).bitPattern), 0)
    }

    func testCanonicalNaN() {
        let fns: [(UInt32) -> UInt32] = [
            CertMath.exp_bits, CertMath.exp2_bits, CertMath.exp10_bits, CertMath.expm1_bits,
            CertMath.log_bits, CertMath.log2_bits, CertMath.log10_bits, CertMath.log1p_bits,
            CertMath.sin_bits, CertMath.cos_bits, CertMath.tan_bits, CertMath.sinpi_bits,
            CertMath.cospi_bits, CertMath.asin_bits, CertMath.acos_bits, CertMath.atan_bits,
            CertMath.sinh_bits, CertMath.cosh_bits, CertMath.tanh_bits, CertMath.asinh_bits,
            CertMath.acosh_bits, CertMath.atanh_bits, CertMath.sqrt_bits, CertMath.rsqrt_bits,
            CertMath.cbrt_bits, CertMath.srgb_encode_bits, CertMath.srgb_decode_bits,
            CertMath.erf_bits, CertMath.erfc_bits, CertMath.erfinv_bits, CertMath.ndtri_bits,
            CertMath.sigmoid_bits, CertMath.silu_bits, CertMath.gelu_bits, CertMath.softplus_bits,
            CertMath.lgamma_bits, CertMath.digamma_bits, CertMath.lambert_w0_bits,
            CertMath.bessel_i0_bits, CertMath.bessel_j0_bits,
        ]
        for f in fns {
            for nan: UInt32 in [0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001] {
                XCTAssertEqual(f(nan), 0x7FC0_0000)
            }
        }
    }
}
