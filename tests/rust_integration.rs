//! Integration test exercising the standalone `#![no_std]` `#![forbid(unsafe_code)]` certmath crate.

fn f32_bits(x: f32) -> u32 {
    x.to_bits()
}

#[test]
fn special_values_and_wrappers() {
    assert_eq!(certmath::exp_bits(0), f32_bits(1.0));
    assert_eq!(certmath::exp(0.0), 1.0);
    assert_eq!(certmath::exp2_bits(f32_bits(-149.0)), 1);
    assert_eq!(certmath::exp2_bits(f32_bits(-150.0)), 0);
    assert_eq!(certmath::log_bits(f32_bits(1.0)), 0);
    assert_eq!(certmath::log2_bits(1), f32_bits(-149.0));
    assert_eq!(certmath::sin_bits(0x8000_0000), 0x8000_0000);
    assert_eq!(certmath::cos_bits(0), f32_bits(1.0));
    assert_eq!(certmath::tanh_bits(f32_bits(45.0)), f32_bits(1.0));
    assert_eq!(certmath::tanh_bits(0x3000_0000), 0x3000_0000);
    assert_eq!(certmath::sqrt_bits(f32_bits(9.0)), f32_bits(3.0));
    assert_eq!(certmath::cbrt_bits(f32_bits(-27.0)), f32_bits(-3.0));
    assert_eq!(certmath::srgb_encode_bits(0x3B4D_2E1B), 0x3D25_AED5);
    assert_eq!(certmath::srgb_encode_bits(0x3B4D_2E1C), 0x3D25_AECE);
    assert_eq!(certmath::srgb_decode_bits(0x3D25_AEE6), 0x3B4D_2E31);
    assert_eq!(certmath::srgb_decode_bits(0x3D25_AEE7), 0x3B4D_2E3C);
    assert_eq!(certmath::lambert_w0_bits(0xBEBC_5AB1), 0xBF7F_EA0B);
    assert_eq!(certmath::lambert_w0_bits(0xBEBC_5AB2), 0x7FC0_0000);
    assert_eq!(certmath::bessel_j0_bits(0x7F7F_FFFF), 0x1E3F_4FEA);
    assert_eq!(certmath::ndtri_bits(f32_bits(0.5)), 0);
}

#[test]
fn canonical_nan_across_all_40_functions() {
    let fns: [fn(u32) -> u32; 40] = [
        certmath::exp_bits, certmath::exp2_bits, certmath::exp10_bits, certmath::expm1_bits,
        certmath::log_bits, certmath::log2_bits, certmath::log10_bits, certmath::log1p_bits,
        certmath::sin_bits, certmath::cos_bits, certmath::tan_bits, certmath::sinpi_bits,
        certmath::cospi_bits, certmath::asin_bits, certmath::acos_bits, certmath::atan_bits,
        certmath::sinh_bits, certmath::cosh_bits, certmath::tanh_bits, certmath::asinh_bits,
        certmath::acosh_bits, certmath::atanh_bits, certmath::sqrt_bits, certmath::rsqrt_bits,
        certmath::cbrt_bits, certmath::srgb_encode_bits, certmath::srgb_decode_bits,
        certmath::erf_bits, certmath::erfc_bits, certmath::erfinv_bits, certmath::ndtri_bits,
        certmath::sigmoid_bits, certmath::silu_bits, certmath::gelu_bits, certmath::softplus_bits,
        certmath::lgamma_bits, certmath::digamma_bits, certmath::lambert_w0_bits,
        certmath::bessel_i0_bits, certmath::bessel_j0_bits,
    ];
    for f in fns {
        for nan in [0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001] {
            assert_eq!(f(nan), 0x7FC0_0000);
        }
    }
}
