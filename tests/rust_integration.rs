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

type Bits = fn(u32) -> u32;

const FUNCTIONS: [(&str, Bits); 40] = [
    ("exp", certmath::exp_bits), ("exp2", certmath::exp2_bits), ("exp10", certmath::exp10_bits),
    ("expm1", certmath::expm1_bits), ("log", certmath::log_bits), ("log2", certmath::log2_bits),
    ("log10", certmath::log10_bits), ("log1p", certmath::log1p_bits), ("sin", certmath::sin_bits),
    ("cos", certmath::cos_bits), ("tan", certmath::tan_bits), ("sinpi", certmath::sinpi_bits),
    ("cospi", certmath::cospi_bits), ("asin", certmath::asin_bits), ("acos", certmath::acos_bits),
    ("atan", certmath::atan_bits), ("sinh", certmath::sinh_bits), ("cosh", certmath::cosh_bits),
    ("tanh", certmath::tanh_bits), ("asinh", certmath::asinh_bits), ("acosh", certmath::acosh_bits),
    ("atanh", certmath::atanh_bits), ("sqrt", certmath::sqrt_bits), ("rsqrt", certmath::rsqrt_bits),
    ("cbrt", certmath::cbrt_bits), ("srgb_encode", certmath::srgb_encode_bits),
    ("srgb_decode", certmath::srgb_decode_bits), ("erf", certmath::erf_bits),
    ("erfc", certmath::erfc_bits), ("erfinv", certmath::erfinv_bits), ("ndtri", certmath::ndtri_bits),
    ("sigmoid", certmath::sigmoid_bits), ("silu", certmath::silu_bits), ("gelu", certmath::gelu_bits),
    ("softplus", certmath::softplus_bits), ("lgamma", certmath::lgamma_bits),
    ("digamma", certmath::digamma_bits), ("lambert_w0", certmath::lambert_w0_bits),
    ("bessel_i0", certmath::bessel_i0_bits), ("bessel_j0", certmath::bessel_j0_bits),
];

#[test]
fn canonical_nan_across_all_40_functions() {
    for (name, f) in FUNCTIONS {
        for nan in [0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001] {
            assert_eq!(f(nan), 0x7FC0_0000, "{name}");
        }
    }
}

/// The vectors every port is checked against. They are in the repository but not in the published crate.
#[test]
fn shared_conformance_vectors() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("evidence/conformance_vectors.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            assert!(
                !manifest_dir.join("certmath").is_dir(),
                "missing conformance vectors inside repository checkout: {}",
                path.display()
            );
            eprintln!("skipped: no {}, as in the published crate", path.display());
            return;
        }
        Err(error) => panic!("{}: {error}", path.display()),
    };
    assert!(text.contains("\"schema\": \"certmath.conformance.v1\""));
    let is_hex8 = |s: &str| s.len() == 8 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    for (name, f) in FUNCTIONS {
        // One line per function: "name": "x:y x:y ..."
        let key = format!("\"{name}\": \"");
        let start = text.find(&key).unwrap_or_else(|| panic!("no vectors for {name}")) + key.len();
        let line = &text[start..start + text[start..].find('"').unwrap()];
        let mut checked = 0;
        for pair in line.split(' ') {
            let (x_str, y_str) = pair.split_once(':').unwrap_or_else(|| panic!("{name}: malformed pair {pair:?}"));
            assert!(is_hex8(x_str) && is_hex8(y_str), "{name}: invalid hex token in {pair:?}");
            let x = u32::from_str_radix(x_str, 16).unwrap();
            let y = u32::from_str_radix(y_str, 16).unwrap();
            assert_eq!(f(x), y, "{name}({x:#010x})");
            checked += 1;
        }
        assert!(checked >= 26, "{name}: only {checked} vectors");
    }
}
