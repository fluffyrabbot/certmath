#!/usr/bin/env python3
"""Write evidence/conformance_vectors.json: a few dozen telling inputs per function, for any port to check.

    python3 scripts/conformance_vectors.py [--check]

The answers come from the integer recipes, run by the interpreter in certmath/ir.py. The Python tests
compute them again with the prover's oracle; the Rust and Swift tests run their ports on the same file.
The output depends on nothing but the recipes and the inputs below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certmath.functions import FUNCTIONS  # noqa: E402
from certmath.ir import evaluate  # noqa: E402

PATH = ROOT / "evidence" / "conformance_vectors.json"
SIGN = 0x80000000

# Zero, the ends of the subnormals and normals, 1/2, 1 and its neighbours, 2, infinity, a quiet and a
# signalling NaN. Every function gets these with both signs.
COMMON = (0, 1, 0x007FFFFF, 0x00800000, 0x3F000000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x40000000,
          0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x7F800001)

# Places particular to a function, with the signs given.
SPECIAL = {
    "exp": (0x33000000, 0x33000001, 0xB3000001),                                 # leaves 1
    "exp2": (0x42FE0000, 0x43000000, 0xC2FC0000, 0xC3150000, 0xC3160000),        # 127 128 -126 -149 -150
    "exp10": (0x41200000, 0x42180000, 0x421C0000, 0xC2340000, 0xC2380000),       # 10 38 39 -45 -46
    "log2": (0x7F000000, 0x41000000, 0x3E000000),                                # exact powers of two
    "log10": (0x41200000, 0x447A0000, 0x501502F9, 0x3DCCCCCD),                   # 10 1000 1e10 0.1
    "sin": (0x40490FDA, 0x40490FDB, 0x3FC90FDB, 0x6A1976F1),                     # pi, pi/2, a huge one
    "cos": (0x40490FDB, 0x3FC90FDA, 0x3FC90FDB, 0x6A1976F1),
    "tan": (0x40490FDB, 0x3FC90FDA, 0x3FC90FDB, 0x6A1976F1),
    "sinpi": (0x3FC00000, 0x40200000, 0xBFC00000, 0x4AFFFFFF, 0x4B000000),       # 1.5 2.5 -1.5, last half
    "cospi": (0x3FC00000, 0x40200000, 0xBFC00000, 0x4AFFFFFF, 0x4B800000),
    "asin": (0x3F3504F3, 0x3F3504F4), "acos": (0x3F3504F3, 0xBF3504F4),          # sqrt(1/2)
    "tanh": (0x30000000, 0x42300000, 0x42317218),                                # 2^-31, 44, 44.36142
    "sqrt": (0x41100000, 0x40800001), "rsqrt": (0x40800000, 0x3E800000), "cbrt": (0x41D80000, 0xC1D80000),
    "srgb_encode": (0x3B4D2E1B, 0x3B4D2E1C, 0xBB4D2E1B, 0xBB4D2E1C),             # the knees
    "srgb_decode": (0x3D25AEE6, 0x3D25AEE7, 0xBD25AEE6, 0xBD25AEE7),
    "ndtri": (0x3EFFFFFF, 0x3F000001),
    "lgamma": (0xC0400000, 0xC03FFFFF, 0xC0400001, 0xBFC00000, 0xCAFFFFFF,       # around the poles
               0x40400000, 0x3FFFFFFF, 0x40000001, 0x3D80F53B),
    "digamma": (0xC0400000, 0xC03FFFFF, 0xC0400001, 0xBFC00000, 0xCAFFFFFF, 0x3FBB16C3, 0x3FBB16C2),
    "lambert_w0": (0xBEBC5AB0, 0xBEBC5AB1, 0xBEBC5AB2, 0x402DF854),              # -1/e and e
    "bessel_j0": (0x4019E8AA, 0x40B0A47F),                                       # zeros
}

# The inputs nearest a rounding boundary among one binary32 in sixteen, 2^-19 to 2^-53 ULP from it and with
# different significands. Found with certmath/prove.c at step 16 and ranked at 200 bits.
HARD = {
    "exp": "b3000000 33800000 b6b50020 b3c00000 3a3ffa00 badd0ab0 3734ffc0 be715290",
    "exp2": "baec2b40 b8acad70 b63b8cf0 3f4d2720 3fe69390 be4b6380 bf996c70 39b8b000",
    "exp10": "417d7f60 baac4a50 3a30bfe0 c00833b0 35808d10 3ebee2b0 3b79fcc0 406f2b60",
    "expm1": "b3800000 34000000 bcde0d30 bcd475d0 349cc470 b7663350 3f326e60 b79153e0",
    "log": "66a8c860 3bf86ef0 22f6d580 44bc4360 6a2510d0 7a708b30 195a8a50 3fdc4750",
    "log2": "00914a90 00eb8090 3f442160 37c72e10 1fbd2020 3f6cdb80 2f8b0ee0 3ea6df40",
    "log10": "214a9d50 3c695cc0 5038f940 51e73790 02786410 27b9df50 42da5020 655528b0",
    "log1p": "66a8c860 37c6e0e0 ba800b50 3cf58230 44bc2360 52fa32c0 6a2510d0 7a708b30",
    "sin": "6446cec0 616d8730 401f2100 75a6a9d0 6201be80 55a209a0 67a8ecf0 6e60ecb0",
    "cos": "5922aa80 39800000 4b511330 6e1b06c0 3dac4fc0 4215bfe0 58b939c0 47cfed50",
    "tan": "5f3c8e00 7dee4a30 3d7f15c0 642677d0 4a1ce1f0 49a5a110 7c9c3490 5cb11810",
    "sinpi": "3ceeb990 364d79e0 357e1a70 38bda500 3671e5f0 3aca6680 38d7df40 3a98ea10",
    "cospi": "39579860 3af9b610 3b3d89c0 3c047ce0 3c4b2330 3e32cab0 3b5d96b0 38a2f980",
    "asin": "3ecdbda0 3a128600 3c9088d0 3b1583b0 3e605640 3f35ad20 3a7a8d30 3df899e0",
    "acos": "bf006330 328885a0 bb5dc5a0 3a3b4910 3eeb61e0 bf59bf20 3c2808d0 3d4f8f40",
    "atan": "4c700510 4c700520 46b205c0 4ae1e270 4a700050 4c700500 4c700530 49c77b20",
    "sinh": "3a128600 3b9bd6e0 3f7700b0 3f44a0c0 3a7a8d30 3dd565c0 3e80d590 404304e0",
    "cosh": "3a6f7750 3ac542e0 3a1cc470 3f71b9b0 3ea48c70 39b504f0 3c6b5a60 3ee40df0",
    "tanh": "40acb4d0 3c4e34b0 3ca1e990 3e82a780 40d35ab0 3bac8a00 39b89ba0 3bb76620",
    "asinh": "6628c860 69a510d0 79f08b30 44b4e0e0 493b6170 3dbde5d0 42869090 4d4b02f0",
    "acosh": "6628c860 69a510d0 79f08b30 473621f0 4d4b02f0 7bfa5810 6f8a6520 55e0d110",
    "atanh": "3cf75c10 39b89ba0 3db21cb0 3db01d90 3ba20030 3e68ae50 3a71e7a0 3ec8ce40",
    "sqrt": "00349890 00d26240",
    "rsqrt": "00ed3230 00d7aea0 00b278a0 000a72f0 0029cbc0 00a72f00 009db6d0",
    "cbrt": "00b7d5d0 014e02b0 0016f3a0 00b79d00 00bdff70 0049f9a0 0193f340",
    "srgb_encode": "5d106d60 3c1a7770 55445f70 4b775bb0 645f3890 5cc31200 70054a00 4bd3df70",
    "srgb_decode": "40f30b50 46db81c0 3d5e33a0 47dfbda0 3e52f6e0 42b3e4a0 4624b230 464c5ac0",
    "erf": "3e1fcc60 3758bfa0 39473f40 34214e80 33a14e80 33214e80 32a14e80 32214e80",
    "erfc": "bfab99c0 3798a710 b92ff8b0 3faf0760 32e2dfc0 b362dfc0 b53855d0 34b855d0",
    "erfinv": "340ce640 357fb100 3a3e4b30 338ce640 330ce640 328ce640 320ce640 318ce640",
    "ndtri": "12339470 20119fb0 258bb970 1b0a6f60 0960a350 388e6630 19ea9ff0 22bf9070",
    "sigmoid": "b3800000 34000000 b4400000 34c00000 b4a00000 b4e00000 35200000 b5100000",
    "silu": "b3800000 34000000 35400000 36200000 36600000 37100000 37300000 37500000",
    "gelu": "37b911b0 342f80e0 3cff5ff0 3abf6ae0 4077fb00 38638ba0 35682b50 334aa760",
    "softplus": "39ea41d0 33882e30 b36fa3a0 b685df50 3dd59410 3d4d8680 3d1d1430 3861c350",
    "lgamma": "6b9ce710 c18458a0 bd35f1b0 22f6d580 b553e8e0 43b03320 c6460e10 995a8a50",
    "digamma": "66a8c860 350b1a60 a9de9bd0 3a6f6560 4d54cbc0 4efb2070 6a2510d0 a9e58fd0",
    "lambert_w0": "617a0740 547fd360 b44a62c0 704c8730 33000000 6c0d8170 497c2560 59e91cc0",
    "bessel_i0": "3a000000 3ef172b0 3d754e10 41a16f50 3d958640 40d4dcf0 3db6ff80 3fda2890",
    "bessel_j0": "7df8a3a0 7f141a40 5f452ca0 79858eb0 781f0b40 3c2879e0 69d8ea10 7d02a970",
}


# Exact final-constant transitions for periodic or pole-bearing ranges where naive binary search
# across [0, 2^127) is not monotonic.
ANALYTIC_SATURATION = {
    ("sinpi", 0): (0x4AFFFFFF, 0x4B000000),
    ("sinpi", SIGN): (0xCAFFFFFF, 0xCB000000),
    ("cospi", 0): (0x4B7FFFFF, 0x4B800000),
    ("cospi", SIGN): (0xCB7FFFFF, 0xCB800000),
    ("lgamma", SIGN): (0xCAFFFFFF, 0xCB000000),
    ("digamma", SIGN): (0xCAFFFFFF, 0xCB000000),
}


def saturation(fn, sign: int) -> tuple[int, ...]:
    """The last input before a function's final constant value (zero, one, infinity, NaN...) and the first at it."""
    name = fn.name.removeprefix("certmath_").removesuffix("_bits")
    final = evaluate(fn, sign | 0x7F7FFFFF)
    if (name, sign) in ANALYTIC_SATURATION:
        low, high = ANALYTIC_SATURATION[(name, sign)]
        assert evaluate(fn, low) != final and evaluate(fn, high) == final, (name, hex(low), hex(high))
        return low, high
    if evaluate(fn, sign | 0x7F000000) != final or evaluate(fn, sign | 0) == final:
        return ()
    low, high = 0, 0x7F000000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if evaluate(fn, sign | middle) == final else (middle, high)
    assert evaluate(fn, sign | low) != final and evaluate(fn, sign | high) == final, (name, hex(sign | low), hex(sign | high))
    return sign | low, sign | high


def render() -> str:
    vectors = {}
    for fn in FUNCTIONS:
        name = fn.name.removeprefix("certmath_").removesuffix("_bits")
        inputs = [sign | x for x in COMMON for sign in (0, SIGN)]
        inputs += [*saturation(fn, 0), *saturation(fn, SIGN), *SPECIAL.get(name, ())]
        inputs += [int(x, 16) for x in HARD[name].split()]
        vectors[name] = " ".join(f"{x:08x}:{evaluate(fn, x):08x}" for x in dict.fromkeys(inputs))
    return json.dumps({
        "schema": "certmath.conformance.v1",
        "format": "x:y are binary32 bit patterns in hexadecimal; NAME_bits(x) must be exactly y",
        "vectors": vectors,
    }, indent=1) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if the file is not what would be written")
    if ap.parse_args().check:
        current = PATH.exists() and PATH.read_text(encoding="utf-8") == render()
        if not current:
            print(f"run python3 scripts/{Path(__file__).name}")
        return int(not current)
    PATH.write_text(render(), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
