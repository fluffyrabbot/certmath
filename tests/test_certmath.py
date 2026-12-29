"""certmath: generated code is current, verified, consistent across all targets, and matches device evidence."""

from __future__ import annotations

from functools import cache
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certmath import ports  # noqa: E402
from certmath.__main__ import GENERATED, certificates, is_valid_cert, outputs, prover_hash, short  # noqa: E402
from certmath.emit import C, TARGETS, render_code_only  # noqa: E402
from certmath.functions import FUNCTIONS  # noqa: E402
from certmath.ir import U32, Table, const, evaluate, function, lookup, select  # noqa: E402
from certmath.prove import exact, validate_step_and_threads  # noqa: E402

NAMES = [short(fn) for fn in FUNCTIONS]
BY_NAME = dict(zip(NAMES, FUNCTIONS))
STEP = 1 << 14
NAN, INF, NEG = 0x7FC00000, 0x7F800000, 0x80000000


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


@cache
def digests(port: str, step: int = STEP):
    return ports.digests(port, NAMES, step)


def test_generated_files_match_the_recipes():
    for file, text in outputs().items():
        assert (GENERATED / file).read_text() == text, f"{file}: run python -m certmath generate"


def test_every_function_is_proven_as_it_stands():
    certs = certificates()
    assert set(certs) == set(NAMES), "run python -m certmath prove"
    for cert in certs.values():
        assert cert["inputs"] == 1 << 32 and cert["wrong"] == 0
        assert ports.add(cert["chunks"]) == cert["digest"]


def test_committed_device_evidence_matches_certificates():
    certs = certificates()
    assert set(certs) == set(NAMES)
    ev_files = sorted((ROOT / "evidence" / "devices").glob("*.json"))
    assert len(ev_files) == 5
    for ev_file in ev_files:
        raw = ev_file.read_text()
        assert "/Users/" not in raw and "@gmail.com" not in raw
        data = json.loads(raw)
        assert data["step"] == 1
        groups = []
        if "functions" in data:
            groups.append(("functions", data["functions"]))
        for key in ("cuda", "wgsl"):
            if key in data:
                groups.append((key, data[key]))
        assert groups, ev_file.name
        for label, fn_map in groups:
            assert set(fn_map) == set(NAMES), (ev_file.name, label)
            for name in NAMES:
                assert fn_map[name]["digest"] == certs[name]["digest"], (ev_file.name, label, name)
                assert fn_map[name]["chunks"] == certs[name]["chunks"], (ev_file.name, label, name)


@pytest.mark.parametrize("port", [p for p in ports.PORTS if p != "c"])
def test_port_gives_the_same_bits_as_c(port):
    got = digests(port)
    if got is None:
        pytest.skip(f"no toolchain or device for {port}")
    assert got == digests("c")


def test_nvidia_job_refuses_unproven_code_and_wrong_answers(tmp_path):
    nvidia_py = ROOT / "integrations" / "colablab" / "nvidia.py"

    def job(root, *args):
        return subprocess.run([sys.executable, str(root / "integrations" / "colablab" / "nvidia.py"), *args],
                              cwd=root, capture_output=True, text=True)

    proven = {name: {"digest": cert["digest"], "chunks": cert["chunks"]}
              for name, cert in certificates().items()}
    result = {"gpu": "test", "step": 1, "cuda": proven}
    (tmp_path / "nvidia.json").write_text(json.dumps(result))
    assert job(ROOT, "--verify", tmp_path).returncode == 0
    bad_chunks = list(proven["exp"]["chunks"])
    bad_chunks[0] = "0" * 16
    for broken_payload in (
        result | {"cuda": {**proven, "exp": {"digest": "0" * 16, "chunks": proven["exp"]["chunks"]}}},
        result | {"cuda": {**proven, "exp": {"digest": proven["exp"]["digest"], "chunks": bad_chunks}}},
        result | {"cuda": {k: v for k, v in proven.items() if k != "cos"}},
        {"gpu": "test", "step": 1},
        {"gpu": "test", "step": 4096, "cuda": proven},
    ):
        (tmp_path / "nvidia.json").write_text(json.dumps(broken_payload))
        assert job(ROOT, "--verify", tmp_path).returncode == 1

    copy = tmp_path / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv", "target", ".build"))
    certs = json.loads((copy / "certs.json").read_text())
    del certs["cos"]
    (copy / "certs.json").write_text(json.dumps(certs))
    refused = job(copy, "--smoke")
    assert refused.returncode == 1 and "Not proven as they stand: cos" in refused.stderr


def test_interpreter_gives_the_same_bits_as_c():
    step = 1 << 23
    for name, want in digests("c", step).items():
        d0 = d1 = 0
        for x in range(0, 1 << 32, step):
            h = ((evaluate(BY_NAME[name], x) ^ x * 0x9E3779B1) & 0xFFFFFFFF) * 0x85EBCA6B & 0xFFFFFFFF
            h ^= h >> 15
            d0, d1 = d0 + h, d1 + (h * 0xC2B2AE35 & 0xFFFFFFFF ^ h >> 13)
        assert f"{d1 & 0xFFFFFFFF:08x}{d0 & 0xFFFFFFFF:08x}" == want, name


@pytest.mark.parametrize("by", ["+ 1", "- 1"])
def test_prover_rejects_every_answer_that_is_off_by_one(by, tmp_path):
    wrong = "".join(f"static uint32_t wrong_{n}(uint32_t x) {{ return certmath_{n}_bits(x) {by}; }}\n"
                    f"#define certmath_{n}_bits wrong_{n}\n" for n in NAMES)
    (tmp_path / "certmath.h").write_text((GENERATED / "certmath.h").read_text() + wrong)
    subprocess.run(["cc", "-O1", "-std=c11", "-ffp-contract=off", "-I", tmp_path, ROOT / "certmath" / "prove.c",
                    "-o", tmp_path / "prove", "-lm", "-lpthread"], check=True)
    for name in NAMES:
        out = subprocess.run([tmp_path / "prove", name, "0", "16", "1048573"], check=True, capture_output=True, text=True).stdout
        kinds = [line.split()[0] for line in out.splitlines()]
        tested = 16 * len(range(0, 1 << 28, 1048573))
        assert kinds.count("bad") + kinds.count("near") == tested and kinds.count("near") <= 1, name


def test_inverse_prover_rejects_spurious_fixed_points_and_sentinels(tmp_path):
    cases = [
        ("erfinv", 0x3EA171D2, 0x3F700000),
        ("erfinv", 0x3F000000, 0x3F85E960),
        ("ndtri", 0x3F0966D0, 0x3F960000),
        ("ndtri", 0x3EC00000, 0x3FB504F3),
        ("lambert_w0", 0x3F800000, 0xC0000000),
        ("lambert_w0", 0x3F800000, 0xBF800000),
    ]
    probe_c = (
        (ROOT / "certmath" / "prove.c").read_text().replace("int main(", "static int orig_main(")
        + "\nint main(void) {\n"
        + "    uint32_t want = 0;\n"
        + "\n".join(
            f"    if (screen_{name}({x:#x}u, {bad_y:#x}u, &want) != RES_BAD) return {i + 1};"
            for i, (name, x, bad_y) in enumerate(cases)
        )
        + "\n    const double m = 1.0 + 0x1p-24;\n"
        + "    const double r = m - 0x1p-44;\n"
        + "    if (screen_value(r, 0.0, false, 0x3f800000u, &want) != RES_NEAR) return 99;\n"
        + "    return 0;\n}\n"
    )
    (tmp_path / "certmath.h").write_text((GENERATED / "certmath.h").read_text())
    (tmp_path / "probe.c").write_text(probe_c)
    subprocess.run(
        ["cc", "-O2", "-std=c11", "-Wall", "-Werror", "-Wno-unused-function", "-ffp-contract=off",
         "-I", str(tmp_path), str(tmp_path / "probe.c"), "-o", str(tmp_path / "probe"), "-lm", "-lpthread"],
        check=True,
    )
    subprocess.run([str(tmp_path / "probe")], check=True)


def test_certificate_validation_and_cli_fail_closed(tmp_path):
    fn = BY_NAME["exp"]
    cert = certificates()["exp"]
    psha = prover_hash()
    assert is_valid_cert(fn, cert, psha)

    bad_chunks = list(cert["chunks"])
    bad_chunks[0] = "0" * 16
    for mutated in (
        cert | {"wrong": 1},
        cert | {"inputs": 0},
        cert | {"chunks": bad_chunks},
        cert | {"chunks": cert["chunks"][:15]},
        cert | {"digest": "0" * 16},
        cert | {"prover": "0" * 64},
        cert | {"targets": {**cert["targets"], "certmath.wgsl": "0" * 64}},
        cert | {"settled_exactly": -1},
    ):
        assert not is_valid_cert(fn, mutated, psha)

    for bad_step, bad_threads in ((0, 8), (3, 8), (1, 0), (1, -1), (1, 17)):
        with pytest.raises(ValueError):
            validate_step_and_threads(bad_step, bad_threads)

    bad_name = subprocess.run([sys.executable, "-m", "certmath", "prove", "not_a_fn"],
                              cwd=ROOT, capture_output=True, text=True)
    assert bad_name.returncode == 2
    bad_thr = subprocess.run([sys.executable, "-m", "certmath", "prove", "exp", "--threads", "-1"],
                             cwd=ROOT, capture_output=True, text=True)
    assert bad_thr.returncode == 2

    # Subset CLI generates minimal standalone file (< 6 KB for exp in WGSL)
    sub_out = tmp_path / "exp_only.wgsl"
    sub_run = subprocess.run([sys.executable, "-m", "certmath", "subset", "wgsl", "exp", "--out", str(sub_out)],
                             cwd=ROOT, capture_output=True, text=True)
    assert sub_run.returncode == 0
    sub_text = sub_out.read_text()
    assert "fn certmath_exp_bits(" in sub_text and "certmath_bessel_j0_bits" not in sub_text
    assert len(sub_text) < 6000

    code_only = render_code_only(C, [fn])
    assert "Generated by" not in code_only and "SPDX-License-Identifier" not in code_only


def test_internal_helpers_are_private_in_rust_and_swift():
    rust_src = (GENERATED / "certmath.rs").read_text()
    swift_src = (GENERATED / "CertMath.swift").read_text()
    for helper in ("certmath_round", "certmath_divide", "certmath_inverse_root", "certmath_pow2",
                   "certmath_log2_fraction", "certmath_quadrant", "certmath_half_turns",
                   "certmath_arctan", "certmath_arcsine", "certmath_scaled_erfc", "certmath_inverse_erfc"):
        assert f"pub fn {helper}(" not in rust_src, helper
        assert f"public static func {helper}(" not in swift_src, helper
    for name in NAMES:
        assert f"pub fn {name}_bits(" in rust_src
        assert f"public static func {name}_bits(" in swift_src


def test_c_header_strict_c99_and_macro_hygiene(tmp_path):
    check_c = (
        '#include "certmath.h"\n'
        '#if defined(CERTMATH_FN) || defined(CERTMATH_TABLE) || defined(CERTMATH_CLZ)\n'
        '#error "internal macros leaked from certmath.h"\n'
        '#endif\n'
        'uint32_t smoke(uint32_t x) { return certmath_exp_bits(x); }\n'
    )
    (tmp_path / "t.c").write_text(check_c)
    subprocess.run(
        ["cc", "-std=c99", "-pedantic-errors", "-Wall", "-Werror", "-fsyntax-only",
         "-I", str(GENERATED), str(tmp_path / "t.c")],
        check=True,
    )


def test_exact_oracle_matches_ir_across_families():
    pytest.importorskip("mpmath")
    samples = [
        ("exp", bits(0.5)), ("exp2", bits(-3.25)), ("log", bits(1.75)),
        ("sinpi", bits(0.3)), ("cospi", bits(1.25)), ("asin", bits(0.5)),
        ("acos", bits(-0.25)), ("atan", bits(1.5)), ("atan", 0x4C700518), ("sqrt", bits(3.0)),
        ("rsqrt", bits(2.0)), ("cbrt", bits(-5.0)), ("srgb_encode", 0x3B4D2E1B),
        ("srgb_encode", 0x3B4D2E1C), ("srgb_decode", 0x3D25AEE6), ("srgb_decode", 0x3D25AEE7),
        ("erf", bits(0.75)), ("erfc", bits(2.5)), ("erfinv", bits(0.5)),
        ("ndtri", bits(0.1)), ("sigmoid", bits(-1.5)), ("silu", bits(0.25)),
        ("gelu", bits(-0.5)), ("softplus", bits(1.0)), ("lgamma", bits(-1.5)),
        ("digamma", bits(2.5)), ("lambert_w0", bits(1.0)), ("lambert_w0", 0xBEBC5AB1),
        ("bessel_i0", bits(1.5)), ("bessel_j0", bits(2.5)),
    ]
    for name, x in samples:
        assert exact(name, x) == evaluate(BY_NAME[name], x), (name, hex(x))


def test_browser_certify_js_quick_chunks_and_html_script():
    if not shutil.which("deno"):
        pytest.skip("no deno")
    html = (GENERATED / "certify.html").read_text()
    assert 'type="module"' in html
    assert "suppressed (reference check failed)" in html
    assert "All 16/16 reference fingerprints matched" in html
    probe = (
        'import { certify, WGSL_BUILTINS } from "./web/certify.js";'
        'const a = await navigator.gpu?.requestAdapter();'
        'if (!a) Deno.exit(77);'
        'const d = await a.requestDevice();'
        'const lib = await Deno.readTextFile("./generated/certmath.wgsl");'
        'const r = await certify(d, lib, "sin", { builtin: WGSL_BUILTINS.sin, chunks: [3], stride: 1024 });'
        'd.destroy();'
        'console.log(JSON.stringify({ chunks: r.chunksChecked, specViolations: r.spec.violations, specWorst: r.spec.worst }));'
    )
    run = subprocess.run(["deno", "eval", "--unstable-webgpu", probe], cwd=ROOT, capture_output=True, text=True)
    if run.returncode == 77:
        pytest.skip("no WebGPU adapter")
    assert run.returncode == 0, run.stderr
    parsed = json.loads(run.stdout.strip())
    assert parsed["chunks"] == [3]
    assert parsed["specViolations"] == 0


def test_symmetry_and_special_values():
    f = {name: (lambda fn: lambda x: evaluate(fn, x))(fn) for name, fn in BY_NAME.items()}
    not_odd = ("expm1 log1p exp exp2 exp10 log log2 log10 cos cospi acos cosh acosh sqrt rsqrt "
               "erfc ndtri sigmoid silu gelu softplus lgamma digamma lambert_w0 bessel_i0 bessel_j0").split()
    for x in range(0x00012345, INF, 0x01234567):
        for name in set(NAMES) - set(not_odd):
            assert f[name](x | NEG) == f[name](x) ^ (0 if f[name](x) == NAN else NEG), name
        for name in ("cos", "cospi", "cosh", "bessel_i0", "bessel_j0"):
            assert f[name](x | NEG) == f[name](x), name
    for name in NAMES:
        for nan in (NAN, NAN | NEG, 0x7F800001):
            assert f[name](nan) == NAN, name


def test_interpreter_rejects_bad_shifts_and_constant_div_is_exact():
    @function(U32)
    def risky(x):
        """Shifts by x."""
        return select(x < 32, const(1) << x, const(0))

    assert evaluate(risky, 31) == NEG
    with pytest.raises(ArithmeticError):
        evaluate(risky, 32)

    @function(U32)
    def past_the_end(x):
        """Reads entry x."""
        return lookup(Table("T", U32, (7,)), x)

    with pytest.raises(ArithmeticError):
        evaluate(past_the_end, 1)

    for d in (3, 5, 12, 25, 323, 1000):
        @function(U32)
        def divide(x):
            """x / d."""
            return x // d

        top = (1 << 29) - 1
        for x in (0, 1, d - 1, d, d + 1, top - 1, top, top // d * d, top // d * d - 1):
            assert evaluate(divide, x) == x // d
