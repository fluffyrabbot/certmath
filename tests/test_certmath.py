"""certmath: generated code is current, verified, consistent across all targets, and matches device evidence."""

from __future__ import annotations

import decimal
from fractions import Fraction
from functools import cache
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certmath import __main__ as cli, ports, prove as prover  # noqa: E402
from certmath.__main__ import GENERATED, certificates, is_valid_cert, outputs, prover_hash, short  # noqa: E402
from certmath.emit import C, SWIFT, render, render_code_only, render_subset  # noqa: E402
from certmath.functions import FUNCTIONS  # noqa: E402
from certmath.ir import U32, Table, const, evaluate, function, lookup, select  # noqa: E402
from certmath.prove import exact, validate_step_and_threads  # noqa: E402

NAMES = [short(fn) for fn in FUNCTIONS]
BY_NAME = dict(zip(NAMES, FUNCTIONS))
STEP = 1 << 14
C_COMPILERS = (("cc", "-std=c99"), ("c++", "-x", "c++", "-std=c++11"))
NAN, INF, NEG = 0x7FC00000, 0x7F800000, 0x80000000
SOFTWARE_ADAPTER_TOKENS = (
    "fallback true", "swiftshader", "llvmpipe", "lavapipe", "software", "microsoft basic render",
)


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# Expected outputs at (+inf, -inf) from SPECIFICATION.md.
INF_EXPECTED = {
    "exp": (INF, 0),
    "exp2": (INF, 0),
    "exp10": (INF, 0),
    "expm1": (INF, bits(-1.0)),
    "log": (INF, NAN),
    "log2": (INF, NAN),
    "log10": (INF, NAN),
    "log1p": (INF, NAN),
    "sin": (NAN, NAN),
    "cos": (NAN, NAN),
    "tan": (NAN, NAN),
    "sinpi": (NAN, NAN),
    "cospi": (NAN, NAN),
    "asin": (NAN, NAN),
    "acos": (NAN, NAN),
    "atan": (0x3FC90FDB, 0xBFC90FDB),
    "sinh": (INF, INF | NEG),
    "cosh": (INF, INF),
    "tanh": (bits(1.0), bits(-1.0)),
    "asinh": (INF, INF | NEG),
    "acosh": (INF, NAN),
    "atanh": (NAN, NAN),
    "sqrt": (INF, NAN),
    "rsqrt": (0, NAN),
    "cbrt": (INF, INF | NEG),
    "srgb_encode": (INF, INF | NEG),
    "srgb_decode": (INF, INF | NEG),
    "erf": (bits(1.0), bits(-1.0)),
    "erfc": (0, bits(2.0)),
    "erfinv": (NAN, NAN),
    "ndtri": (NAN, NAN),
    "sigmoid": (bits(1.0), 0),
    "silu": (INF, NEG),
    "gelu": (INF, NEG),
    "softplus": (INF, 0),
    "lgamma": (INF, INF),
    "digamma": (INF, NAN),
    "lambert_w0": (INF, NAN),
    "bessel_i0": (INF, INF),
    "bessel_j0": (0, 0),
}


def run_cli(*args, cwd=ROOT, **kwargs):
    return subprocess.run([sys.executable, "-m", "certmath", *map(str, args)], cwd=cwd, capture_output=True, text=True, **kwargs)


def deno(*args):
    """Output of a Deno script that needs WebGPU and exits with 77 without it."""
    if not shutil.which("deno"):
        pytest.skip("no deno")
    run = subprocess.run(["deno", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if run.returncode == 77:
        pytest.skip("no WebGPU adapter")
    assert run.returncode == 0, run.stderr
    return run.stdout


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


def check_device_report(data: dict, certs: dict) -> None:
    """An exhaustive report, from the job on NVIDIA or exported by certify.html, that agrees with every certificate."""
    assert type(data.get("step")) is int and data["step"] == 1
    assert data.get("chunksChecked", list(range(16))) == list(range(16))
    assert data.get("status", "completed") == "completed"
    assert data.get("fatalError") is None
    assert data.get("mode") != "quick"
    adapter = data.get("adapter")
    if isinstance(adapter, dict):
        assert not (adapter.get("fallback") or adapter.get("isFallbackAdapter")), "software"
        adapter_text = " ".join(str(v) for v in adapter.values() if isinstance(v, str)).lower()
        assert not any(tok in adapter_text for tok in SOFTWARE_ADAPTER_TOKENS), "software"
    elif isinstance(adapter, str):
        assert not any(tok in adapter.lower() for tok in SOFTWARE_ADAPTER_TOKENS), "software"
    is_certify_report = data.get("schema") == "certmath.certify.report.v1"
    if is_certify_report:
        assert data.get("mode") == "exhaustive"
        assert "chunksChecked" in data and data["chunksChecked"] == list(range(16))
        assert data.get("status") == "completed"
        assert data.get("expectedFunctions") == len(NAMES)
        assert data.get("librarySha256") == hashlib.sha256((GENERATED / "certmath.wgsl").read_bytes()).hexdigest()
        assert data.get("proverSha256") == prover_hash()
    groups = {key: data[key] for key in ("functions", "cuda", "wgsl") if key in data}
    assert groups
    for label, entries in groups.items():
        assert set(entries) == set(NAMES), label
        for name in NAMES:
            entry = entries[name]
            assert entry["digest"] == certs[name]["digest"], (label, name)
            assert entry["chunks"] == certs[name]["chunks"], (label, name)
            if is_certify_report:
                assert entry.get("status") == "matched" and entry.get("referenceMatched") is True, (label, name)


def test_committed_device_evidence_matches_certificates():
    certs = certificates()
    assert set(certs) == set(NAMES)
    ev_files = sorted((ROOT / "evidence" / "devices").glob("*.json"))
    assert len(ev_files) >= 5
    for ev_file in ev_files:
        raw = ev_file.read_text()
        assert "/Users/" not in raw and "@gmail.com" not in raw, ev_file.name
        data = json.loads(raw)
        check_device_report(data, certs)
        if ev_file.name == "nvidia_t4_cuda_webgpu.json":
            assert {"cuda", "wgsl"} <= set(data)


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
    spec = importlib.util.spec_from_file_location("nvidia", nvidia_py)
    nvidia = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvidia)
    result = {"mode": "cuda", "gpu": "test", "step": 1, "sources": nvidia.source_hashes(), "cuda": proven}

    def verdict(payload, **kwargs):
        return nvidia.verify(payload, **kwargs)

    (tmp_path / "nvidia.json").write_text(json.dumps(result))
    assert job(ROOT, "--verify", tmp_path).returncode == 0
    assert job(ROOT, "--verify", tmp_path, "--require-wgsl").returncode == 1
    assert job(ROOT, "--smoke", "--require-wgsl").returncode == 2
    assert job(ROOT, "--smoke", "--verify", tmp_path).returncode == 2
    dual = result | {
        "mode": "cuda+webgpu",
        "adapter": "vendor 4318, arch , device 7864, Tesla T4, fallback false",
        "wgsl": proven,
    }
    assert verdict(dual, require_wgsl=True) == 0
    bad_chunks = list(proven["exp"]["chunks"])
    bad_chunks[0] = "0" * 16
    for broken_payload in (
        result | {"cuda": {**proven, "exp": {"digest": "0" * 16, "chunks": proven["exp"]["chunks"]}}},
        result | {"cuda": {**proven, "exp": {"digest": proven["exp"]["digest"], "chunks": bad_chunks}}},
        result | {"cuda": {k: v for k, v in proven.items() if k != "cos"}},
        {k: v for k, v in result.items() if k != "cuda"},
        result | {"step": 4096},
        result | {"step": True},
        result | {"gpu": True},
        result | {"gpu": "   "},
        result | {"gpu": None, "step": nvidia.SAMPLE, "mode": "cpu-simulation", "wgsl": proven},
        result | {"mode": "cuda+webgpu"},
        dual | {"mode": "cuda"},
        dual | {"wgsl_error": "driver failed"},
        dual | {"adapter": "vendor 4318, device 7864, Tesla T4, fallback true"},
        dual | {"adapter": "vendor 0, SwiftShader, fallback false"},
        {k: v for k, v in dual.items() if k != "adapter"},
        {k: v for k, v in result.items() if k != "sources"},
        result | {"sources": result["sources"] | {"generated/certmath.h": "0" * 64}},
    ):
        assert verdict(broken_payload) == 1
    nvidia.ports.run, run = (lambda *_: None), nvidia.ports.run
    try:
        with pytest.raises(RuntimeError, match="lacks the toolchain"):
            nvidia.check("cuda", 1)
    finally:
        nvidia.ports.run = run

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


@pytest.fixture(scope="module")
def prover_binary(tmp_path_factory):
    source = tmp_path_factory.mktemp("prover-source")
    shutil.copy2(prover.HERE / "prove.c", source / "prove.c")
    (source / "certmath.h").write_text('#error "shadowed"\n')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prover, "HERE", source)
        patch.setattr(prover, "GENERATED", source)
        return prover.build(str(tmp_path_factory.mktemp("prover-build")))


def test_prover_build_ignores_sibling_and_generated_headers(prover_binary):
    snapshot = Path(prover_binary).parent
    assert (snapshot / "certmath.h").read_text() == render(C, FUNCTIONS)
    assert (snapshot / "prove.c").read_bytes() == (prover.HERE / "prove.c").read_bytes()


def test_prover_fails_on_stdout_write_error(prover_binary):
    with (prover.HERE / "prove.c").open("rb") as read_only:
        done = subprocess.run([prover_binary, "exp", "0", "1", str(1 << 28)], stdout=read_only)
    assert done.returncode == 5


def test_prover_settles_exp2_underflow_midpoint(prover_binary, monkeypatch):
    step = 1 << 17                               # largest stride that hits -150.0
    run = subprocess.run([prover_binary, "exp2", "12", "1", str(step)], capture_output=True, text=True, check=True)
    assert "near c3160000 00000000" in run.stdout.splitlines()
    settled = {}

    def track(name, x):
        settled[name, x] = exact(name, x)
        return settled[name, x]

    monkeypatch.setattr(prover, "exact", track)
    result = prover.prove("exp2", step, threads=3, binary=prover_binary)
    assert settled["exp2", 0xC3160000] == 0
    assert result["inputs"] == (1 << 32) // step and result["wrong"] == 0
    assert result["settled_exactly"] == len(settled)


def test_prover_rejects_corrupt_or_incomplete_transcripts():
    near = b"near 30000000 3f800000\n"
    bad = b"bad 31000000 00000000 3f800000\n"
    summary = b"digest 3 0123456789abcdef 16 1 1\n"
    valid = near + bad + summary

    def parse(data):
        return prover._read_chunks(io.BytesIO(data), "exp", 3, 1, 1 << 24, None, None)

    assert parse(valid) == [prover.Chunk("0123456789abcdef", 16, 1, 1)]
    for broken in (
        b"", near + bad, valid[:-1], valid[:-3], valid + summary, valid + b"\n",
        valid + b"badd 32000000 00000000 3f800000\n", valid + b"x" * 100,
        valid.replace(b"near ", b"near 00000000 "), valid.replace(b"bad ", b"bad 00 "),
        valid.replace(b"30000000", b"3000000g"), valid.replace(b"3f800000", b"3f80000"),
        valid.replace(b"00000000", b"0x000000"), valid.replace(b"abcdef", b"abcde!"),
        valid.replace(b"abcdef", b"abcde"), valid.replace(b" 16 ", b" +16 "),
        valid.replace(b" 16 ", b" 15 "), valid.replace(b" 16 ", b" 17 "),
        valid.replace(b"digest 3", b"digest 4"), valid.replace(b"digest 3", b"digest 16"),
        valid.replace(b"30000000", b"20000000"), valid.replace(b"31000000", b"41000000"),
        valid.replace(b"30000000", b"30000001"), near + near + bad + summary,
        bad + near + summary, near + summary + bad, valid + near,
        bad + summary, near + summary, valid.replace(b" 1 1\n", b" 0 1\n"),
        valid.replace(b" 1 1\n", b" 1 0\n"), valid.replace(b" 1 1\n", b" 2 1\n"),
        valid.replace(b" 1 1\n", b" 1 2\n"), valid.replace(b" 1 1\n", b" 1 1 0\n"),
    ):
        with pytest.raises(RuntimeError):
            parse(broken)


def test_prover_counts_hidden_failures_and_c_port_rejects_them(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    monkeypatch.setattr(ports, "build", lambda _: str(worker))
    step = 1 << 24
    records = "".join(f"bad {i * step:08x} 00000000 3f800000\n" for i in range(8))
    summaries = "".join(f"digest {c} {c:016x} 16 {16 if c == 0 else 0} 0\n" for c in range(16))

    def emit(text, status=0):
        worker.write_text(f"#!/bin/sh\ncat <<'END'\n{text}END\nexit {status}\n")
        worker.chmod(0o700)

    emit(records + summaries)
    result = prover.prove("exp", step, threads=16, binary=str(worker))
    assert result["wrong"] == 16 and result["inputs"] == 256
    assert result["examples"] == [f"{i * step:08x}" for i in range(8)]
    with pytest.raises(RuntimeError, match="16 bad outputs"):
        ports.c_chunks(["exp"], step)
    clean = summaries.replace("16 16 0", "16 0 0")
    for broken in ("unknown x y\n" + clean, clean + "digest 0 broken\n", summaries,
                   records + summaries.replace("16 16 0", "16 17 0"),
                   records + "bad 08000000 00000000 3f800000\n" + summaries):
        emit(broken)
        with pytest.raises(RuntimeError):
            ports.c_chunks(["exp"], step)
        with pytest.raises(RuntimeError):
            prover.prove("exp", step, threads=16, binary=str(worker))
    emit(clean, status=5)
    with pytest.raises(subprocess.CalledProcessError):
        prover.prove("exp", step, threads=16, binary=str(worker))


def test_prover_settles_near_incrementally_and_counts_every_mismatch(monkeypatch):
    # These large positive integers all give exp2(x) = +inf after rounding.
    step, threads = 1 << 17, 2
    total = 2 * (4 * threads * prover.NEAR_BATCH) + 1
    settled = 0

    def track(name, x):
        nonlocal settled
        settled += 1
        return exact(name, x)

    def screen(binary, name, first, count, stride, *, on_near, examples):
        lines = []
        for c in range(first, first + count):
            near = total if c == 5 else 0
            lines.extend(f"near {(c << 28) + i * stride:08x} 00000000\n" for i in range(near))
            lines.append(f"digest {c} {c:016x} 2048 0 {near}\n")
        result = prover._read_chunks(io.BytesIO("".join(lines).encode()), name, first, count, stride, on_near, examples)
        if first == 4:
            assert settled == total - 1           # full batches are done, one input remains
        return result

    class LocalPool:
        @staticmethod
        def map(fn, tasks):
            return map(fn, tasks)

    monkeypatch.setattr(prover, "run_chunks", screen)
    monkeypatch.setattr(prover, "exact", track)
    result = prover.prove("exp2", step, threads, binary="unused", pool=LocalPool())
    assert settled == result["settled_exactly"] == result["wrong"] == total
    assert result["examples"] == [f"{0x50000000 + i * step:08x}" for i in range(8)]


@pytest.mark.parametrize("by", ["+ 1", "- 1"])
def test_prover_rejects_every_answer_that_is_off_by_one(by, tmp_path):
    wrong = "".join(f"static uint32_t wrong_{n}(uint32_t x) {{ return certmath_{n}_bits(x) {by}; }}\n"
                    f"#define certmath_{n}_bits wrong_{n}\n" for n in NAMES)
    (tmp_path / "certmath.h").write_text((GENERATED / "certmath.h").read_text() + wrong)
    subprocess.run(["cc", "-O1", "-std=c11", "-ffp-contract=off", "-I", tmp_path, ROOT / "certmath" / "prove.c",
                    "-o", tmp_path / "prove", "-lm", "-lpthread"], check=True)
    step = 1048573
    tested = 16 * len(range(0, 1 << 28, step))
    for name in NAMES:
        chunks = prover.run_chunks(str(tmp_path / "prove"), name, 0, 16, step)
        bad_count = sum(c.bad_count for c in chunks)
        near_count = sum(c.near_count for c in chunks)
        assert sum(c.checked for c in chunks) == bad_count + near_count == tested and near_count <= 1, name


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
        + "    double lo, hi;\n"
        + "    cell_bounds(0.0f, &lo, &hi);\n"
        + "    if (lo != 0.0 || signbit(lo) || hi != 0x1p-150) return 100;\n"
        + "    cell_bounds(-0.0f, &lo, &hi);\n"
        + "    if (lo != -0x1p-150 || hi != 0.0 || !signbit(hi)) return 101;\n"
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
        cert | {"settled_exactly": (1 << 32) + 1},
        cert | {"settled_exactly": True},
        cert | {"settled_exactly": 0.0},
        cert | {"wrong": False},
        cert | {"wrong": 0.0},
        cert | {"inputs": float(1 << 32)},
        cert | {"environment": ""},
        cert | {"environment": "not-hex!"},
        {k: v for k, v in cert.items() if k != "environment"},
    ):
        assert not is_valid_cert(fn, mutated, psha)

    for bad_step, bad_threads in ((0, 8), (3, 8), (1, 0), (1, -1), (1, 17), (True, 8), (1, True), (1.0, 8), (1, 8.0)):
        with pytest.raises(ValueError):
            validate_step_and_threads(bad_step, bad_threads)

    assert run_cli("prove", "not_a_fn").returncode == 2
    assert run_cli("prove", "exp", "--threads", "-1").returncode == 2

    code_only = render_code_only(C, [fn])
    assert "Generated by" not in code_only and "SPDX-License-Identifier" not in code_only


def test_certs_file_is_rejected_as_a_whole_if_it_is_not_what_it_says(tmp_path):
    text = (ROOT / "certs.json").read_text()
    raw, environments = cli.read_certs(text)
    assert set(raw) == set(NAMES)
    assert all({"platform", "arch", "compiler", "python", "mpmath"} == set(e) for e in environments.values())
    assert all(cert["environment"] in environments for cert in raw.values())
    data = json.loads(text)
    meta = data["_meta"]
    env_id, env = next(iter(meta["environments"].items()))
    for broken in (
        text.replace('"exp2": {', '"exp": {', 1),                                   # a duplicate key
        text.replace('"wrong": 0', '"wrong": NaN', 1),                              # nonstandard JSON constant
        json.dumps(data | {"exp3": data["exp"]}),
        json.dumps({k: v for k, v in data.items() if k != "_meta"}),
        json.dumps(data | {"_meta": meta | {"schema": "certmath.certs.v2"}}),
        json.dumps(data | {"_meta": meta | {"fingerprint": "other"}}),
        json.dumps(data | {"_meta": meta | {"extra": 1}}),
        json.dumps(data | {"_meta": meta | {"environments": None}}),
        json.dumps(data | {"_meta": meta | {"environments": {env_id: {}}}}),
        json.dumps(data | {"_meta": meta | {"environments": {"00000000": env}}}),
        json.dumps(data | {"_meta": meta | {"environments": {env_id: env | {"compiler": 123}}}}),
        json.dumps(data | {"_meta": meta | {"environments": {env_id: env | {"compiler": "   "}}}}),
        "[]", "", "{",
    ):
        with pytest.raises(cli.CertsError):
            cli.read_certs(broken)
        (tmp_path / "certs.json").write_text(broken)
        refused = run_cli("check", "--out-dir", tmp_path)
        assert refused.returncode == 1 and "certs.json" in refused.stdout and "run prove:" in refused.stdout


def test_prove_refuses_to_overwrite_malformed_certs(tmp_path):
    pytest.importorskip("mpmath")
    assert run_cli("generate", "--out-dir", tmp_path).returncode == 0
    broken = "{not valid json"
    (tmp_path / "certs.json").write_text(broken)
    refused = run_cli("prove", "exp", "--step", "16384", "--threads", "1", "--out-dir", tmp_path)
    assert refused.returncode == 1 and "refusing to overwrite" in refused.stderr
    assert (tmp_path / "certs.json").read_text() == broken


def test_check_is_silent_when_all_is_well_and_files_are_world_readable(tmp_path):
    done = run_cli("check")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert run_cli("generate", "--out-dir", tmp_path).returncode == 0
    assert run_cli("check", "--out-dir", tmp_path).returncode == 0
    if sys.platform != "win32":
        written = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert {p.stat().st_mode & 0o777 for p in [*written, ROOT / "certs.json"]} == {0o644}
    (tmp_path / "web" / "certify.js").unlink()
    missing_web = run_cli("check", "--out-dir", tmp_path)
    assert missing_web.returncode == 1 and "web/certify.js" in missing_web.stdout


def test_prover_hash_and_check_do_not_depend_on_line_endings(tmp_path, monkeypatch):
    want = prover_hash()
    for name in ("prove.c", "prove.py"):
        text = (ROOT / "certmath" / name).read_bytes()
        assert b"\r\n" not in text
        (tmp_path / name).write_bytes(text.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(cli, "HERE", tmp_path)
    assert prover_hash() == want
    (tmp_path / "prove.c").write_bytes(b"changed")
    assert prover_hash() != want


def test_subset_names_each_function_once_and_c_subsets_meet_in_one_file(tmp_path):
    out = tmp_path / "exp_only.wgsl"
    assert run_cli("subset", "wgsl", "exp", "--out", out).returncode == 0
    text = out.read_text()
    assert "fn certmath_exp_bits(" in text and "certmath_bessel_j0_bits" not in text
    assert len(text) < 6000
    assert run_cli("subset", "wgsl", "exp", "exp").stdout == text
    assert text.count("fn certmath_exp(") == 1

    guards = {}
    for file, names in {"a.h": ["exp", "exp"], "b.h": ["tanh", "exp"], "c.h": ["sinpi"]}.items():
        header = run_cli("subset", "c", *names).stdout
        (tmp_path / file).write_text(header)
        guards[file] = re.search(r"#ifndef (CERTMATH_SUBSET_[0-9a-f]{8}_H)\n#define \1\n", header)[1]
    assert len(set(guards.values())) == 3
    for order in (["a.h", "b.h", "c.h"], ["certmath.h", "a.h", "c.h", "b.h"], ["b.h", "a.h", "b.h", "certmath.h"]):
        (tmp_path / "t.c").write_text("".join(f'#include "{h}"\n' for h in order)
                                      + "uint32_t f(uint32_t x) { return certmath_exp_bits(x) ^ certmath_tanh_bits(x); }\n")
        for compiler in C_COMPILERS:
            subprocess.run([*compiler, "-pedantic-errors", "-Wall", "-Werror", "-fsyntax-only", "-I", tmp_path, "-I", GENERATED,
                            tmp_path / "t.c"], check=True)


def test_an_installed_copy_knows_what_it_can_do(tmp_path):
    shutil.copytree(ROOT / "certmath", tmp_path / "certmath", ignore=shutil.ignore_patterns("__pycache__"))
    subset = run_cli("subset", "wgsl", "exp", cwd=tmp_path)
    assert subset.returncode == 0 and "fn certmath_exp_bits(" in subset.stdout
    for command in ("generate", "prove"):
        refused = run_cli(command, cwd=tmp_path)
        assert refused.returncode == 2 and "--out-dir" in refused.stderr and "Traceback" not in refused.stderr


def test_recipes_do_not_touch_or_depend_on_the_callers_decimal_context():
    probe = ("import decimal, hashlib; c = decimal.getcontext(); c.prec = 5; c.rounding = decimal.ROUND_UP\n"
             "from certmath.emit import C, render; from certmath.functions import FUNCTIONS\n"
             "assert decimal.getcontext() is c and c.prec == 5 and c.rounding == decimal.ROUND_UP\n"
             "print(render(C, FUNCTIONS), end='')")
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout == (GENERATED / "certmath.h").read_text()
    assert decimal.getcontext().prec != 100


def test_only_the_40_functions_look_public():
    public = {f"certmath_{n}" for n in NAMES} | {f"certmath_{n}_bits" for n in NAMES}
    for file, declaration in (("certmath.h", r"CERTMATH_INTERNAL_FN \w+ (\w+)\("),
                              ("certmath.metal", r"^inline \w+ (\w+)\("),
                              ("certmath.wgsl", r"^fn (\w+)\(")):
        names = re.findall(declaration, (GENERATED / file).read_text(), re.M)
        assert len(names) == len(set(names)), file
        assert {n for n in names if not n.startswith("certmath_internal_")} == public, file
    rust = (GENERATED / "certmath.rs").read_text()
    assert set(re.findall(r"pub fn (\w+)\(", rust)) == {n for name in NAMES for n in (name, f"{name}_bits")}
    assert not re.search(r"\bfn certmath_(?!internal_)", rust)
    assert len(re.findall(r"^/// .*\n#\[inline\]\npub fn ", rust, re.M)) == 80
    swift = (GENERATED / "CertMath.swift").read_text()
    bits_names = {SWIFT.public_name(f"certmath_{n}_bits") for n in NAMES}
    assert {"expBits", "srgbEncodeBits", "lambertW0Bits", "besselJ0Bits"} <= bits_names
    assert set(re.findall(r"public func (\w+)\(", swift)) == bits_names | {n.removesuffix("Bits") for n in bits_names}
    assert "enum CertMath" not in swift
    metal = (GENERATED / "certmath.metal").read_text()
    assert "using namespace" not in metal and not re.search(r"(?<!metal::)\b(clz|mulhi)\(", metal)


@pytest.mark.parametrize("compiler", C_COMPILERS, ids=["c99", "c++11"])
@pytest.mark.parametrize("mode", ["native", "long", "fallback"])
def test_c_header_strict_c99_and_macro_hygiene(tmp_path, compiler, mode):
    # Include system headers before overriding the compiler's feature macros.
    setup = {
        "native": "",
        "long": "#undef UINT_MAX\n#define UINT_MAX 0xffffu\n#define __builtin_clz(x) wrong_builtin(x)\n",
        "fallback": "#undef __GNUC__\n#undef __clang__\n",
    }[mode]
    check_c = """
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
""" + setup + """
#include <certmath.h>
#include "subset.h"
#include <certmath.h>
#if defined(CERTMATH_INTERNAL_FN) || defined(CERTMATH_INTERNAL_TABLE) || defined(CERTMATH_INTERNAL_CLZ)
#error "internal macros leaked from certmath.h"
#endif
int main(void) {
    if (certmath_internal_clz(0) != 32 || certmath_internal_clz(UINT32_MAX) != 0) return 1;
    for (uint32_t i = 0; i < 32; i++) {
        uint32_t x = UINT32_C(1) << i;
        if (certmath_internal_clz(x) != 31 - i || certmath_internal_clz(x - 1) != 32 - i) return 2;
        if (certmath_internal_clz64((uint64_t)x << 32) != 31 - i) return 3;
    }
    if (certmath_log2_bits(UINT32_C(0x40000000)) != UINT32_C(0x3f800000)) return 4;
    if (certmath_exp2_bits(UINT32_C(0xc3160000)) != 0) return 5;
    return 0;
}
"""
    (tmp_path / "subset.h").write_text(render_subset(C, [BY_NAME["log2"]]))
    (tmp_path / "t.c").write_text(check_c)
    probe = tmp_path / "probe"
    subprocess.run([*compiler, "-pedantic-errors", "-Wall", "-Werror", "-I", GENERATED, tmp_path / "t.c",
                    "-o", probe], check=True)
    subprocess.run([probe], check=True)


def test_c_header_with_16_bit_unsigned_int(tmp_path):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("no Clang frontend for AVR")
    # Use Clang's freestanding integer headers. Only the memcpy declaration needs a libc header.
    (tmp_path / "string.h").write_text("#include <stddef.h>\nvoid *memcpy(void *, const void *, size_t);\n")
    probe = """
#include <certmath.h>
#if UINT_MAX != 0xffffu || ULONG_MAX != 0xfffffffful
#error "expected 16-bit unsigned int and 32-bit unsigned long"
#endif
uint32_t f(uint32_t x) { return certmath_log2_bits(x) ^ certmath_exp2_bits(x); }
"""
    for lang, standard in (("c", "c99"), ("c++", "c++11")):
        subprocess.run([clang, "-target", "avr", "-mmcu=atmega328p", "-ffreestanding", "-nostdlibinc",
                        "-x", lang, f"-std={standard}", "-pedantic-errors", "-Wall", "-Werror", "-fsyntax-only",
                        "-I", tmp_path, "-I", GENERATED, "-"], input=probe, text=True, check=True)


def test_signed_zero_rounding_cells_meet_only_at_zero():
    half = Fraction(1, 1 << 150)
    assert prover._cell_midpoints(0) == (Fraction(0), half)
    assert prover._cell_midpoints(NEG) == (-half, Fraction(0))
    for value in (half / 2, half):
        assert prover._round_fraction_f32(value) == 0
        assert prover._round_fraction_f32(-value) == NEG


@pytest.mark.parametrize("sign", [0, NEG])
def test_rational_points_settle_without_multiprecision(sign):
    one = bits(1.0)
    for name, x, want in (("cos", sign, one), ("srgb_encode", sign | one, sign | one),
                          ("srgb_decode", sign | one, sign | one)):
        assert prover._exact_point(name, x, prover._f32_to_fraction(x)) == want
        assert exact(name, x) == want == evaluate(BY_NAME[name], x)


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


def test_exact_settles_rational_points_and_domain_ends_and_refuses_the_rest():
    pytest.importorskip("mpmath")
    one = bits(1.0)
    for name, x, want in (
        ("exp2", one, bits(2.0)), ("exp2", bits(-1.0), bits(0.5)), ("exp2", bits(-149.0), 1),
        ("exp2", bits(-150.0), 0), ("exp2", bits(127.0), 0x7F000000), ("exp2", bits(128.0), INF),
        ("exp2", 0xFF7FFFFF, 0), ("exp10", bits(38.0), bits(1e38)), ("exp10", bits(39.0), INF),
        ("exp10", bits(-46.0), 0), ("log", 0, INF | NEG), ("log1p", bits(-1.0), INF | NEG), ("log10", bits(1000.0), bits(3.0)),
        ("atanh", bits(-1.0), INF | NEG), ("erfinv", one, INF), ("ndtri", 0, INF | NEG), ("ndtri", one, INF),
        ("rsqrt", NEG, INF | NEG), ("sqrt", NEG, NEG), ("lgamma", bits(-3.0), INF), ("digamma", bits(-3.0), NAN),
        ("digamma", 0, INF | NEG), ("digamma", NEG, INF), ("asin", one, 0x3FC90FDB), ("acos", bits(-1.0), 0x40490FDB),
        ("atan", 0x7F7FFFFF, 0x3FC90FDB), ("lgamma", 0x3D80F53B, 0x402ED84D), ("exp", 0x30000000, one),
    ):
        assert exact(name, x) == want == evaluate(BY_NAME[name], x), (name, hex(x))
    for name, x in (("exp", INF), ("exp", NAN), ("log", bits(-1.0)), ("acosh", bits(0.5)), ("asin", bits(1.5)),
                    ("ndtri", bits(-0.5)), ("lambert_w0", 0xBEBC5AB2), ("exp", True), ("exp", -1), ("exp", 1 << 32)):
        with pytest.raises(ValueError):
            exact(name, x)


def test_conformance_vectors_are_current_and_the_oracle_agrees():
    pytest.importorskip("mpmath")
    spec = importlib.util.spec_from_file_location("vectors", ROOT / "scripts" / "conformance_vectors.py")
    vectors = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vectors)
    text = vectors.PATH.read_text()
    assert text == vectors.render(), "run python3 scripts/conformance_vectors.py"
    assert 20_000 < len(text) < 50_000
    data = json.loads(text)
    assert data["schema"] == "certmath.conformance.v1" and list(data["vectors"]) == NAMES
    assert set(INF_EXPECTED) == set(NAMES)
    settled = 0
    inf_checked = 0
    for name, line in data["vectors"].items():
        for pair in line.split():
            x, y = (int(v, 16) for v in pair.split(":"))
            if x in (INF, INF | NEG):
                assert y == INF_EXPECTED[name][0 if x == INF else 1], (name, hex(x), hex(y))
                inf_checked += 1
                continue
            if x & 0x7FFFFFFF > INF:
                assert y == NAN, (name, hex(x), hex(y))
                continue
            try:
                assert exact(name, x) == y, (name, hex(x))
                settled += 1
            except ValueError:                   # outside the real domain
                assert y == NAN, (name, hex(x))
    assert settled > 1000
    assert inf_checked == 2 * len(NAMES)
    for name, required_xs in (
        ("sinpi", ("4affffff", "4b000000", "caffffff", "cb000000")),
        ("cospi", ("4b7fffff", "4b800000", "cb7fffff", "cb800000")),
        ("lgamma", ("caffffff", "cb000000")),
        ("digamma", ("caffffff", "cb000000")),
    ):
        xs = {pair.split(":")[0] for pair in data["vectors"][name].split()}
        assert set(required_xs) <= xs, (name, required_xs)


def test_command_line_numbers_are_plain_digits(tmp_path, prover_binary):
    harness = tmp_path / "check"
    subprocess.run(["c++", "-O1", "-std=c++17", "-x", "c++", "-I", GENERATED, ROOT / "certmath" / "check.cu", "-o", harness],
                   check=True)
    for bad in ("", " 16384", "+16384", "-1", "16384 ", "16384x", "0x4000", "4294983680"):
        assert subprocess.run([prover_binary, "exp", "0", "1", bad], capture_output=True).returncode == 2, bad
        assert subprocess.run([harness, bad, "exp"], capture_output=True).returncode == 2, bad
    assert subprocess.run([prover_binary, "exp", "0", "1", "16384"], capture_output=True).returncode == 0
    assert subprocess.run([harness, "16384", "exp"], capture_output=True).returncode == 0


def test_markdown_tables_have_the_same_cells_in_every_row():
    seen = 0
    for path in (ROOT / "SPECIFICATION.md", ROOT / "README.md", ROOT / "evidence" / "README.md"):
        table = []
        for line in [*path.read_text().splitlines(), ""]:
            if line.startswith("|"):
                table.append(line)
                continue
            if table:
                # GitHub splits at every pipe without a backslash, inside code and math too.
                cells = [len(re.findall(r"(?<!\\)\|", row)) for row in table]
                assert set(cells) == {cells[0]}, (path.name, table[cells.index(next(c for c in cells if c != cells[0]))])
                assert re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", table[1]), (path.name, table[1])
                seen += len(table) - 2
            table = []
    assert seen > 40


def test_npm_entry_points():
    if not shutil.which("deno"):
        pytest.skip("no deno")
    probe = ('import { wgsl, certify, WGSL_BUILTINS } from "./generated/index.js";'
             'import { certify as direct } from "./web/certify.js";'
             'if (certify !== direct || typeof certify !== "function" || !WGSL_BUILTINS.exp) throw new Error("exports");'
             'if (wgsl !== await (await import("node:fs/promises")).readFile("./generated/certmath.wgsl", "utf8")) throw new Error("wgsl");')
    runners = [["deno", "eval", probe]] + ([["bun", "-e", probe]] if shutil.which("bun") else [])
    for runner in runners:
        subprocess.run(runner, cwd=ROOT, check=True, capture_output=True, text=True)
    package = json.loads((ROOT / "package.json").read_text())
    named = [package["main"], package["types"]]
    for target in package["exports"].values():
        named += target.values() if isinstance(target, dict) else [target]
    for path in named:
        assert (ROOT / path).is_file() and path.removeprefix("./") in package["files"], path


def test_certify_js_rejects_bad_ranges():
    probe = """
      import { certify } from "./web/certify.js";
      const bad = [{ stride: 0 }, { stride: 3 }, { stride: "1024" }, { stride: 2 ** 32 }, { stride: NaN }, { stride: 1.5 },
        { chunks: [] }, { chunks: [3, 3] }, { chunks: [16] }, { chunks: ["3"] }, { chunks: [, 3] }, { chunks: "3" }];
      for (const options of bad) {
        const error = await certify(null, "", "exp", options).then(() => null, (e) => e);
        if (!(error instanceof RangeError)) throw new Error(JSON.stringify(options) + " " + error);
      }"""
    deno("eval", probe)


def test_certify_js_judges_builtins_without_false_violations():
    """On a conforming GPU no violation is reported, and nothing WGSL leaves open is judged at all. Apple's
    Metal tanh, which returns NaN and 0 where 1 is right, is caught, with a witness that replays."""
    probe = """
      import { certify, WGSL_BUILTINS } from "./web/certify.js";
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) Deno.exit(77);
      const device = await adapter.requestDevice();
      const library = await Deno.readTextFile("./generated/certmath.wgsl");
      const out = { vendor: adapter.info?.description ?? "" };
      for (const name of ["acosh", "cosh", "sin", "atan", "exp", "log", "rsqrt", "tanh"]) {
        const range = name === "tanh" ? { chunks: [4] } : { chunks: [3, 4, 11, 12], stride: 16 };
        out[name] = await certify(device, library, name, { builtin: WGSL_BUILTINS[name], ...range });
      }
      device.destroy();
      console.log(JSON.stringify(out));
      Deno.exit(0);"""
    got = json.loads(deno("eval", "--unstable-webgpu", probe))
    for name in ("acosh", "cosh"):
        spec = got[name]["spec"]
        assert spec["kind"] == "unjudged" and spec["violations"] is None and spec["anomalies"] is None, name
        assert "specViolation" not in (got[name]["witnesses"] or {}), name
    for name in ("sin", "atan", "exp", "log", "rsqrt"):
        spec = got[name]["spec"]
        assert spec["kind"] == "spec" and spec["compared"] > 0 and spec["violations"] == 0, (name, got[name])
    tanh = got["tanh"]
    assert tanh["chunks"] == [certificates()["tanh"]["chunks"][4]]
    assert tanh["spec"]["kind"] == "anomaly" and tanh["spec"]["violations"] is None
    if "Apple M4" in got["vendor"]:
        assert tanh["spec"]["anomalies"] > 0
        witnesses = tanh["witnesses"]
        for category in ("nonfinite", "anomaly"):
            assert witnesses[category]["category"] == category
            assert witnesses[category]["reproduced"] and witnesses[category]["selection"] == "first found"
        assert witnesses["nonfinite"]["xHex"] == "42317218" and witnesses["nonfinite"]["builtinFloat"] == "NaN"
        assert abs(witnesses["anomaly"]["builtinFloat"] - witnesses["anomaly"]["expectedFloat"]) > 1e-3


def test_browser_page_report(tmp_path):
    page = (GENERATED / "certify.html").read_text()
    assert '<option value="quick" selected>' in page and "<noscript>" in page and "all 40 functions" not in page
    assert "no WGSL violations detected" in page and "float steps" in page and "within the WGSL bound" not in page
    assert page.count("</script>") == 2
    result = json.loads(deno("run", "--no-check", "--unstable-webgpu", "--allow-read", f"--allow-write={tmp_path}",
                             ROOT / "tests" / "run_page.js", GENERATED / "certify.html", tmp_path, "quick", "cosh",
                             "cosh", "tanh", "gelu"))
    report, rows = result["report"], result["rows"]
    assert report["step"] == 1 and report["chunksChecked"] == [3, 4, 11, 12]
    assert report["status"] == "completed_with_failures" and report["adapter"]["isFallbackAdapter"] is False
    # The reference "failed" on cosh, so its comparison must not get out under any name.
    cosh = report["functions"]["cosh"]
    assert cosh["referenceMatched"] is False and cosh["mismatchedChunks"] == [3, 4, 11, 12]
    assert cosh["builtin"] is None and cosh["builtinStatus"] == "suppressed_reference_mismatch"
    assert set(cosh) == {"status", "referenceMatched", "mismatchedChunks", "digest", "chunks", "seconds", "builtin", "builtinStatus"}
    assert "suppressed" in rows["cosh"][1]["text"]
    tanh = report["functions"]["tanh"]
    assert tanh["referenceMatched"] and tanh["builtinStatus"] == "measured" and tanh["builtin"]["spec"]["kind"] == "anomaly"
    assert rows["tanh"][1]["className"] != "good"
    assert report["functions"]["gelu"]["builtin"] is None and report["functions"]["gelu"]["builtinStatus"] == "no_wgsl_builtin"

    # The same report from an exhaustive run is evidence as it is; this one is not.
    certs = certificates()
    with pytest.raises(AssertionError):
        check_device_report(report, certs)
    full = report | {
        "mode": "exhaustive",
        "status": "completed",
        "expectedFunctions": len(NAMES),
        "chunksChecked": list(range(16)),
        "functions": {
            name: tanh | {"status": "matched", "referenceMatched": True,
                          "digest": certs[name]["digest"], "chunks": certs[name]["chunks"]}
            for name in NAMES
        },
    }
    check_device_report(full, certs)
    for bad_report in (
        full | {"step": True},
        full | {"mode": "quick"},
        {k: v for k, v in full.items() if k != "chunksChecked"},
        full | {"fatalError": "device lost"},
        full | {"adapter": "vendor 0, SwiftShader, fallback false"},
        full | {"adapter": "vendor 4318, Tesla T4, fallback true"},
        full | {"librarySha256": "0" * 64},
        full | {"proverSha256": "0" * 64},
        full | {"functions": {**full["functions"], "exp": full["functions"]["exp"] | {"referenceMatched": False}}},
    ):
        with pytest.raises(AssertionError):
            check_device_report(bad_report, certs)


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
        assert f[name](INF) == INF_EXPECTED[name][0], (name, "+inf")
        assert f[name](INF | NEG) == INF_EXPECTED[name][1], (name, "-inf")
        for nan in (NAN, NAN | NEG, 0x7F800001):
            assert f[name](nan) == NAN, name


def test_check_cu_uses_include_path_not_sibling_header(tmp_path):
    shutil.copy2(ROOT / "certmath" / "check.cu", tmp_path / "check.cu")
    (tmp_path / "certmath.h").write_text('#error "sibling certmath.h must not shadow -I generated"\n')
    harness = tmp_path / "check"
    subprocess.run(
        ["c++", "-O1", "-std=c++17", "-x", "c++", "-I", str(GENERATED), str(tmp_path / "check.cu"), "-o", str(harness)],
        check=True,
    )
    assert subprocess.run([str(harness), "16384", "exp"], capture_output=True).returncode == 0


def test_ports_reject_invalid_steps():
    for bad in (0, -1, 3, True, 1.0, 1 << 29):
        with pytest.raises(ValueError):
            ports.run("c", ["exp"], bad)
    for gpu_port in ("metal", "wgsl", "cuda", "cuda_harness_on_cpu"):
        with pytest.raises(ValueError):
            ports.run(gpu_port, ["exp"], 1 << 15)


def test_certify_js_snapshot_abort_empty_builtin_and_types(tmp_path):
    if not shutil.which("deno"):
        pytest.skip("no deno")
    subprocess.run(["deno", "check", "web/certify.d.ts", "generated/index.d.ts"], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    ts_probe = tmp_path / "types_ok.ts"
    ts_probe.write_text(
        f'import {{ certify, probeWitness, WGSL_BUILTINS, type BuiltinSpec }} from "{(ROOT / "generated" / "index.js").as_uri()}";\n'
        "const known: BuiltinSpec = WGSL_BUILTINS.exp;\n"
        "const maybe: BuiltinSpec | undefined = WGSL_BUILTINS.gelu;\n"
        "void known; void maybe; void certify; void probeWitness;\n"
    )
    subprocess.run(["deno", "check", str(ts_probe)], cwd=ROOT, check=True, capture_output=True, text=True)
    ts_bad = tmp_path / "types_bad.ts"
    ts_bad.write_text(
        f'import {{ WGSL_BUILTINS, type BuiltinSpec }} from "{(ROOT / "generated" / "index.js").as_uri()}";\n'
        "const bad: BuiltinSpec = WGSL_BUILTINS.gelu;\n"
        "void bad;\n"
    )
    assert subprocess.run(["deno", "check", str(ts_bad)], cwd=ROOT, capture_output=True, text=True).returncode != 0

    probe = """
      import { certify, probeWitness, shader, WGSL_BUILTINS } from "./web/certify.js";
      for (const empty of ["", "   "]) {
        for (const fn of [
          () => shader("", "exp", empty),
          () => certify(null, "", "exp", { builtin: empty }),
          () => probeWitness(null, "", "exp", empty, 0x3f800000),
        ]) {
          let err = null;
          try { await fn(); } catch (e) { err = e; }
          if (!(err instanceof RangeError)) throw new Error(`expected RangeError for ${JSON.stringify(empty)}: ${err}`);
        }
      }

      globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16 };
      globalThis.GPUMapMode ??= { READ: 1 };
      const makeMockDevice = () => ({
        pushErrorScope() {},
        async popErrorScope() { return null; },
        createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
        async createComputePipelineAsync() { return { getBindGroupLayout() { return {}; } }; },
        createBuffer({ size }) {
          const buf = new ArrayBuffer(size);
          new Uint32Array(buf).fill(0xffffffff);
          return {
            async mapAsync() {},
            getMappedRange() { return buf; },
            destroy() {},
          };
        },
        createBindGroup() { return {}; },
        createCommandEncoder() {
          return {
            beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
            copyBufferToBuffer() {},
            finish() { return {}; },
          };
        },
        queue: {
          writeBuffer() {},
          submit() {},
          async onSubmittedWorkDone() {},
        },
      });

      // M4: mutating caller chunks/builtin during progress must not affect result or readback bounds.
      const chunks = [3, 4];
      const spec = { ...WGSL_BUILTINS.exp };
      const res = await certify(makeMockDevice(), "", "exp", {
        chunks,
        stride: 1 << 14,
        builtin: spec,
        onProgress() {
          chunks.push(5, 6);
          spec.kind = "unjudged";
          spec.boundLabel = "mutated";
        },
      });
      if (JSON.stringify(res.chunksChecked) !== "[3,4]") throw new Error("chunks mutated: " + JSON.stringify(res.chunksChecked));
      if (res.spec.kind !== "spec" || res.spec.bound !== WGSL_BUILTINS.exp.boundLabel) throw new Error("spec mutated");

      // L6: aborting inside the final onProgress must reject with AbortError.
      const controller = new AbortController();
      let abortErr = null;
      try {
        await certify(makeMockDevice(), "", "exp", {
          chunks: [3],
          stride: 1 << 14,
          signal: controller.signal,
          onProgress(p) { if (p === 1) controller.abort(); },
        });
      } catch (e) { abortErr = e; }
      if (!abortErr || abortErr.name !== "AbortError") throw new Error("expected AbortError: " + abortErr);
    """
    subprocess.run(["deno", "eval", probe], cwd=ROOT, check=True, capture_output=True, text=True)

    # M3: exact integer power-of-two exp2(1.0) = 2.0 (0x40000000) allows 5 WGSL ULPs below (0x3ffffffb)
    # and 4 WGSL ULPs above (0x40000002), rejecting 6 WGSL ULPs on either side (0x3ffffffa, 0x40000003).
    exp2_probe = """
      import { probeWitness, WGSL_BUILTINS } from "./web/certify.js";
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) Deno.exit(77);
      const device = await adapter.requestDevice();
      const library = await Deno.readTextFile("./generated/certmath.wgsl");
      const out = {};
      for (const hex of ["3ffffffa", "3ffffffb", "40000002", "40000003"]) {
        const spec = { ...WGSL_BUILTINS.exp2, expr: `bitcast<f32>(0x${hex}u)` };
        out[hex] = (await probeWitness(device, library, "exp2", spec, 0x3f800000)).failure;
      }
      device.destroy();
      console.log(JSON.stringify(out));
      Deno.exit(0);
    """
    got = json.loads(deno("eval", "--unstable-webgpu", exp2_probe))
    assert got == {"3ffffffa": True, "3ffffffb": False, "40000002": False, "40000003": True}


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

    for bad_arg in (-1, 1 << 32, True):
        with pytest.raises((TypeError, ValueError)):
            evaluate(risky, bad_arg)

    for d in (3, 5, 12, 25, 323, 1000):
        @function(U32)
        def divide(x):
            """x / d."""
            return x // d

        top = (1 << 29) - 1
        for x in (0, 1, d - 1, d, d + 1, top - 1, top, top // d * d, top // d * d - 1):
            assert evaluate(divide, x) == x // d
