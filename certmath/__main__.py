"""python -m certmath generate | check | prove [NAME ...] | subset TARGET NAME ..."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from .emit import C, TARGETS, TARGETS_BY_ID, render, render_code_only
from .functions import FUNCTIONS
from .prove import GENERATED, HERE, add, build, prove, validate_step_and_threads

CERTS = GENERATED.parent / "certs.json"
WEB = GENERATED.parent / "web"
HEX16 = re.compile(r"^[0-9a-f]{16}$")


def short(fn) -> str:
    return fn.name.removeprefix("certmath_").removesuffix("_bits")


def source(fn) -> str:
    """Identifies the comment-stripped C rendering of one function and all it calls."""
    return hashlib.sha256(render_code_only(C, [fn]).encode()).hexdigest()


def target_hashes(fn) -> dict[str, str]:
    """Identifies every generated backend rendering (comment-stripped) for one function."""
    return {t.file: hashlib.sha256(render_code_only(t, [fn]).encode()).hexdigest() for t in TARGETS}


def prover_hash() -> str:
    """Identifies the exact prover sources (`prove.c` and `prove.py`)."""
    h = hashlib.sha256()
    for name in ("prove.c", "prove.py"):
        h.update(name.encode() + b"\0")
        h.update((HERE / name).read_bytes() + b"\0")
    return h.hexdigest()


def is_valid_cert(fn, cert: object, expected_prover: str | None = None) -> bool:
    """Fail-closed validation of a single exhaustive 2^32 certificate."""
    if not isinstance(cert, dict):
        return False
    prover_sha = expected_prover if expected_prover is not None else prover_hash()
    if cert.get("source") != source(fn):
        return False
    if cert.get("targets") != target_hashes(fn):
        return False
    if cert.get("prover") != prover_sha:
        return False
    if cert.get("inputs") != 1 << 32 or cert.get("wrong") != 0:
        return False
    settled = cert.get("settled_exactly")
    if type(settled) is not int or settled < 0:
        return False
    chunks = cert.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != 16:
        return False
    if not all(isinstance(c, str) and HEX16.fullmatch(c) for c in chunks):
        return False
    digest = cert.get("digest")
    if not isinstance(digest, str) or not HEX16.fullmatch(digest):
        return False
    return add(chunks) == digest


def certificates() -> dict:
    """Only the exhaustive proofs that strictly match the current targets and prover."""
    if not CERTS.exists():
        return {}
    raw = json.loads(CERTS.read_text())
    if not isinstance(raw, dict):
        return {}
    prover_sha = prover_hash()
    return {short(fn): raw[short(fn)] for fn in FUNCTIONS
            if is_valid_cert(fn, raw.get(short(fn)), prover_sha)}


def outputs(certs: dict | None = None) -> dict[str, str]:
    valid = certificates() if certs is None else certs
    files = {t.file: render(t, FUNCTIONS) for t in TARGETS}
    data = {
        "meta": {
            "librarySha256": hashlib.sha256(files["certmath.wgsl"].encode()).hexdigest(),
            "proverSha256": prover_hash(),
        },
        "library": files["certmath.wgsl"],
        "functions": {
            short(fn): {"about": fn.doc, "digest": cert["digest"], "chunks": cert["chunks"]}
            for fn in FUNCTIONS if (cert := valid.get(short(fn)))
        },
    }
    files["certify.html"] = (WEB / "page.html").read_text().replace(
        "/* certify.js */", (WEB / "certify.js").read_text()).replace("/* data */", json.dumps(data))
    return files


def _write_certs_atomic(certs: dict) -> None:
    CERTS.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=CERTS.parent, prefix=".certs.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(certs, indent=1) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, CERTS)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="certmath", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("generate", help="regenerate all files in generated/")
    sub.add_parser("check", help="verify generated files and all 40 certificates")

    p_prove = sub.add_parser("prove", help="exhaustively prove functions on all 2^32 inputs")
    p_prove.add_argument("names", nargs="*")
    p_prove.add_argument("--step", type=int, default=1, help="test every Nth input; only 1 is a proof")
    p_prove.add_argument("--threads", type=int, default=8)

    p_sub = sub.add_parser("subset", help="emit a minimal single-file bundle for selected functions")
    p_sub.add_argument("target", choices=sorted(TARGETS_BY_ID))
    p_sub.add_argument("names", nargs="+")
    p_sub.add_argument("--out", type=Path, help="write to FILE instead of stdout")

    a = ap.parse_args(argv)
    by_name = {short(fn): fn for fn in FUNCTIONS}

    if a.command == "subset":
        unknown = [n for n in a.names if n not in by_name]
        if unknown:
            print(f"unknown function(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        rendered = render(TARGETS_BY_ID[a.target], [by_name[n] for n in a.names])
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(rendered)
        else:
            sys.stdout.write(rendered)
        return 0

    if a.command == "check":
        valid = certificates()
        stale = [f for f, text in outputs(valid).items()
                 if not (GENERATED / f).exists() or (GENERATED / f).read_text() != text]
        unproven = [short(fn) for fn in FUNCTIONS if short(fn) not in valid]
        print(*(["run generate:", *stale] if stale else []), *(["run prove:", *unproven] if unproven else []))
        return int(bool(stale or unproven))

    def write(certs: dict | None = None):
        GENERATED.mkdir(exist_ok=True)
        for file, text in outputs(certs).items():
            (GENERATED / file).write_text(text)

    if a.command == "generate":
        write(certificates())
        return 0

    unknown = [n for n in a.names if n not in by_name]
    if unknown:
        print(f"unknown function(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        validate_step_and_threads(a.step, a.threads)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2

    valid = certificates()
    write(valid)
    failed = False
    prover_sha = prover_hash()
    selected = [fn for fn in FUNCTIONS if not a.names or short(fn) in a.names]
    with tempfile.TemporaryDirectory() as tmp:
        binary = build(tmp)
        pool = ProcessPoolExecutor(max_workers=a.threads) if a.threads > 1 else None
        try:
            for fn in selected:
                name = short(fn)
                cert = {
                    "source": source(fn),
                    "targets": target_hashes(fn),
                    "prover": prover_sha,
                    **prove(name, a.step, a.threads, binary, pool=pool),
                }
                is_bad = cert["wrong"] > 0
                failed |= is_bad
                print(name, {k: v for k, v in cert.items() if k not in ("chunks", "source", "targets", "prover")}, flush=True)
                if a.step == 1:
                    if not is_bad and is_valid_cert(fn, cert, prover_sha):
                        valid[name] = cert
                    else:
                        valid.pop(name, None)
                        failed = True
                    _write_certs_atomic(valid)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
    write(valid)
    return int(failed)


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
