"""certmath: bit-identical, integer-only binary32 functions.

  certmath subset TARGET NAME ...    print one self-contained source file with just these functions
  certmath check                     verify the certificates, and in a checkout the generated files
  certmath generate                  write generated/ from the recipes
  certmath prove [NAME ...]          check functions on all 2^32 inputs and write certs.json

subset and check also work from an installed wheel; there, generate and prove need --out-dir.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib import metadata, resources, util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

from .emit import C, TARGETS, TARGETS_BY_ID, render, render_code_only, render_subset
from .functions import FUNCTIONS
from .prove import GENERATED, HERE, add, build, prove, validate_step_and_threads

ROOT = HERE.parent
IN_CHECKOUT = GENERATED.is_dir() and (ROOT / "web" / "certify.js").is_file()
SCHEMA = "certmath.certs.v1"
FINGERPRINT = "certmath.mix32-sum64.v1"          # defined in SPECIFICATION.md
HEX8 = re.compile(r"[0-9a-f]{8}")
HEX16 = re.compile(r"[0-9a-f]{16}")
ENV_KEYS = frozenset({"platform", "arch", "compiler", "python", "mpmath"})
WEB_DEPS = ("certify.js", "certify.d.ts")


class CertsError(ValueError):
    """certs.json as a whole cannot be trusted."""


def short(fn) -> str:
    return fn.name.removeprefix("certmath_").removesuffix("_bits")


def source(fn) -> str:
    """Identifies the comment-stripped C rendering of one function and all it calls."""
    return hashlib.sha256(render_code_only(C, [fn]).encode()).hexdigest()


def target_hashes(fn) -> dict[str, str]:
    """Identifies every generated backend rendering (comment-stripped) for one function."""
    return {t.file: hashlib.sha256(render_code_only(t, [fn]).encode()).hexdigest() for t in TARGETS}


def prover_hash(*, prover_c: bytes | None = None) -> str:
    """Identifies the exact prover sources (`prove.c` and `prove.py`), whatever line endings git gave them."""
    h = hashlib.sha256()
    if prover_c is None:
        prover_c = (HERE / "prove.c").read_bytes()
    for name, data in (("prove.c", prover_c), ("prove.py", (HERE / "prove.py").read_bytes())):
        h.update(name.encode() + b"\0")
        h.update(data.replace(b"\r\n", b"\n") + b"\0")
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
    inputs, wrong, settled = (cert.get(key) for key in ("inputs", "wrong", "settled_exactly"))
    if not all(type(v) is int for v in (inputs, wrong, settled)):          # nor bool, nor 4294967296.0
        return False
    if inputs != 1 << 32 or wrong != 0 or not 0 <= settled <= 1 << 32:
        return False
    chunks = cert.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != 16:
        return False
    if not all(isinstance(c, str) and HEX16.fullmatch(c) for c in chunks):
        return False
    digest = cert.get("digest")
    if not isinstance(digest, str) or not HEX16.fullmatch(digest):
        return False
    env_id = cert.get("environment")
    if not isinstance(env_id, str) or not HEX8.fullmatch(env_id):
        return False
    return add(chunks) == digest


def _data(folder: str, name: str) -> str:
    """A file of the repository, which a wheel carries as package data."""
    if IN_CHECKOUT:
        return (ROOT / folder / name).read_text(encoding="utf-8")
    return (resources.files("certmath") / ("_web" if folder == "web" else "_data") / name).read_text(encoding="utf-8")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise CertsError("duplicate key in certs.json")
    return out


def _reject_nonstandard_json(token: str) -> None:
    raise CertsError(f"certs.json contains nonstandard JSON constant: {token}")


def _env_key(env: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:8]


def read_certs(text: str) -> tuple[dict, dict]:
    """(entries by function, prover environments by id) of a certs.json, or CertsError. Entries are not judged."""
    try:
        raw = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_nonstandard_json)
    except json.JSONDecodeError as error:
        raise CertsError(f"certs.json is not JSON: {error}") from error
    meta = raw.pop("_meta", None) if isinstance(raw, dict) else None
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA or meta.get("fingerprint") != FINGERPRINT:
        raise CertsError(f"certs.json is not {SCHEMA} with {FINGERPRINT} fingerprints")
    if set(meta) != {"schema", "fingerprint", "environments"} or not isinstance(meta["environments"], dict):
        raise CertsError("certs.json has a malformed _meta")
    for env_id, env in meta["environments"].items():
        if (not isinstance(env_id, str) or not HEX8.fullmatch(env_id)
                or not isinstance(env, dict) or set(env) != ENV_KEYS
                or not all(isinstance(v, str) and bool(v.strip()) for v in env.values())
                or _env_key(env) != env_id):
            raise CertsError(f"certs.json has a malformed environment entry: {env_id!r}")
    unexpected = set(raw) - {short(fn) for fn in FUNCTIONS}
    if unexpected:
        raise CertsError(f"certs.json has entries for unknown functions: {', '.join(sorted(unexpected))}")
    return raw, meta["environments"]


def _judged(text: str) -> tuple[dict, dict]:
    raw, environments = read_certs(text)
    prover_sha = prover_hash()
    valid = {short(fn): cert for fn in FUNCTIONS if is_valid_cert(fn, cert := raw.get(short(fn)), prover_sha)
             and isinstance(cert.get("environment"), str) and cert["environment"] in environments}
    return valid, environments


def _certs_text(root: Path | None = None) -> str | None:
    """certs.json of a workspace, else the one that came with this copy of certmath."""
    if root is not None and (root / "certs.json").exists():
        return (root / "certs.json").read_text(encoding="utf-8")
    try:
        return _data("", "certs.json")
    except FileNotFoundError:
        return None


def certificates() -> dict:
    """Only the exhaustive proofs that strictly match the current targets and prover."""
    text = _certs_text()
    try:
        return {} if text is None else _judged(text)[0]
    except CertsError:
        return {}


def environment() -> dict[str, str]:
    """What a proof ran on; it trusts this machine's libm, compiler and mpmath."""
    compiler = subprocess.run(["cc", "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    return {"platform": platform.platform(), "arch": platform.machine(), "compiler": compiler,
            "python": platform.python_version(), "mpmath": metadata.version("mpmath")}


INDEX_JS = """/* @ts-self-types="./index.d.ts" */
// Generated by certmath; do not edit.
// SPDX-License-Identifier: MIT OR Apache-2.0
export {{ certify, probeWitness, shader, WGSL_BUILTINS }} from "../web/certify.js";

export const wgsl = {wgsl};
"""

INDEX_D_TS = """// Generated by certmath; do not edit.
// SPDX-License-Identifier: MIT OR Apache-2.0
export * from "../web/certify.js";

/** certmath.wgsl as one string: put it in front of a shader and call `certmath_exp_bits(x)` and the rest. */
export declare const wgsl: string;
"""


def outputs(certs: dict | None = None) -> dict[str, str]:
    valid = certificates() if certs is None else certs
    files = {t.file: render(t, FUNCTIONS) for t in TARGETS}
    library = files["certmath.wgsl"]
    data = {
        "meta": {
            "librarySha256": hashlib.sha256(library.encode()).hexdigest(),
            "proverSha256": prover_hash(),
            "fingerprint": FINGERPRINT,
        },
        "library": library,
        "functions": {
            short(fn): {"about": fn.doc, "digest": cert["digest"], "chunks": cert["chunks"]}
            for fn in FUNCTIONS if (cert := valid.get(short(fn)))
        },
    }
    files["certify.html"] = _data("web", "page.html").replace(
        "/* certify.js */", _data("web", "certify.js")).replace("/* data */", json.dumps(data).replace("</", "<\\/"))
    files["index.js"] = INDEX_JS.format(wgsl=json.dumps(library))
    files["index.d.ts"] = INDEX_D_TS
    return files


def _write(path: Path, text: str) -> None:
    """Replace a file in one step, readable by everyone and with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.chmod(0o644)                    # mkstemp makes it 0600
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_certs(path: Path, certs: dict, environments: dict) -> None:
    used = {cert["environment"] for cert in certs.values()}
    meta = {"schema": SCHEMA, "fingerprint": FINGERPRINT,
            "environments": {key: value for key, value in environments.items() if key in used}}
    _write(path, json.dumps({"_meta": meta, **certs}, indent=1) + "\n")


def _check(root: Path | None) -> int:
    """Print what is stale or unproven. With no root, an installed copy: there are only certificates to check."""
    text, problem = _certs_text(root), None
    try:
        valid = _judged(text)[0] if text is not None else {}
    except CertsError as error:
        valid, problem = {}, error
    if problem:
        print(problem)
    stale = []
    if root is not None:
        folder = root / "generated"
        stale = [f for f, text in outputs(valid).items()
                 if not (folder / f).exists() or (folder / f).read_text(encoding="utf-8") != text]
        web_dir = root / "web"
        for wf in WEB_DEPS:
            wp = web_dir / wf
            if root != ROOT:
                if not wp.exists() or wp.read_text(encoding="utf-8") != _data("web", wf):
                    stale.append(f"web/{wf}")
            elif not wp.exists():
                stale.append(f"web/{wf}")
    unproven = [short(fn) for fn in FUNCTIONS if short(fn) not in valid]
    if stale:
        print("run generate:", *stale)
    if unproven:
        print("run prove:", *unproven)
    return int(bool(problem or stale or unproven))


def _generate(root: Path, certs: dict) -> None:
    for file, text in outputs(certs).items():
        _write(root / "generated" / file, text)
    if root != ROOT:                             # index.js and index.d.ts refer to these
        for file in WEB_DEPS:
            _write(root / "web" / file, _data("web", file))


def _prove(root: Path, names: list[str], step: int, threads: int) -> int:
    certs_path = root / "certs.json"
    if certs_path.exists():
        try:
            valid, environments = _judged(certs_path.read_text(encoding="utf-8"))
        except CertsError as error:
            print(f"refusing to overwrite malformed {certs_path}: {error}", file=sys.stderr)
            return 1
    else:
        try:
            fallback = _certs_text(root)
            valid, environments = _judged(fallback) if fallback is not None else ({}, {})
        except CertsError as error:
            print(f"starting from no certificates: {error}", file=sys.stderr)
            valid, environments = {}, {}
    _generate(root, valid)
    failed = False
    prover_c = (HERE / "prove.c").read_bytes()
    prover_sha, here = prover_hash(prover_c=prover_c), environment()
    key = _env_key(here)
    environments[key] = here
    selected = [(fn, target_hashes(fn)) for fn in FUNCTIONS if not names or short(fn) in names]
    with tempfile.TemporaryDirectory() as tmp:
        binary = build(tmp, prover_c=prover_c)
        pool = ProcessPoolExecutor(max_workers=threads) if threads > 1 else None
        try:
            for fn, targets in selected:
                name = short(fn)
                result = prove(name, step, threads, binary, pool=pool)
                cert = {"source": targets[C.file], "targets": targets, "prover": prover_sha,
                        "environment": key, **result}
                is_bad = cert["wrong"] > 0
                failed |= is_bad
                print(name, {k: v for k, v in result.items() if k != "chunks"}, flush=True)
                if step == 1:
                    if not is_bad and is_valid_cert(fn, cert, prover_sha):
                        valid[name] = cert
                    else:
                        valid.pop(name, None)
                        failed = True
                    ordered = {short(f): valid[short(f)] for f in FUNCTIONS if short(f) in valid}
                    _write_certs(root / "certs.json", ordered, environments)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
    _generate(root, valid)
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="certmath", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    workspace = argparse.ArgumentParser(add_help=False)
    workspace.add_argument("--out-dir", type=Path, metavar="DIR",
                           help="work on DIR/generated and DIR/certs.json instead of this checkout")

    sub.add_parser("generate", parents=[workspace], help="regenerate all files in generated/")
    sub.add_parser("check", parents=[workspace], help="verify all certificates, and the generated files")

    p_prove = sub.add_parser("prove", parents=[workspace], help="exhaustively prove functions on all 2^32 inputs")
    p_prove.add_argument("names", nargs="*", metavar="NAME")
    p_prove.add_argument("--step", type=int, default=1, help="test every Nth input; only 1 is a proof")
    p_prove.add_argument("--threads", type=int, default=8)

    p_sub = sub.add_parser("subset", help="emit a minimal single-file bundle for selected functions")
    p_sub.add_argument("target", choices=sorted(TARGETS_BY_ID))
    p_sub.add_argument("names", nargs="+", metavar="NAME")
    p_sub.add_argument("--out", type=Path, help="write to FILE instead of stdout")

    a = ap.parse_args(argv)
    by_name = {short(fn): fn for fn in FUNCTIONS}
    unknown = [n for n in getattr(a, "names", ()) if n not in by_name]
    if unknown:
        print(f"unknown function(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    if a.command == "subset":
        rendered = render_subset(TARGETS_BY_ID[a.target], [by_name[n] for n in a.names])
        if a.out:
            _write(a.out, rendered)
        else:
            sys.stdout.write(rendered)
        return 0

    root = a.out_dir.resolve() if a.out_dir else ROOT if IN_CHECKOUT else None
    if a.command == "check":
        return _check(root)
    if root is None:
        print(f"certmath {a.command} writes into a repository checkout, and this is an installed copy; "
              "pass --out-dir DIR to write there instead", file=sys.stderr)
        return 2
    if a.command == "generate":
        try:
            _generate(root, _judged(_certs_text(root) or "")[0])
        except CertsError as error:
            print(f"generating without certificates: {error}", file=sys.stderr)
            _generate(root, {})
        return 0
    try:
        validate_step_and_threads(a.step, a.threads)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2
    if util.find_spec("mpmath") is None:
        print("certmath prove needs mpmath: pip install 'certmath[prove]'", file=sys.stderr)
        return 2
    return _prove(root, a.names, a.step, a.threads)


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
