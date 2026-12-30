#!/usr/bin/env python3
"""Compare certs.json with CORE-MATH, an independent correctly rounded library, on all 2^32 inputs.

    python3 scripts/verify_core_math.py [--core-math-dir DIR] [--threads N] [--step N] [NAME ...]

CORE-MATH (https://core-math.gitlabpages.inria.fr/) has a binary32 version of 27 of the 40 functions; it
has none of sqrt. Each is compiled from one pinned commit and run on every input, and the fingerprints of
all 16 chunks must equal those in certs.json. The only adjustment is that every NaN becomes 0x7fc00000,
as certmath defines. Nothing of certmath runs unless a chunk differs; then its C port finds the input.

Without --core-math-dir the commit is cloned into a temporary directory. Needs git and a C compiler.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certmath import ports  # noqa: E402
from certmath.__main__ import certificates  # noqa: E402
from certmath.prove import GENERATED, add, validate_step_and_threads  # noqa: E402

URL = "https://gitlab.inria.fr/core-math/core-math.git"
COMMIT = "441f0ee772d5643ff21b223ebdaf320505302694"
SHARED = ("exp exp2 exp10 expm1 log log2 log10 log1p sin cos tan sinpi cospi asin acos atan "
          "sinh cosh tanh asinh acosh atanh rsqrt cbrt erf erfc lgamma").split()

HARNESS = r"""
#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include "certmath.h"
float CORE_MATH(float x);

static uint32_t reference(uint32_t x) {
    float f;
    memcpy(&f, &x, 4);
    f = CORE_MATH(f);
    if (isnan(f)) return 0x7fc00000u;
    memcpy(&x, &f, 4);
    return x;
}
static uint32_t step, digests[16][2];
static atomic_uint next_chunk;
static void *work(void *unused) {
    for (uint32_t c; (c = atomic_fetch_add(&next_chunk, 1)) < 16;) {
        uint32_t d0 = 0, d1 = 0;
        for (uint32_t i = 0; i < 1u << 28; i += step) {
            const uint32_t x = (c << 28) + i;
            uint32_t h = (reference(x) ^ x * 0x9E3779B1u) * 0x85EBCA6Bu;
            h ^= h >> 15;
            d0 += h;
            d1 += h * 0xC2B2AE35u ^ h >> 13;
        }
        digests[c][0] = d0;
        digests[c][1] = d1;
    }
    return unused;
}
// THREADS STEP: the fingerprints of all chunks. THREADS STEP CHUNK: the first input where the two differ.
int main(int argc, char **argv) {
    if (argc < 3 || fegetround() != FE_TONEAREST) return 2;
    const int threads = atoi(argv[1]);
    step = (uint32_t)atoi(argv[2]);
    if (argc > 3) {
        const uint32_t first = (uint32_t)atoi(argv[3]) << 28;
        for (uint32_t i = 0; i < 1u << 28; i += step) {
            const uint32_t x = first + i, want = reference(x), got = CERTMATH(x);
            if (want == got) continue;
            printf("x = %08x: certmath %08x, CORE-MATH %08x\n", x, got, want);
            break;
        }
        return 0;
    }
    pthread_t pool[64];
    for (int t = 0; t < threads; t++) if (pthread_create(&pool[t], NULL, work, NULL)) return 3;
    for (int t = 0; t < threads; t++) pthread_join(pool[t], NULL);
    for (int c = 0; c < 16; c++) printf("%08x%08x\n", digests[c][1], digests[c][0]);
    return 0;
}
"""


def run(*command: object, cwd: Path | None = None) -> str:
    done = subprocess.run([str(c) for c in command], cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{' '.join(map(str, command[:4]))} ... failed:\n{(done.stderr or done.stdout)[-2000:]}")
    return done.stdout


def checkout(directory: Path) -> Path:
    print(f"cloning CORE-MATH {COMMIT[:7]}", flush=True)
    run("git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", URL, directory)
    run("git", "sparse-checkout", "set", "src/binary32", cwd=directory)
    run("git", "-c", "advice.detachedHead=false", "checkout", "--quiet", COMMIT, cwd=directory)
    return directory


def check_pin(directory: Path) -> None:
    head = run("git", "rev-parse", "HEAD", cwd=directory).strip()
    if head != COMMIT:
        sys.exit(f"{directory} is at {head}, not at the pinned {COMMIT}")
    if run("git", "status", "--porcelain", "--untracked-files=no", "--", "src/binary32", cwd=directory).strip():
        sys.exit(f"{directory} has local changes in src/binary32")


def compare(name: str, source: Path, want: list[str], threads: int, step: int, tmp: Path) -> bool:
    binary = tmp / name
    run(os.environ.get("CC", "cc"), "-O3", "-march=native", "-ffp-contract=off", "-w", "-I", GENERATED,
        f"-DCORE_MATH=cr_{name}f", f"-DCERTMATH=certmath_{name}_bits", tmp / "harness.c", source,
        "-o", binary, "-lm", "-lpthread")
    start = time.monotonic()
    chunks = run(binary, threads, step).split()
    bad = [c for c in range(16) if chunks[c] != want[c]]
    print(f"{name:8} {add(chunks)}  {16 - len(bad)}/16 chunks match  {time.monotonic() - start:.1f} s", flush=True)
    if bad:
        print("  ", run(binary, 1, step, bad[0]).strip(), flush=True)
    return not bad


def expected(names: list[str], step: int) -> dict[str, list[str]]:
    if step == 1:
        certs = certificates()
        missing = [n for n in names if n not in certs]
        if missing:
            sys.exit(f"no valid certificate for {', '.join(missing)}; see python -m certmath check")
        return {n: certs[n]["chunks"] for n in names}
    return ports.c_chunks(names, step)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"default: all {len(SHARED)}")
    ap.add_argument("--core-math-dir", type=Path, help="a clone of CORE-MATH at the pinned commit")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--step", type=int, default=1, help="test every Nth input, against the C port; only 1 is exhaustive")
    a = ap.parse_args()
    unknown = [n for n in a.names if n not in SHARED]
    if unknown:
        sys.exit(f"not shared with CORE-MATH: {', '.join(unknown)}")
    try:
        validate_step_and_threads(a.step, a.threads)
    except ValueError as error:
        sys.exit(str(error))
    names = [n for n in SHARED if not a.names or n in a.names]
    want = expected(names, a.step)
    with tempfile.TemporaryDirectory(prefix="certmath-core-math-") as tmp_name:
        tmp = Path(tmp_name)
        core = a.core_math_dir.resolve() if a.core_math_dir else checkout(tmp / "core-math")
        check_pin(core)
        (tmp / "harness.c").write_text(HARNESS)
        good = [n for n in names
                if compare(n, core / "src" / "binary32" / n / f"{n}f.c", want[n], a.threads, a.step, tmp)]
    print(f"{len(good)}/{len(names)} functions identical to CORE-MATH {COMMIT[:7]} on "
          + ("all 2^32 inputs" if a.step == 1 else f"one input in {a.step} (a sample, not a proof)"))
    return int(len(good) != len(names))


if __name__ == "__main__":
    sys.exit(main())
