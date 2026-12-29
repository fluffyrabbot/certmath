"""Check the core on an NVIDIA GPU, through CUDA and through WebGPU on Vulkan.

    nvidia.py [--smoke]      on the machine with the GPU; writes nvidia.json
    nvidia.py --verify DIR   back home; compares nvidia.json with certs.json

With no NVIDIA GPU it runs the CUDA harness on the CPU over a sample instead, and says so.
Run it through `colablab run colablab.toml`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if (_ROOT / 'certmath').is_dir() and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from certmath import ports
from certmath.__main__ import certificates, short
from certmath.functions import FUNCTIONS

HERE = Path(__file__).resolve().parents[2]
NAMES = [short(fn) for fn in FUNCTIONS]
CERTS = certificates()                           # only proofs of the code exactly as it is
SAMPLE = 1 << 12
if set(CERTS) != set(NAMES):
    sys.exit(f"Not proven as they stand: {', '.join(n for n in NAMES if n not in CERTS)}. Run python -m certmath prove.")
os.environ["PATH"] += ":/usr/local/cuda/bin"


def shell(*command: str, **env: str) -> tuple[int, str]:
    print("$", *command, flush=True)
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=240, env=os.environ | env)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, str(error)
    return run.returncode, run.stdout + run.stderr


def check(port: str, step: int) -> dict:
    """Fingerprints, seconds and per-sixteenth fingerprints of every function."""
    out = {}
    for line in ports.run(port, NAMES, step).splitlines():
        name, digest, seconds, *chunks = line.split()
        out[name] = {"digest": digest, "seconds": float(seconds), "chunks": chunks}
        verdict = "" if step > 1 else "  matches" if digest == CERTS[name]["digest"] else "  DIFFERS"
        print(f"{port:5} {name:12} {digest} {seconds:>8} s{verdict}", flush=True)
    return out


def adapter() -> str:
    _, text = shell("deno", "run", "--unstable-webgpu", "--allow-read", str(HERE / "web/certify_deno.js"),
                    str(HERE / "generated/certmath.wgsl"), "1")
    found = re.search(r"adapter: (.*)", text)
    return found[1] if found else "none: " + " ".join(text.split())[-300:]


def is_nvidia(adapter: str) -> bool:
    return "NVIDIA" in adapter or adapter.startswith("vendor 4318")


def reach_nvidia_with_vulkan(driver: str) -> str:
    """Get WebGPU onto the NVIDIA card, not a software renderer. Returns the adapter it found."""
    if not shutil.which("deno"):
        code, text = shell(sys.executable, "-m", "pip", "install", "-q", "deno")
        if code:
            return "none: could not install Deno. " + text[-300:]
    icd = Path("/tmp/nvidia_icd.json")
    icd.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {
        "library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}))
    os.environ["VK_ICD_FILENAMES"] = os.environ["VK_DRIVER_FILES"] = str(icd)
    seen = adapter()
    for packages in (["libvulkan1"], [f"libnvidia-gl-{driver.split('.')[0]}"]):
        if is_nvidia(seen):
            break
        shell("apt-get", "update", "-qq")
        code, text = shell("apt-get", "install", "-y", "-qq", *packages, DEBIAN_FRONTEND="noninteractive")
        print(text[-400:] if code else "installed", flush=True)
        seen = adapter()
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    if a.verify:
        return verify(json.loads((a.verify / "nvidia.json").read_text()))
    code, gpu = shell("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    real = code == 0
    if a.smoke:
        got = ports.digests("cuda" if real else "cuda_harness_on_cpu", NAMES, 1 << 14)
        want = ports.digests("c", NAMES, 1 << 14)
        print("smoke:", gpu.strip() if real else "no NVIDIA GPU, using the CPU",
              f"{len(got or {})}/{len(NAMES)} functions", flush=True)
        if not got or got != want:
            diff = [n for n in NAMES if (got or {}).get(n) != (want or {}).get(n)]
            print("smoke MISMATCH:", *diff, file=sys.stderr, flush=True)
            return 1
        return 0
    result = {"gpu": gpu.strip() if real else None, "step": 1 if real else SAMPLE}
    out = Path(os.environ.get("REFINERY_OUTPUT_DIR", "."), "nvidia.json")
    result["cuda"] = check("cuda" if real else "cuda_harness_on_cpu", result["step"])
    out.write_text(json.dumps(result, indent=1) + "\n")
    if real:
        result["nvcc"] = shell("nvcc", "--version")[1].strip().splitlines()[-1]
        # WebGPU needs a driver this machine may lack, so failing to reach it is a result, not an error.
        result["adapter"] = reach_nvidia_with_vulkan(gpu.strip().split(", ")[1])
        print("WebGPU adapter:", result["adapter"], flush=True)
        if is_nvidia(result["adapter"]):
            try:
                result["wgsl"] = check("wgsl", 1)
            except (RuntimeError, AttributeError) as error:
                result["wgsl_error"] = str(error)[-2000:]
                print(result["wgsl_error"], flush=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


def verify(result: dict) -> int:
    """Judge the returned fingerprints against the local proof, trusting nothing said remotely."""
    if not isinstance(result, dict):
        print("invalid report payload", file=sys.stderr)
        return 1
    gpu = result.get("gpu")
    step = result.get("step")
    if type(step) is not int or step < 1 or step > (1 << 14) or (step & (step - 1)):
        print(f"invalid step: {step!r}", file=sys.stderr)
        return 1
    if gpu and step != 1:
        print(f"real GPU run must cover step=1, got step={step}", file=sys.stderr)
        return 1
    if not gpu and step != SAMPLE:
        print(f"CPU simulation must use step={SAMPLE}, got step={step}", file=sys.stderr)
        return 1
    if not isinstance(result.get("cuda"), dict):
        print("missing required cuda results", file=sys.stderr)
        return 1

    want = {n: c["digest"] for n, c in CERTS.items()} if step == 1 else ports.digests("c", NAMES, step)
    print("GPU:", gpu or "none, a simulation on the CPU", "| WebGPU:", result.get("adapter", "not run"))
    failed = False
    for port in ("cuda", "wgsl"):
        if port not in result:
            print(f"{port}: not checked. {result.get('wgsl_error', '')[:300]}")
            continue
        entries = result[port]
        if not isinstance(entries, dict):
            print(f"{port}: malformed port payload", file=sys.stderr)
            failed = True
            continue
        missing = [n for n in want if n not in entries]
        extra = [n for n in entries if n not in want]
        wrong = []
        for n, want_digest in want.items():
            rec = entries.get(n)
            if not isinstance(rec, dict) or rec.get("digest") != want_digest:
                wrong.append(n)
                continue
            if step == 1:
                chunks = rec.get("chunks")
                if not isinstance(chunks, list) or chunks != CERTS[n]["chunks"]:
                    wrong.append(n)
        failed |= bool(missing or extra or wrong)
        print(f"{port}: {len(want) - len(wrong)} of {len(want)} functions match on "
              + ("every input" if step == 1 else f"one input in {step}"), *wrong)
        if missing:
            print(f"{port}: missing functions:", *missing, file=sys.stderr)
        if extra:
            print(f"{port}: unexpected functions:", *extra, file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
