"""Check the core on an NVIDIA GPU, through CUDA and through WebGPU on Vulkan.

    nvidia.py [--smoke] [--require-wgsl]      on the machine with the GPU; writes nvidia.json
    nvidia.py --verify DIR [--require-wgsl]   back home; compares nvidia.json with certs.json

nvidia.json says in "mode" what was covered:

    cuda+webgpu      both, on every input
    cuda             CUDA on every input; WebGPU could not reach the card, and "wgsl_error" says why
    cpu-simulation   no NVIDIA GPU: the CUDA harness compiled for the CPU, on a sample. Proves nothing about a GPU

WebGPU needs a driver component that many CUDA machines lack, so by default "cuda" passes too, and says
that it is CUDA only. With --require-wgsl anything but "cuda+webgpu" fails.
Run it through `colablab run colablab.toml`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
DUAL, CUDA_ONLY, SIMULATION = "cuda+webgpu", "cuda", "cpu-simulation"
SOURCES = ("generated/certmath.h", "generated/certmath.wgsl", "certmath/check.cu", "web/certify.js", "web/certify_deno.js")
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


def source_hashes() -> dict[str, str]:
    """SHA-256 of the exact files that ran (with LF line endings)."""
    return {name: hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in SOURCES}


def version(*command: str, line: int = 0) -> str | None:
    code, text = shell(*command)
    return text.strip().splitlines()[line].strip() if code == 0 and text.strip() else None


def _parse_report(port: str, report: str, step: int) -> dict:
    out = {}
    for line in report.splitlines():
        name, digest, seconds, *chunks = line.split()
        out[name] = {"digest": digest, "seconds": float(seconds), "chunks": chunks}
        verdict = "" if step > 1 else "  matches" if (
            name in CERTS and digest == CERTS[name]["digest"] and chunks == CERTS[name]["chunks"]
        ) else "  DIFFERS"
        print(f"{port:5} {name:12} {digest} {seconds:>8} s{verdict}", flush=True)
    return out


def check(port: str, step: int) -> dict:
    """Fingerprints, seconds and per-sixteenth fingerprints of every function."""
    report = ports.run(port, NAMES, step)
    if report is None:
        raise RuntimeError(f"{port}: this machine lacks the toolchain or the device")
    return _parse_report(port, report, step)


def check_wgsl_with_adapter(step: int) -> tuple[dict, str]:
    """Run the WGSL sweep and bind the reported adapter to that exact Deno process."""
    report, stderr = ports.wgsl_with_stderr(NAMES, step)
    if report is None:
        raise RuntimeError("wgsl: this machine lacks the toolchain or the device")
    found = re.search(r"adapter: (.*)", stderr)
    sweep_adapter = found[1] if found else "none: " + " ".join(stderr.split())[-300:]
    if not is_nvidia(sweep_adapter):
        raise RuntimeError(f"wgsl sweep ran on non-NVIDIA or fallback adapter: {sweep_adapter}")
    return _parse_report("wgsl", report, step), sweep_adapter


def adapter() -> str:
    _, text = shell("deno", "run", "--unstable-webgpu", "--allow-read", str(HERE / "web/certify_deno.js"),
                    str(HERE / "generated/certmath.wgsl"), "1")
    found = re.search(r"adapter: (.*)", text)
    return found[1] if found else "none: " + " ".join(text.split())[-300:]


def is_nvidia(adapter: object) -> bool:
    if not isinstance(adapter, str):
        return False
    lower = adapter.lower()
    if "fallback false" not in lower or "fallback true" in lower:
        return False
    if any(token in lower for token in ("swiftshader", "llvmpipe", "lavapipe", "software", "microsoft basic render")):
        return False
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
    ap.add_argument("--verify", type=Path, metavar="DIR")
    ap.add_argument("--require-wgsl", action="store_true", help="fail unless WebGPU was checked on the GPU as well")
    a = ap.parse_args()
    if a.smoke and a.verify:
        ap.error("--smoke cannot be combined with --verify")
    if a.smoke and a.require_wgsl:
        ap.error("--smoke does not exercise WebGPU and cannot be combined with --require-wgsl")
    if a.verify:
        return verify(json.loads((a.verify / "nvidia.json").read_text()), a.require_wgsl)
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
    out = Path(os.environ.get("REFINERY_OUTPUT_DIR", "."), "nvidia.json")
    result = {
        "mode": CUDA_ONLY if real else SIMULATION,
        "gpu": gpu.strip() if real else None,
        "step": 1 if real else SAMPLE,
        "sources": source_hashes(),
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     "compiler": version("nvcc", "--version", line=-1) if real else version("c++", "--version")},
    }

    def save() -> None:
        out.write_text(json.dumps(result, indent=1) + "\n")

    result["cuda"] = check("cuda" if real else "cuda_harness_on_cpu", result["step"])
    save()
    if real:
        # WebGPU needs a driver this machine may lack, so failing to reach it is a result, not an error.
        result["adapter"] = reach_nvidia_with_vulkan(gpu.strip().split(", ")[1])
        result["versions"]["deno"] = version("deno", "--version")
        print("WebGPU adapter:", result["adapter"], flush=True)
        if is_nvidia(result["adapter"]):
            try:
                wgsl_data, sweep_adapter = check_wgsl_with_adapter(1)
                result["adapter"] = sweep_adapter
                result["wgsl"] = wgsl_data
                result["mode"] = DUAL
            except RuntimeError as error:
                result["wgsl_error"] = str(error)[-2000:]
        else:
            result["wgsl_error"] = f"no NVIDIA WebGPU adapter: {result['adapter']}"
        if "wgsl_error" in result:
            print(result["wgsl_error"], flush=True)
        save()
    print("mode:", result["mode"], flush=True)
    if a.require_wgsl and result["mode"] != DUAL:
        print(f"--require-wgsl: this run covered only {result['mode']}", file=sys.stderr)
        return 1
    if result["step"] == 1:
        return verify(result, require_wgsl=a.require_wgsl)
    return 0


def verify(result: dict, require_wgsl: bool = False) -> int:
    """Judge the returned fingerprints against the local proof, trusting nothing said remotely."""
    if not isinstance(result, dict):
        print("invalid report payload", file=sys.stderr)
        return 1
    gpu = result.get("gpu")
    if gpu is not None and (not isinstance(gpu, str) or not gpu.strip()):
        print(f"invalid gpu field: {gpu!r}", file=sys.stderr)
        return 1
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
    if not gpu and "wgsl" in result:
        print("CPU simulation cannot include wgsl results", file=sys.stderr)
        return 1
    if "wgsl" in result and "wgsl_error" in result:
        print("contradictory report: both wgsl and wgsl_error are present", file=sys.stderr)
        return 1
    if not isinstance(result.get("cuda"), dict):
        print("missing required cuda results", file=sys.stderr)
        return 1
    mode = SIMULATION if not gpu else DUAL if "wgsl" in result else CUDA_ONLY
    if result.get("mode") != mode:
        print(f"the report calls itself {result.get('mode')!r}, but its contents are {mode!r}", file=sys.stderr)
        return 1
    if mode == DUAL and not is_nvidia(result.get("adapter")):
        print(f"dual mode requires a non-fallback NVIDIA WebGPU adapter, got {result.get('adapter')!r}", file=sys.stderr)
        return 1
    if require_wgsl and mode != DUAL:
        print(f"--require-wgsl: the report covers only {mode}", file=sys.stderr)
        return 1
    if result.get("sources") != source_hashes():
        print("the report is for other sources than these, or does not say which", file=sys.stderr)
        return 1

    want = {n: c["digest"] for n, c in CERTS.items()} if step == 1 else ports.digests("c", NAMES, step)
    print("mode:", mode, "| GPU:", gpu or "none, a simulation on the CPU", "| WebGPU:", result.get("adapter", "not run"))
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
