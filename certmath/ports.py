"""Run the generated code in each language and compare fingerprints.

Each runner covers every `step`-th input (a power of two) and returns lines that start
"FUNCTION DIGEST", or None if this machine lacks the toolchain. C is the reference, since
`prove.py` proves it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .emit import SWIFT as SWIFT_TARGET
from .prove import GENERATED, HERE, add, build

WEB = GENERATED.parent / "web"

RUST = """extern crate certmath;
fn digest(f: fn(u32) -> u32, step: usize) -> u64 {
    let (mut d0, mut d1) = (0u32, 0u32);
    for i in (0..1u64 << 32).step_by(step) {
        let x = i as u32;
        let mut h = (f(x) ^ x.wrapping_mul(0x9E3779B1)).wrapping_mul(0x85EBCA6B);
        h ^= h >> 15;
        d0 = d0.wrapping_add(h);
        d1 = d1.wrapping_add(h.wrapping_mul(0xC2B2AE35) ^ h >> 13);
    }
    (d1 as u64) << 32 | d0 as u64
}
fn main() {
%(calls)s
}
"""

SWIFT = """func digest(_ f: (UInt32) -> UInt32, _ step: UInt64) -> String {
    var d0: UInt32 = 0, d1: UInt32 = 0, i: UInt64 = 0
    while i < 1 << 32 {
        let x = UInt32(i)
        var h = (f(x) ^ x &* 0x9E3779B1) &* 0x85EBCA6B
        h ^= h >> 15
        d0 = d0 &+ h
        d1 = d1 &+ (h &* 0xC2B2AE35 ^ h >> 13)
        i += step
    }
    let s = String(UInt64(d1) << 32 | UInt64(d0), radix: 16)
    return String(repeating: "0", count: 16 - s.count) + s
}
%(calls)s
"""

METAL_KERNEL = """
kernel void digest_%(name)s(device atomic_uint* total [[buffer(0)]], constant uint2& batch [[buffer(1)]],
                            uint id [[thread_position_in_grid]]) {
    uint d0 = 0, d1 = 0;
    for (uint i = 0; i < 256; i++) {
        const uint x = batch.x + (id * 256 + i) * batch.y;
        uint h = (certmath_%(name)s_bits(x) ^ (x * 0x9E3779B1u)) * 0x85EBCA6Bu;
        h ^= h >> 15;
        d0 += h;
        d1 += (h * 0xC2B2AE35u) ^ (h >> 13);
    }
    atomic_fetch_add_explicit(&total[0], d0, memory_order_relaxed);
    atomic_fetch_add_explicit(&total[1], d1, memory_order_relaxed);
}
"""

# Test under MTLMathMode.fast, the mode that gives the compiler the most freedom, whatever the default is.
METAL_HOST = """import Metal
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { exit(77) }
let opts = MTLCompileOptions()
if #available(macOS 15.0, *) { opts.mathMode = .fast }
let library = try device.makeLibrary(source: String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8), options: opts)
guard let step = UInt32(CommandLine.arguments[2]), step >= 1, step <= (1 << 14), (step & (step - 1)) == 0 else {
    exit(2)
}
for name in CommandLine.arguments[3...] {
    let state = try device.makeComputePipelineState(function: library.makeFunction(name: "digest_" + name)!)
    let total = device.makeBuffer(length: 8, options: .storageModeShared)!
    let perChunk = (1 << 28) / Int(step)
    for chunk in 0..<16 {
        var batch = SIMD2<UInt32>(UInt32(chunk) << 28, step)
        let commands = queue.makeCommandBuffer()!, pass = commands.makeComputeCommandEncoder()!
        pass.setComputePipelineState(state)
        pass.setBuffer(total, offset: 0, index: 0)
        pass.setBytes(&batch, length: 8, index: 1)
        pass.dispatchThreads(MTLSize(width: perChunk / 256, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        pass.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { fatalError("\\(error)") }
    }
    let d = total.contents().bindMemory(to: UInt32.self, capacity: 2)
    print(name, String(format: "%%08x%%08x", d[1], d[0]))
}
"""


def _output(run: subprocess.CompletedProcess) -> str | None:
    if run.returncode == 77:
        return None
    if run.returncode:
        raise RuntimeError(run.stderr or run.stdout)
    return run.stdout


def _run(*command: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in command], capture_output=True, text=True)


def _compiled(tmp: Path, file: str, text: str, *command: str) -> subprocess.CompletedProcess:
    (tmp / file).write_text(text)
    done = _run(*command)
    if done.returncode:
        raise RuntimeError(done.stderr)
    return _run(tmp / "run")


def _c_chunks(names, step, tmp) -> dict[str, list[str]]:
    binary = build(str(tmp))
    out = {}
    for name in names:
        run = _run(binary, name, 0, 16, step)
        if run.returncode != 0:
            raise RuntimeError(run.stderr or run.stdout or f"prove failed for {name}")
        lines = run.stdout.splitlines()
        bad = [line for line in lines if line.startswith("bad ")]
        if bad:
            raise RuntimeError(f"C reference reported bad output for {name}: {bad[0]}")
        chunks = [line.split()[2] for line in lines if line.startswith("digest ")]
        if len(chunks) != 16:
            raise RuntimeError(f"C reference returned {len(chunks)} chunks for {name}")
        out[name] = chunks
    return out


def c(names, step, tmp):
    return "".join(f"{name} {add(chunks)}\n" for name, chunks in _c_chunks(names, step, tmp).items())


def rust(names, step, tmp):
    rustc = shutil.which("rustc") or os.path.expanduser("~/.cargo/bin/rustc")
    if not os.path.exists(rustc):
        return None
    rlib = tmp / "libcertmath.rlib"
    lib_build = _run(rustc, "--edition", "2021", "--crate-type", "lib", "--crate-name", "certmath",
                     "-O", "-D", "warnings", GENERATED / "certmath.rs", "-o", rlib)
    if lib_build.returncode:
        raise RuntimeError(lib_build.stderr)
    calls = "\n".join(f'    println!("{n} {{:016x}}", digest(certmath::{n}_bits, {step}));' for n in names)
    return _output(_compiled(tmp, "main.rs", RUST % {"calls": calls},
                            rustc, "--edition", "2021", "-O", "-D", "warnings",
                            "--extern", f"certmath={rlib}", tmp / "main.rs", "-o", tmp / "run"))


def swift(names, step, tmp):
    if not shutil.which("swiftc"):
        return None
    calls = "\n".join(f'print("{n}", digest({SWIFT_TARGET.public_name(f"certmath_{n}_bits")}, {step}))' for n in names)
    return _output(_compiled(tmp, "main.swift", SWIFT % {"calls": calls},
                            "swiftc", "-O", GENERATED / "CertMath.swift", tmp / "main.swift", "-o", tmp / "run"))


def metal(names, step, tmp):
    if not (shutil.which("swiftc") and shutil.which("xcrun")):
        return None
    kernels = "".join(METAL_KERNEL % {"name": n} for n in names)
    (tmp / "kernels.metal").write_text((GENERATED / "certmath.metal").read_text() + "\nusing namespace metal;\n" + kernels)
    (tmp / "host.swift").write_text(METAL_HOST.replace("%%", "%"))
    done = _run("swiftc", "-O", tmp / "host.swift", "-o", tmp / "run")
    if done.returncode:
        raise RuntimeError(done.stderr)
    return _output(_run(tmp / "run", tmp / "kernels.metal", step, *names))


def wgsl_with_stderr(names, step) -> tuple[str | None, str]:
    validate_port_step("wgsl", step)
    if not shutil.which("deno"):
        return None, ""
    done = _run("deno", "run", "--unstable-webgpu", "--allow-read", WEB / "certify_deno.js",
                GENERATED / "certmath.wgsl", step, *names)
    return _output(done), done.stderr


def wgsl(names, step, tmp):
    return wgsl_with_stderr(names, step)[0]


def cuda(names, step, tmp):
    if not (shutil.which("nvcc") and shutil.which("nvidia-smi") and _run("nvidia-smi", "-L").returncode == 0):
        return None
    return _harness(names, step, tmp, "nvcc", "-O3", "-std=c++17")


def cuda_harness_on_cpu(names, step, tmp):
    """The CUDA harness compiled as plain C++, to test it on a machine without a GPU."""
    return _harness(names, step, tmp, "c++", "-O3", "-std=c++17", "-x", "c++")


def _harness(names, step, tmp, *compiler):
    done = _run(*compiler, "-I", GENERATED, HERE / "check.cu", "-o", tmp / "run")
    if done.returncode:
        raise RuntimeError(done.stderr)
    return _output(_run(tmp / "run", step, *names))


PORTS = {"c": c, "rust": rust, "swift": swift, "metal": metal, "wgsl": wgsl, "cuda": cuda,
         "cuda_harness_on_cpu": cuda_harness_on_cpu}
MAX_STEP = {
    "c": 1 << 28, "rust": 1 << 28, "swift": 1 << 28,
    "metal": 1 << 14, "wgsl": 1 << 14, "cuda": 1 << 14, "cuda_harness_on_cpu": 1 << 14,
}


def validate_port_step(port: str, step: int) -> None:
    if port not in PORTS:
        raise ValueError(f"unknown port: {port!r}")
    limit = MAX_STEP[port]
    if type(step) is not int or step < 1 or step > limit or (step & (step - 1)) != 0:
        raise ValueError(f"step for {port} must be a power of two in [1, {limit}], got {step!r}")


def run(port: str, names: list[str], step: int) -> str | None:
    validate_port_step(port, step)
    with tempfile.TemporaryDirectory() as tmp:
        return PORTS[port](names, step, Path(tmp))


def c_chunks(names: list[str], step: int) -> dict[str, list[str]]:
    """The 16 chunk fingerprints of each function from the C port."""
    validate_port_step("c", step)
    with tempfile.TemporaryDirectory() as tmp:
        return _c_chunks(names, step, Path(tmp))


def digests(port: str, names: list[str], step: int) -> dict[str, str] | None:
    out = run(port, names, step)
    return None if out is None else dict(line.split()[:2] for line in out.splitlines())
